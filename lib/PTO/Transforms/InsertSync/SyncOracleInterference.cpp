// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

//===- SyncOracleInterference.cpp - Oracle non-interference gate -----------===//
//
// Implements G2 live event and buffer intervals over emitted IR and pre-codegen
// records. Shared slot-family recognition stays in SyncOracleExtract.
//===----------------------------------------------------------------------===//

#include "PTO/Transforms/InsertSync/SyncOracleGates.h"
#include "SyncOracleControlFlow.h"
#include "PTO/IR/PTO.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include <algorithm>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <tuple>

using namespace mlir;
using namespace mlir::pto;
using namespace mlir::pto::oracle;

/// The `scf.if`/`scf.index_switch` REGIONS enclosing `op`, outermost first.
/// Loops are skipped on purpose. Two ops in different blocks of the same loop nest
/// are still reached together whenever the loop body runs at all, and requiring the
/// two halves of an event pair to share a block would reject the set-outside /
/// wait-inside priming idiom, which is what the corpus overwhelmingly emits.
llvm::SmallVector<mlir::Region*, mlir::pto::kValue4> mlir::pto::oracle::detail::conditionalGuards(Operation* op)
{
    llvm::SmallVector<mlir::Region*, mlir::pto::kValue4> guards;
    for (Operation* p = op; p; p = p->getParentOp()) {
        Operation* parent = p->getParentOp();
        if (parent && isa<scf::IfOp, scf::IndexSwitchOp>(parent)) {
            guards.push_back(p->getParentRegion());
        }
    }
    std::reverse(guards.begin(), guards.end());
    return guards;
}

llvm::StringRef mlir::pto::oracle::interferenceKindName(InterferenceKind kind)
{
    switch (kind) {
        case InterferenceKind::EventIdNested:
            return "event-id-nested";
        case InterferenceKind::EventIdWaitWithoutSet:
            return "event-id-wait-without-set";
        case InterferenceKind::EventIdUnclosed:
            return "event-id-unclosed";
        case InterferenceKind::EventIdPairGuardMismatch:
            return "event-id-pair-guard-mismatch";
        case InterferenceKind::BufIdNested:
            return "buf-id-nested";
        case InterferenceKind::BufIdReleaseWithoutAcquire:
            return "buf-id-release-without-acquire";
        case InterferenceKind::BufIdUnclosed:
            return "buf-id-unclosed";
        case InterferenceKind::BufIdPipeMismatch:
            return "buf-id-pipe-mismatch";
        case InterferenceKind::BufIdSinglePipe:
            return "buf-id-single-pipe";
        case InterferenceKind::BufIdTooManyPipes:
            return "buf-id-spans-more-than-2-pipes";
        case InterferenceKind::BufIdPairSplitAcrossBlocks:
            return "buf-id-pair-split-across-blocks";
        case InterferenceKind::BufIdDirectionalModeUnsupported:
            return "buf-id-directional-mode-unsupported";
    }
    return "?";
}

llvm::StringRef mlir::pto::oracle::severityName(Severity severity)
{
    return severity == Severity::Warning ? "warning" : "error";
}

namespace {

/// One live get_buf, remembered so its release can be checked against it: the
/// release must be on the same pipe (B4) and in the same block (B7).
struct BufOpen {
    unsigned order;
    PipelineType pipe;
    mlir::Block* block;
};

/// One live interval stack per id key. `depth > 1` means two hazards hold the
/// same id at once -- the bug G2 exists to find.
/// An open interval owned by nothing in particular. The IR view has no notion of an
/// owning hazard (a rotating pair's ops carry eventId = -1 there), so it passes this
/// and every overlap conflicts, exactly as before.
constexpr int64_t kNoOwner = -1;

/// One open interval. `op` is null in the pre-codegen record view, which carries no
/// ops; a null disables only the checks that need a position in the IR.
struct Open {
    unsigned order;
    int64_t owner;
    Operation* op;
    bool slotFamily = false;
};

struct LiveIntervals {
    llvm::SmallVector<Open> opens;

    /// Returns the order of an already-live interval that CONFLICTS with this open, or
    /// -1 if this open is legal.
    /// Two opens with the same non-sentinel owner do NOT conflict: they are two halves
    /// of ONE hazard -- the loop-carried compensation pair and the in-body pair it
    /// primes, which share the rotating ids by construction (one stamp covers set,
    /// wait, head and tail alike). Anything else still conflicts, INCLUDING a
    /// compensation op against a different hazard, which is the whole point of keying on
    /// the owner rather than just skipping compensation records.
    int64_t open(unsigned order, int64_t owner = kNoOwner, Operation* op = nullptr)
    {
        int64_t live = -1;
        for (const auto& o : opens) {
            if (owner != kNoOwner && o.owner == owner) {
                continue; // same hazard: its own prime/drain, not a competing interval
            }
            live = int64_t(o.order);
            break;
        }
        opens.push_back({order, owner, op});
        return live;
    }
    /// The interval this close pops, or nullopt when there is none to pop.
    std::optional<Open> close()
    {
        if (opens.empty()) {
            return std::nullopt;
        }
        Open top = opens.back();
        opens.pop_back();
        return top;
    }
};

std::string eventKeyName(PipelineType src, PipelineType dst, int64_t id)
{
    return (oracle::pipelineTypeName(src) + "->" + oracle::pipelineTypeName(dst) + " id=" + llvm::Twine(id)).str();
}

/// The shared scan. `Key` is whatever makes two intervals conflict.
template <typename KeyT>
void scanOpen(
    llvm::DenseMap<KeyT, LiveIntervals>& live, const KeyT& key, unsigned order, llvm::StringRef opName,
    llvm::StringRef keyName, InterferenceKind nestedKind, llvm::SmallVectorImpl<InterferenceViolation>& out,
    int64_t owner = kNoOwner, Operation* op = nullptr)
{
    int64_t alreadyLive = live[key].open(order, owner, op);
    if (alreadyLive >= 0) {
        out.push_back(
            {nestedKind, Severity::Error, order, unsigned(alreadyLive), opName.str(), keyName.str(),
             "this id is still live from the interval opened earlier; two "
             "overlapping hazards share it"});
    }
}

template <typename KeyT>
void scanClose(
    llvm::DenseMap<KeyT, LiveIntervals>& live, const KeyT& key, unsigned order, llvm::StringRef opName,
    llvm::StringRef keyName, InterferenceKind orphanKind, llvm::SmallVectorImpl<InterferenceViolation>& out,
    Operation* op = nullptr)
{
    std::optional<Open> opened = live[key].close();
    if (!opened) {
        out.push_back(
            {orphanKind, Severity::Error, order, 0, opName.str(), keyName.str(),
             "closes an id that no earlier op opened"});
        return;
    }
    // The two halves must be equally guarded, or a path runs one without the other.
    // A flattened scan cannot see this: the counts balance and the stack pairs them.
    const bool guardMismatch =
        op && opened->op && oracle::detail::conditionalGuards(opened->op) != oracle::detail::conditionalGuards(op);
    if (guardMismatch) {
        out.push_back(
            {InterferenceKind::EventIdPairGuardMismatch, Severity::Error, order, opened->order, opName.str(),
             keyName.str(),
             "this op and the one that opened the id sit under different "
             "conditionals, so some path executes one without the other: a "
             "wait with no set hangs, a set with no wait leaks the id"});
    }
}

using EventLiveIntervals = llvm::DenseMap<std::tuple<int, int, int64_t>, LiveIntervals>;

void closeOwnedSlotInterval(
    EventLiveIntervals& eventLive, const std::tuple<int, int, int64_t>& key, int64_t owner, unsigned order,
    llvm::StringRef keyName, llvm::SmallVectorImpl<InterferenceViolation>& violations)
{
    auto& opens = eventLive[key].opens;
    for (auto it = opens.rbegin(); it != opens.rend(); ++it) {
        if (it->slotFamily && it->owner == owner) {
            opens.erase(std::next(it).base());
            return;
        }
    }
    scanClose(eventLive, key, order, "slot_family", keyName, InterferenceKind::EventIdWaitWithoutSet, violations);
}
} // namespace

namespace {
class SyncOracleInterference {
public:
    llvm::SmallVector<InterferenceViolation> check(llvm::ArrayRef<IRSyncRecord> records)
    {
        slotBoundaries = collectMatchedSlotBoundaries(records);
        auto unprimed = collectUnprimedSlotFamilies(records, slotBoundaries);
        slotBoundaries.append(unprimed.begin(), unprimed.end());
        for (unsigned index = 0; index < slotBoundaries.size(); ++index) {
            const auto& group = slotBoundaries[index];
            knownBoundaries.insert(group.operations.begin(), group.operations.end());
            slotOperations.insert(group.operations.begin(), group.operations.end());
            slotOperations.insert(group.bodyOperations.begin(), group.bodyOperations.end());
            slotStarts[group.first].push_back(index);
            slotEnds[group.last].push_back(index);
        }
        for (const IRSyncRecord& rec : records) {
            auto start = slotStarts.find(rec.op);
            if (start != slotStarts.end()) {
                for (unsigned index : start->second) {
                    scanSlotBoundary(rec, index, true);
                }
            }
            scanRecord(rec);
            auto end = slotEnds.find(rec.op);
            if (end != slotEnds.end()) {
                for (unsigned index : llvm::reverse(end->second)) {
                    scanSlotBoundary(rec, index, false);
                }
            }
        }

        checkBufferPipes();

        checkLeaks();

        return violations;
    }

private:
    llvm::SmallVector<SlotBoundaryGroup> slotBoundaries;
    llvm::SmallPtrSet<Operation*, kValue8> knownBoundaries;
    llvm::SmallPtrSet<Operation*, kValue8> slotOperations;
    llvm::DenseMap<Operation*, llvm::SmallVector<unsigned>> slotStarts;
    llvm::DenseMap<Operation*, llvm::SmallVector<unsigned>> slotEnds;

    void scanSlotBoundary(const IRSyncRecord& rec, unsigned groupIndex, bool opening)
    {
        const SlotBoundaryGroup& group = slotBoundaries[groupIndex];
        const int64_t owner = static_cast<int64_t>(groupIndex);
        for (int id : group.eventIds) {
            auto key = std::make_tuple(int(group.srcPipe), int(group.dstPipe), int64_t(id));
            std::string name = eventKeyName(group.srcPipe, group.dstPipe, id);
            if (opening) {
                scanOpen(
                    eventLive, key, rec.order, rec.opName, name, InterferenceKind::EventIdNested, violations, owner,
                    group.carrier);
                eventLive[key].opens.back().slotFamily = true;
            } else {
                closeOwnedSlotInterval(eventLive, key, owner, rec.order, name, violations);
            }
        }
    }

    void scanForeignDynamic(const IRSyncRecord& rec)
    {
        Value eventId;
        if (auto set = dyn_cast_or_null<pto::SetFlagDynOp>(rec.op)) {
            eventId = set.getEventId();
        } else if (auto wait = dyn_cast_or_null<pto::WaitFlagDynOp>(rec.op)) {
            eventId = wait.getEventId();
        }
        auto selector = eventId ? decodeDynamicEventSelector(eventId) : std::nullopt;
        llvm::SmallVector<std::pair<int64_t, unsigned>> hits;
        for (const auto& entry : eventLive) {
            auto [src, dst, id] = entry.first;
            const bool sameChannel = src == int(rec.srcPipeType) && dst == int(rec.dstPipeType);
            const bool maySelect = !selector || llvm::is_contained(selector->eventIds, id);
            if (sameChannel && maySelect && !entry.second.opens.empty()) {
                hits.emplace_back(id, entry.second.opens.front().order);
            }
        }
        llvm::sort(hits);
        for (const auto& [id, since] : hits) {
            violations.push_back(
                {InterferenceKind::EventIdNested, Severity::Error, rec.order, since, rec.opName,
                 eventKeyName(rec.srcPipeType, rec.dstPipeType, id),
                 "an unowned dynamic operation can access an id reserved by a slot family"});
        }
        if (hits.empty()) {
            const auto kind = rec.opName == "pto.wait_flag_dyn" ? InterferenceKind::EventIdWaitWithoutSet
                                                                : InterferenceKind::EventIdPairGuardMismatch;
            violations.push_back(
                {kind, Severity::Error, rec.order, rec.order, rec.opName,
                 eventKeyName(rec.srcPipeType, rec.dstPipeType, -1),
                 "an unowned dynamic operation does not belong to any verified slot family"});
        }
    }
    llvm::SmallVector<InterferenceViolation> violations;

    // Event ids are per-(src,dst) disjoint hardware; buffer ids are a global pool.
    llvm::DenseMap<std::tuple<int, int, int64_t>, LiveIntervals> eventLive;
    // Buffer ids need more than a depth counter: the release must match the
    // acquire's pipe (B4) and block (B7), so remember both per open interval.
    llvm::DenseMap<int64_t, llvm::SmallVector<BufOpen>> bufLive;
    std::map<int64_t, std::set<int>> bufPipes; // ordered: deterministic reporting

    void scanEvent(const IRSyncRecord& rec)
    {
        auto key = std::make_tuple(int(rec.srcPipeType), int(rec.dstPipeType), rec.eventId);
        std::string name = eventKeyName(rec.srcPipeType, rec.dstPipeType, rec.eventId);
        const bool reserved = llvm::any_of(eventLive[key].opens, [](const Open& open) { return open.slotFamily; });
        if (reserved) {
            violations.push_back(
                {InterferenceKind::EventIdNested, Severity::Error, rec.order, eventLive[key].opens.front().order,
                 rec.opName, name, "an unowned static operation can access an id reserved by a slot family"});
            return;
        }
        if (rec.opName == "pto.set_flag") {
            scanOpen(
                eventLive, key, rec.order, rec.opName, name, InterferenceKind::EventIdNested, violations, kNoOwner,
                rec.op);
        } else {
            scanClose(
                eventLive, key, rec.order, rec.opName, name, InterferenceKind::EventIdWaitWithoutSet, violations,
                rec.op);
        }
    }

    void pairBuffer(const IRSyncRecord& rec, const std::string& key)
    {
        if (rec.opName == "pto.get_buf") {
            // B1: re-acquiring a live id. Covers same-pipe nesting and
            // cross-pipe interleave alike -- both are "opened twice".
            auto& live = bufLive[rec.bufId];
            if (!live.empty()) {
                violations.push_back(
                    {InterferenceKind::BufIdNested, Severity::Error, rec.order, live.front().order, rec.opName, key,
                     "this id is still live from the interval opened earlier; a "
                     "second acquire double-increments the counter and the get may "
                     "never pop"});
            }
            live.push_back({rec.order, rec.srcPipeType, rec.block});
        } else {
            auto& live = bufLive[rec.bufId];
            if (live.empty()) {
                // B2
                violations.push_back(
                    {InterferenceKind::BufIdReleaseWithoutAcquire, Severity::Error, rec.order, 0, rec.opName, key,
                     "closes an id that no earlier get_buf opened"});
            } else {
                BufOpen open = live.back();
                live.pop_back();
                // B4: the release must be on the same pipe as its acquire.
                if (open.pipe != rec.srcPipeType) {
                    violations.push_back(
                        {InterferenceKind::BufIdPipeMismatch, Severity::Error, rec.order, open.order, rec.opName, key,
                         "released on " + oracle::pipelineTypeName(rec.srcPipeType).str() + " but acquired on " +
                             oracle::pipelineTypeName(open.pipe).str() + "; the token brackets one op on one pipe"});
                }
                // B7: the pair must sit in one block, or only one arm may execute.
                if (open.block && rec.block && open.block != rec.block) {
                    violations.push_back(
                        {InterferenceKind::BufIdPairSplitAcrossBlocks, Severity::Error, rec.order, open.order,
                         rec.opName, key,
                         "get_buf and rls_buf are in different blocks; if they are in "
                         "different control-flow arms only one executes and the id's "
                         "counters desync"});
                }
            }
        }
    }

    void scanBuffer(const IRSyncRecord& rec)
    {
        // Buffer-ID legality. See SyncOracleGates.h for the rules, and
        // docs/bufid_sync_a5_design.md "Correctness Invariants" for the protocol.
        std::string key = ("buf_id=" + llvm::Twine(rec.bufId)).str();

        // Track pipes-per-id (B5/B6) for the bidirectional token only: the
        // directional mode has a different pipe discipline and is deferred.
        if (rec.mode == 0) {
            bufPipes[rec.bufId].insert(int(rec.srcPipeType));
        }

        // The strict pairing discipline is defined for the bidirectional token
        // (mode 0). The directional mode is explicitly freed from strict pairing
        // by the spec and is a deferred mechanism -- report it, do not pair it.
        if (rec.mode != 0) {
            violations.push_back(
                {InterferenceKind::BufIdDirectionalModeUnsupported, Severity::Error, rec.order, 0, rec.opName, key,
                 "mode " + std::to_string(rec.mode) +
                     " is the directional token (set_flagV2), a deferred mechanism "
                     "this allocator does not emit"});
            return;
        }

        pairBuffer(rec, key);
    }

    void scanRecord(const IRSyncRecord& rec)
    {
        const bool invalidBoundary =
            rec.op && rec.op->hasAttr(kSlotBoundaryOwnerAttr) && !knownBoundaries.contains(rec.op);
        if (invalidBoundary) {
            violations.push_back(
                {InterferenceKind::EventIdPairGuardMismatch, Severity::Error, rec.order, rec.order, rec.opName,
                 "slot boundary", "the emitted slot boundary bundle could not be validated"});
            return;
        }
        if (slotOperations.contains(rec.op)) {
            return;
        }

        if (rec.opName == "pto.set_flag" || rec.opName == "pto.wait_flag") {
            scanEvent(rec);
        } else if (rec.opName == "pto.get_buf" || rec.opName == "pto.rls_buf") {
            scanBuffer(rec);
        } else if (rec.opName == "pto.set_flag_dyn" || rec.opName == "pto.wait_flag_dyn") {
            scanForeignDynamic(rec);
        }
    }

    void checkBufferPipes()
    {
        // B5 / B6: how many distinct pipes does each id span?
        llvm::SmallVector<int64_t> ids;
        for (const auto& entry : bufPipes) {
            ids.push_back(entry.first);
        }
        llvm::sort(ids);
        for (int64_t id : ids) {
            const auto& pipes = bufPipes[id];
            std::string key = ("buf_id=" + llvm::Twine(id)).str();
            const size_t pipeCount = pipes.size();
            if (pipeCount == 1) {
                violations.push_back(
                    {InterferenceKind::BufIdSinglePipe, Severity::Error, 0, 0, "pto.get_buf", key,
                     "spans only 1 pipe (" + oracle::pipelineTypeName(PipelineType(*pipes.begin())).str() +
                         "); buffer-ID is only for sync between TWO different pipes -- "
                         "same-pipe ordering needs bar.pipe"});
            } else if (pipeCount > mlir::pto::kValue2) {
                // Soft rule, not an illegality: this gate must accept an id that spans
                // more than two pipes, so the case is reported rather than failed.
                violations.push_back(
                    {InterferenceKind::BufIdTooManyPipes, Severity::Warning, 0, 0, "pto.get_buf", key,
                     "spans " + std::to_string(pipes.size()) +
                         " pipes (>2 pipe-pairs on one id); the spec advises against "
                         "this -- it is the coalescing bound the allocator must decide"});
            }
        }
    }

    void checkLeaks()
    {
        // A leaked id: opened, never closed. Deterministic order for diffability.
        llvm::SmallVector<InterferenceViolation> leaks;
        for (const auto& entry : eventLive) {
            for (const auto& open : entry.second.opens) {
                unsigned order = open.order;
                leaks.push_back(
                    {InterferenceKind::EventIdUnclosed, Severity::Error, order, order, "pto.set_flag",
                     eventKeyName(
                         PipelineType(std::get<0>(entry.first)), PipelineType(std::get<1>(entry.first)),
                         std::get<2>(entry.first)),
                     "opened but never waited: the id is leaked"});
            }
        }
        for (const auto& entry : bufLive) {
            for (const BufOpen& open : entry.second) {
                leaks.push_back(
                    {InterferenceKind::BufIdUnclosed, Severity::Error, open.order, open.order, "pto.get_buf",
                     ("buf_id=" + llvm::Twine(entry.first)).str(),
                     "acquired but never released: the id's counters desync"});
            }
        }
        llvm::sort(
            leaks, [](const InterferenceViolation& a, const InterferenceViolation& b) { return a.order < b.order; });
        violations.append(leaks.begin(), leaks.end());
    }
};
} // namespace

llvm::SmallVector<InterferenceViolation> mlir::pto::oracle::checkNonInterference(llvm::ArrayRef<IRSyncRecord> records)
{
    return SyncOracleInterference().check(records);
}

namespace {
struct SyncOpSlotSpan {
    int64_t owner = kNoOwner;
    int srcPipe = -1;
    int dstPipe = -1;
    llvm::SmallVector<int, mlir::pto::kValue2> eventIds;
    std::string firstKeyName;
    unsigned order = 0;
    size_t startPos = 0;
    size_t endPos = 0;
    std::optional<unsigned> carrierStartIr;
    std::optional<unsigned> carrierEndIr;
    unsigned setCount = 0;
    unsigned waitCount = 0;
    bool sawExplicitSlot = false;
    bool sawNonExplicitSlot = false;
    bool sawMultiLane = false;
    bool shapeConsistent = true;
    bool hasDuplicateIds = false;
    bool balancedPrefix = true;
};

int64_t recordOwnerOf(const SyncOpRecord& rec)
{
    return rec.isCompensation && rec.compensationOf >= 0 ? int64_t(rec.compensationOf) : int64_t(rec.syncIndex);
}

bool hasDuplicateEventIds(llvm::ArrayRef<int> ids)
{
    for (size_t i = 0; i < ids.size(); ++i) {
        for (size_t j = i + 1; j < ids.size(); ++j) {
            if (ids[i] == ids[j]) {
                return true;
            }
        }
    }
    return false;
}

void mergeCarrierRange(SyncOpSlotSpan& span, const SyncOpRecord& rec)
{
    if (rec.carrierBeginId) {
        span.carrierStartIr =
            span.carrierStartIr ? std::min(*span.carrierStartIr, *rec.carrierBeginId) : *rec.carrierBeginId;
    }
    if (rec.carrierEndId) {
        span.carrierEndIr = span.carrierEndIr ? std::max(*span.carrierEndIr, *rec.carrierEndId) : *rec.carrierEndId;
    }
}

void updateSlotSpanRecord(SyncOpSlotSpan& span, bool inserted, size_t pos, const SyncOpRecord& rec)
{
    using TYPE = SyncOperation::TYPE;
    if (inserted) {
        span.owner = recordOwnerOf(rec);
        span.srcPipe = rec.srcPipe;
        span.dstPipe = rec.dstPipe;
        span.eventIds.assign(rec.eventIds.begin(), rec.eventIds.end());
        const int firstId = rec.eventIds.empty() ? -1 : rec.eventIds.front();
        span.firstKeyName = eventKeyName(PipelineType(rec.srcPipe), PipelineType(rec.dstPipe), firstId);
        span.order = rec.isCompensation && rec.compensationOf >= 0 ? static_cast<unsigned>(rec.compensationOf)
                                                                   : rec.syncIndex;
        span.startPos = pos;
    } else {
        const bool sameShape =
            span.srcPipe == rec.srcPipe && span.dstPipe == rec.dstPipe && span.eventIds == rec.eventIds;
        span.shapeConsistent = span.shapeConsistent && sameShape;
    }
    span.endPos = pos;
    span.sawExplicitSlot = span.sawExplicitSlot || rec.hasExplicitSlotProtocol;
    span.sawNonExplicitSlot = span.sawNonExplicitSlot || !rec.hasExplicitSlotProtocol;
    span.sawMultiLane = span.sawMultiLane || rec.eventIds.size() >= mlir::pto::kValue2;
    span.hasDuplicateIds = span.hasDuplicateIds || hasDuplicateEventIds(rec.eventIds);
    mergeCarrierRange(span, rec);
    const bool isSet = static_cast<TYPE>(rec.typeCode) == TYPE::SET_EVENT;
    if (isSet) {
        ++span.setCount;
        return;
    }
    if (span.waitCount >= span.setCount) {
        span.balancedPrefix = false;
    }
    ++span.waitCount;
}

// Include both carrierStartIr (LOOP_BEGIN) and carrierEndIr (LOOP_END) to match the allocators'
// [carrierBeginId, carrierEndId + 1) slot ownership and getForwardEventLifetimeEnd() on LOOP_BEGIN.
void expandSlotSpanToCarrier(SyncOpSlotSpan& span, llvm::ArrayRef<SyncOpRecord> ordered)
{
    for (size_t i = 0; i < ordered.size(); ++i) {
        const bool extendStart = span.carrierStartIr && ordered[i].irIndex >= *span.carrierStartIr && i < span.startPos;
        if (extendStart) {
            span.startPos = i;
        }
        const bool extendEnd = span.carrierEndIr && ordered[i].irIndex <= *span.carrierEndIr && i > span.endPos;
        if (extendEnd) {
            span.endPos = i;
        }
    }
}

llvm::SmallVector<SyncOpSlotSpan> collectSyncOpSlotSpans(
    llvm::ArrayRef<SyncOpRecord> ordered, llvm::SmallDenseSet<int64_t>& spannedOwners,
    llvm::SmallVectorImpl<InterferenceViolation>& violations)
{
    using TYPE = SyncOperation::TYPE;
    llvm::MapVector<int64_t, SyncOpSlotSpan> byOwner;
    for (size_t i = 0; i < ordered.size(); ++i) {
        TYPE type = static_cast<TYPE>(ordered[i].typeCode);
        if (type != TYPE::SET_EVENT && type != TYPE::WAIT_EVENT) {
            continue;
        }
        auto [it, inserted] = byOwner.try_emplace(recordOwnerOf(ordered[i]));
        updateSlotSpanRecord(it->second, inserted, i, ordered[i]);
    }
    llvm::SmallVector<SyncOpSlotSpan> spans;
    for (auto& entry : byOwner) {
        SyncOpSlotSpan& span = entry.second;
        const bool hasCarrier = span.carrierStartIr.has_value() || span.carrierEndIr.has_value();
        if (!span.sawExplicitSlot && !hasCarrier) {
            continue;
        }
        const bool malformed = (span.sawExplicitSlot && span.sawNonExplicitSlot) || !span.shapeConsistent ||
                               (span.sawMultiLane && span.hasDuplicateIds);
        if (malformed) {
            violations.push_back(
                {InterferenceKind::EventIdNested, Severity::Error, span.order, span.order, "slot_family",
                 span.firstKeyName, "inconsistent loop-scoped or explicit-slot event family shares one owner"});
            continue;
        }
        const bool wantsSpan = (span.sawExplicitSlot && span.sawMultiLane) || hasCarrier;
        const bool spannable = wantsSpan && span.balancedPrefix && span.setCount > 0 &&
                               span.setCount == span.waitCount && !span.hasDuplicateIds;
        if (spannable) {
            expandSlotSpanToCarrier(span, ordered);
            spannedOwners.insert(span.owner);
            spans.push_back(std::move(span));
        }
    }
    return spans;
}

void toggleSyncOpSlotSpan(
    const SyncOpSlotSpan& span, bool opening, EventLiveIntervals& eventLive,
    llvm::SmallVectorImpl<InterferenceViolation>& violations)
{
    for (int id : span.eventIds) {
        auto key = std::make_tuple(span.srcPipe, span.dstPipe, int64_t(id));
        std::string name = eventKeyName(PipelineType(span.srcPipe), PipelineType(span.dstPipe), id);
        if (opening) {
            scanOpen(eventLive, key, span.order, "slot_family", name, InterferenceKind::EventIdNested, violations,
                     span.owner);
            eventLive[key].opens.back().slotFamily = true;
        } else {
            closeOwnedSlotInterval(eventLive, key, span.owner, span.order, name, violations);
        }
    }
}

void scanSyncOpRecord(
    const SyncOpRecord& rec, EventLiveIntervals& eventLive, llvm::SmallVectorImpl<InterferenceViolation>& violations)
{
    using TYPE = SyncOperation::TYPE;
    TYPE type = static_cast<TYPE>(rec.typeCode);
    if (type != TYPE::SET_EVENT && type != TYPE::WAIT_EVENT) {
        return;
    }
    int64_t owner = recordOwnerOf(rec);
    const bool scopedOwner =
        rec.hasExplicitSlotProtocol || rec.carrierBeginId.has_value() || rec.carrierEndId.has_value();
    for (int id : rec.eventIds) {
        auto key = std::make_tuple(rec.srcPipe, rec.dstPipe, int64_t(id));
        std::string name = eventKeyName(PipelineType(rec.srcPipe), PipelineType(rec.dstPipe), id);
        auto foreignIt = llvm::find_if(eventLive[key].opens, [&](const Open& open) {
            return (open.slotFamily || scopedOwner) && open.owner != owner;
        });
        if (foreignIt != eventLive[key].opens.end()) {
            violations.push_back(
                {InterferenceKind::EventIdNested, Severity::Error, rec.syncIndex, foreignIt->order,
                 rec.type, name, "a different hazard cannot consume or replace a live slot family's id"});
            continue;
        }
        if (type == TYPE::SET_EVENT) {
            scanOpen(eventLive, key, rec.syncIndex, rec.type, name, InterferenceKind::EventIdNested, violations, owner);
            eventLive[key].opens.back().slotFamily = scopedOwner;
        } else {
            scanClose(
                eventLive, key, rec.syncIndex, rec.type, name, InterferenceKind::EventIdWaitWithoutSet, violations);
        }
    }
}
llvm::SmallVector<SyncOpRecord> sortSyncOpRecords(llvm::ArrayRef<SyncOpRecord> records)
{
    llvm::SmallVector<SyncOpRecord> ordered(records.begin(), records.end());
    llvm::stable_sort(ordered, [](const SyncOpRecord& a, const SyncOpRecord& b) {
        if (a.irIndex != b.irIndex) {
            return a.irIndex < b.irIndex;
        }
        return a.placementOrder.value_or(std::numeric_limits<size_t>::max()) <
               b.placementOrder.value_or(std::numeric_limits<size_t>::max());
    });
    return ordered;
}

void toggleSpansAt(
    const llvm::DenseMap<size_t, llvm::SmallVector<size_t>>& table, size_t pos, bool opening,
    llvm::ArrayRef<SyncOpSlotSpan> slotSpans, EventLiveIntervals& eventLive,
    llvm::SmallVectorImpl<InterferenceViolation>& violations)
{
    auto it = table.find(pos);
    if (it == table.end()) {
        return;
    }
    if (opening) {
        for (size_t idx : it->second) {
            toggleSyncOpSlotSpan(slotSpans[idx], true, eventLive, violations);
        }
        return;
    }
    for (size_t idx : llvm::reverse(it->second)) {
        toggleSyncOpSlotSpan(slotSpans[idx], false, eventLive, violations);
    }
}

void scanOrderedSyncOpRecords(
    llvm::ArrayRef<SyncOpRecord> ordered, llvm::ArrayRef<SyncOpSlotSpan> slotSpans,
    const llvm::SmallDenseSet<int64_t>& spannedOwners, EventLiveIntervals& eventLive,
    llvm::SmallVectorImpl<InterferenceViolation>& violations)
{
    llvm::DenseMap<size_t, llvm::SmallVector<size_t>> spanStarts;
    llvm::DenseMap<size_t, llvm::SmallVector<size_t>> spanEnds;
    for (size_t idx = 0; idx < slotSpans.size(); ++idx) {
        spanStarts[slotSpans[idx].startPos].push_back(idx);
        spanEnds[slotSpans[idx].endPos].push_back(idx);
    }
    for (size_t i = 0; i < ordered.size(); ++i) {
        toggleSpansAt(spanStarts, i, true, slotSpans, eventLive, violations);
        const SyncOpRecord& rec = ordered[i];
        const auto type = static_cast<SyncOperation::TYPE>(rec.typeCode);
        const bool isEvent = type == SyncOperation::TYPE::SET_EVENT || type == SyncOperation::TYPE::WAIT_EVENT;
        const bool coveredBySpan = isEvent && spannedOwners.contains(recordOwnerOf(rec));
        if (!coveredBySpan) {
            scanSyncOpRecord(rec, eventLive, violations);
        }
        toggleSpansAt(spanEnds, i, false, slotSpans, eventLive, violations);
    }
}

void appendUnclosedEventLeaks(
    const EventLiveIntervals& eventLive, llvm::SmallVectorImpl<InterferenceViolation>& violations)
{
    llvm::SmallVector<InterferenceViolation> leaks;
    for (const auto& entry : eventLive) {
        std::string key = eventKeyName(
            PipelineType(std::get<0>(entry.first)), PipelineType(std::get<1>(entry.first)), std::get<2>(entry.first));
        for (const auto& open : entry.second.opens) {
            leaks.push_back(
                {InterferenceKind::EventIdUnclosed, Severity::Error, open.order, open.order, "set_event", key,
                 "opened but never waited: the id is leaked"});
        }
    }
    llvm::sort(leaks, [](const InterferenceViolation& a, const InterferenceViolation& b) { return a.order < b.order; });
    violations.append(leaks.begin(), leaks.end());
}
} // namespace

llvm::SmallVector<InterferenceViolation> mlir::pto::oracle::checkNonInterference(llvm::ArrayRef<SyncOpRecord> records)
{
    llvm::SmallVector<InterferenceViolation> violations;
    EventLiveIntervals eventLive;
    // Restore SyncIR program order from storage order before scanning set/wait nesting.
    auto ordered = sortSyncOpRecords(records);
    llvm::SmallDenseSet<int64_t> spannedOwners;
    auto slotSpans = collectSyncOpSlotSpans(ordered, spannedOwners, violations);
    scanOrderedSyncOpRecords(ordered, slotSpans, spannedOwners, eventLive, violations);
    appendUnclosedEventLeaks(eventLive, violations);
    return violations;
}

unsigned mlir::pto::oracle::countErrors(llvm::ArrayRef<InterferenceViolation> violations)
{
    return llvm::count_if(violations, [](const InterferenceViolation& v) { return v.severity == Severity::Error; });
}

void mlir::pto::oracle::printInterferenceViolations(
    llvm::raw_ostream& os, llvm::StringRef funcName, llvm::StringRef view, size_t recordCount,
    llvm::ArrayRef<InterferenceViolation> violations)
{
    unsigned errors = countErrors(violations);
    unsigned warnings = violations.size() - errors;
    os << "[sync-gate:g2] func=" << funcName << " view=" << view << " records=" << recordCount << " errors=" << errors
       << " warnings=" << warnings << (errors == 0 ? " OK" : "") << "\n";
    for (const InterferenceViolation& v : violations) {
        os << (v.severity == Severity::Warning ? "  ~~ " : "  !! ");
        os << "#" << v.order << " " << v.opName << " kind=" << interferenceKindName(v.kind) << " " << v.key;
        if (v.kind == InterferenceKind::EventIdNested || v.kind == InterferenceKind::BufIdNested ||
            v.kind == InterferenceKind::BufIdPipeMismatch || v.kind == InterferenceKind::BufIdPairSplitAcrossBlocks) {
            os << " live_since=#" << v.openedAt;
        }
        os << " : " << v.detail << "\n";
    }
}
