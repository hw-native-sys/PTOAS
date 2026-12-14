// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "PTO/Support/CodeConstants.h"
#include "PTO/Transforms/InsertSync/SyncOracleGates.h"
#include "PTO/Transforms/InsertSync/PTOIRTranslator.h"
#include "PTO/Transforms/InsertSync/SyncEventIdAllocation.h"
#include "PTO/Transforms/InsertSync/SyncMacroModel.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include <limits>
#include <tuple>

using namespace mlir;
using namespace mlir::pto;
using namespace mlir::pto::oracle;

llvm::StringRef mlir::pto::oracle::idViolationKindName(IdViolationKind kind)
{
    switch (kind) {
        case IdViolationKind::EventIdOutOfRange:
            return "event-id-out-of-range";
        case IdViolationKind::EventIdReservedForDirection:
            return "event-id-reserved-for-direction";
        case IdViolationKind::EventIdReservedForBlockAll:
            return "event-id-reserved-for-block-all";
        case IdViolationKind::BlockAllEventIdWrong:
            return "block-all-event-id-wrong";
        case IdViolationKind::BarrierCarriesEventId:
            return "barrier-carries-event-id";
        case IdViolationKind::BufIdOutOfRange:
            return "buf-id-out-of-range";
        case IdViolationKind::BufIdExceedsArchCapacity:
            return "buf-id-exceeds-arch-capacity";
        case IdViolationKind::EventIdCollidesWithMacroHidden:
            return "event-id-collides-with-macro-hidden";
        case IdViolationKind::EventSetWaitUnbalanced:
            return "event-set-wait-unbalanced";
        case IdViolationKind::InvalidSlotBoundary:
            return "invalid-slot-boundary";
    }
    return "?";
}

namespace {

std::string pipeDir(PipelineType src, PipelineType dst)
{
    return (oracle::pipelineTypeName(src) + "->" + oracle::pipelineTypeName(dst)).str();
}

/// R1 + R2: an intra-core set/wait event id.
void checkIntraCoreEventId(
    int64_t id, PipelineType src, PipelineType dst, unsigned poolSize, unsigned order, llvm::StringRef opName,
    llvm::SmallVectorImpl<IdViolation>& out)
{
    if (id < 0 || id >= static_cast<int64_t>(poolSize)) {
        out.push_back(
            {IdViolationKind::EventIdOutOfRange, order, opName.str(), id,
             ("intra-core event pool for " + pipeDir(src, dst) + " is [0, " + std::to_string(poolSize) + ")")});
        return;
    }
    uint64_t reserved = SyncEventIdAllocation::GetReservedEventIdNum(src, dst);
    if (reserved > 0 && id >= static_cast<int64_t>(poolSize - reserved)) {
        out.push_back(
            {IdViolationKind::EventIdReservedForDirection, order, opName.str(), id,
             (pipeDir(src, dst) + " reserves its top " + std::to_string(reserved) + " id(s); available is [0, " +
              std::to_string(poolSize - reserved) + ")")});
    }
}

/// R4 + R5: a buffer id.
void checkBufId(
    int64_t id, unsigned order, llvm::StringRef opName, const DeviceIdLimits& limits,
    llvm::SmallVectorImpl<IdViolation>& out)
{
    if (id < 0 || id >= static_cast<int64_t>(limits.bufIdHwMax)) {
        out.push_back(
            {IdViolationKind::BufIdOutOfRange, order, opName.str(), id,
             ("hardware buf_id field is [0, " + std::to_string(limits.bufIdHwMax) + ")")});
        return;
    }
    if (id >= static_cast<int64_t>(limits.bufIdCapacity)) {
        out.push_back(
            {IdViolationKind::BufIdExceedsArchCapacity, order, opName.str(), id,
             ("this compilation exposes K=" + std::to_string(limits.bufIdCapacity) +
              " buffer id(s); buffer-id sync needs K > 0 (A5)")});
    }
}

void reportDynamicEventIdError(
    const IRSyncRecord& rec, const char* detail, llvm::SmallVectorImpl<IdViolation>& violations)
{
    violations.push_back({IdViolationKind::EventIdOutOfRange, rec.order, rec.opName, -1, detail});
}

Value getDynamicEventIdValue(Operation* op)
{
    if (auto set = dyn_cast_or_null<pto::SetFlagDynOp>(op)) {
        return set.getEventId();
    }
    if (auto wait = dyn_cast_or_null<pto::WaitFlagDynOp>(op)) {
        return wait.getEventId();
    }
    return Value();
}

void checkDynamicEventIds(
    const IRSyncRecord& rec, const DeviceIdLimits& limits, llvm::SmallVectorImpl<IdViolation>& violations)
{
    Value eventId = getDynamicEventIdValue(rec.op);
    if (!eventId) {
        return;
    }
    llvm::SmallVector<Value, mlir::pto::kValue8> worklist{eventId};
    llvm::SmallPtrSet<Value, mlir::pto::kValue8> visited;
    constexpr size_t kMaxSelectNodes = 64;
    size_t expandedSelects = 0;
    while (!worklist.empty()) {
        Value current = worklist.pop_back_val();
        if (!visited.insert(current).second) {
            continue;
        }
        if (auto select = current.getDefiningOp<arith::SelectOp>()) {
            if (expandedSelects >= kMaxSelectNodes) {
                reportDynamicEventIdError(rec, "dynamic event id select DAG exceeds verification node limit",
                                          violations);
                return;
            }
            ++expandedSelects;
            worklist.push_back(select.getTrueValue());
            worklist.push_back(select.getFalseValue());
            continue;
        }
        APInt constant;
        if (!matchPattern(current, m_ConstantInt(&constant))) {
            reportDynamicEventIdError(rec, "dynamic event id leaf is not a compile-time constant", violations);
            continue;
        }
        constexpr unsigned kIdWidth = std::numeric_limits<int64_t>::digits + 1;
        if (!constant.isSignedIntN(kIdWidth)) {
            reportDynamicEventIdError(rec, "dynamic event id constant does not fit in a 64-bit signed integer",
                                      violations);
            continue;
        }
        checkIntraCoreEventId(
            constant.getSExtValue(), rec.srcPipeType, rec.dstPipeType, limits.intraCoreEventIdNum, rec.order,
            rec.opName, violations);
    }
}

void checkStaticEventBalance(
    llvm::ArrayRef<IRSyncRecord> records, const llvm::SmallPtrSetImpl<Operation*>& plannedBoundaries,
    llvm::SmallVectorImpl<IdViolation>& violations)
{
    // Every (direction, id) must carry as many sets as waits. A shortfall either way
    // is a hang: a wait with no set never retires, and a set with no wait leaves the
    // flag raised for whoever takes the id next.
    //
    // Rotating pairs are excluded, not overlooked: `set_flag_dyn`/`wait_flag_dyn`
    // choose their id at runtime and it is recorded as -1, so a rotating set cannot be
    // paired with its wait by this static tally. Canonical maps are range-checked
    // above; lane balance requires the protocol proof and independent replay.
    llvm::DenseMap<std::tuple<int, int, int64_t>, std::pair<unsigned, unsigned>> tally;
    llvm::DenseMap<std::tuple<int, int, int64_t>, unsigned> firstOrder;
    for (const IRSyncRecord& rec : records) {
        bool isSet = rec.opName == "pto.set_flag";
        bool isWait = rec.opName == "pto.wait_flag";
        const bool countedStatic = (isSet || isWait) && rec.eventId >= 0 && !plannedBoundaries.contains(rec.op);
        if (!countedStatic) {
            continue;
        }
        auto key = std::make_tuple(static_cast<int>(rec.srcPipeType), static_cast<int>(rec.dstPipeType), rec.eventId);
        auto& slot = tally[key];
        (isSet ? slot.first : slot.second)++;
        if (firstOrder.count(key) == 0) {
            firstOrder[key] = rec.order;
        }
    }
    llvm::SmallVector<std::tuple<int, int, int64_t>> keys;
    for (const auto& kv : tally) {
        keys.push_back(kv.first);
    }
    llvm::sort(keys);
    for (const auto& key : keys) {
        auto [sets, waits] = tally[key];
        if (sets == waits) {
            continue;
        }
        violations.push_back(
            {IdViolationKind::EventSetWaitUnbalanced, firstOrder[key], "pto.set_flag",
             static_cast<int>(std::get<2>(key)),
             ("direction " + std::to_string(std::get<0>(key)) + "->" + std::to_string(std::get<1>(key)) + " carries " +
              std::to_string(sets) + " set_flag and " + std::to_string(waits) + " wait_flag")});
    }
}

} // namespace

llvm::SmallVector<IdViolation> mlir::pto::oracle::checkDeviceIdLegality(
    llvm::ArrayRef<IRSyncRecord> records, const DeviceIdLimits& limits)
{
    llvm::SmallVector<IdViolation> violations;
    llvm::SmallPtrSet<Operation*, kValue8> plannedBoundaries;
    for (const auto& group : collectMatchedSlotBoundaries(records)) {
        plannedBoundaries.insert(group.operations.begin(), group.operations.end());
    }

    for (const IRSyncRecord& rec : records) {
        const bool invalidBoundary =
            rec.op && rec.op->hasAttr(kSlotBoundaryOwnerAttr) && !plannedBoundaries.contains(rec.op);
        if (invalidBoundary) {
            violations.push_back(
                {IdViolationKind::InvalidSlotBoundary, rec.order, rec.opName, -1,
                 "the compiler slot boundary bundle does not match its emitted selectors and exit phase"});
        }
        if (rec.opName == "pto.set_flag" || rec.opName == "pto.wait_flag") {
            checkIntraCoreEventId(
                rec.eventId, rec.srcPipeType, rec.dstPipeType, limits.intraCoreEventIdNum, rec.order, rec.opName,
                violations);
        } else if (rec.opName == "pto.set_flag_dyn" || rec.opName == "pto.wait_flag_dyn") {
            checkDynamicEventIds(rec, limits, violations);
        } else if (rec.opName == "pto.get_buf" || rec.opName == "pto.rls_buf") {
            checkBufId(rec.bufId, rec.order, rec.opName, limits, violations);
        } else if (rec.opName == "pto.barrier" && rec.eventId >= 0) {
            violations.push_back(
                {IdViolationKind::BarrierCarriesEventId, rec.order, rec.opName, rec.eventId,
                 "a pipe barrier takes no event id"});
        }
    }

    checkStaticEventBalance(records, plannedBoundaries, violations);

    return violations;
}

namespace {
static void checkBlockEventIds(
    const SyncOpRecord& rec, bool blockAllPresent, unsigned blockPool, llvm::SmallVectorImpl<IdViolation>& violations)
{
    for (int id : rec.eventIds) {
        if (blockAllPresent &&
            (id == static_cast<int>(kBlockSyncAllCubeEventId) || id == static_cast<int>(kBlockSyncAllVectorEventId))) {
            violations.push_back(
                {IdViolationKind::EventIdReservedForBlockAll, rec.syncIndex, rec.type, id,
                 ("ids " + std::to_string(kBlockSyncAllCubeEventId) + "/" + std::to_string(kBlockSyncAllVectorEventId) +
                  " belong to sync_block_all while one is live")});
            continue;
        }
        if (id < 0 || id >= static_cast<int64_t>(blockPool)) {
            violations.push_back(
                {IdViolationKind::EventIdOutOfRange, rec.syncIndex, rec.type, id,
                 ("block-sync pool is [0, " + std::to_string(blockPool) + ")")});
        }
    }
}

} // namespace

llvm::SmallVector<IdViolation> mlir::pto::oracle::checkDeviceIdLegality(
    llvm::ArrayRef<SyncOpRecord> records, const DeviceIdLimits& limits)
{
    using TYPE = SyncOperation::TYPE;
    llvm::SmallVector<IdViolation> violations;

    // The block-sync pool only shrinks when a SYNC_BLOCK_ALL is actually present;
    // mirrors SyncEventIdAllocation::reserveBlockAllEventIds().
    bool blockAllPresent = llvm::any_of(
        records, [](const SyncOpRecord& rec) { return rec.typeCode == static_cast<int>(TYPE::SYNC_BLOCK_ALL); });
    const unsigned blockPool = limits.blockSyncEventIdNum - (blockAllPresent ? kReservedBlockSyncEventIdNum : 0u);

    for (const SyncOpRecord& rec : records) {
        auto src = static_cast<PipelineType>(rec.srcPipe);
        auto dst = static_cast<PipelineType>(rec.dstPipe);

        switch (static_cast<TYPE>(rec.typeCode)) {
            case TYPE::SET_EVENT:
            case TYPE::WAIT_EVENT:
                // EVERY id a hazard holds is checked, not just the first. A rotating hazard
                // carries several, and its emitted form (`set_flag_dyn`/`wait_flag_dyn`)
                // resolves the id at runtime, so once emitted the id cannot be checked at
                // all -- these pre-codegen records are the only place the full set is visible.
                // Weakening or narrowing this loop --
                // e.g. back to `eventIds[0]` -- would not fail any test: it would make that
                // blind spot LIVE SILENTLY, because no other view can catch an illegal id
                // on a rotating pair.
                //
                // Iterating the FULL set is the point: nothing else validates these ids, so
                // narrowing it to `eventIds[0]` would silently stop checking the rest.
                for (int id : rec.eventIds) {
                    checkIntraCoreEventId(
                        id, src, dst, limits.intraCoreEventIdNum, rec.syncIndex, rec.type, violations);
                }
                break;

            case TYPE::SYNC_BLOCK_SET:
            case TYPE::SYNC_BLOCK_WAIT:
                checkBlockEventIds(rec, blockAllPresent, blockPool, violations);
                break;

            case TYPE::SYNC_BLOCK_ALL:
                for (int id : rec.eventIds) {
                    const bool hasInvalidBlockAllEventId = id != static_cast<int>(kBlockSyncAllCubeEventId) &&
                                                           id != static_cast<int>(kBlockSyncAllVectorEventId);
                    if (hasInvalidBlockAllEventId) {
                        violations.push_back(
                            {IdViolationKind::BlockAllEventIdWrong, rec.syncIndex, rec.type, id,
                             ("sync_block_all must use " + std::to_string(kBlockSyncAllCubeEventId) + " (cube) or " +
                              std::to_string(kBlockSyncAllVectorEventId) + " (vector)")});
                    }
                }
                break;

            case TYPE::PIPE_BARRIER:
            case TYPE::PIPE_BARRIER_CUBE:
            case TYPE::PIPE_BARRIER_VECTOR:
                for (int id : rec.eventIds) {
                    violations.push_back(
                        {IdViolationKind::BarrierCarriesEventId, rec.syncIndex, rec.type, id,
                         "a pipe barrier takes no event id"});
                }
                break;
        }
    }

    return violations;
}

namespace {
struct Reservation {
    int srcPipe;
    int dstPipe;
    int id;
    unsigned begin;
    unsigned end;
    std::string macroName;
};

struct Live {
    int srcPipe = -1;
    int dstPipe = -1;
    unsigned lo = ~0u;
    unsigned hi = 0;
    llvm::SmallVector<int, mlir::pto::kValue2> ids;
};

llvm::SmallVector<Reservation> macroReservations(const SyncIRs& syncIR)
{
    llvm::SmallVector<Reservation> reserved;
    for (size_t i = 0; i < syncIR.size(); ++i) {
        auto* first = dyn_cast<pto::CompoundInstanceElement>(syncIR[i].get());
        if (!first || first->macroOpInstanceId != 0 || !first->elementOp) {
            continue;
        }
        auto model = pto::getSyncMacroModel(first->elementOp);
        if (!model || model->hiddenEvents.empty()) {
            continue;
        }
        // The span is first phase -> last phase of the SAME op, then padded one index
        // each side so an adjacent hazard ending where the call begins cannot slip by.
        auto span = getSyncMacroSpan(syncIR, i);
        if (!span) {
            continue;
        }
        auto [begin, end] = *span;
        for (const auto& hidden : model->hiddenEvents) {
            for (unsigned id : hidden.eventIds) {
                reserved.push_back(
                    {int(hidden.srcPipe), int(hidden.dstPipe), int(id), begin, end,
                     first->elementOp->getName().getStringRef().str()});
            }
        }
    }
    return reserved;
}

bool isLoopBeginMarker(const SyncIRs& syncIR, unsigned index)
{
    if (index >= syncIR.size()) {
        return false;
    }
    auto* loop = dyn_cast<LoopInstanceElement>(syncIR[index].get());
    return loop && loop->getLoopKind() == KindOfLoop::LOOP_BEGIN;
}

unsigned incSaturated(unsigned value)
{
    return value < std::numeric_limits<unsigned>::max() ? value + 1 : value;
}

llvm::MapVector<unsigned, Live> liveMacroHazards(const SyncIRs& syncIR, llvm::ArrayRef<SyncOpRecord> records)
{
    using TYPE = SyncOperation::TYPE;
    llvm::MapVector<unsigned, Live> byHazard;
    for (const SyncOpRecord& r : records) {
        TYPE type = static_cast<TYPE>(r.typeCode);
        const bool isEvent = type == TYPE::SET_EVENT || type == TYPE::WAIT_EVENT;
        const bool skipRecord = r.eventIds.empty() || !isEvent;
        if (skipRecord) {
            continue;
        }
        const bool isComp = r.isCompensation && r.compensationOf >= 0;
        const unsigned key = isComp ? static_cast<unsigned>(r.compensationOf) : r.syncIndex;
        Live& L = byHazard[key];
        L.srcPipe = r.srcPipe;
        L.dstPipe = r.dstPipe;
        unsigned recStart = r.irIndex;
        const bool loopBeginWait = type == TYPE::WAIT_EVENT && isLoopBeginMarker(syncIR, r.irIndex);
        unsigned recEnd = loopBeginWait ? incSaturated(r.irIndex) : r.irIndex;
        if (r.carrierBeginId) {
            recStart = std::min(recStart, *r.carrierBeginId);
        }
        if (r.carrierEndId) {
            recEnd = std::max(recEnd, incSaturated(*r.carrierEndId));
        }
        L.lo = std::min(L.lo, recStart);
        L.hi = std::max(L.hi, recEnd);
        for (int id : r.eventIds) {
            if (!llvm::is_contained(L.ids, id)) {
                L.ids.push_back(id);
            }
        }
    }
    for (auto& entry : byHazard) {
        Live& L = entry.second;
        if (L.lo != ~0u && L.hi <= L.lo) {
            L.hi = incSaturated(L.lo);
        }
    }
    return byHazard;
}
} // namespace

llvm::SmallVector<IdViolation> mlir::pto::oracle::checkMacroHiddenEventCollisions(
    const SyncIRs& syncIR, llvm::ArrayRef<SyncOpRecord> records)
{
    llvm::SmallVector<IdViolation> violations;
    auto reserved = macroReservations(syncIR);
    if (reserved.empty()) {
        return violations;
    }
    auto byHazard = liveMacroHazards(syncIR, records);
    for (const auto& entry : byHazard) {
        const Live& L = entry.second;
        for (const Reservation& R : reserved) {
            if (L.srcPipe != R.srcPipe || L.dstPipe != R.dstPipe || L.hi <= R.begin || R.end <= L.lo) {
                continue;
            }
            for (int id : L.ids) {
                if (id != R.id) {
                    continue;
                }
                violations.push_back(
                    {IdViolationKind::EventIdCollidesWithMacroHidden, entry.first, "set/wait", id,
                     ("event id " + std::to_string(id) + " on direction " + std::to_string(R.srcPipe) + "->" +
                      std::to_string(R.dstPipe) + " is reserved by `" + R.macroName + "` over SyncIR [" +
                      std::to_string(R.begin) + ", " + std::to_string(R.end) + "); this hazard holds it over [" +
                      std::to_string(L.lo) + ", " + std::to_string(L.hi) +
                      "), so the library's own wait can be satisfied by this producer")});
            }
        }
    }
    return violations;
}

void mlir::pto::oracle::printIdViolations(
    llvm::raw_ostream& os, llvm::StringRef funcName, llvm::StringRef view, size_t recordCount,
    llvm::ArrayRef<IdViolation> violations)
{
    os << "[sync-gate:g3] func=" << funcName << " view=" << view << " records=" << recordCount
       << " violations=" << violations.size() << (violations.empty() ? " OK" : "") << "\n";
    for (const IdViolation& v : violations) {
        os << "  !! #" << v.order << " " << v.opName << " kind=" << idViolationKindName(v.kind) << " id=" << v.id
           << " : " << v.detail << "\n";
    }
}
