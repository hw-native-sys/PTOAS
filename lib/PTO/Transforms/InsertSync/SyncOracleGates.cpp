// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

//===- SyncOracleGates.cpp - Oracle correctness gates ---------------------===//
//
// Implements G4 sync-count checks, the happens-before edge model, and G1-self
// (dependency coverage), plus the read-only passes that run the oracle gates on a
// compiled function. G2 lives in SyncOracleInterference.cpp and G3 lives in
// SyncOracleDeviceId.cpp.
//===----------------------------------------------------------------------===//

#include "PTO/Support/CodeConstants.h"
#include "SyncHelperCall.h"
#include "SyncOracleControlFlow.h"
#include "PTO/Transforms/InsertSync/SyncOracleGates.h"
#include "PTO/IR/PTO.h"
#include "PTO/IR/PTOSyncUtils.h"
#include "PTO/Transforms/InsertSync/MemoryDependentAnalyzer.h"
#include "PTO/Transforms/InsertSync/PTOIRTranslator.h"
#include "PTO/Transforms/Passes.h"
#include "PTO/Transforms/SlotAffineAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/xxhash.h"
#include <map>
#include <set>
#include <tuple>

namespace mlir {
namespace pto {
namespace func = ::mlir::func;

#define GEN_PASS_DEF_PTOCHECKSYNCIDS
#define GEN_PASS_DEF_PTOCHECKSYNCSELFCOVERAGE
#define GEN_PASS_DEF_PTOCHECKSYNCINTERFERENCE
#define GEN_PASS_DEF_PTODUMPSYNCCOVERAGE
#define GEN_PASS_DEF_PTOCHECKSYNCCOVERAGE
#define GEN_PASS_DEF_PTODUMPSYNCCOUNTS
#define GEN_PASS_DEF_PTOCHECKSYNCCOUNTFLOOR
#include "PTO/Transforms/Passes.h.inc"

} // namespace pto
} // namespace mlir

using namespace mlir;
using namespace mlir::pto;
using namespace mlir::pto::oracle;

//===----------------------------------------------------------------------===//
// G4: sync-count floor
//===----------------------------------------------------------------------===//

llvm::StringRef mlir::pto::oracle::countViolationKindName(CountViolationKind kind)
{
    switch (kind) {
        case CountViolationKind::TotalIncreased:
            return "total-sync-count-increased";
        case CountViolationKind::BarrierIncreased:
            return "barrier-count-increased";
        case CountViolationKind::BarrierAllIncreased:
            return "barrier-all-count-increased";
        case CountViolationKind::MissingReference:
            return "missing-reference-profile";
    }
    return "?";
}

SyncCountProfile mlir::pto::oracle::computeSyncCounts(llvm::ArrayRef<IRSyncRecord> records)
{
    SyncCountProfile p;
    for (const IRSyncRecord& rec : records) {
        // Rotation's dyn ops count toward the SAME classes as their static
        // counterparts -- they are set/wait pairs whose id is chosen at runtime. They
        // were previously counted as NOTHING, so G4 undercounted every rotating
        // kernel and an allocator that replaced static pairs with dyn pairs would
        // have looked like it REDUCED the op count.
        if (rec.opName == "pto.set_flag" || rec.opName == "pto.set_flag_dyn") {
            ++p.setFlag;
        } else if (rec.opName == "pto.wait_flag" || rec.opName == "pto.wait_flag_dyn") {
            ++p.waitFlag;
        } else if (rec.opName == "pto.get_buf") {
            ++p.getBuf;
        } else if (rec.opName == "pto.rls_buf") {
            ++p.rlsBuf;
        } else if (rec.opName == "pto.barrier") {
            ++p.barrier;
            if (rec.srcPipeType == PipelineType::PIPE_ALL) {
                ++p.barrierAll;
            }
        }
    }
    return p;
}

llvm::SmallVector<CountViolation> mlir::pto::oracle::checkSyncCountFloor(
    const SyncCountProfile& candidate, const SyncCountProfile& reference)
{
    llvm::SmallVector<CountViolation> violations;

    if (candidate.total() > reference.total()) {
        violations.push_back(
            {CountViolationKind::TotalIncreased, candidate.total(), reference.total(),
             "the new mode emits more sync ops than InsertSync"});
    }

    // Load-bearing: one barrier can replace a set/wait pair, lowering the total
    // while strictly worsening the schedule. On vadd the degenerate ties on total.
    if (candidate.barrier > reference.barrier) {
        violations.push_back(
            {CountViolationKind::BarrierIncreased, candidate.barrier, reference.barrier,
             "a barrier orders every pipe; a set/wait pair orders one direction"});
    }

    if (candidate.barrierAll > reference.barrierAll) {
        violations.push_back(
            {CountViolationKind::BarrierAllIncreased, candidate.barrierAll, reference.barrierAll,
             "PIPE_ALL barriers fully serialize the core"});
    }

    return violations;
}

void mlir::pto::oracle::printSyncCounts(
    llvm::raw_ostream& os, llvm::StringRef funcName, const SyncCountProfile& profile)
{
    os << "[sync-count] func=" << funcName << " set=" << profile.setFlag << " wait=" << profile.waitFlag
       << " get=" << profile.getBuf << " rls=" << profile.rlsBuf << " barrier=" << profile.barrier
       << " barrier_all=" << profile.barrierAll << " total=" << profile.total() << "\n";
}

llvm::StringMap<SyncCountProfile> mlir::pto::oracle::parseSyncCounts(llvm::StringRef text)
{
    llvm::StringMap<SyncCountProfile> profiles;

    llvm::SmallVector<llvm::StringRef> lines;
    text.split(lines, '\n');
    for (llvm::StringRef line : lines) {
        line = line.trim();
        if (!line.consume_front("[sync-count]")) {
            continue;
        }

        llvm::StringRef name;
        SyncCountProfile p;
        llvm::SmallVector<llvm::StringRef> fields;
        line.split(fields, ' ', -1, false);
        for (llvm::StringRef field : fields) {
            auto [key, value] = field.split('=');
            if (key == "func") {
                name = value;
                continue;
            }
            unsigned parsed = 0;
            if (value.getAsInteger(mlir::pto::kValue10, parsed)) {
                continue;
            }
            if (key == "set") {
                p.setFlag = parsed;
            } else if (key == "wait") {
                p.waitFlag = parsed;
            } else if (key == "get") {
                p.getBuf = parsed;
            } else if (key == "rls") {
                p.rlsBuf = parsed;
            } else if (key == "barrier") {
                p.barrier = parsed;
            } else if (key == "barrier_all") {
                p.barrierAll = parsed;
            }
            // `total` is derived; ignore it on read so a hand-edited file cannot lie.
        }
        if (!name.empty()) {
            profiles[name] = p;
        }
    }

    return profiles;
}

void mlir::pto::oracle::printCountViolations(
    llvm::raw_ostream& os, llvm::StringRef funcName, const SyncCountProfile& candidate,
    const SyncCountProfile& reference, llvm::ArrayRef<CountViolation> violations)
{
    os << "[sync-gate:g4] func=" << funcName << " candidate_total=" << candidate.total()
       << " reference_total=" << reference.total() << " violations=" << violations.size()
       << (violations.empty() ? " OK" : "") << "\n";
    os << "  candidate: ";
    printSyncCounts(os, funcName, candidate);
    os << "  reference: ";
    printSyncCounts(os, funcName, reference);
    for (const CountViolation& v : violations) {
        os << "  !! kind=" << countViolationKindName(v.kind) << " candidate=" << v.candidate
           << " reference=" << v.reference << " : " << v.detail << "\n";
    }
}

//===----------------------------------------------------------------------===//
// G2: non-interference
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// The happens-before edge model, consumed by G1-self
//===----------------------------------------------------------------------===//

namespace {

/// An op that needs ordering: carries a pipe and touches memory. This is the
/// same test InjectBarrierAllSync uses to decide where a barrier is required.
bool isAnchor(Operation* op)
{
    if (isa<pto::SetFlagOp, pto::WaitFlagOp, pto::GetBufOp, pto::RlsBufOp, pto::BarrierOp, pto::SetFlagDynOp,
            pto::WaitFlagDynOp>(op)) {
        return false;
    }
    auto memEffect = dyn_cast<MemoryEffectOpInterface>(op);
    if (!memEffect || !(memEffect.hasEffect<MemoryEffects::Read>() || memEffect.hasEffect<MemoryEffects::Write>())) {
        return false;
    }
    return isa<pto::OpPipeInterface>(op);
}

/// A sync op, positioned by how many anchors precede it.
struct SyncEvent {
    enum class Kind { BarrierAll, BarrierPipe, SetFlag, WaitFlag, GetBuf, RlsBuf, SetFlagDyn, WaitFlagDyn };
    Kind kind;
    unsigned slot;
    pto::PIPE srcPipe;
    pto::PIPE dstPipe;
    int64_t id; // event id, or buf id
    // The iteration dimension. `order` is the walk position, used only to say
    // "before"/"after" in program order; `loop` is the NEAREST enclosing loop, or
    // null at function level.
    Operation* op = nullptr;
    unsigned order = 0;
    Operation* loop = nullptr;
};

/// What one loop contributes to the iteration dimension: the anchor range of
/// its body (inclusive) and the walk position of the earliest op inside it.
///
/// `firstOrder` is taken from the loop's CONTENTS, not from the loop op itself:
/// `walk` is post-order, so the loop op is visited *after* its body, and using
/// its own position would place the whole body "before" the loop.
struct LoopSpan {
    unsigned firstAnchor = std::numeric_limits<unsigned>::max();
    unsigned lastAnchor = 0;
    unsigned firstOrder = std::numeric_limits<unsigned>::max();
    bool hasAnchors() const { return firstAnchor <= lastAnchor; }
};

/// Decode only body selectors. A rotated exit drain uses an AND lane expression
/// and cannot establish a memory-dependency edge of its own.
std::optional<DynamicEventSelector> bodyEventSelector(const SyncEvent& event)
{
    if (!event.op) {
        return std::nullopt;
    }
    Value eventId;
    if (auto set = dyn_cast<pto::SetFlagDynOp>(event.op)) {
        eventId = set.getEventId();
    } else if (auto wait = dyn_cast<pto::WaitFlagDynOp>(event.op)) {
        eventId = wait.getEventId();
    }
    auto decoded = eventId ? decodeDynamicEventSelector(eventId) : std::nullopt;
    if (!decoded) {
        return std::nullopt;
    }
    const bool legalIds = llvm::all_of(decoded->eventIds, [](int id) { return id >= 0 && id < int(kTotalEventIdNum); });
    if (!legalIds) {
        return std::nullopt;
    }
    auto rem = decoded->lane.getDefiningOp<arith::RemUIOp>();
    APInt count;
    const bool bodyLane = rem && matchPattern(rem.getRhs(), m_ConstantInt(&count)) &&
                          count.getLimitedValue() == decoded->eventIds.size();
    if (!bodyLane) {
        return std::nullopt;
    }
    decoded->lane = rem.getLhs();
    return decoded;
}

/// Is `op` nested anywhere inside `loop`?
bool insideLoop(Operation* op, const Operation* loop)
{
    for (Operation* p = op->getParentOp(); p; p = p->getParentOp()) {
        if (p == loop) {
            return true;
        }
    }
    return false;
}

/// The blocks on `loop`'s ancestor spine: the block holding `loop` itself, plus
/// the block holding each of its ancestor ops, up to the function.
/// An op in one of these blocks and earlier in program order executes on EVERY
/// path that reaches `loop` (structured control flow, single-block regions), so
/// the spine is what "unconditionally before the loop" means concretely. An op
/// in any other block sits inside a region the loop is not inside -- a
/// conditional arm, or a sibling loop that may run zero times -- and may not
/// execute at all. This is strictly stronger than "not inside the loop", and it
/// has to be: see the P1' note in `isPrimed`.
llvm::SmallPtrSet<Block*, mlir::pto::kValue8> spineBlocks(Operation* loop)
{
    llvm::SmallPtrSet<Block*, mlir::pto::kValue8> blocks;
    for (Operation* p = loop; p; p = p->getParentOp()) {
        if (Block* block = p->getBlock()) {
            blocks.insert(block);
        }
    }
    return blocks;
}

/// Does `op` execute exactly once per iteration of `loop`?
/// A single-block fusion region preserves execution frequency. A conditional
/// arm or a nested loop can skip its producer on some iterations.
bool executesEachIteration(Operation* op, const Operation* loop)
{
    return getSyncExecutionBlock(op)->getParentOp() == loop;
}

// The innermost optional region is sufficient. An endpoint in that region
// also executes in all of its ancestors. The before region of scf.while
// runs even on the exit path, but the after region is skipped on that path.
Region* optionalRegion(Operation* op)
{
    for (Operation* p = op; p && p->getParentOp(); p = p->getParentOp()) {
        Operation* parent = p->getParentOp();
        Region* region = p->getParentRegion();
        auto loop = dyn_cast<scf::WhileOp>(parent);
        const bool after = loop && region == &loop.getAfter();
        const bool maySkip = isa<scf::ForOp>(parent) && getSyncTripCount(parent).value_or(0) == 0;
        if (after || maySkip || isa<scf::IfOp, scf::IndexSwitchOp>(parent)) {
            return region;
        }
    }
    return nullptr;
}

bool executesWithEndpoints(Region* guard, Operation* src, Operation* dst)
{
    return !guard || guard->isAncestor(src->getParentRegion()) || guard->isAncestor(dst->getParentRegion());
}

} // namespace

namespace {

// A flat coverage profile cannot distinguish two back edges at different
// nesting levels. Keep the carrier alongside the evidence for G1-self.
using LoopOrderings = llvm::DenseMap<Operation*, std::set<CarriedEdge>>;

/// Builds forward and carried coverage from emitted synchronization, independently
/// of allocator decisions. All state belongs to one function walk.
class CoverageBuilder {
public:
    CoverageBuilder(func::FuncOp func, llvm::DenseMap<Operation*, unsigned>* anchorIndex,
                    bool inspectHelperBodies = false, LoopOrderings* orders = nullptr)
        : func(func), anchorIndex(anchorIndex), inspectHelperBodies(inspectHelperBodies), orders(orders)
    {}
    bool hasLocalPops() const { return !localPops.empty(); }

    CoverageProfile build()
    {
        func.walk([&](Operation* op) { recordOperation(op); });
        indexCertifiedSlotFamilies();

        profile.anchorCount = anchorPipes.size();
        // xxh3, NOT llvm::hash_value: this value crosses a process boundary, and
        // llvm::hash_value seeds itself from a function address when
        // LLVM_ENABLE_ABI_BREAKING_CHECKS is on, so ASLR makes identical source hash
        // differently in every run.
        profile.anchorSignature = llvm::xxh3_64bits(llvm::StringRef(signatureText));
        profile.signatureVersion = kCoverageSignatureVersion;

        computeForwardEdges();
        for (const auto& entry : loops) {
            addDynamicEventEdges(entry.first);
        }

        profile.edges.assign(edges.begin(), edges.end());
        llvm::sort(profile.edges);

        //===--------------------------------------------------------------------===//
        // The iteration dimension. Rules 1-3 (see SyncOracleGates.h).
        //
        // Deliberately a SECOND, INDEPENDENT scan. The forward pass above already
        // consumes the head/tail compensation into two forward pairs, so bending it to
        // pair backwards would change nothing -- which is precisely the measurement
        // that motivated this. Nothing above this line is touched, so no existing
        // forward edge can move.
        //
        // BARRIER-REALISED CARRIED ORDERINGS are handled here: a barrier
        // are credited by the covering rule below. It was going to be deferred
        // as untestable, but adversarial review showed it FIRES TODAY -- see the
        // derivation at the covering loop.
        //===--------------------------------------------------------------------===//

        for (const auto& entry : loops) {
            EventPairs openProducers, strandedConsumers;
            collectLoopPairs(entry.first, openProducers, strandedConsumers);
            addLoopBarrierEdges(entry.first);
            addLoopPairEdges(entry.first, openProducers, strandedConsumers);
        }

        for (const auto& owned : carriedOwner) {
            profile.carriedEdges.push_back(
                {std::get<0>(owned.first), std::get<1>(owned.first), std::get<2>(owned.first)});
        }
        llvm::sort(profile.carriedEdges);

        // Through emitReport like every other oracle print: nested func passes run in
        // PARALLEL and ptoas does not disable threading, so an unsynchronised write here
        // can interleave with another function's report.
        if (loopKeyCollisions != 0) {
            oracle::emitReport([&](llvm::raw_ostream& os) {
                os << "[sync-cov] !! carried-edge-loop-collision func=" << func.getName()
                   << " count=" << loopKeyCollisions
                   << " : one anchor pair is carried at two nest levels; the "
                      "(from,to,distance) key cannot tell them apart\n";
            });
        }

        return profile;
    }

private:
    using EventPairs = std::map<std::tuple<int, int, int64_t>, llvm::SmallVector<unsigned>>;
    func::FuncOp func;
    llvm::DenseMap<Operation*, unsigned>* anchorIndex;
    bool inspectHelperBodies;
    LoopOrderings* orders;
    CoverageProfile profile;

    llvm::SmallVector<pto::PIPE> anchorPipes;
    /// Parallel to `anchorPipes`, same index space, filled by the same walk. The edge
    /// filter needs the op itself to ask whether a sync reaches it; building this list
    /// in a second walk is what would let the two drift out of step.
    llvm::SmallVector<Operation*> anchorOps;
    llvm::SmallDenseSet<unsigned> localPops;
    llvm::SmallVector<SyncEvent> events;
    struct CertifiedBoundaryInfo {
        Operation* carrier = nullptr;
        unsigned maxOrder = std::numeric_limits<unsigned>::max();
    };
    llvm::DenseMap<Operation*, CertifiedBoundaryInfo> certifiedBoundaries;
    llvm::DenseMap<Operation*, CertifiedBoundaryInfo> balancedSlotProducers;

    static unsigned computeGroupMaxOrder(
        const SlotBoundaryGroup& group, const llvm::DenseMap<Operation*, unsigned>& eventOrders)
    {
        unsigned computedMax = 0;
        bool sawAny = false;
        auto visit = [&](llvm::ArrayRef<Operation*> ops) {
            for (Operation* op : ops) {
                auto it = eventOrders.find(op);
                if (it == eventOrders.end()) {
                    return false;
                }
                computedMax = std::max(computedMax, it->second);
                sawAny = true;
            }
            return true;
        };
        const bool complete = visit(group.operations) && visit(group.bodyOperations) && sawAny;
        return complete ? computedMax : std::numeric_limits<unsigned>::max();
    }

    void indexCertifiedSlotFamilies()
    {
        llvm::DenseMap<Operation*, unsigned> eventOrders;
        for (const SyncEvent& ev : events) {
            if (ev.op) {
                eventOrders.try_emplace(ev.op, ev.order);
            }
        }
        auto irRecords = extractFromIR(func);
        auto boundaries = collectMatchedSlotBoundaries(irRecords);
        for (const auto& group : boundaries) {
            CertifiedBoundaryInfo info{group.carrier, computeGroupMaxOrder(group, eventOrders)};
            for (Operation* op : group.operations) {
                certifiedBoundaries.try_emplace(op, info);
                balancedSlotProducers.try_emplace(op, info);
            }
            for (Operation* op : group.bodyOperations) {
                balancedSlotProducers.try_emplace(op, info);
            }
        }
        for (const auto& family : collectUnprimedSlotFamilies(irRecords, boundaries)) {
            CertifiedBoundaryInfo info{family.carrier, computeGroupMaxOrder(family, eventOrders)};
            for (Operation* op : family.operations) {
                balancedSlotProducers.try_emplace(op, info);
            }
            for (Operation* op : family.bodyOperations) {
                balancedSlotProducers.try_emplace(op, info);
            }
        }
    }
    std::string signatureText;
    // Deterministic iteration order: the carried-edge scan walks these.
    llvm::MapVector<Operation*, LoopSpan> loops;
    unsigned walkOrder = 0;
    llvm::DenseSet<std::pair<unsigned, unsigned>> edges;
    // (from, to, distance) -> the loop that carries it. Second insert from a
    // DIFFERENT loop means one anchor pair is carried at two nest levels, which
    // this flat key cannot tell apart. The counter is a tripwire: nonzero means the
    // key has become ambiguous and the closure below cannot be trusted.

    std::map<std::tuple<unsigned, unsigned, unsigned>, Operation*> carriedOwner;
    unsigned loopKeyCollisions = 0;

    llvm::SmallVector<Operation*, mlir::pto::kValue4> enclosingLoops(Operation* op)
    {
        llvm::SmallVector<Operation*, mlir::pto::kValue4> chain;
        for (Operation* p = op->getParentOp(); p && p != func.getOperation(); p = p->getParentOp()) {
            if (isa<LoopLikeOpInterface>(p)) {
                chain.push_back(p);
            }
        }
        return chain;
    }

    void recordAnchor(Operation* op, pto::PIPE pipe, llvm::ArrayRef<Operation*> chain)
    {
        unsigned index = anchorPipes.size();
        anchorPipes.push_back(pipe);
        anchorOps.push_back(op);
        if (auto pop = dyn_cast<pto::TPopOp>(op)) {
            bool local = isa<pto::TileBufType>(pop.getTile().getType()) && !pto::isTargetArchA5(op);
            if (local) {
                localPops.insert(index);
            }
        }
        if (anchorIndex) {
            (*anchorIndex)[op] = index;
        }
        for (Operation* loop : chain) {
            LoopSpan& span = loops[loop];
            span.firstAnchor = std::min(span.firstAnchor, index);
            span.lastAnchor = std::max(span.lastAnchor, index);
        }
        signatureText += op->getName().getStringRef().str();
        signatureText += ':';
        signatureText += stringifyPIPE(pipe).str();
        // The carried-edge comparison presumes both runs agree on loop
        // structure. The signature is where presumptions get checked rather than
        // assumed, so the nest depth goes in it.
        signatureText += "#";
        signatureText += std::to_string(chain.size());
        signatureText += ';';
    }

    bool recordStaticEvent(Operation* op, unsigned slot, unsigned order, Operation* nearest)
    {
        if (auto setFlag = dyn_cast<pto::SetFlagOp>(op)) {
            events.push_back(
                {SyncEvent::Kind::SetFlag, slot, setFlag.getSrcPipeAttr().getPipe(), setFlag.getDstPipeAttr().getPipe(),
                 int64_t(setFlag.getEventIdAttr().getEvent()), op, order, nearest});
        } else if (auto waitFlag = dyn_cast<pto::WaitFlagOp>(op)) {
            events.push_back(
                {SyncEvent::Kind::WaitFlag, slot, waitFlag.getSrcPipeAttr().getPipe(),
                 waitFlag.getDstPipeAttr().getPipe(), int64_t(waitFlag.getEventIdAttr().getEvent()), op, order,
                 nearest});
        } else if (auto getBuf = dyn_cast<pto::GetBufOp>(op)) {
            // A spelling this does not decode drops the event, and a dropped event is
            // indistinguishable from an absent one: the ordering the token establishes
            // then reads as uncovered. `isConcreteSyncPipe` mirrors `verifyBufSyncOp`,
            // which rejects PIPE_ALL and PIPE_UNASSIGNED on these ops.
            pto::PIPE pipe = oracle::bufSyncPipe(getBuf.getOpTypeAttr());
            if (pto::isConcreteSyncPipe(pipe)) {
                events.push_back(
                    {SyncEvent::Kind::GetBuf, slot, pipe, pipe, int64_t(getBuf.getBufId()), op, order, nearest});
            }
        } else if (auto rlsBuf = dyn_cast<pto::RlsBufOp>(op)) {
            pto::PIPE pipe = oracle::bufSyncPipe(rlsBuf.getOpTypeAttr());
            if (pto::isConcreteSyncPipe(pipe)) {
                events.push_back(
                    {SyncEvent::Kind::RlsBuf, slot, pipe, pipe, int64_t(rlsBuf.getBufId()), op, order, nearest});
            }
        } else {
            return false;
        }
        return true;
    }

    void recordEvent(Operation* op, unsigned order, Operation* nearest)
    {
        unsigned slot = anchorPipes.size();
        if (recordStaticEvent(op, slot, order, nearest)) {
            return;
        }
        if (auto setDyn = dyn_cast<pto::SetFlagDynOp>(op)) {
            // The rotating pair is what multi-buffering emits, and it was
            // previously invisible: the type chain below had no Dyn case, so the op
            // fell off the end and contributed NO edge. `id` is -1 because there is no
            // static id -- the id is chosen at runtime -- so it cannot collide with a
            // static key.
            events.push_back(
                {SyncEvent::Kind::SetFlagDyn, slot, setDyn.getSrcPipeAttr().getPipe(),
                 setDyn.getDstPipeAttr().getPipe(), -1, op, order, nearest});
        } else if (auto waitDyn = dyn_cast<pto::WaitFlagDynOp>(op)) {
            events.push_back(
                {SyncEvent::Kind::WaitFlagDyn, slot, waitDyn.getSrcPipeAttr().getPipe(),
                 waitDyn.getDstPipeAttr().getPipe(), -1, op, order, nearest});
        } else if (auto barrier = dyn_cast<pto::BarrierOp>(op)) {
            pto::PIPE pipe = barrier.getPipeAttr().getPipe();
            if (pipe == pto::PIPE::PIPE_ALL) {
                ++profile.barrierAll;
            }
            events.push_back(
                {pipe == pto::PIPE::PIPE_ALL ? SyncEvent::Kind::BarrierAll : SyncEvent::Kind::BarrierPipe, slot, pipe,
                 pipe, -1, op, order, nearest});
        }
    }

    void recordOperation(Operation* op)
    {
        unsigned order = walkOrder++;
        llvm::SmallVector<Operation*, mlir::pto::kValue4> chain = enclosingLoops(op);
        for (Operation* loop : chain) {
            LoopSpan& span = loops[loop];
            span.firstOrder = std::min(span.firstOrder, order);
        }

        if (isAnchor(op)) {
            recordAnchor(op, cast<pto::OpPipeInterface>(op).getPipe(), chain);
            return;
        }
        const bool modeledMxCall = inspectHelperBodies && isa<func::CallOp>(op) &&
            classifyA5MxScaleCall(op, inspectHelperBodies) == A5MxScaleCallKind::Modeled;
        if (modeledMxCall) {
            recordAnchor(op, pto::PIPE::PIPE_M, chain);
            return;
        }
        recordEvent(op, order, chain.empty() ? nullptr : chain.front());
    }

    /// `reachedBy` is the op whose execution the edge depends on -- the CONSUMING end of
    /// the mechanism: a barrier itself, the `wait_flag` of a flag pair, the `get_buf` of
    /// a token pair. An edge is credited only when that op is reached on every path that
    /// reaches the sink, because a sync the sink can skip establishes nothing.
    /// Guard coverage is checked structurally against the sink path.
    /// "Reached on every path" is tested as: the conditionals enclosing the sync must be
    /// a PREFIX of those enclosing the sink.
    /// Loop coverage intentionally differs from dominance-based coverage.
    /// NOT `DominanceInfo`, and the difference is not cosmetic. Structural dominance
    /// says an op in a loop body never dominates an op after the loop, which withdraws
    /// credit from a barrier inside a constant-trip-count loop -- it always executes, so
    /// the ordering does hold. Measured: that rejection alone turns
    /// `control_flow_nested_vec` from clean to three uncovered same-pipe dependencies.
    /// For local receive kernels additionally require the sync to run with at
    /// least one endpoint when an intervening loop can skip its body.
    /// Only the sink-side guard relationship is required.
    /// Sink side only, deliberately. A sync inside an `scf.if` arm legitimately orders a
    /// dependence whose sink is in that same arm -- every path reaching the sink passes
    /// through it -- so also requiring the sync to be reached whenever the SOURCE is
    /// would reject the shape the emitter produces most.

    void addEdges(
        unsigned beforeSlot, pto::PIPE fromPipe, unsigned afterSlot, pto::PIPE toPipe, bool anyPipe,
        Operation* reachedBy, Operation* producer = nullptr)
    {
        Region* waitGuard = hasLocalPops() ? optionalRegion(reachedBy) : nullptr;
        Region* setGuard = hasLocalPops() ? optionalRegion(producer) : nullptr;
        llvm::SmallVector<mlir::Region*, mlir::pto::kValue4> syncGuards;
        if (reachedBy) {
            syncGuards = oracle::detail::conditionalGuards(reachedBy);
        }
        for (unsigned i = 0; i < beforeSlot; ++i) {
            if (!anyPipe && anchorPipes[i] != fromPipe) {
                continue;
            }
            for (unsigned j = afterSlot; j < anchorPipes.size(); ++j) {
                if (!anyPipe && anchorPipes[j] != toPipe) {
                    continue;
                }
                const bool reached = executesWithEndpoints(waitGuard, anchorOps[i], anchorOps[j]) &&
                                     executesWithEndpoints(setGuard, anchorOps[i], anchorOps[j]);
                if (!reached) {
                    continue;
                }
                if (reachedBy) {
                    llvm::SmallVector<mlir::Region*, mlir::pto::kValue4> sinkGuards =
                        oracle::detail::conditionalGuards(anchorOps[j]);
                    const bool skipsRequiredGuard =
                        syncGuards.size() > sinkGuards.size() ||
                        !std::equal(syncGuards.begin(), syncGuards.end(), sinkGuards.begin());
                    if (skipsRequiredGuard) {
                        continue;
                    }
                }
                if (i < j) {
                    edges.insert({i, j});
                }
            }
        }
    }

    void computeForwardEdges()
    {
        for (size_t e = 0; e < events.size(); ++e) {
            const SyncEvent& ev = events[e];
            switch (ev.kind) {
                case SyncEvent::Kind::BarrierAll:
                    addEdges(ev.slot, ev.srcPipe, ev.slot, ev.dstPipe, true, ev.op);
                    break;
                case SyncEvent::Kind::BarrierPipe:
                    addEdges(ev.slot, ev.srcPipe, ev.slot, ev.dstPipe, false, ev.op);
                    break;
                case SyncEvent::Kind::SetFlag:
                    if (ev.op && certifiedBoundaries.contains(ev.op)) {
                        break;
                    }
                    // Pair with the next matching non-boundary wait. G2 guarantees the
                    // interval discipline that makes "next" the right answer.
                    for (size_t w = e + 1; w < events.size(); ++w) {
                        const SyncEvent& wait = events[w];
                        if (isNonBoundaryStaticWait(wait, ev)) {
                            // The WAIT is the consuming end: the sink is ordered only if the wait ran.
                            addEdges(ev.slot, ev.srcPipe, wait.slot, wait.dstPipe, false, wait.op, ev.op);
                            bool sameLoop = ev.loop && ev.loop == wait.loop && !localPops.empty();
                            if (sameLoop && !isPrimed(ev, ev.loop)) {
                                // A primed set before the first wait can be a double set.
                                // Credit only a genuine forward pair on this path.
                                for (Operation* loop : enclosingLoops(ev.op)) {
                                    addPopOrders(ev, wait, loop, false);
                                }
                            }
                            break;
                        }
                    }
                    break;
                case SyncEvent::Kind::RlsBuf:
                    // Buffer-token happens-before: get_buf acquires what the previous holder
                    // released, so rls precedes get for the same buffer id.
                    for (size_t g = e + 1; g < events.size(); ++g) {
                        const SyncEvent& get = events[g];
                        if (get.kind == SyncEvent::Kind::GetBuf && get.id == ev.id) {
                            // The acquire is the consuming end, as the wait is for a flag pair.
                            addEdges(ev.slot, ev.srcPipe, get.slot, get.dstPipe, false, get.op);
                        }
                    }
                    break;
                case SyncEvent::Kind::WaitFlag:
                case SyncEvent::Kind::GetBuf:
                    break;
                case SyncEvent::Kind::SetFlagDyn:
                case SyncEvent::Kind::WaitFlagDyn:
                    // A separate selector proof distinguishes same-iteration ordering
                    // from the exact carried distance. Exit drains establish no edge.
                    break;
            }
        }
    }

    void recordOrder(Operation* loop, unsigned x, unsigned y, unsigned distance)
    {
        auto [it, inserted] = carriedOwner.emplace(std::make_tuple(x, y, distance), loop);
        if (!inserted && it->second != loop) {
            ++loopKeyCollisions;
        }
        if (orders && !localPops.empty()) {
            (*orders)[loop].insert({x, y, distance});
        }
    }

    // An actual static flag orders the source pipe up to its set, and the
    // destination pipe from its wait onwards. A read after the set needs the
    // NEXT set. A pop before the wait is protected only in the NEXT trip.
    // For example, B_read(i) -> wait_before_B(i+1) -> A_pop(i+2).
    void addPopOrders(const SyncEvent& set, const SyncEvent& wait, Operation* loop, bool wraps)
    {
        Block* block = getSyncExecutionBlock(set.op);
        bool serialPair = isa<scf::ForOp, scf::WhileOp>(loop) && block == getSyncExecutionBlock(wait.op);
        if (!serialPair) {
            return;
        }
        const LoopSpan& span = loops[loop];
        const bool unconditional = executesEachIteration(set.op, loop);
        for (unsigned x = span.firstAnchor; x <= span.lastAnchor; ++x) {
            if (anchorPipes[x] != set.srcPipe) {
                continue;
            }
            for (unsigned y = span.firstAnchor; y <= span.lastAnchor; ++y) {
                bool touchesPop = localPops.contains(x) || localPops.contains(y);
                if (anchorPipes[y] != wait.dstPipe || !touchesPop) {
                    continue;
                }
                // A forward pair inside an arm is usable across iterations
                // only if that arm runs with the source or with the sink.
                bool withSrc = x < set.slot && getSyncExecutionBlock(anchorOps[x]) == block;
                bool withDst = y >= wait.slot && getSyncExecutionBlock(anchorOps[y]) == block;
                if (!unconditional && !withSrc && !withDst) {
                    continue;
                }
                unsigned distance = unsigned(wraps) + unsigned(x >= set.slot) + unsigned(y < wait.slot);
                if (wraps && distance == 1) {
                    continue; // already recorded by addCarried
                }
                recordOrder(loop, x, y, std::max(1u, distance));
            }
        }
    }

    void addCarried(const SyncEvent& producer, const SyncEvent& consumer, Operation* loop, unsigned distance)
    {
        const LoopSpan& span = loops[loop];
        if (!span.hasAnchors()) {
            return;
        }
        // Rule 2. Both endpoints restricted to the carrying loop's body: an anchor
        // outside it has no iteration index, so a d=1 edge touching one would be
        // meaningless.
        for (unsigned x = span.firstAnchor; x <= span.lastAnchor && x < producer.slot; ++x) {
            if (anchorPipes[x] != producer.srcPipe) {
                continue;
            }
            for (unsigned y = std::max(span.firstAnchor, consumer.slot); y <= span.lastAnchor; ++y) {
                if (anchorPipes[y] != consumer.dstPipe) {
                    continue;
                }
                recordOrder(loop, x, y, distance);
            }
        }
    }

    bool dynamicFlagMayMatch(Operation* op, int eventId) const
    {
        Value selector;
        if (auto waitDyn = dyn_cast_or_null<pto::WaitFlagDynOp>(op)) {
            selector = waitDyn.getEventId();
        } else if (auto setDyn = dyn_cast_or_null<pto::SetFlagDynOp>(op)) {
            selector = setDyn.getEventId();
        }
        if (!selector) {
            return true;
        }
        auto decoded = decodeDynamicEventSelector(selector);
        return !decoded || llvm::is_contained(decoded->eventIds, eventId);
    }

    bool primeConsumed(const SyncEvent& producer, const SyncEvent& head, Operation* loop, unsigned entry) const
    {
        for (const SyncEvent& wait : events) {
            if (wait.srcPipe != producer.srcPipe || wait.dstPipe != producer.dstPipe) {
                continue;
            }
            const bool matchingStatic = wait.kind == SyncEvent::Kind::WaitFlag && wait.id == producer.id;
            const bool matchingDynamic =
                wait.kind == SyncEvent::Kind::WaitFlagDyn && dynamicFlagMayMatch(wait.op, producer.id);
            if (!matchingStatic && !matchingDynamic) {
                continue;
            }
            if (insideLoop(wait.op, loop)) {
                continue;
            }
            if (wait.order > head.order && wait.order < entry) {
                return true;
            }
        }
        return false;
    }

    bool isNonBoundaryStaticWait(const SyncEvent& wait, const SyncEvent& producer) const
    {
        return wait.op && !certifiedBoundaries.contains(wait.op) && wait.srcPipe == producer.srcPipe &&
               wait.dstPipe == producer.dstPipe && wait.kind == SyncEvent::Kind::WaitFlag && wait.id == producer.id;
    }

    bool primeMustBeConsumed(
        const SyncEvent& producer, unsigned afterOrder, unsigned beforeOrder, Operation* loop,
        const llvm::SmallPtrSetImpl<Block*>& spine, bool inclusiveAfter = false) const
    {
        for (const SyncEvent& wait : events) {
            const bool skipWait = !isNonBoundaryStaticWait(wait, producer) || insideLoop(wait.op, loop);
            if (skipWait) {
                continue;
            }
            const bool afterOk = inclusiveAfter ? wait.order >= afterOrder : wait.order > afterOrder;
            const bool onSpineBetween = afterOk && wait.order < beforeOrder && spine.contains(wait.op->getBlock());
            if (onSpineBetween) {
                return true;
            }
        }
        return false;
    }

    bool hasSameBlockStaticWaitAfter(
        const SyncEvent& producer, const SyncEvent& head,
        unsigned beforeOrder = std::numeric_limits<unsigned>::max()) const
    {
        Block* block = head.op ? head.op->getBlock() : nullptr;
        if (!block) {
            return false;
        }
        for (const SyncEvent& wait : events) {
            const bool killed = isNonBoundaryStaticWait(wait, producer) && wait.op->getBlock() == block &&
                                wait.order > head.order && wait.order < beforeOrder;
            if (killed) {
                return true;
            }
        }
        return false;
    }

    bool hasSameBlockStaticWaitAfterOp(const SyncEvent& producer, Operation* anchor) const
    {
        Block* block = anchor ? anchor->getBlock() : nullptr;
        if (!block) {
            return false;
        }
        for (const SyncEvent& wait : events) {
            const bool killed = isNonBoundaryStaticWait(wait, producer) && wait.op->getBlock() == block &&
                                anchor->isBeforeInBlock(wait.op);
            if (killed) {
                return true;
            }
        }
        return false;
    }

    bool isBalancedSiblingBoundary(Operation* op, Operation* loop, unsigned entry) const
    {
        auto ownerIt = balancedSlotProducers.find(op);
        if (ownerIt == balancedSlotProducers.end()) {
            return false;
        }
        const CertifiedBoundaryInfo& info = ownerIt->second;
        return info.carrier && info.carrier != loop && !info.carrier->isAncestor(loop) && info.maxOrder < entry;
    }

    bool isBalancedWithinLoop(Operation* op, Operation* loop) const
    {
        auto ownerIt = balancedSlotProducers.find(op);
        if (ownerIt == balancedSlotProducers.end()) {
            return false;
        }
        Operation* carrier = ownerIt->second.carrier;
        return carrier && (carrier == loop || loop->isProperAncestor(carrier));
    }

    bool mayCarryFromEnclosingLoop(
        const SyncEvent& producer, const SyncEvent& head, Operation* loop, unsigned entry,
        const llvm::SmallPtrSetImpl<Block*>& spine) const
    {
        constexpr bool kInclusiveAfter = true;
        for (Operation* parent = loop->getParentOp(); parent; parent = parent->getParentOp()) {
            const bool enclosingLoop = isa<LoopLikeOpInterface>(parent) && head.op && parent->isProperAncestor(head.op);
            if (!enclosingLoop) {
                continue;
            }
            auto ownerIt = balancedSlotProducers.find(head.op);
            const bool balancedInner = ownerIt != balancedSlotProducers.end() && ownerIt->second.carrier &&
                                       ownerIt->second.carrier != parent &&
                                       !ownerIt->second.carrier->isAncestor(loop) &&
                                       parent->isProperAncestor(ownerIt->second.carrier);
            if (balancedInner || hasSameBlockStaticWaitAfter(producer, head)) {
                return false;
            }
            auto loopIt = loops.find(parent);
            const bool clearedBeforeEntry =
                loopIt != loops.end() &&
                primeMustBeConsumed(producer, loopIt->second.firstOrder, entry, loop, spine, kInclusiveAfter);
            return !clearedBeforeEntry;
        }
        return false;
    }

    bool mayBePrimed(const SyncEvent& producer, Operation* loop)
    {
        unsigned entry = loops[loop].firstOrder;
        llvm::SmallPtrSet<Block*, mlir::pto::kValue8> spine = spineBlocks(loop);
        const bool hasOuterLoop = loop->getParentOfType<LoopLikeOpInterface>() != nullptr;
        for (const SyncEvent& head : events) {
            if (!head.op || head.srcPipe != producer.srcPipe || head.dstPipe != producer.dstPipe) {
                continue;
            }
            const bool matchingStatic = head.kind == SyncEvent::Kind::SetFlag && head.id == producer.id;
            const bool matchingDynamic =
                head.kind == SyncEvent::Kind::SetFlagDyn && dynamicFlagMayMatch(head.op, producer.id);
            if (!matchingStatic && !matchingDynamic) {
                continue;
            }
            if (insideLoop(head.op, loop)) {
                const bool carries = hasOuterLoop && !isBalancedWithinLoop(head.op, loop) &&
                                     !hasSameBlockStaticWaitAfterOp(producer, loop) &&
                                     mayCarryFromEnclosingLoop(producer, head, loop, entry, spine);
                if (carries) {
                    return true;
                }
                continue;
            }
            if (head.order < entry) {
                const bool cleared = isBalancedSiblingBoundary(head.op, loop, entry) ||
                                     hasSameBlockStaticWaitAfter(producer, head, entry) ||
                                     primeMustBeConsumed(producer, head.order, entry, loop, spine);
                if (!cleared) {
                    return true;
                }
                continue;
            }
            if (mayCarryFromEnclosingLoop(producer, head, loop, entry, spine)) {
                return true;
            }
        }
        return false;
    }

    // Rule 3: is this loop-carried EVENT pair primed by a set outside the loop?
    // P1' IS A REACHABILITY TEST, NOT A NESTING TEST -- and that distinction was
    // a REAL FALSE PASS, found by adversarial review and reproduced. The first
    // version asked only `!insideLoop(head.op, loop)`, which credits a head that
    // may never execute. Four deadlocking shapes were blessed `violations=0 OK`:
    //   (a) a conditional set before the loop, which hangs when the condition is
    //       false;
    //   (b) `scf.if %c { set_flag } else { <the loop> }` -- prime and loop on
    //       MUTUALLY EXCLUSIVE arms, so the prime provably never ran when the loop
    //       runs: hangs for EVERY value of %c;
    //   (c) the same with a guarded drain too, which balances G2's flat scan --
    //       every gate reported OK on a certain hang;
    //   (d) `scf.for %j = 0 to %n { set_flag }` before the loop -- a zero-trip
    //       prime, on the very kernel named `test_dynamic_valid_shape`.
    // `scf.if` is not a LoopLikeOpInterface, so nesting-only reasoning cannot see
    // any of them. Blessing a hang is worse than having no iteration dimension at
    // all, so P1' requires the head to be ON THE LOOP'S SPINE.

    bool isPrimed(
        const SyncEvent& producer, Operation* loop, bool requireParentBlock = false, bool allowSameLoopBoundary = false)
    {
        unsigned entry = loops[loop].firstOrder;
        llvm::SmallPtrSet<Block*, mlir::pto::kValue8> spine = spineBlocks(loop);
        for (const SyncEvent& head : events) {
            if (head.kind != SyncEvent::Kind::SetFlag || head.id != producer.id || head.srcPipe != producer.srcPipe ||
                head.dstPipe != producer.dstPipe) {
                continue;
            }
            auto ownerIt = certifiedBoundaries.find(head.op);
            const bool otherLoopBoundary = ownerIt != certifiedBoundaries.end() &&
                                           (!allowSameLoopBoundary || ownerIt->second.carrier != loop);
            if (otherLoopBoundary) {
                continue;
            }
            const bool wrongBlock = requireParentBlock && head.op->getBlock() != loop->getBlock();
            if (wrongBlock) {
                continue;
            }
            // P1' -- unconditionally reached. Subsumes the old P1: a block inside the
            // loop body is not on the spine either.
            if (!spine.contains(head.op->getBlock())) {
                continue;
            }
            if (head.order >= entry) { // P2
                continue;
            }
            bool consumed = primeConsumed(producer, head, loop, entry);
            if (!consumed) {
                return true;
            }
        }
        return false;
    }

    void collectLoopPairs(Operation* loop, EventPairs& openProducers, EventPairs& strandedConsumers)
    {
        auto flagKey = [](const SyncEvent& e) { return std::make_tuple(int(e.srcPipe), int(e.dstPipe), e.id); };
        auto bufKey = [](const SyncEvent& e) { return std::make_tuple(-1, -1, e.id); };

        for (unsigned i = 0; i < events.size(); ++i) {
            const SyncEvent& ev = events[i];
            if (ev.loop != loop) {
                continue;
            }
            // The mirror of P1' on the IN-BODY side, and a reproduced false pass in
            // its own right: with an unconditional prime and drain but the in-body
            // producer under `scf.if`, iterations 2..N have nothing to wait on and the
            // kernel hangs -- yet G1 and G2 both reported OK. `ev.loop` is the NEAREST
            // enclosing LOOP, so an op inside an `scf.if` inside the body still lands
            // here; only a direct child of the body runs every iteration.
            const bool skipLoopEvent = !executesEachIteration(ev.op, loop) || certifiedBoundaries.contains(ev.op);
            if (skipLoopEvent) {
                continue;
            }
            switch (ev.kind) {
                case SyncEvent::Kind::SetFlag:
                    openProducers[flagKey(ev)].push_back(i);
                    break;
                case SyncEvent::Kind::RlsBuf:
                    openProducers[bufKey(ev)].push_back(i);
                    break;
                case SyncEvent::Kind::WaitFlag:
                case SyncEvent::Kind::GetBuf: {
                    auto key = ev.kind == SyncEvent::Kind::GetBuf ? bufKey(ev) : flagKey(ev);
                    auto& open = openProducers[key];
                    if (!open.empty()) {
                        open.erase(open.begin()); // forward pair, consumed in this iteration
                    } else {
                        strandedConsumers[key].push_back(i);
                    }
                    break;
                }
                case SyncEvent::Kind::BarrierAll:
                case SyncEvent::Kind::BarrierPipe:
                case SyncEvent::Kind::SetFlagDyn:
                case SyncEvent::Kind::WaitFlagDyn:
                    break;
            }
        }
    }

    const SyncEvent* uniqueDynamicWait(const SyncEvent& producer, const DynamicEventSelector& selector)
    {
        const SyncEvent* consumer = nullptr;
        for (const SyncEvent& candidate : events) {
            const bool sameDomain = candidate.op && insideLoop(candidate.op, producer.loop) &&
                                    candidate.srcPipe == producer.srcPipe && candidate.dstPipe == producer.dstPipe &&
                                    candidate.op != producer.op && !certifiedBoundaries.contains(candidate.op);
            if (!sameDomain) {
                continue;
            }
            const bool staticFlag = candidate.kind == SyncEvent::Kind::SetFlag ||
                                    candidate.kind == SyncEvent::Kind::WaitFlag;
            if (staticFlag && llvm::is_contained(selector.eventIds, candidate.id)) {
                return nullptr;
            }
            const bool dynamic = candidate.kind == SyncEvent::Kind::SetFlagDyn ||
                                 candidate.kind == SyncEvent::Kind::WaitFlagDyn;
            if (!dynamic) {
                continue;
            }
            Value id;
            if (candidate.kind == SyncEvent::Kind::SetFlagDyn) {
                id = cast<pto::SetFlagDynOp>(candidate.op).getEventId();
            } else {
                id = cast<pto::WaitFlagDynOp>(candidate.op).getEventId();
            }
            auto other = decodeDynamicEventSelector(id);
            if (!other) {
                return nullptr;
            }
            const bool overlaps = llvm::any_of(other->eventIds, [&](int lane) {
                return llvm::is_contained(selector.eventIds, lane);
            });
            if (!overlaps) {
                continue;
            }
            const bool sameBlock = producer.op && candidate.op && producer.op->getBlock() == candidate.op->getBlock();
            const bool matches = candidate.kind == SyncEvent::Kind::WaitFlagDyn && !consumer &&
                                 other->eventIds == selector.eventIds && candidate.loop == producer.loop && sameBlock;
            if (!matches) {
                return nullptr;
            }
            consumer = &candidate;
        }
        return consumer;
    }

    bool hasDynamicPrimes(const SyncEvent& producer, const DynamicEventSelector& selector,
                          const SlotRotation& rotation, unsigned distance)
    {
        unsigned count = static_cast<unsigned>(selector.eventIds.size());
        if (count < kValue2 || count > kMaxMultiBufferCount) {
            return false;
        }
        for (unsigned offset = 0; offset < count; ++offset) {
            unsigned lane = (rotation.lowerPhase + rotation.consumerOffset + offset) % count;
            SyncEvent token = producer;
            token.id = selector.eventIds[lane];
            const bool expectPrimed = offset < distance;
            constexpr bool kRequireParentBlock = true;
            constexpr bool kAllowSameLoopBoundary = true;
            const bool laneOk = expectPrimed
                                    ? isPrimed(token, producer.loop, kRequireParentBlock, kAllowSameLoopBoundary)
                                    : !mayBePrimed(token, producer.loop);
            if (!laneOk) {
                return false;
            }
        }
        return true;
    }

    bool allLanesUnprimed(const SyncEvent& producer, const DynamicEventSelector& selector)
    {
        for (int id : selector.eventIds) {
            SyncEvent token = producer;
            token.id = id;
            if (mayBePrimed(token, producer.loop)) {
                return false;
            }
        }
        return true;
    }

    static bool hasStructuredConditionalPath(Operation* op, Operation* loop)
    {
        if (!op || !loop) {
            return false;
        }
        for (Operation* cur = op; cur != loop; cur = cur->getParentOp()) {
            Region* region = cur->getParentRegion();
            Operation* parent = cur->getParentOp();
            const bool invalidRegion = !region || !parent || !region->hasOneBlock();
            const bool unsupportedOp = parent && parent != loop && !isa<scf::IfOp, scf::IndexSwitchOp>(parent);
            if (invalidRegion || unsupportedOp) {
                return false;
            }
        }
        return true;
    }

    void addDynamicPairEdges(const SyncEvent& producer, const SyncEvent& consumer,
                              const DynamicEventSelector& selector, scf::ForOp carryingFor)
    {
        auto sink = bodyEventSelector(consumer);
        unsigned count = static_cast<unsigned>(selector.eventIds.size());
        if (!sink || count < kValue2 || count > kMaxMultiBufferCount) {
            return;
        }
        auto proof = proveEventSlotSelectors(selector.lane, sink->lane, carryingFor, count);
        if (!proof) {
            return;
        }
        Operation* loopOp = carryingFor.getOperation();
        const bool unconditional = executesEachIteration(producer.op, loopOp);
        const bool invalidCond = !unconditional && !hasStructuredConditionalPath(producer.op, loopOp);
        if (invalidCond) {
            return;
        }
        const bool forward = producer.order < consumer.order;
        if (!proof->rotation) {
            const bool emitForward = forward && allLanesUnprimed(producer, selector);
            if (emitForward) {
                addEdges(producer.slot, producer.srcPipe, consumer.slot, consumer.dstPipe, false, consumer.op);
            }
            return;
        }
        const auto& rotation = *proof->rotation;
        const bool equalLane = rotation.producerOffset == rotation.consumerOffset;
        if (!unconditional && !equalLane) {
            return;
        }
        unsigned distance = (rotation.producerOffset + count - rotation.consumerOffset) % count;
        if (distance == 0 && !forward) {
            distance = count;
        }
        if (distance == 0) {
            if (allLanesUnprimed(producer, selector)) {
                addEdges(producer.slot, producer.srcPipe, consumer.slot, consumer.dstPipe, false, consumer.op);
            }
        } else if (unconditional) {
            // Keep carriedEdges strictly unconditional because closeReach() composes without guards.
            if (hasDynamicPrimes(producer, selector, rotation, distance)) {
                addCarried(producer, consumer, loopOp, distance);
            }
        }
    }

    void addDynamicEventEdges(Operation* loop)
    {
        auto carryingFor = dyn_cast<scf::ForOp>(loop);
        if (!carryingFor) {
            return;
        }
        for (const SyncEvent& producer : events) {
            const bool inBody = producer.loop == loop && producer.kind == SyncEvent::Kind::SetFlagDyn && producer.op;
            if (!inBody) {
                continue;
            }
            auto selector = bodyEventSelector(producer);
            if (!selector) {
                continue;
            }
            const SyncEvent* consumer = uniqueDynamicWait(producer, *selector);
            if (consumer) {
                addDynamicPairEdges(producer, *consumer, *selector, carryingFor);
            }
        }
    }

    void addLoopBarrierEdges(Operation* loop)
    {
        // Barrier-realised carried orderings fire on real kernels. A barrier in the
        // body establishes carried orderings without any flag pair, so a candidate
        // that serializes instead of pairing has nothing for Rule 1 to detect and
        // was REJECTED for an ordering it does establish. That is a false failure,
        // and it is reachable with an in-tree flag on an in-tree sample:
        //   --enable-inject-barrier-all-sync on samples/Sync/test_dynamic_valid_shape.pto
        // reported `!! missing-backward-ordering anchor#1 -> anchor#0 (d=1)` against
        // the InsertSync reference. (The earlier "no corpus kernel emits that shape"
        // reading was scoped to PINNED tests, which is not the same as reachable.)
        //
        // THE COVERING RULE. Unroll two iterations around a body barrier at slot s:
        //     iter k:   a_0 .. a_{s-1}  BARRIER  a_s .. a_{n-1}
        //     iter k+1: a_0 .. a_{s-1}  BARRIER  a_s .. a_{n-1}
        // For the carried edge (from=x, to=y) -- "x in iter k before y in iter k+1":
        //   x < s   => iter k's OWN barrier follows x and precedes all of iter k+1;
        //   y >= s  => iter k+1's barrier precedes y and follows all of iter k.
        // So it is covered iff (x < s || y >= s), i.e. UNCOVERED only in the wrap
        // gap y < s <= x. A PIPE_ALL barrier covers any pipes; a per-pipe barrier
        // covers only anchors on its own pipe, mirroring the forward rule.
        //
        // A barrier needs no priming -- it is unconditional hardware serialization,
        // not a flag -- but it must still RUN every iteration, hence the
        // `executesEachIteration` filter above applies to it as well.
        for (const SyncEvent& ev : events) {
            if (ev.loop != loop || !executesEachIteration(ev.op, loop)) {
                continue;
            }
            if (ev.kind != SyncEvent::Kind::BarrierAll && ev.kind != SyncEvent::Kind::BarrierPipe) {
                continue;
            }
            const LoopSpan& span = loops[loop];
            if (!span.hasAnchors()) {
                continue;
            }
            bool anyPipe = ev.kind == SyncEvent::Kind::BarrierAll;
            for (unsigned x = span.firstAnchor; x <= span.lastAnchor; ++x) {
                if (!anyPipe && anchorPipes[x] != ev.srcPipe) {
                    continue;
                }
                for (unsigned y = span.firstAnchor; y <= span.lastAnchor; ++y) {
                    if (!anyPipe && anchorPipes[y] != ev.dstPipe) {
                        continue;
                    }
                    if (!(x < ev.slot || y >= ev.slot)) {
                        continue;
                    }
                    // A barrier drains the pipe, so it orders EVERY pair of adjacent
                    // iterations -- distance 1, and by transitive closure every larger
                    // distance too. It is the strongest carried ordering, so it is
                    // recorded at d=1 regardless of any rotation in the loop.
                    recordOrder(loop, x, y, 1);
                }
            }
        }
    }

    void addLoopPairEdges(Operation* loop, EventPairs& openProducers, const EventPairs& strandedConsumers)
    {
        for (auto& open : openProducers) {
            auto stranded = strandedConsumers.find(open.first);
            if (stranded == strandedConsumers.end()) {
                continue;
            }
            unsigned pairs = std::min(open.second.size(), stranded->second.size());
            for (unsigned k = 0; k < pairs; ++k) {
                const SyncEvent& producer = events[open.second[k]];
                const SyncEvent& consumer = events[stranded->second[k]];
                if (consumer.order >= producer.order) {
                    continue; // not backward: nothing wraps
                }
                // Rule 3 applies to events only. A buffer token's ticket lock starts
                // free, so iteration 1's get_buf needs no priming op -- there is no
                // unprimed state to discriminate against.
                if (producer.kind == SyncEvent::Kind::SetFlag && !isPrimed(producer, loop)) {
                    continue;
                }
                addCarried(producer, consumer, loop, 1);
                if (producer.kind == SyncEvent::Kind::SetFlag && !localPops.empty()) {
                    addPopOrders(producer, consumer, loop, true);
                }
            }
        }
    }
};

} // namespace

CoverageProfile mlir::pto::oracle::computeCoverage(func::FuncOp func, llvm::DenseMap<Operation*, unsigned>* anchorIndex)
{
    return CoverageBuilder(func, anchorIndex).build();
}

//===----------------------------------------------------------------------===//
// G1: coverage superset (differential)
//===----------------------------------------------------------------------===//

llvm::StringRef mlir::pto::oracle::coverageViolationKindName(CoverageViolationKind kind)
{
    switch (kind) {
        case CoverageViolationKind::MissingOrdering:
            return "missing-ordering";
        case CoverageViolationKind::MissingBackwardOrdering:
            return "missing-backward-ordering";
        case CoverageViolationKind::AnchorMismatch:
            return "anchor-signature-mismatch";
        case CoverageViolationKind::MissingReference:
            return "missing-reference-profile";
        case CoverageViolationKind::ProfileVersionMismatch:
            return "coverage-profile-version-mismatch";
    }
    return "?";
}

llvm::SmallVector<CoverageViolation> mlir::pto::oracle::checkCoverageSuperset(
    const CoverageProfile& candidate, const CoverageProfile& reference)
{
    llvm::SmallVector<CoverageViolation> violations;

    // Checked BEFORE the signature, because a stale profile's signature is guaranteed to
    // differ and reporting that as an anchor mismatch would blame the kernel for a
    // format change.
    if (reference.signatureVersion != candidate.signatureVersion) {
        violations.push_back(
            {CoverageViolationKind::ProfileVersionMismatch, 0, 0,
             "the reference profile was written with signature version " + std::to_string(reference.signatureVersion) +
                 " but this build writes version " + std::to_string(candidate.signatureVersion) +
                 " -- regenerate it with --dump-sync-coverage; the stored digest is not "
                 "comparable with the one computed here"});
        return violations;
    }

    if (candidate.anchorCount != reference.anchorCount || candidate.anchorSignature != reference.anchorSignature) {
        violations.push_back(
            {CoverageViolationKind::AnchorMismatch, 0, 0,
             "the two runs did not see the same ops: candidate has " + std::to_string(candidate.anchorCount) +
                 " anchor(s), reference has " + std::to_string(reference.anchorCount) +
                 " -- the coverage comparison would be meaningless"});
        return violations;
    }

    llvm::DenseSet<std::pair<unsigned, unsigned>> have;
    for (const auto& edge : candidate.edges) {
        have.insert(edge);
    }
    for (const auto& edge : reference.edges) {
        if (have.count(edge) == 0) {
            violations.push_back(
                {CoverageViolationKind::MissingOrdering, edge.first, edge.second,
                 "the reference orders this pair; the candidate does not"});
        }
    }

    // Carried edges are a SEPARATE superset, not merged into the forward set.
    // A carried edge (x, y, d=1) with x < y is possible and would key identically
    // to the forward edge (x, y) -- yet it is a strictly WEAKER claim, so merging
    // would let a candidate that established only the cross-iteration ordering
    // satisfy a reference demanding the same-iteration one.
    std::set<std::tuple<unsigned, unsigned, unsigned>> haveCarried;
    for (const CarriedEdge& edge : candidate.carriedEdges) {
        haveCarried.insert({edge.from, edge.to, edge.distance});
    }
    for (const CarriedEdge& edge : reference.carriedEdges) {
        if (haveCarried.count({edge.from, edge.to, edge.distance}) == 0) {
            violations.push_back(
                {CoverageViolationKind::MissingBackwardOrdering, edge.from, edge.to,
                 "the reference orders this pair across iterations; the candidate "
                 "does not -- an unprimed loop-carried wait blocks forever",
                 edge.distance});
        }
    }

    return violations;
}

void mlir::pto::oracle::printCoverage(llvm::raw_ostream& os, llvm::StringRef funcName, const CoverageProfile& profile)
{
    os << "[sync-cov] func=" << funcName << " anchors=" << profile.anchorCount
       << " sig=" << llvm::format_hex(profile.anchorSignature, mlir::pto::kValue18)
       << " edge_count=" << profile.edges.size() << " edges=";
    for (size_t i = 0; i < profile.edges.size(); ++i) {
        if (i != 0) {
            os << ",";
        }
        os << profile.edges[i].first << "-" << profile.edges[i].second;
    }
    // Carried-edge fields are APPENDED, never interleaved: every existing pin ends at the
    // forward `edges=` list and FileCheck matches substrings, so a line that grows
    // a suffix still matches. Reordering would break all of them for no reason.
    os << " bedge_count=" << profile.carriedEdges.size() << " bedges=";
    for (size_t i = 0; i < profile.carriedEdges.size(); ++i) {
        if (i != 0) {
            os << ",";
        }
        os << profile.carriedEdges[i].from << "-" << profile.carriedEdges[i].to << "@"
           << profile.carriedEdges[i].distance;
    }
    os << " barrier_all="
       << profile.barrierAll
       // APPENDED, like the carried-edge fields above and for the same reason.
       << " sigver=" << profile.signatureVersion << "\n";
}

namespace {
static void parseForwardEdges(llvm::StringRef value, CoverageProfile& p)
{
    llvm::SmallVector<llvm::StringRef> pairs;
    value.split(pairs, ',', -1, false);
    for (llvm::StringRef pair : pairs) {
        auto [a, b] = pair.split('-');
        unsigned from = 0, to = 0;
        if (!a.getAsInteger(mlir::pto::kValue10, from) && !b.getAsInteger(mlir::pto::kValue10, to)) {
            p.edges.push_back({from, to});
        }
    }
}

static void parseCarriedEdges(llvm::StringRef value, CoverageProfile& p)
{
    // `j-i@d`. A profile written before carried edges existed has no `bedges=` field and
    // parses to an empty carried set -- which is the right reading for the
    // hand-written deliberate-mismatch fixtures. No version tag: no .cov
    // file is checked in, so producer and consumer always move together.
    llvm::SmallVector<llvm::StringRef> triples;
    value.split(triples, ',', -1, false);
    for (llvm::StringRef triple : triples) {
        auto [pair, distText] = triple.split('@');
        auto [a, b] = pair.split('-');
        unsigned from = 0, to = 0, distance = 0;
        const bool hasValidCarriedEdge = !a.getAsInteger(mlir::pto::kValue10, from) &&
                                         !b.getAsInteger(mlir::pto::kValue10, to) &&
                                         !distText.getAsInteger(mlir::pto::kValue10, distance);
        if (hasValidCarriedEdge) {
            p.carriedEdges.push_back({from, to, distance});
        }
    }
}

} // namespace

namespace {
void parseCoverageField(llvm::StringRef key, llvm::StringRef value, CoverageProfile& p)
{
    if (key == "anchors") {
        if (value.getAsInteger(mlir::pto::kValue10, p.anchorCount)) {
            p.anchorCount = 0;
        }
        return;
    }
    if (key == "sig") {
        if (value.getAsInteger(0, p.anchorSignature)) {
            p.anchorSignature = 0;
        }
        return;
    }
    if (key == "sigver") {
        // Older profiles leave version zero and are rejected by the version gate.
        if (value.getAsInteger(mlir::pto::kValue10, p.signatureVersion)) {
            p.signatureVersion = 0;
        }
        return;
    }
    if (key == "barrier_all") {
        // Missing or malformed counts remain zero; this field is reporting only.
        if (value.getAsInteger(mlir::pto::kValue10, p.barrierAll)) {
            p.barrierAll = 0;
        }
        return;
    }
    if (key == "edges" && !value.empty()) {
        parseForwardEdges(value, p);
    }
    if (key == "bedges" && !value.empty()) {
        parseCarriedEdges(value, p);
    }
}
} // namespace

llvm::StringMap<CoverageProfile> mlir::pto::oracle::parseCoverage(llvm::StringRef text)
{
    llvm::StringMap<CoverageProfile> profiles;

    llvm::SmallVector<llvm::StringRef> lines;
    text.split(lines, '\n');
    for (llvm::StringRef line : lines) {
        line = line.trim();
        if (!line.consume_front("[sync-cov]")) {
            continue;
        }

        llvm::StringRef name;
        CoverageProfile p;
        llvm::SmallVector<llvm::StringRef> fields;
        line.split(fields, ' ', -1, false);
        for (llvm::StringRef field : fields) {
            auto [key, value] = field.split('=');
            if (key == "func") {
                name = value;
            } else {
                parseCoverageField(key, value, p);
            }
        }
        if (!name.empty()) {
            llvm::sort(p.edges);
            llvm::sort(p.carriedEdges);
            profiles[name] = p;
        }
    }

    return profiles;
}

void mlir::pto::oracle::printCoverageViolations(
    llvm::raw_ostream& os, llvm::StringRef funcName, const CoverageProfile& candidate, const CoverageProfile& reference,
    llvm::ArrayRef<CoverageViolation> violations)
{
    os << "[sync-gate:g1] func=" << funcName << " candidate_edges=" << candidate.edges.size()
       << " reference_edges=" << reference.edges.size() << " violations=" << violations.size()
       << (violations.empty() ? " OK" : "") << " candidate_bedges=" << candidate.carriedEdges.size()
       << " reference_bedges=" << reference.carriedEdges.size() << " candidate_barrier_all=" << candidate.barrierAll
       << " reference_barrier_all=" << reference.barrierAll << "\n";
    // The two barrier counts are reported and nothing is concluded from them. An
    // earlier version added a line reading the difference as coarseness rather than
    // lost coverage, and the deliberate-fault fixtures refused it: an empty allocation
    // and a hand-written missing-carried-ordering both show the reference ahead on
    // barriers, because the reference carries the auto-sync tail barrier and they do
    // not. The same delta therefore appears on the exact fault class this gate exists
    // to catch, and a line explaining it away would have excused them. The reading
    // belongs where it can be qualified; see BARRIER COARSENESS in the header.
    unsigned shown = 0;
    for (const CoverageViolation& v : violations) {
        if ((v.kind == CoverageViolationKind::MissingOrdering ||
             v.kind == CoverageViolationKind::MissingBackwardOrdering) &&
            shown >= mlir::pto::kValue8) {
            os << "  ... and " << (violations.size() - shown) << " more\n";
            break;
        }
        ++shown;
        os << "  !! kind=" << coverageViolationKindName(v.kind);
        if (v.kind == CoverageViolationKind::MissingOrdering) {
            os << " anchor#" << v.from << " -> anchor#" << v.to;
        }
        if (v.kind == CoverageViolationKind::MissingBackwardOrdering) {
            os << " anchor#" << v.from << " -> anchor#" << v.to << " (d=" << v.distance << ")";
        }
        os << " : " << v.detail << "\n";
    }
}

//===----------------------------------------------------------------------===//
// G1-self: absolute coverage against the dependency analysis
//===----------------------------------------------------------------------===//

namespace {

/// Return the pipe for an already mapped dependency endpoint. The only
/// calls in the coverage coordinates are modeled A5 Cube helpers.
std::optional<pto::PIPE> anchorPipe(Operation* op)
{
    if (auto pipeOp = dyn_cast<pto::OpPipeInterface>(op)) {
        return pipeOp.getPipe();
    }
    if (isa<func::CallOp>(op)) {
        return pto::PIPE::PIPE_M;
    }
    return std::nullopt;
}

std::string anchorPipeName(Operation* op)
{
    if (auto pipe = anchorPipe(op)) {
        return stringifyPIPE(*pipe).str();
    }
    return "?";
}

/// Can `a` and `b` both execute in one pass through the function?
/// FALSE only when they sit in DIFFERENT REGIONS of a common `scf.if`: the arms
/// are mutually exclusive, so no ordering between them can ever be required and
/// no sync can ever establish one. This is the same reasoning the carried rules apply to
/// priming -- a set on the `then` arm cannot prime a loop on the `else` arm.
/// DELIBERATELY AS NARROW AS THE CORPUS ALLOWS. A too-broad exclusivity
/// predicate silently EXCUSES real dependencies, and that failure is invisible in
/// any "the number went down" check -- so this recognises `scf.if` and nothing
/// else -- not `scf.index_switch`, `cf.cond_br` or `cf.switch`. If another
/// mutually-exclusive-region op appears in the post-sync IR, this must be revisited
/// explicitly rather than generalised on a hunch.
/// A one-armed `scf.if` is handled correctly by construction: if `b` is outside
/// the `if` entirely, the `if` never appears as a common ancestor, so the pair is
/// NOT excluded -- `b` always runs while `a` runs conditionally, and the ordering
/// is still required.
bool canBothExecute(Operation* a, Operation* b)
{
    llvm::SmallDenseMap<Operation*, Region*, mlir::pto::kValue8> aRegionOf;
    for (Operation* p = a; p && p->getParentOp(); p = p->getParentOp()) {
        aRegionOf[p->getParentOp()] = p->getParentRegion();
    }
    for (Operation* p = b; p && p->getParentOp(); p = p->getParentOp()) {
        auto it = aRegionOf.find(p->getParentOp());
        if (it == aRegionOf.end() || it->second == p->getParentRegion()) {
            continue;
        }
        if (isa<scf::IfOp>(p->getParentOp())) {
            return false;
        }
    }
    return true;
}

/// The innermost loop enclosing `op`, or null.
Operation* innermostLoop(Operation* op)
{
    for (Operation* p = op->getParentOp(); p; p = p->getParentOp()) {
        if (isa<LoopLikeOpInterface>(p)) {
            return p;
        }
    }
    return nullptr;
}

} // namespace

namespace {

/// Compares dependency requirements against the capped emitted-edge closure.
class SelfCoverageChecker {
public:
    explicit SelfCoverageChecker(func::FuncOp func, bool reportReuse = false) : func(func)
    {
        if (reportReuse) {
            func.walk([this](InitializeL2G2LPipeOp init) {
                pipeIds.try_emplace(init.getPipe(), pipeIds.size());
            });
        }
    }
    SelfCoverageReport check(bool inspectHelperBodies)
    {
        // --- The CANDIDATE side: what the emitted sync actually orders -------------
        CoverageBuilder builder(func, &anchorIndex, inspectHelperBodies, &orders);
        profile = builder.build();
        n = profile.anchorCount;
        if (builder.hasLocalPops()) {
            anchorOps.resize(n);
            anchorGuards.resize(n);
            for (auto entry : anchorIndex) {
                anchorOps[entry.second] = entry.first;
                anchorGuards[entry.second] = optionalRegion(entry.first);
            }
        }

        // Transitive closure with distances. reach[i][j] = 0 (same iteration), any
        // distance up to the cap (loop-carried), or unreached. Happens-before is
        // transitive and the raw edge set is not closed -- pipe filtering breaks chains
        // across three pipes -- so closing it is required to avoid false "uncovered".
        // Distances compose additively; only a sum above the cap is dropped.
        // The closure is CAPPED, and the cap direction is load-bearing.
        //
        // `reach[i][j]` holds the SMALLEST distance at which emitted sync orders i
        // before j. It used to be {0, 1, unreached}; rotation needs general N. The cap
        // bounds the table, and ANYTHING ABOVE IT FALLS TO UNREACHED -- i.e. to
        // UNCOVERED, never to covered. A cap that silently credited large N would be a
        // false pass hiding in an implementation detail, which is the one direction
        // that must not happen.
        //
        // 32 matches K, the buffer-id pool, and exceeds every event pool (8 per
        // direction), so no representable rotation depth can reach it.
        reach.assign(size_t(n) * n, kUnreached);
        seedReach();
        closeReach(0, n, nullptr, [&](unsigned i, unsigned j) -> uint8_t& { return at(i, j); });

        // --- The EXPECTED side: the front-end dependency analysis, used DIRECTLY ---
        // Nothing below reads InsertSync's decisions. `IsMemInfoHasDependency` is
        // deliberately NOT called: it layers InsertSync's policy (the tload->tload WAW
        // exemption, the ACC read/read case) on top of DepBetween, and policy is the
        // thing under audit.
        // Target intra-pipe guarantees. Read through the SAME predicates the
        // codegen uses (PTO/IR/PTO.h) rather than re-deriving them from
        // the module attribute, so the oracle and the emitter cannot drift apart.
        isA5 = pto::isTargetArchA5(func.getOperation());

        PTOIRTranslator translator(
            syncIR, memAnalyzer, buffer2MemInfoMap, opAccessMemInfos, func, SyncAnalysisMode::NORMALSYNC);
        translator.Build(PTOIRTranslator::FusionRegionModel::PerOperation, inspectHelperBodies);

        for (auto& element : syncIR) {
            if (auto* c = dyn_cast<pto::CompoundInstanceElement>(element.get())) {
                if (c->elementOp) {
                    compounds.push_back(c);
                    auto isBound = [](const BaseMemInfo* info) { return info->tpop.pop != nullptr; };
                    bool touchesPop = llvm::any_of(c->defVec, isBound) || llvm::any_of(c->useVec, isBound);
                    if (touchesPop) {
                        bound.insert(c);
                    }
                }
            }
        }
        report.compounds = compounds.size();

        for (size_t i = 0; i < compounds.size(); ++i) {
            for (size_t j = i + 1; j < compounds.size(); ++j) {
                checkCompoundPair(compounds[i], compounds[j]);
            }
        }

        // SELF-PAIRS: one compound against ITSELF across the back edge.
        //
        // The pair loop above starts at `j = i + 1`, so `x` in iteration k is never
        // asked about against `x` in iteration k+1. That requirement is real -- an op
        // that touches the same location on consecutive iterations must be ordered
        // against its own previous execution -- and until it is enumerated here it sits
        // in NO bucket: not `dependencies`, so not `covered`, `uncovered`, `armExcluded`
        // or `archGuaranteed`. A gate that cannot see a requirement reports GREEN when
        // the op realising it is deleted, which is indistinguishable from the
        // requirement having never existed.
        //
        // The coverage side already answers these without change. A same-pipe body
        // barrier records carried edges over every (x, y) anchor pair in its loop span
        // subject to `x < slot || y >= slot`, which is trivially true when x == y, so
        // the barrier contributes a carried SELF-edge at distance 1. Nothing seeds the
        // closure diagonal otherwise -- the reach table starts every cell at
        // `kUnreached` -- so a self-pair is covered exactly when some emitted op really
        // does order the op against its own next execution.
        //
        // Only ops inside a loop are considered: without a back edge there is no second
        // execution to conflict with.
        for (auto* x : compounds) {
            checkSelfPair(x);
        }

        return report;
    }

private:
    static constexpr uint8_t kMaxDistance = 32;
    static constexpr uint8_t kUnreached = kMaxDistance + 1;
    func::FuncOp func;
    SelfCoverageReport report;
    CoverageProfile profile;
    llvm::DenseMap<Operation*, unsigned> anchorIndex;
    LoopOrderings orders;
    llvm::SmallVector<Operation*> anchorOps;
    llvm::SmallVector<Region*> anchorGuards;
    llvm::SmallPtrSet<CompoundInstanceElement*, mlir::pto::kValue8> bound;
    unsigned n = 0;
    bool isA5 = false;
    std::vector<uint8_t> reach;
    MemoryDependentAnalyzer memAnalyzer;
    SyncIRs syncIR;
    Buffer2MemInfoMap buffer2MemInfoMap;
    OpAccessMemInfos opAccessMemInfos;
    llvm::SmallVector<pto::CompoundInstanceElement*> compounds;
    uint8_t& at(unsigned i, unsigned j) { return reach[size_t(i) * n + j]; }
    void seedReach()
    {
        for (const auto& e : profile.edges) {
            if (e.first < n && e.second < n) {
                at(e.first, e.second) = 0;
            }
        }
        for (const CarriedEdge& e : profile.carriedEdges) {
            if (e.from < n && e.to < n && e.distance >= 1 && e.distance <= kMaxDistance) {
                at(e.from, e.to) = std::min<uint8_t>(at(e.from, e.to), uint8_t(e.distance));
            }
        }
    }

    template <typename Cell>
    void closeReach(unsigned first, unsigned end, Operation* loop, Cell cell)
    {
        for (unsigned k = first; k < end; ++k) {
            // Between two back edges neither endpoint guarantees execution.
            if (loop && !executesEachIteration(anchorOps[k], loop)) {
                continue;
            }
            for (unsigned i = first; i < end; ++i) {
                uint8_t ik = cell(i, k);
                if (ik == kUnreached) {
                    continue;
                }
                for (unsigned j = first; j < end; ++j) {
                    uint8_t kj = cell(k, j);
                    if (kj == kUnreached) {
                        continue;
                    }
                    // Distances compose additively: i -before- k at d1 and k -before- j at
                    // d2 gives i -before- j at d1+d2. Above the cap the composition is
                    // DROPPED, which leaves the pair unreached -> uncovered. Conservative by
                    // construction.
                    unsigned sum = unsigned(ik) + unsigned(kj);
                    // Two independently valid edges through a skipped body
                    // cannot establish a forward order between its neighbors.
                    const bool checkGuard = sum == 0 && !anchorGuards.empty();
                    if (checkGuard && !executesWithEndpoints(anchorGuards[k], anchorOps[i], anchorOps[j])) {
                        continue;
                    }
                    if (sum <= kMaxDistance) {
                        cell(i, j) = std::min<uint8_t>(cell(i, j), uint8_t(sum));
                    }
                }
            }
        }
    }

    int anchorOf(pto::CompoundInstanceElement* c) const
    {
        auto it = anchorIndex.find(c->elementOp);
        return it == anchorIndex.end() ? -1 : int(it->second);
    }

    // A local receive can conflict at a positive distance in either static
    // direction. A zero-distance path in the flat closure cannot prove that
    // the right loop's back edge was crossed. Keep only positive distances
    // for this loop, with forward prefixes and suffixes on guaranteed paths.
    struct LoopReach {
        unsigned first = 0;
        unsigned size = 0;
        std::vector<uint8_t> dist;

        bool contains(unsigned i) const { return first <= i && i - first < size; }
        uint8_t& cell(unsigned i, unsigned j) { return dist[size_t(i - first) * size + j - first]; }
    };
    llvm::DenseMap<Operation*, LoopReach> loopReach;

    void computeLoopReach(Operation* loop, LoopReach& result)
    {
        const auto& carried = orders.find(loop)->second;
        unsigned end = 0;
        result.first = n;
        for (unsigned i = 0; i < n; ++i) {
            if (insideLoop(anchorOps[i], loop)) {
                result.first = std::min(result.first, i);
                end = i + 1;
            }
        }
        if (result.first >= end) {
            return;
        }
        // Both dimensions are bounded by the flat reach matrix built above.
        result.size = end - result.first;
        result.dist.assign(size_t(result.size) * result.size, kUnreached);
        for (const auto& e : carried) {
            uint8_t& d = result.cell(e.from, e.to);
            if (e.distance < d) {
                d = uint8_t(e.distance);
            }
        }

        // A conditional intermediate can be used if the source guarantees
        // it on the prefix, or the sink guarantees it on the suffix. This
        // allows then(t) -> else(t+1) without inventing a path through a
        // skipped arm. Forward edges are sorted in topological order.
        auto runsWith = [&](unsigned x, unsigned y) {
            return result.contains(x) && result.contains(y) &&
                   spineBlocks(anchorOps[x]).contains(anchorOps[y]->getBlock());
        };
        for (auto [x, y] : llvm::reverse(profile.edges)) {
            if (!runsWith(x, y)) {
                continue;
            }
            for (unsigned j = result.first; j < end; ++j) {
                result.cell(x, j) = std::min(result.cell(x, j), result.cell(y, j));
            }
        }
        for (auto [x, y] : profile.edges) {
            if (!runsWith(y, x)) {
                continue;
            }
            for (unsigned i = result.first; i < end; ++i) {
                result.cell(i, y) = std::min(result.cell(i, y), result.cell(i, x));
            }
        }
        closeReach(result.first, end, loop, [&](unsigned i, unsigned j) -> uint8_t& { return result.cell(i, j); });
    }

    uint8_t carriedReach(Operation* loop, unsigned i, unsigned j)
    {
        if (!orders.contains(loop)) {
            return kUnreached;
        }
        auto [entry, inserted] = loopReach.try_emplace(loop);
        if (inserted) {
            computeLoopReach(loop, entry->second);
        }
        LoopReach& proof = entry->second;
        return proof.contains(i) && proof.contains(j) ? proof.cell(i, j) : kUnreached;
    }

    bool excludedByExecutionOrPipe(
        pto::CompoundInstanceElement* src, pto::CompoundInstanceElement* dst, Operation* carrier)
    {
        // (a2) Mutually exclusive arms. Counted, NOT silently dropped: `armExcluded`
        // exists so the exclusion is auditable, and so that
        // `uncovered + armExcluded` reproduces the pre-predicate uncovered count
        // exactly. A predicate that quietly swallowed real dependencies would look
        // identical to a correct one in any total-only check.
        if (!carrier && !canBothExecute(src->elementOp, dst->elementOp)) {
            ++report.armExcluded;
            return true;
        }
        // A3/A5 M->M memory ordering and A5 V->V ordering are target
        // guarantees, except A3 small-output matmul pairs. This also covers
        // aliasing allocations and loop-carried hazards.
        // Neither MTE pipes nor cross-pipe hazards are covered by this exemption.
        {
            auto srcPipe = anchorPipe(src->elementOp);
            auto dstPipe = anchorPipe(dst->elementOp);
            const bool orderedA3M =
                isTargetArchA3(src->elementOp) && !requiresA3MatmulDependencyBarrier(src->elementOp, dst->elementOp);
            const bool orderedM = (isA5 || orderedA3M) && srcPipe && *srcPipe == pto::PIPE::PIPE_M;
            const bool orderedV = isA5 && srcPipe && *srcPipe == pto::PIPE::PIPE_V;
            if (srcPipe && dstPipe && *srcPipe == *dstPipe && (orderedM || orderedV)) {
                ++report.archGuaranteed;
                return true;
            }
        }
        // (a3) PIPE_S->PIPE_S, on every arch.
        //
        // THIS IS INFERENCE FROM COMPILER BEHAVIOUR, NOT AN ARCHITECTURAL FACT, and it is
        // counted separately from `archGuaranteed` for that reason. No ISA or design
        // document in this tree states the ordering the scalar pipe gives its own ops, and
        // `pipe_barrier(PIPE_S)` is expressible and does reach the emitted code, so the
        // omission below cannot be argued from the barrier being unavailable.
        //
        // What it does rest on is the same assumption encoded independently TWICE:
        // `IsNoNeedToInsertSync` returns early for a same-pipe PIPE_S pair before any
        // dependence analysis runs, deliberately -- the comment beside it declines to
        // short-circuit same-pipe pairs in general -- and GraphSyncSolver's same-pipe
        // barrier path (`SyncSolver.cpp`, guarded by `corePipeSrc == corePipeDst`) returns
        // for PIPE_S unconditionally while gating PIPE_V and PIPE_M on `isRegBasedArch`.
        // Two separate allocators decline to order this pair on every arch, so demanding
        // it here would make the gate unsatisfiable rather than strict.
        //
        // Arch-independent, unlike (a1), because that is how both allocators key it.
        {
            auto srcPipe = anchorPipe(src->elementOp);
            auto dstPipe = anchorPipe(dst->elementOp);
            if (srcPipe && dstPipe && *srcPipe == pto::PIPE::PIPE_S && *dstPipe == pto::PIPE::PIPE_S) {
                ++report.pipeSelfOrdered;
                return true;
            }
        }
        return false;
    }

    llvm::DenseMap<Value, unsigned> pipeIds;

    // Only an overwrite by a receive is a FIFO reuse. In particular, the
    // reverse direction of a forward RAW must not be reported unconditionally.
    using Witnesses = llvm::ArrayRef<DepBaseMemInfoPairVec::value_type>;
    void reportReuseWar(CompoundInstanceElement* src, CompoundInstanceElement* dst,
                        unsigned distance, bool covered, Witnesses pairs)
    {
        auto pop = dyn_cast<TPopOp>(dst->elementOp);
        if (!pop || pairs.empty()) {
            return;
        }
        if (!distance && !canBothExecute(src->elementOp, dst->elementOp)) {
            return;
        }
        std::set<uint64_t> slots;
        bool exact = distance == 0 && dst->defVec.size() == 1;
        for (const auto& [read, write] : pairs) {
            if (write->tpop.pop != dst->elementOp) {
                continue;
            }
            if (write->tpop.count) {
                slots.insert(write->tpop.slot);
            }
            exact &= read->hasKnownPhysicalAddresses && !read->impreciseBase &&
                     write->hasKnownPhysicalAddresses && !read->aliasesUnknownRange;
        }
        auto pipe = pipeIds.find(pop.getPipeHandle());
        bool foundPipe = pipe != pipeIds.end();
        if (!foundPipe || dst->defVec.empty()) {
            return;
        }
        const auto scope = dst->defVec.front()->scope;
        const bool singleSource = llvm::all_of(src->useVec, [&](const BaseMemInfo* info) {
            return *info == *pairs.front().first;
        });
        oracle::emitReport([&](llvm::raw_ostream& os) {
            os << "[tpop-reuse-war] func=" << func.getSymName() << " pipe=" << pipe->second
               << " direction=" << (scope == AddressSpace::VEC ? "C2V" : "V2C")
               << " scope=" << stringifyAddressSpace(scope) << " slots=";
            if (slots.empty()) {
                os << "unknown";
            } else {
                llvm::interleaveComma(slots, os);
            }
            os << " reuse=" << (exact && singleSource ? "confirmed" : "possible")
               << " read=#" << anchorOf(src) << " write=#" << anchorOf(dst)
               << " distance=" << distance << " covered=" << (covered ? "yes" : "no")
               << " " << src->elementOp->getLoc() << " -> " << dst->elementOp->getLoc() << "\n";
        });
    }

    void record(
        pto::CompoundInstanceElement* src, pto::CompoundInstanceElement* dst, llvm::StringRef hazard, unsigned distance,
        Operation* carrier = nullptr, Witnesses pairs = {})
    {
        int as = anchorOf(src);
        int ad = anchorOf(dst);
        if (as < 0 || ad < 0) {
            // NOT dropped -- counted. An endpoint with no anchor cannot be expressed
            // in the coverage coordinate system at all.
            ++report.unmappable;
            return;
        }
        ++report.dependencies;
        // Any distance >= 1 is loop-carried; 0 is same-iteration. Counting only
        // d == 1 would hide rotating deps from the report once they carry
        // their true distance.
        if (distance >= 1) {
            ++report.carriedDeps;
        }
        uint8_t actual = carrier ? carriedReach(carrier, unsigned(as), unsigned(ad)) : at(unsigned(as), unsigned(ad));
        bool covered = actual != kUnreached && actual <= distance;
        bool reportWar = !pipeIds.empty() && hazard.starts_with("war") && !pairs.empty();
        if (reportWar) {
            reportReuseWar(src, dst, distance, covered, pairs);
        }
        if (covered) {
            ++report.covered;
            if (distance >= 1) {
                ++report.carriedCovered;
            }
            return;
        }
        if (excludedByExecutionOrPipe(src, dst, carrier)) {
            return;
        }
        if (anchorPipeName(src->elementOp) == anchorPipeName(dst->elementOp)) {
            ++report.uncoveredSamePipe;
        } else {
            ++report.uncoveredCrossPipe;
        }
        report.violations.push_back(
            {unsigned(as), unsigned(ad), distance, hazard.str(), src->opName.getStringRef().str(),
             dst->opName.getStringRef().str(), anchorPipeName(src->elementOp), anchorPipeName(dst->elementOp)});
    }

    void checkPopDirection(CompoundInstanceElement* src, CompoundInstanceElement* dst, Operation* loop)
    {
        auto trips = getSyncTripCount(loop);
        // Candidate addresses describe possible bindings, not rotation
        // depths. The first conflicting pair of each hazard wins.
        auto check = [&](const auto& a, const auto& b, llvm::StringRef hazard) {
            DepBaseMemInfoPairVec scratch;
            memAnalyzer.DepBetween(a, b, scratch, IterationRelation::Carried, loop);
            std::optional<uint64_t> earliest;
            for (auto [from, to] : scratch) {
                if (!from->tpop.pop && !to->tpop.pop) {
                    continue;
                }
                uint64_t d = MemoryDependentAnalyzer::firstCarriedDistance(from, to, loop);
                if (!earliest || d < *earliest) {
                    earliest = d;
                }
            }
            if (earliest && (!trips || *earliest < *trips)) {
                auto distance = unsigned(std::min<uint64_t>(*earliest, std::numeric_limits<unsigned>::max()));
                record(src, dst, hazard, distance, loop, scratch);
            }
        };
        check(src->defVec, dst->useVec, src == dst ? "raw/carried-self" : "raw/carried");
        check(src->useVec, dst->defVec, src == dst ? "war/carried-self" : "war/carried");
        check(src->defVec, dst->defVec, src == dst ? "waw/carried-self" : "waw/carried");
    }

    void checkPopCarried(CompoundInstanceElement* a, CompoundInstanceElement* b)
    {
        bool touchesPop = bound.contains(a) || bound.contains(b);
        if (!touchesPop) {
            return;
        }
        for (Operation* loop = innermostLoop(a->elementOp); loop; loop = innermostLoop(loop)) {
            if (!insideLoop(b->elementOp, loop)) {
                continue;
            }
            checkPopDirection(a, b, loop);
            if (a != b) {
                checkPopDirection(b, a, loop);
            }
        }
    }

    struct PairSlotRotation {
        unsigned count = 0;
        unsigned producerOffset = 0;
        unsigned consumerOffset = 0;
    };

    std::optional<PairSlotRotation> computePairRotation(
        scf::ForOp loop, bool sameIteration, const pto::DepBaseMemInfoPairVec::value_type& pair) const
    {
        auto a = pair.first ? findMultiTileGetOp(pair.first->baseBuffer) : pto::MultiTileGetOp();
        auto b = pair.second ? findMultiTileGetOp(pair.second->baseBuffer) : pto::MultiTileGetOp();
        unsigned count = a ? a.getSource().getType().getCount() : 0;
        const bool disjointRanges =
            sameIteration && a && b && haveDisjointMultiTileSlots(*pair.first, *pair.second, a, b, count);
        auto proof = disjointRanges ? proveEventSlotSelectors(a.getSlot(), b.getSlot(), loop, count) : std::nullopt;
        if (!proof || !proof->rotation) {
            return std::nullopt;
        }
        return PairSlotRotation{count, proof->rotation->producerOffset, proof->rotation->consumerOffset};
    }

    unsigned computeSelfHazardDistance(
        pto::CompoundInstanceElement* x, const pto::DepBaseMemInfoPairVec& pairs, bool symmetric) const
    {
        auto carrier = x->elementOp->getParentOfType<LoopLikeOpInterface>();
        auto loop = carrier ? dyn_cast<scf::ForOp>(carrier.getOperation()) : scf::ForOp();
        unsigned distance = std::numeric_limits<unsigned>::max();
        for (const auto& pair : pairs) {
            auto rot = computePairRotation(loop, bool(loop), pair);
            if (!rot) {
                return 1;
            }
            if (rot->producerOffset == rot->consumerOffset) {
                distance = std::min(distance, rot->count);
                continue;
            }
            unsigned dFwd = (rot->producerOffset + rot->count - rot->consumerOffset) % rot->count;
            unsigned step = dFwd;
            if (symmetric) {
                unsigned dBwd = (rot->consumerOffset + rot->count - rot->producerOffset) % rot->count;
                step = std::min(dFwd, dBwd);
            }
            distance = std::min(distance, step);
        }
        return distance == std::numeric_limits<unsigned>::max() ? 1U : distance;
    }

    std::pair<unsigned, unsigned> computeHazardSlotDistances(
        pto::CompoundInstanceElement* front, pto::CompoundInstanceElement* now,
        const pto::DepBaseMemInfoPairVec& pairs)
    {
        auto carrier = front->elementOp->getParentOfType<LoopLikeOpInterface>();
        auto other = now->elementOp->getParentOfType<LoopLikeOpInterface>();
        auto loop = carrier ? dyn_cast<scf::ForOp>(carrier.getOperation()) : scf::ForOp();
        const bool sameIteration = loop && other && carrier.getOperation() == other.getOperation();
        unsigned forwardDist = std::numeric_limits<unsigned>::max();
        unsigned backwardDist = std::numeric_limits<unsigned>::max();
        for (const auto& pair : pairs) {
            auto rot = computePairRotation(loop, sameIteration, pair);
            if (!rot) {
                forwardDist = 0;
                backwardDist = 1;
            } else if (rot->producerOffset != rot->consumerOffset) {
                unsigned dFwd = (rot->producerOffset + rot->count - rot->consumerOffset) % rot->count;
                unsigned dBwd = (rot->consumerOffset + rot->count - rot->producerOffset) % rot->count;
                forwardDist = std::min(forwardDist, dFwd);
                backwardDist = std::min(backwardDist, dBwd);
            } else {
                forwardDist = 0;
                backwardDist = std::min(backwardDist, rot->count);
            }
        }
        return {forwardDist == std::numeric_limits<unsigned>::max() ? 0U : forwardDist,
                backwardDist == std::numeric_limits<unsigned>::max() ? 1U : backwardDist};
    }

    static bool touchesPopSlot(const DepBaseMemInfoPairVec::value_type& pair)
    {
        return pair.first->tpop.pop || pair.second->tpop.pop;
    }

    // A flag can repeat even when its tile never aliases across trips.
    // Preserve same-trip requirements. For a carried requirement every
    // ordinary witness must prove a distinct row, and an outer loop must
    // not be able to restart the scan.
    static bool disjointCarriedRows(Operation* op, const DepBaseMemInfoPairVec& pairs)
    {
        auto loop = dyn_cast_or_null<scf::ForOp>(innermostLoop(op));
        const bool singleLoop = loop && !innermostLoop(loop);
        if (!singleLoop) {
            return false;
        }
        return llvm::all_of(pairs, [&](const auto& pair) {
            auto* a = pair.first;
            auto* b = pair.second;
            const bool local = a->scope == AddressSpace::VEC || a->scope == AddressSpace::MAT;
            return local && a->scope == b->scope && !touchesPopSlot(pair) &&
                   areSubviewIterationsDisjoint(a->baseBuffer, b->baseBuffer, loop);
        });
    }

    void recordHazardClass(
        pto::CompoundInstanceElement* front, pto::CompoundInstanceElement* now, bool sameInnerLoop,
        llvm::StringRef fwdName, llvm::StringRef fwdCarriedName, llvm::StringRef bwdCarriedName,
        pto::DepBaseMemInfoPairVec& pairs)
    {
        // A receive slot has a separate rotation from a multi-tile selector.
        // Keep ordinary witnesses in mixed groups for the reverse hazard.
        const bool pop = llvm::any_of(pairs, touchesPopSlot);
        if (pop) {
            record(front, now, fwdName, 0, nullptr, pairs);
            llvm::erase_if(pairs, touchesPopSlot);
        }
        if (pairs.empty()) {
            return;
        }
        auto [forwardDist, backwardDist] = computeHazardSlotDistances(front, now, pairs);
        if (forwardDist == 0 && !pop) {
            record(front, now, fwdName, 0);
        } else if (forwardDist && sameInnerLoop) {
            record(front, now, fwdCarriedName, forwardDist);
        }
        if (sameInnerLoop && !disjointCarriedRows(front->elementOp, pairs)) {
            record(now, front, bwdCarriedName, backwardDist);
        }
    }

    void checkCompoundPair(pto::CompoundInstanceElement* front, pto::CompoundInstanceElement* now)
    {
        pto::DepBaseMemInfoPairVec rawPairs;
        pto::DepBaseMemInfoPairVec warPairs;
        pto::DepBaseMemInfoPairVec wawPairs;
        memAnalyzer.DepBetween(front->defVec, now->useVec, rawPairs, IterationRelation::Same); // W then R
        memAnalyzer.DepBetween(front->useVec, now->defVec, warPairs, IterationRelation::Same); // R then W
        memAnalyzer.DepBetween(front->defVec, now->defVec, wawPairs, IterationRelation::Same); // W then W
        Operation* loop = innermostLoop(front->elementOp);
        const bool sameInnerLoop = loop && loop == innermostLoop(now->elementOp);
        recordHazardClass(front, now, sameInnerLoop, "raw", "raw/carried", "war/carried", rawPairs);
        recordHazardClass(front, now, sameInnerLoop, "war", "war/carried", "raw/carried", warPairs);
        recordHazardClass(front, now, sameInnerLoop, "waw", "waw/carried", "waw/carried", wawPairs);
        checkPopCarried(front, now);
    }

    void checkSelfPair(pto::CompoundInstanceElement* x)
    {
        if (!innermostLoop(x->elementOp)) {
            return;
        }
        // Read against write in both orders: across the back edge "k writes then
        // k+1 reads" and "k reads then k+1 writes" are two distinct orderings, and
        // both have to hold. They are recorded separately for that reason, not by
        // oversight.
        checkPopCarried(x, x);
        pto::DepBaseMemInfoPairVec wawPairs;
        pto::DepBaseMemInfoPairVec rawPairs;
        pto::DepBaseMemInfoPairVec warPairs;
        auto ordinary = [&](const auto& a, const auto& b, DepBaseMemInfoPairVec& pairs) {
            memAnalyzer.DepBetween(a, b, pairs);
            llvm::erase_if(pairs, touchesPopSlot);
            return !pairs.empty() && !disjointCarriedRows(x->elementOp, pairs);
        };
        if (ordinary(x->defVec, x->defVec, wawPairs)) {
            constexpr bool kSymmetric = true;
            record(x, x, "waw/carried-self", computeSelfHazardDistance(x, wawPairs, kSymmetric));
        }
        if (ordinary(x->defVec, x->useVec, rawPairs)) {
            constexpr bool kDirected = false;
            record(x, x, "raw/carried-self", computeSelfHazardDistance(x, rawPairs, kDirected));
        }
        if (ordinary(x->useVec, x->defVec, warPairs)) {
            constexpr bool kDirected = false;
            record(x, x, "war/carried-self", computeSelfHazardDistance(x, warPairs, kDirected));
        }
    }
};

} // namespace

SelfCoverageReport mlir::pto::oracle::computeSelfCoverage(func::FuncOp func, bool inspectHelperBodies)
{
    return SelfCoverageChecker(func).check(inspectHelperBodies);
}

void mlir::pto::oracle::printSelfCoverage(
    llvm::raw_ostream& os, llvm::StringRef funcName, const SelfCoverageReport& report, unsigned cap)
{
    unsigned uncovered = report.violations.size();
    os << "[sync-gate:g1-self] func=" << funcName << " compounds=" << report.compounds
       << " deps=" << report.dependencies << " covered=" << report.covered << " uncovered=" << uncovered
       << " (samepipe=" << report.uncoveredSamePipe << " crosspipe=" << report.uncoveredCrossPipe << ")"
       << " carried=" << report.carriedDeps << "/" << report.carriedCovered << " arm_excluded=" << report.armExcluded
       << " arch_guaranteed=" << report.archGuaranteed << " pipe_self_ordered=" << report.pipeSelfOrdered
       << " unmappable=" << report.unmappable << (uncovered == 0 ? " OK" : "") << "\n";
    unsigned shown = 0;
    for (const SelfCoverageViolation& v : report.violations) {
        if (cap != 0 && shown >= cap) {
            os << "  ... and " << (uncovered - shown) << " more\n";
            break;
        }
        ++shown;
        os << "  !! kind=uncovered-dependency " << v.hazard << " anchor#" << v.srcAnchor << " (" << v.srcName
           << ") -> anchor#" << v.dstAnchor << " (" << v.dstName << ")"
           << " " << v.srcPipe << "->" << v.dstPipe;
        if (v.distance != 0) {
            os << " (d=" << v.distance << ")";
        }
        os << " : the dependency analysis reports this ordering; no emitted sync "
              "establishes it\n";
    }
}

namespace {

/// Test-only synthetic faults for the classes the IR cannot spell.
/// The injection happens *after* extraction, into the gate's own record buffer.
/// It never touches the IR and therefore cannot reach codegen. Its only purpose
/// is to prove the gate rejects what it claims to reject.
/// False when `kind` names no fault, which the caller must report: a silent no-op
/// would leave the gate finding nothing and passing, so a misspelled selector would
/// vacuously satisfy the very test that exists to prove the gate is not vacuous.
bool injectFaultRecords(
    llvm::StringRef kind, llvm::SmallVectorImpl<IRSyncRecord>& irRecords,
    llvm::SmallVectorImpl<SyncOpRecord>& syncOpRecords)
{
    using TYPE = SyncOperation::TYPE;

    if (kind == "event-oor") {
        // An event id past the end of the intra-core pool. Unrepresentable in IR
        // (`pto.set_flag`'s event_id enum stops at EVENT_ID7) but writable into
        // SyncOperation::eventIds by any allocator.
        SyncOpRecord rec;
        rec.type = "set_event";
        rec.typeCode = static_cast<int>(TYPE::SET_EVENT);
        rec.srcPipe = static_cast<int>(PipelineType::PIPE_V);
        rec.dstPipe = static_cast<int>(PipelineType::PIPE_MTE3);
        rec.eventIds.push_back(mlir::pto::kValue9);
        syncOpRecords.push_back(std::move(rec));
        return true;
    }

    if (kind == "block-all-stomp") {
        // A live sync_block_all owns id 14; a block set that also takes 14 stomps it.
        SyncOpRecord all;
        all.type = "sync_block_all";
        all.typeCode = static_cast<int>(TYPE::SYNC_BLOCK_ALL);
        all.srcPipe = static_cast<int>(PipelineType::PIPE_ALL);
        all.dstPipe = static_cast<int>(PipelineType::PIPE_ALL);
        all.eventIds.push_back(static_cast<int>(kBlockSyncAllCubeEventId));
        syncOpRecords.push_back(std::move(all));

        SyncOpRecord set;
        set.type = "sync_block_set";
        set.typeCode = static_cast<int>(TYPE::SYNC_BLOCK_SET);
        set.srcPipe = static_cast<int>(PipelineType::PIPE_MTE3);
        set.dstPipe = static_cast<int>(PipelineType::PIPE_V);
        set.eventIds.push_back(static_cast<int>(kBlockSyncAllCubeEventId));
        set.syncIndex = 1;
        syncOpRecords.push_back(std::move(set));
        return true;
    }

    if (kind == "bufid-oor") {
        // Past the hardware buf_id field, which real IR cannot spell, so the fault is
        // injected into the gate's record buffer instead.
        IRSyncRecord rec;
        rec.opName = "pto.get_buf";
        rec.srcPipe = "PIPE_MTE2";
        rec.dstPipe = "PIPE_MTE2";
        rec.srcPipeType = PipelineType::PIPE_MTE2;
        rec.dstPipeType = PipelineType::PIPE_MTE2;
        rec.bufId = mlir::pto::kValue64;
        rec.order = irRecords.size();
        irRecords.push_back(std::move(rec));
        return true;
    }

    return false;
}

/// Appends the `comp-conflict` shape: a compensation record that shares its ids
/// with the hazard it primes BY DESIGN, plus a second record colliding with a
/// different hazard.
/// A compensation record's link to the hazard it primes exists only before
/// codegen, so this shape cannot be written as input IR.
void appendCompConflictRecords(llvm::SmallVectorImpl<SyncOpRecord>& records)
{
    using TYPE = SyncOperation::TYPE;

    // Synthetic indices for the injected records. They only have to be distinct
    // from each other and from the real IR, which numbers from 0.
    constexpr unsigned kCompSyncIndex = 900;
    constexpr unsigned kCompIrIndex = 900;
    constexpr int kCompensatedHazard = 901;
    constexpr unsigned kOtherSyncIndex = 902;
    constexpr unsigned kOtherIrIndex = 901;

    // The pairing must not read as a collision. A collision with any OTHER hazard
    // still must: exempting on `isCompensation` alone would excuse both, which is why
    // the scan keys on the owning hazard rather than on the flag.
    SyncOpRecord comp;
    comp.type = "set_event";
    comp.typeCode = static_cast<int>(TYPE::SET_EVENT);
    comp.srcPipe = static_cast<int>(PipelineType::PIPE_MTE2);
    comp.dstPipe = static_cast<int>(PipelineType::PIPE_V);
    comp.eventIds.push_back(mlir::pto::kValue3);
    comp.syncIndex = kCompSyncIndex;
    comp.irIndex = kCompIrIndex;
    comp.isCompensation = true;
    comp.compensationOf = kCompensatedHazard;
    SyncOpRecord other = comp;
    other.isCompensation = false;
    other.compensationOf = -1;
    other.syncIndex = kOtherSyncIndex;
    other.irIndex = kOtherIrIndex;
    records.push_back(std::move(comp));
    records.push_back(std::move(other));
}

/// Appends the `multi-id-conflict` shape: two records that differ on their first
/// id and collide on their second. A rotating hazard's ids are resolved at runtime
/// once emitted, so this shape cannot be written as input IR either.
void appendMultiIdConflictRecords(llvm::SmallVectorImpl<SyncOpRecord>& records)
{
    using TYPE = SyncOperation::TYPE;

    // Synthetic indices for the injected records. They only have to be distinct
    // from each other and from the real IR, which numbers from 0.
    constexpr unsigned kRotSyncIndex = 910;
    constexpr unsigned kRotIrIndex = 910;
    constexpr int kRotCompensatedHazard = 911;
    constexpr unsigned kClashSyncIndex = 912;
    constexpr unsigned kClashIrIndex = 911;

    // The scan must check EVERY id a hazard holds, not just the first, so a
    // first-id-only scan finds nothing while the full scan reports the collision.
    SyncOpRecord rot;
    rot.type = "set_event";
    rot.typeCode = static_cast<int>(TYPE::SET_EVENT);
    rot.srcPipe = static_cast<int>(PipelineType::PIPE_MTE2);
    rot.dstPipe = static_cast<int>(PipelineType::PIPE_V);
    rot.eventIds.push_back(0);
    rot.eventIds.push_back(1);
    rot.syncIndex = kRotSyncIndex;
    rot.irIndex = kRotIrIndex;
    rot.isCompensation = true;
    rot.compensationOf = kRotCompensatedHazard;
    SyncOpRecord clash = rot;
    clash.eventIds.clear();
    clash.eventIds.push_back(mlir::pto::kValue7);
    clash.eventIds.push_back(1);
    clash.isCompensation = false;
    clash.compensationOf = -1;
    clash.syncIndex = kClashSyncIndex;
    clash.irIndex = kClashIrIndex;
    records.push_back(std::move(rot));
    records.push_back(std::move(clash));
}

/// Appends a synthetic G2 shape to a record list. Returns false when `kind` names
/// none, which the caller must report: injecting nothing would leave the gate with
/// nothing to find, so a misspelled selector would report clean and prove nothing.
bool injectInterferenceRecords(llvm::StringRef kind, llvm::SmallVectorImpl<SyncOpRecord>& records)
{
    if (kind == "comp-conflict") {
        appendCompConflictRecords(records);
        return true;
    }
    if (kind == "multi-id-conflict") {
        appendMultiIdConflictRecords(records);
        return true;
    }
    return false;
}

/// Runs G3 on a compiled function. Read-only apart from diagnostics.
struct PTOCheckSyncIdsPass : public mlir::pto::impl::PTOCheckSyncIdsBase<PTOCheckSyncIdsPass> {
    unsigned bufidCapacity = 0;
    std::string injectFault;

    void runOnOperation() override
    {
        func::FuncOp func = getOperation();
        if (func.isDeclaration()) {
            return;
        }

        DeviceIdLimits limits;
        limits.bufIdCapacity = bufidCapacity;

        llvm::SmallVector<IRSyncRecord> irRecords = oracle::extractFromIR(func);
        llvm::SmallVector<SyncOpRecord> syncOpRecords;
        if (!injectFault.empty() && !injectFaultRecords(injectFault, irRecords, syncOpRecords)) {
            func.emitError() << "unknown --check-sync-ids-inject-fault selector '" << injectFault
                             << "'; expected event-oor, block-all-stomp or bufid-oor";
            signalPassFailure();
            return;
        }

        auto irViolations = oracle::checkDeviceIdLegality(irRecords, limits);
        llvm::SmallVector<IdViolation> syncOpViolations;
        if (!syncOpRecords.empty()) {
            syncOpViolations = oracle::checkDeviceIdLegality(syncOpRecords, limits);
        }

        oracle::emitReport([&](llvm::raw_ostream& os) {
            oracle::printIdViolations(os, func.getSymName(), "ir", irRecords.size(), irViolations);
            if (!syncOpRecords.empty()) {
                oracle::printIdViolations(os, func.getSymName(), "syncops", syncOpRecords.size(), syncOpViolations);
            }
        });

        size_t total = irViolations.size() + syncOpViolations.size();
        if (total > 0) {
            func.emitError() << "G3 device-id legality: " << total << " illegal sync id(s)";
            signalPassFailure();
        }
    }
};

/// G2: runs the non-interference check on a compiled function.
struct PTOCheckSyncInterferencePass
    : public mlir::pto::impl::PTOCheckSyncInterferenceBase<PTOCheckSyncInterferencePass> {
    std::string injectFault;

    void runOnOperation() override
    {
        func::FuncOp func = getOperation();
        if (func.isDeclaration()) {
            return;
        }

        auto records = oracle::extractFromIR(func);
        auto violations = oracle::checkNonInterference(records);
        oracle::emitReport([&](llvm::raw_ostream& os) {
            oracle::printInterferenceViolations(os, func.getSymName(), "ir", records.size(), violations);
        });

        // The two synthetic shapes concern the pre-codegen view, so they are judged on
        // their own record list rather than mixed into the emitted-op scan above.
        if (!injectFault.empty()) {
            llvm::SmallVector<SyncOpRecord> synthetic;
            if (!injectInterferenceRecords(injectFault, synthetic)) {
                func.emitError() << "unknown --check-sync-interference-inject-fault "
                                    "selector '"
                                 << injectFault << "'; expected comp-conflict or multi-id-conflict";
                signalPassFailure();
                return;
            }
            auto synthViolations = oracle::checkNonInterference(synthetic);
            oracle::emitReport([&](llvm::raw_ostream& os) {
                oracle::printInterferenceViolations(
                    os, func.getSymName(), "syncops", synthetic.size(), synthViolations);
            });
            if (unsigned errors = oracle::countErrors(synthViolations); errors != 0) {
                func.emitError() << "G2 non-interference: " << errors << " illegal sync id use(s)";
                signalPassFailure();
                return;
            }
        }
        // Warnings (a soft rule, such as an id spanning more than two pipes) are
        // reported but do not fail the gate; only errors do.
        if (unsigned errors = oracle::countErrors(violations); errors != 0) {
            func.emitError() << "G2 non-interference: " << errors << " illegal sync id use(s)";
            signalPassFailure();
        }
    }
};

/// G1-self: ABSOLUTE, not differential. Asserts that every dependency the
/// front-end analysis reports is ordered by emitted sync. No reference file --
/// the expected set comes from `DepBetween`, so there is nothing to compare
/// against and nothing inherited from InsertSync's choices.
struct PTOCheckSyncSelfCoveragePass
    : public mlir::pto::impl::PTOCheckSyncSelfCoverageBase<PTOCheckSyncSelfCoveragePass> {
    /// Violations printed per function; 0 = all. Threaded in from the driver rather
    /// than read from a global, so nothing that links this library inherits a flag.
    unsigned maxViolations = 8;
    bool inspectHelperBodies = false;
    bool reportReuse = false;
    bool enforce = true;

    void runOnOperation() override
    {
        func::FuncOp func = getOperation();
        if (func.isDeclaration()) {
            return;
        }
        if (!enforce) {
            auto result = func.walk([](TPopOp) { return WalkResult::interrupt(); });
            if (!result.wasInterrupted()) {
                return;
            }
        }
        auto report = SelfCoverageChecker(func, reportReuse).check(inspectHelperBodies);
        if (!enforce) {
            return;
        }
        oracle::emitReport(
            [&](llvm::raw_ostream& os) { oracle::printSelfCoverage(os, func.getSymName(), report, maxViolations); });
        if (!report.violations.empty()) {
            func.emitError() << "G1-self coverage: " << report.violations.size()
                             << " dependency ordering(s) are not established by any "
                                "emitted sync";
            signalPassFailure();
        }
    }
};

/// G1 reference side: writes the happens-before edges this run's sync induces.
struct PTODumpSyncCoveragePass : public mlir::pto::impl::PTODumpSyncCoverageBase<PTODumpSyncCoveragePass> {
    void runOnOperation() override
    {
        func::FuncOp func = getOperation();
        if (func.isDeclaration()) {
            return;
        }
        auto profile = oracle::computeCoverage(func);
        oracle::emitReport([&](llvm::raw_ostream& os) { oracle::printCoverage(os, func.getSymName(), profile); });
    }
};

/// G1: every ordering the reference establishes must also be established here.
struct PTOCheckSyncCoveragePass : public mlir::pto::impl::PTOCheckSyncCoverageBase<PTOCheckSyncCoveragePass> {
    std::string referenceFile;

    void runOnOperation() override
    {
        func::FuncOp func = getOperation();
        if (func.isDeclaration()) {
            return;
        }

        auto bufferOr = llvm::MemoryBuffer::getFile(referenceFile);
        if (!bufferOr) {
            func.emitError() << "G1 coverage: cannot read reference profile '" << referenceFile
                             << "': " << bufferOr.getError().message();
            return signalPassFailure();
        }

        llvm::StringMap<CoverageProfile> reference = oracle::parseCoverage((*bufferOr)->getBuffer());
        llvm::StringRef name = func.getSymName();
        CoverageProfile candidate = oracle::computeCoverage(func);

        auto it = reference.find(name);
        if (it == reference.end()) {
            oracle::emitReport([&](llvm::raw_ostream& os) {
                os << "[sync-gate:g1] func=" << name << " violations=1\n  !! kind="
                   << oracle::coverageViolationKindName(CoverageViolationKind::MissingReference)
                   << " : no reference profile for this function in '" << referenceFile << "'\n";
            });
            func.emitError() << "G1 coverage: no reference profile for '" << name << "'";
            return signalPassFailure();
        }

        const CoverageProfile& ref = it->second;
        auto violations = oracle::checkCoverageSuperset(candidate, ref);
        oracle::emitReport(
            [&](llvm::raw_ostream& os) { oracle::printCoverageViolations(os, name, candidate, ref, violations); });

        if (!violations.empty()) {
            // An anchor mismatch is not "missing orderings" -- nothing is missing, the
            // two runs simply did not compile the same program. Say so.
            if (violations.front().kind == CoverageViolationKind::AnchorMismatch) {
                func.emitError() << "G1 coverage: candidate and reference did not see "
                                    "the same program (anchor signature mismatch)";
            } else {
                func.emitError() << "G1 coverage: " << violations.size()
                                 << " ordering(s) the reference establishes are missing";
            }
            signalPassFailure();
        }
    }
};

/// Writes this run's kernel-body sync-op counts. Read-only.
struct PTODumpSyncCountsPass : public mlir::pto::impl::PTODumpSyncCountsBase<PTODumpSyncCountsPass> {
    void runOnOperation() override
    {
        func::FuncOp func = getOperation();
        if (func.isDeclaration()) {
            return;
        }
        auto profile = oracle::computeSyncCounts(oracle::extractFromIR(func));
        oracle::emitReport([&](llvm::raw_ostream& os) { oracle::printSyncCounts(os, func.getSymName(), profile); });
    }
};

/// G4: compares this run's counts against a reference run's profile.
struct PTOCheckSyncCountFloorPass : public mlir::pto::impl::PTOCheckSyncCountFloorBase<PTOCheckSyncCountFloorPass> {
    std::string referenceFile;

    void runOnOperation() override
    {
        func::FuncOp func = getOperation();
        if (func.isDeclaration()) {
            return;
        }

        auto bufferOr = llvm::MemoryBuffer::getFile(referenceFile);
        if (!bufferOr) {
            func.emitError() << "G4 sync-count floor: cannot read reference profile '" << referenceFile
                             << "': " << bufferOr.getError().message();
            return signalPassFailure();
        }

        llvm::StringMap<SyncCountProfile> reference = oracle::parseSyncCounts((*bufferOr)->getBuffer());

        llvm::StringRef name = func.getSymName();
        SyncCountProfile candidate = oracle::computeSyncCounts(oracle::extractFromIR(func));

        auto it = reference.find(name);
        if (it == reference.end()) {
            // Not a pass: a gate that skips what it cannot find is not a gate.
            oracle::emitReport([&](llvm::raw_ostream& os) {
                os << "[sync-gate:g4] func=" << name << " violations=1\n  !! kind="
                   << oracle::countViolationKindName(CountViolationKind::MissingReference)
                   << " : no reference profile for this function in '" << referenceFile << "'\n";
            });
            func.emitError() << "G4 sync-count floor: no reference profile for '" << name << "'";
            return signalPassFailure();
        }

        const SyncCountProfile& ref = it->second;
        auto violations = oracle::checkSyncCountFloor(candidate, ref);
        oracle::emitReport(
            [&](llvm::raw_ostream& os) { oracle::printCountViolations(os, name, candidate, ref, violations); });

        if (!violations.empty()) {
            func.emitError() << "G4 sync-count floor: " << violations.size()
                             << " regression(s) against the reference profile";
            signalPassFailure();
        }
    }
};
} // namespace

std::unique_ptr<Pass> mlir::pto::createPTOCheckSyncIdsPass(unsigned bufidCapacity, llvm::StringRef injectFault)
{
    auto pass = std::make_unique<PTOCheckSyncIdsPass>();
    pass->bufidCapacity = bufidCapacity;
    pass->injectFault = injectFault.str();
    return pass;
}

std::unique_ptr<Pass> mlir::pto::createPTOCheckSyncInterferencePass(llvm::StringRef injectFault)
{
    auto pass = std::make_unique<PTOCheckSyncInterferencePass>();
    pass->injectFault = injectFault.str();
    return pass;
}

std::unique_ptr<Pass> mlir::pto::oracle::createTPopReuseReportPass(bool checkCoverage, bool inspectHelperBodies)
{
    auto pass = std::make_unique<PTOCheckSyncSelfCoveragePass>();
    pass->inspectHelperBodies = inspectHelperBodies;
    pass->reportReuse = true;
    pass->enforce = checkCoverage;
    return pass;
}

std::unique_ptr<Pass> mlir::pto::createPTOCheckSyncSelfCoveragePass(unsigned maxViolations, bool inspectHelperBodies)
{
    auto pass = std::make_unique<PTOCheckSyncSelfCoveragePass>();
    pass->maxViolations = maxViolations;
    pass->inspectHelperBodies = inspectHelperBodies;
    return pass;
}

std::unique_ptr<Pass> mlir::pto::createPTODumpSyncCoveragePass() { return std::make_unique<PTODumpSyncCoveragePass>(); }

std::unique_ptr<Pass> mlir::pto::createPTOCheckSyncCoveragePass(llvm::StringRef referenceFile)
{
    auto pass = std::make_unique<PTOCheckSyncCoveragePass>();
    pass->referenceFile = referenceFile.str();
    return pass;
}

std::unique_ptr<Pass> mlir::pto::createPTODumpSyncCountsPass() { return std::make_unique<PTODumpSyncCountsPass>(); }

std::unique_ptr<Pass> mlir::pto::createPTOCheckSyncCountFloorPass(llvm::StringRef referenceFile)
{
    auto pass = std::make_unique<PTOCheckSyncCountFloorPass>();
    pass->referenceFile = referenceFile.str();
    return pass;
}
