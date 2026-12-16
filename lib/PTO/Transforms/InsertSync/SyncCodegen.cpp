// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "PTO/Transforms/InsertSync/SyncCodegen.h"
#include "PTO/Transforms/InsertSync/SyncMacroModel.h"
#include "PTO/IR/PTO.h"
#include "PTO/IR/PTOMultiBuffer.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <limits>
#include <tuple>

#define DEBUG_TYPE "pto-inject-sync"

using namespace mlir;
using namespace mlir::pto;

namespace {

constexpr unsigned kReturnOpInlineCapacity = 4;

static bool isPlannedSlotBoundary(const SyncOperation& sync)
{
    return sync.compensationOf >= 0 && sync.slotBoundaryMasks.has_value();
}

} // namespace

// ==============================================================================
// 1. Helper Functions
// ==============================================================================

static pto::PipeAttr getPipeAttr(Builder &builder, PipelineType pipe) {
  auto odsPipeVal = static_cast<pto::PIPE>(pipe);
  return pto::PipeAttr::get(builder.getContext(), odsPipeVal);
}

static pto::EventAttr getEventAttr(Builder &builder, int id) {
  auto odsEventVal = static_cast<pto::EVENT>(id);
  return pto::EventAttr::get(builder.getContext(), odsEventVal);
}

static bool IsSameSyncSignature(const SyncOperation *existing,
                                const SyncOperation *candidate) {
  if (existing->GetType() != candidate->GetType()) {
    return false;
  }
  if (existing->GetActualSrcPipe() != candidate->GetActualSrcPipe()) {
    return false;
  }
  if (existing->GetActualDstPipe() != candidate->GetActualDstPipe()) {
    return false;
  }
  if (existing->IsAutoSyncTailBarrier() != candidate->IsAutoSyncTailBarrier()) {
    return false;
  }
  if (candidate->isSyncSetType() || candidate->isSyncWaitType()) {
    if (existing->slotSSAExpr != candidate->slotSSAExpr ||
        existing->slotBoundaryMasks.has_value() != candidate->slotBoundaryMasks.has_value()) {
      return false;
    }
    const bool plannedBoundary = isPlannedSlotBoundary(*existing) || isPlannedSlotBoundary(*candidate);
    const bool explicitSlot = existing->hasExplicitSlotProtocol || candidate->hasExplicitSlotProtocol;
    const bool sameProtocolOwner =
        existing->hasExplicitSlotProtocol == candidate->hasExplicitSlotProtocol &&
        (!explicitSlot || existing->GetSyncIndex() == candidate->GetSyncIndex());
    const bool sameOwner = (!plannedBoundary || existing->compensationOf == candidate->compensationOf) &&
                           sameProtocolOwner;
    if (existing->slotBoundaryMasks != candidate->slotBoundaryMasks || !sameOwner) {
      return false;
    }
    return existing->eventIds == candidate->eventIds;
  }
  return true;
}

static bool IsSyncExist(const SyncOps &list, SyncOperation *newSync) {
  // Tombstone entries are soft-deleted and should never participate in
  // deduplication; otherwise they can shadow a later live sync with
  // the same signature.
  if (newSync->uselessSync) {
    return true;
  }

  for (auto *existing : list) {
    if (existing == newSync) {
      return true;
    }
    if (existing->uselessSync) {
      continue;
    }
    if (!IsSameSyncSignature(existing, newSync)) {
      continue;
    }
    return true;
  }
  return false;
}

static void MergeSyncList(SyncOps &dstList, const SyncOps &srcList) {
  for (auto *sync : srcList) {
    if (sync->uselessSync) {
      continue;
    }
    if (!IsSyncExist(dstList, sync)) {
      dstList.push_back(sync);
    }
  }
}

static Operation *resolveSyncInsertAnchor(Operation *op,
                                          const SyncOperation *sync) {
  if (!sync->isCompensation) {
    return op;
  }

  if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
    if (!ifOp.elseBlock()) {
      OpBuilder builder(ifOp.getContext());
      auto elseBlock = std::make_unique<Block>();
      ifOp.getElseRegion().push_back(elseBlock.get());
      builder.setInsertionPointToEnd(elseBlock.get());
      (void)elseBlock.release();
      builder.create<scf::YieldOp>(ifOp.getLoc());
    }
    return ifOp.getElseRegion().front().getTerminator();
  }

  if (op->hasTrait<OpTrait::IsTerminator>()) {
    return op;
  }
  return op->getBlock()->getTerminator();
}

static bool shouldInsertBefore(Operation *op, bool beforeInsert,
                               const SyncOperation *sync) {
  return beforeInsert || sync->isCompensation ||
         op->hasTrait<OpTrait::IsTerminator>();
}

static LogicalResult validateSlotBoundary(func::FuncOp func, Operation* anchor, const SyncOperation& sync,
                                          bool before, DominanceInfo& dominance, const SyncIRs& syncIR)
{
    const auto& plan = *sync.slotBoundaryMasks;
    const auto count = sync.eventIds.size();
    if (count < kPtoMultiBufferMinNum || count > kPtoMultiBufferMaxNum || count != sync.slotCount) {
        return func.emitError("sync codegen: invalid allocated slot boundary width");
    }
    const auto carrier = sync.GetForEndIndex();
    const bool validCarrier = carrier && *carrier >= 0 && static_cast<size_t>(*carrier) < syncIR.size();
    const bool atLoopBoundary = validCarrier && syncIR[*carrier]->elementOp == anchor &&
                                isa<scf::ForOp>(anchor) && before == sync.isSyncSetType();
    if (!atLoopBoundary) {
        return func.emitError("sync codegen: slot boundary must stay at its carrying loop");
    }
    auto lanes = (uint32_t{1} << count) - 1;
    const bool selectsUnallocated = ((plan.prime | plan.drain) & ~lanes) != 0;
    if (selectsUnallocated) {
        return func.emitError("sync codegen: slot boundary selects an unallocated lane");
    }
    if (!plan.upperBound) {
        return success();
    }
    const bool lowerAvailable = isSlotValueAvailableAtAnchor(plan.lowerBound, anchor, before, dominance);
    const bool upperAvailable = isSlotValueAvailableAtAnchor(plan.upperBound, anchor, before, dominance);
    const bool valid = lowerAvailable && upperAvailable && plan.lowerBound.getType().isIndex() &&
                       plan.upperBound.getType().isIndex() &&
                       llvm::isPowerOf2_32(static_cast<uint32_t>(count));
    if (!valid) {
        return func.emitError("sync codegen: rotating boundary is unavailable at the carrying loop");
    }
    return success();
}

static LogicalResult validateSlotSyncList(
    func::FuncOp func, Operation* op, const SyncOps& syncs, bool beforeInsert, DominanceInfo& dominance,
    const SyncIRs& syncIR)
{
    for (const auto* sync : syncs) {
        if (sync->uselessSync) {
            continue;
        }
        if (isPlannedSlotBoundary(*sync)) {
            Operation* anchor = resolveSyncInsertAnchor(op, sync);
            const bool before = shouldInsertBefore(anchor, beforeInsert, sync);
            if (failed(validateSlotBoundary(func, anchor, *sync, before, dominance, syncIR))) {
                return failure();
            }
            continue;
        }
        const bool wrongWidth = sync->hasExplicitSlotProtocol && sync->slotSSAExpr &&
                                sync->eventIds.size() != sync->slotCount;
        if (wrongWidth) {
            return func.emitError("sync codegen: slot event family was only partially allocated");
        }
        const bool isLiveDynamicSlot = !sync->uselessSync && (sync->isSyncSetType() || sync->isSyncWaitType()) &&
                                       sync->eventIds.size() > 1 && sync->slotSSAExpr;
        if (!isLiveDynamicSlot) {
            continue;
        }
        Operation* anchor = resolveSyncInsertAnchor(op, sync);
        bool insertBefore = shouldInsertBefore(anchor, beforeInsert, sync);
        if (!isSlotValueAvailableAtAnchor(sync->slotSSAExpr, anchor, insertBefore, dominance)) {
            func.emitError() << "sync codegen: slot value for " << SyncOperation::TypeName(sync->GetType())
                             << " syncIndex " << sync->GetSyncIndex() << " (src pipe "
                             << static_cast<int>(sync->GetActualSrcPipe()) << " -> dst pipe "
                             << static_cast<int>(sync->GetActualDstPipe()) << ") is unavailable at insertion anchor "
                             << anchor->getLoc();
            return failure();
        }
    }
    return success();
}

static void setSyncInsertionPoint(IRRewriter &rewriter, Operation *op,
                                  bool insertBefore) {
  if (insertBefore) {
    rewriter.setInsertionPoint(op);
    return;
  }
  rewriter.setInsertionPointAfter(op);
}

namespace {

struct SlotPlacements {
    const SyncOperation* set{nullptr};
    const SyncOperation* wait{nullptr};
    const SyncOperation* prime{nullptr};
    const SyncOperation* drain{nullptr};
};

bool recordSlotPlacement(DenseMap<unsigned, SlotPlacements>& families, const SyncOperation& sync)
{
    if (sync.uselessSync || !sync.hasExplicitSlotProtocol || !sync.slotBoundaryMasks) {
        return true;
    }
    const bool boundary = isPlannedSlotBoundary(sync);
    const auto owner = boundary ? static_cast<unsigned>(sync.compensationOf) : sync.GetSyncIndex();
    auto& placements = families[owner];
    const bool set = sync.isSyncSetType();
    auto& endpoint = boundary ? (set ? placements.prime : placements.drain) : (set ? placements.set : placements.wait);
    if (endpoint) {
        return false;
    }
    endpoint = &sync;
    return true;
}

bool equalSlotAllocation(const SyncOperation& a, const SyncOperation& b)
{
    return a.GetActualSrcPipe() == b.GetActualSrcPipe() && a.GetActualDstPipe() == b.GetActualDstPipe() &&
           a.eventIds == b.eventIds && a.slotBoundaryMasks == b.slotBoundaryMasks &&
           a.GetForEndIndex() == b.GetForEndIndex();
}

bool hasCompleteSlotPlacements(const SlotPlacements& placements)
{
    const auto* set = placements.set;
    const auto* wait = placements.wait;
    const bool consistent = set && wait && equalSlotAllocation(*set, *wait);
    if (!consistent) {
        return false;
    }
    if (!set->needsLoopCompensation()) {
        return !placements.prime && !placements.drain;
    }
    return placements.prime && placements.drain && equalSlotAllocation(*set, *placements.prime) &&
           equalSlotAllocation(*set, *placements.drain);
}

} // namespace

static bool hasNeighborBarrier(Block *block, Block::iterator ip,
                               pto::PipeAttr pipeAttr, bool insertBefore) {
  if (insertBefore) {
    if (ip == block->begin()) {
      return false;
    }
    auto prevBarrier = dyn_cast<pto::BarrierOp>(&*std::prev(ip));
    return prevBarrier && prevBarrier.getPipe() == pipeAttr;
  }

  if (ip == block->end()) {
    return false;
  }
  auto nextBarrier = dyn_cast<pto::BarrierOp>(&*ip);
  return nextBarrier && nextBarrier.getPipe() == pipeAttr;
}

static Operation* createSetOrWaitFlagOp(
    IRRewriter& rewriter, Operation* op, const SyncOperation* sync, pto::PipeAttr srcPipe, pto::PipeAttr dstPipe,
    pto::EventAttr eventId)
{
    if (sync->isSyncWaitType()) {
        return rewriter.create<pto::WaitFlagOp>(op->getLoc(), srcPipe, dstPipe, eventId).getOperation();
    }
    return rewriter.create<pto::SetFlagOp>(op->getLoc(), srcPipe, dstPipe, eventId).getOperation();
}

static Value selectEventId(IRRewriter& rewriter, Location loc, Value lane, ArrayRef<int> ids)
{
    Value selected = rewriter.create<arith::ConstantIndexOp>(loc, ids.front());
    for (unsigned i = 1; i < ids.size(); ++i) {
        Value index = rewriter.create<arith::ConstantIndexOp>(loc, i);
        Value match = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, lane, index);
        Value id = rewriter.create<arith::ConstantIndexOp>(loc, ids[i]);
        selected = rewriter.create<arith::SelectOp>(loc, match, id, selected);
    }
    return selected;
}

static Value emitExitPhaseDelta(IRRewriter& rewriter, Location loc, const SlotEventBoundaryMasks& plan, unsigned count)
{
    Value end = rewriter.create<arith::MaxSIOp>(loc, plan.lowerBound, plan.upperBound);
    Value mask = rewriter.create<arith::ConstantIndexOp>(loc, count - 1);
    Value endPhase = rewriter.create<arith::AndIOp>(loc, end, mask);
    Value startPhase = rewriter.create<arith::AndIOp>(loc, plan.lowerBound, mask);
    // The planned mask already includes the lower-bound phase.
    Value delta = rewriter.create<arith::SubIOp>(loc, endPhase, startPhase);
    return rewriter.create<arith::AndIOp>(loc, delta, mask);
}

static void emitSlotBoundary(IRRewriter& rewriter, Operation* anchor, SyncOperation* sync,
                             PipeAttr srcPipe, PipeAttr dstPipe)
{
    const auto& plan = *sync->slotBoundaryMasks;
    const bool prime = sync->isSyncSetType();
    uint32_t pending = prime ? plan.prime : plan.drain;
    Location loc = anchor->getLoc();
    unsigned count = static_cast<unsigned>(sync->eventIds.size());
    auto owner = rewriter.getI64IntegerAttr(sync->compensationOf);
    Value delta;
    Value mask;
    if (!prime && plan.upperBound) {
        delta = emitExitPhaseDelta(rewriter, loc, plan, count);
        mask = rewriter.create<arith::ConstantIndexOp>(loc, count - 1);
    }
    for (unsigned lane = 0; lane < count; ++lane) {
        const bool hasToken = (pending & (uint32_t{1} << lane)) != 0;
        if (!hasToken) {
            continue;
        }
        if (!delta) {
            auto id = getEventAttr(rewriter, sync->eventIds[lane]);
            auto* flag = createSetOrWaitFlagOp(rewriter, anchor, sync, srcPipe, dstPipe, id);
            flag->setAttr(kSlotBoundaryOwnerAttr, owner);
            continue;
        }
        Value laneIndex = rewriter.create<arith::ConstantIndexOp>(loc, lane);
        Value shifted = rewriter.create<arith::AddIOp>(loc, laneIndex, delta);
        Value rotated = rewriter.create<arith::AndIOp>(loc, shifted, mask);
        Value id = selectEventId(rewriter, loc, rotated, sync->eventIds);
        auto flag = rewriter.create<pto::WaitFlagDynOp>(loc, srcPipe, dstPipe, id);
        flag->setAttr(kSlotBoundaryOwnerAttr, owner);
    }
}

// ==============================================================================
// 2. SyncCodegen Implementation
// ==============================================================================

static LogicalResult validateFinalSlotPlacements(
    func::FuncOp func, const DenseMap<const Operation*, SyncPipeBuild>& placed, const SyncIRs& syncIR)
{
    // Validate every final placement before emitting any synchronization ops.
    DominanceInfo dominance(func);
    DenseMap<unsigned, SlotPlacements> families;
    WalkResult validation = func->walk([&](Operation* op) {
        auto it = placed.find(op);
        if (it == placed.end()) {
            return WalkResult::advance();
        }
        if (failed(validateSlotSyncList(func, op, it->second.pipeBefore, true, dominance, syncIR))) {
            return WalkResult::interrupt();
        }
        if (failed(validateSlotSyncList(func, op, it->second.pipeAfter, false, dominance, syncIR))) {
            return WalkResult::interrupt();
        }
        for (const auto* syncs : {&it->second.pipeBefore, &it->second.pipeAfter}) {
            for (const auto* sync : *syncs) {
                const bool recorded = recordSlotPlacement(families, *sync);
                if (!recorded) {
                    func.emitError("sync codegen: duplicate placement of a slot event endpoint");
                    return WalkResult::interrupt();
                }
            }
        }
        return WalkResult::advance();
    });
    if (validation.wasInterrupted()) {
        return failure();
    }
    for (const auto& [owner, placements] : families) {
        const bool complete = hasCompleteSlotPlacements(placements);
        if (!complete) {
            return func.emitError() << "sync codegen: incomplete boundaries for slot event family " << owner;
        }
    }

    return success();
}

using EventChannel = std::tuple<unsigned, unsigned, int>;

struct EventChannelUses {
    unsigned firstUnscopedWait = std::numeric_limits<unsigned>::max();
    unsigned lastUnscopedWait = 0;
    unsigned lastSet = 0;
};

struct LoopEventFences {
    DenseSet<Operation*> before;
    DenseSet<Operation*> after;
};

static EventChannel getEventChannel(const SyncOperation& sync, int id)
{
    return {static_cast<unsigned>(sync.GetActualSrcPipe()), static_cast<unsigned>(sync.GetActualDstPipe()), id};
}

static bool isLoopEvent(const SyncOperation& sync)
{
    const bool singleFlag = sync.eventIdNum == 1 && sync.needsLoopCompensation();
    return (sync.hasExplicitSlotProtocol || singleFlag) && sync.GetForEndIndex() && sync.usesLoopEventLifetime();
}

static void recordEventUses(const SyncOps& syncs, unsigned index, DenseMap<EventChannel, EventChannelUses>& uses,
                            SmallVectorImpl<const SyncOperation*>& scopedEvents)
{
    for (const auto* sync : syncs) {
        const bool allocated = !sync->uselessSync && !sync->eventIds.empty() &&
                               sync->GetMechanism() == SyncOperation::MECHANISM::EVENT;
        if (!allocated) {
            continue;
        }
        const bool scoped = isLoopEvent(*sync);
        // Only loop-local drains can race a fresh prime. InsertSync may
        // place ordinary compensation at function scope instead. Slot
        // families also own their channels when the drain mask is empty.
        const bool slot = sync->hasExplicitSlotProtocol && sync->isSyncSetType() && sync->compensationOf < 0;
        const bool drain = !sync->hasExplicitSlotProtocol && sync->compensationOf >= 0 && sync->isSyncWaitType() &&
                           sync->GetForEndIndex() == static_cast<int>(index);
        if (scoped && (slot || drain)) {
            scopedEvents.push_back(sync);
        }
        for (int id : sync->eventIds) {
            auto& channel = uses[getEventChannel(*sync, id)];
            if (sync->isSyncSetType()) {
                channel.lastSet = std::max(channel.lastSet, index);
            } else if (sync->isSyncWaitType() && !scoped) {
                channel.firstUnscopedWait = std::min(channel.firstUnscopedWait, index);
                channel.lastUnscopedWait = std::max(channel.lastUnscopedWait, index);
            }
        }
    }
}

static void recordMacroHiddenEventUses(const SyncIRs& syncIR, DenseMap<EventChannel, EventChannelUses>& uses)
{
    for (size_t i = 0; i < syncIR.size(); ++i) {
        auto* first = dyn_cast<CompoundInstanceElement>(syncIR[i].get());
        if (!first || first->macroOpInstanceId != 0 || !first->elementOp) {
            continue;
        }
        auto macro = getSyncMacroModel(first->elementOp);
        if (!macro || macro->hiddenEvents.empty()) {
            continue;
        }
        unsigned firstIdx = first->GetIndex();
        unsigned lastIdx = firstIdx;
        for (size_t j = i + 1; j < syncIR.size(); ++j) {
            auto* other = dyn_cast<CompoundInstanceElement>(syncIR[j].get());
            if (other && other->elementOp == first->elementOp) {
                lastIdx = std::max(lastIdx, other->GetIndex());
            }
        }
        for (const auto& hidden : macro->hiddenEvents) {
            for (unsigned rawId : hidden.eventIds) {
                if (rawId > static_cast<unsigned>(std::numeric_limits<int>::max())) {
                    continue;
                }
                EventChannel key{static_cast<unsigned>(hidden.srcPipe), static_cast<unsigned>(hidden.dstPipe),
                                 static_cast<int>(rawId)};
                auto& channel = uses[key];
                channel.lastSet = std::max(channel.lastSet, lastIdx);
                channel.firstUnscopedWait = std::min(channel.firstUnscopedWait, firstIdx);
                channel.lastUnscopedWait = std::max(channel.lastUnscopedWait, lastIdx);
            }
        }
    }
}

static bool hasEnclosingMultiBlockRegion(Operation* loop)
{
    for (Region* region = loop->getParentRegion(); region != nullptr; region = region->getParentRegion()) {
        if (!region->hasOneBlock()) {
            return true;
        }
        if (isa_and_nonnull<func::FuncOp>(region->getParentOp())) {
            break;
        }
    }
    return false;
}

// A return on the next inner trip need not precede a different use of
// the same ID in the outer body. Fence the boundary crossed on reentry,
// only for channels actually shared across the nested loop boundary.
static void planNestedFlagHandoffs(const SyncIRs& ir, const DenseMap<EventChannel, EventChannelUses>& uses,
                                   LoopEventFences& fences)
{
    SmallVector<const LoopInstanceElement*> loops;
    for (const auto& node : ir) {
        auto* loop = dyn_cast<LoopInstanceElement>(node.get());
        const bool end = loop && loop->getLoopKind() == KindOfLoop::LOOP_END;
        if (end) {
            loops.pop_back();
            continue;
        }
        // An entry wait belongs to the surrounding body, before this loop.
        const bool nested = loops.size() > 1;
        if (nested) {
            const auto* inner = loops.back();
            for (const auto* wait : node->pipeBefore) {
                const bool forward = wait->isStaticEvent() && wait->isSyncWaitType() &&
                                     !wait->needsLoopCompensation() && !wait->eventIds.empty();
                if (!forward) {
                    continue;
                }
                auto channel = uses.lookup(getEventChannel(*wait, wait->eventIds.front()));
                if (channel.firstUnscopedWait <= inner->beginId) {
                    fences.after.insert(inner->elementOp);
                }
                if (channel.lastSet >= inner->endId) {
                    fences.before.insert(inner->elementOp);
                }
            }
        }
        if (loop) {
            loops.push_back(loop);
        }
    }
}

static LoopEventFences planLoopEventFences(const SyncIRs& syncIR)
{
    DenseMap<EventChannel, EventChannelUses> uses;
    SmallVector<const SyncOperation*> scopedEvents;
    for (const auto& element : syncIR) {
        recordEventUses(element->pipeBefore, element->GetIndex(), uses, scopedEvents);
        recordEventUses(element->pipeAfter, element->GetIndex(), uses, scopedEvents);
    }
    recordMacroHiddenEventUses(syncIR, uses);

    LoopEventFences fences;
    planNestedFlagHandoffs(syncIR, uses, fences);
    for (const auto* event : scopedEvents) {
        const int carrier = *event->GetForEndIndex();
        const bool validCarrier = carrier >= 0 && static_cast<size_t>(carrier) < syncIR.size();
        if (!validCarrier) {
            continue;
        }
        auto* span = dyn_cast<LoopInstanceElement>(syncIR[carrier].get());
        if (!span || !span->elementOp) {
            continue;
        }
        Operation* loop = span->elementOp;
        const bool multiBlock = hasEnclosingMultiBlockRegion(loop);
        const bool enclosed = bool(loop->getParentOfType<LoopLikeOpInterface>()) || multiBlock;
        // Each nested invocation can reuse its own IDs, including on zero trips.
        if (enclosed) {
            fences.after.insert(loop);
        }
        for (int id : event->eventIds) {
            const auto channel = uses.lookup(getEventChannel(*event, id));
            // A different pipe can issue the next set before the prior wait retires.
            // On an outer backedge or unstructured CFG, earlier/later indices can wrap.
            const bool reentryReuse = enclosed && channel.lastUnscopedWait >= span->endId;
            const bool entryReuse = channel.firstUnscopedWait <= span->beginId || reentryReuse;
            const bool exitReuse = channel.lastSet >= span->endId;
            if (entryReuse) {
                fences.before.insert(loop);
            }
            if (exitReuse) {
                fences.after.insert(loop);
            }
        }
    }
    return fences;
}

static bool isScopedLoopBoundary(const SyncOperation* sync)
{
    return sync && isLoopEvent(*sync) && sync->compensationOf >= 0;
}

static void emitEventHandoffFence(IRRewriter& rewriter, Operation* op, bool before)
{
    setSyncInsertionPoint(rewriter, op, before);
    rewriter.create<pto::BarrierOp>(op->getLoc(), getPipeAttr(rewriter, PipelineType::PIPE_ALL));
}

void SyncCodegen::emitSyncListWithFence(
    IRRewriter& rewriter, Operation* op, const SyncOps& ops, bool before, bool withFence)
{
    auto emitFiltered = [&](bool wantBoundary) {
        auto visit = [&](SyncOperation* sync) {
            const bool match = !withFence || isScopedLoopBoundary(sync) == wantBoundary;
            if (match) {
                SyncInsert(rewriter, op, sync, before);
            }
        };
        if (before) {
            llvm::for_each(ops, visit);
            return;
        }
        // Insert-after prepends right after op, so reverse to emit drains closest to op.
        llvm::for_each(llvm::reverse(ops), visit);
    };
    emitFiltered(false);
    if (withFence) {
        emitEventHandoffFence(rewriter, op, before);
        emitFiltered(true);
    }
}

LogicalResult SyncCodegen::Run()
{
    MLIRContext* ctx = func_->getContext();
    IRRewriter rewriter(ctx);

    UpdateOpInsertSync();

    if (failed(validateFinalSlotPlacements(func_, op2InsertSync, syncIR_))) {
        return failure();
    }

    const auto fences = planLoopEventFences(syncIR_);
    func_->walk<WalkOrder::PreOrder>([&](Operation* op) {
        const bool fenceBefore = fences.before.contains(op);
        const bool fenceAfter = fences.after.contains(op);
        auto placed = op2InsertSync.find(op);
        if (placed == op2InsertSync.end()) {
            if (fenceBefore) {
                emitEventHandoffFence(rewriter, op, true);
            }
            if (fenceAfter) {
                emitEventHandoffFence(rewriter, op, false);
            }
            return;
        }
        emitSyncListWithFence(rewriter, op, placed->second.pipeBefore, true, fenceBefore);
        emitSyncListWithFence(rewriter, op, placed->second.pipeAfter, false, fenceAfter);
    });

    // Ensure the tail clean barrier is emitted at function tail, right before
    // return, instead of being interleaved with other trailing sync ops.
    AppendAutoSyncTailBarrierIfNeeded(rewriter);
    return success();
}

void SyncCodegen::UpdateOpInsertSync() {
  for (auto &nowElement : syncIR_) {
    if (auto *compoundElement = dyn_cast<CompoundInstanceElement>(nowElement.get())) {
      UpdateCompoundOpInsertSync(compoundElement);
    } else if (auto *placeHolder = dyn_cast<PlaceHolderInstanceElement>(nowElement.get())) {
      updatePlaceHolderOpInsertSync(placeHolder);
    } else if (auto *loopElement = dyn_cast<LoopInstanceElement>(nowElement.get())) {
      UpdateLoopOpInsertSync(loopElement);
    } else if (auto *branchElement = dyn_cast<BranchInstanceElement>(nowElement.get())) {
      UpdateBranchOpInsertSync(branchElement);
    }
  }
}

void SyncCodegen::UpdateCompoundOpInsertSync(CompoundInstanceElement *nowCompound) {
  auto &pipeBuild = op2InsertSync[nowCompound->elementOp];
  MergeSyncList(pipeBuild.pipeBefore, nowCompound->pipeBefore);
  MergeSyncList(pipeBuild.pipeAfter, nowCompound->pipeAfter);
}

void SyncCodegen::UpdateLoopOpInsertSync(LoopInstanceElement *nowElement) {
  if (nowElement->getLoopKind() == KindOfLoop::LOOP_END) {
    auto *loopBegin = dyn_cast<LoopInstanceElement>(syncIR_[nowElement->beginId].get());
    auto &pipeBuild = op2InsertSync[nowElement->elementOp];
    MergeSyncList(pipeBuild.pipeBefore, loopBegin->pipeBefore);
    MergeSyncList(pipeBuild.pipeAfter, nowElement->pipeAfter);
  }
}

void SyncCodegen::UpdateBranchOpInsertSync(BranchInstanceElement *nowElement) {
  if (nowElement->getBranchKind() == KindOfBranch::IF_END) {
    auto *branchBegin = dyn_cast<BranchInstanceElement>(syncIR_[nowElement->beginId].get());
    auto &pipeBuild = op2InsertSync[nowElement->elementOp];
    MergeSyncList(pipeBuild.pipeBefore, branchBegin->pipeBefore);
    MergeSyncList(pipeBuild.pipeAfter, nowElement->pipeAfter);
  }
}

void SyncCodegen::updatePlaceHolderOpInsertSync(PlaceHolderInstanceElement *placeHolder) {
  // 1. 处理 Virtual Else
  if (placeHolder->isVirtualElse) {
      auto ifOp = dyn_cast<scf::IfOp>(placeHolder->parentIfOp);
      if (!ifOp) {
        return;
      }

      // 如果还没有 else block，创建一个
      if (!ifOp.elseBlock()) {
          OpBuilder builder(ifOp.getContext());
          // 只有当确实有 Sync 指令需要插入时才创建
          if (!placeHolder->pipeBefore.empty() || !placeHolder->pipeAfter.empty()) {
               Region &elseRegion = ifOp.getElseRegion();
               auto elseBlock = std::make_unique<Block>();
               elseRegion.push_back(elseBlock.get());
               builder.setInsertionPointToEnd(elseBlock.get());
               (void)elseBlock.release();
               builder.create<scf::YieldOp>(ifOp.getLoc());
          }
      }

      // 更新映射：将 Virtual Placeholder 映射到新创建的 Yield Op
      if (ifOp.elseBlock()) {
          placeHolder->elementOp = ifOp.getElseRegion().front().getTerminator();
      } else {
          // 依然没有 Sync 需要插入，直接返回
          return;
      }
  }
  // 2. 处理 Normal PlaceHolder (Then End or Existing Else End)
  else if (placeHolder->elementOp == placeHolder->parentIfOp) {
      // 之前的 Translator 逻辑把 Normal Placeholder 也映射到了 ifOp
      // 我们需要修正它指向 Yield
      // 判断是 Then 还是 Else
      // 简单判断：看 index。或者 Translator 里直接存 Yield Op。
      // 这里假设 Translator 存的是 IfOp，我们需要找到对应的 Yield。
      // ...
      // 建议在 Translator 里直接让 elementOp 指向 Yield Op（如果存在）。
  }

  // 执行常规的 Sync 插入
  if (!placeHolder->elementOp) {
    return;
  }
  auto &pipeBuild = op2InsertSync[placeHolder->elementOp];
  MergeSyncList(pipeBuild.pipeBefore, placeHolder->pipeBefore);
  MergeSyncList(pipeBuild.pipeAfter, placeHolder->pipeAfter);
}

void SyncCodegen::SyncInsert(IRRewriter &rewriter, Operation *op,
                             SyncOperation *sync, bool beforeInsert) {
  if (sync->uselessSync) {
    return;
  }

  Operation *insertAnchorOp = resolveSyncInsertAnchor(op, sync);
  bool forceBefore = shouldInsertBefore(insertAnchorOp, beforeInsert, sync);
  if (sync->GetType() == SyncOperation::TYPE::PIPE_BARRIER) {
    CreateBarrierOp(rewriter, insertAnchorOp, sync, forceBefore);
  } else if (sync->isSyncSetType() || sync->isSyncWaitType()) {
    // A set/wait hazard with NO event id has no mechanism realised: nothing below
    // will emit anything for it, and the hazard's ordering simply vanishes from the
    // kernel. That must be LOUD.
    //
    // It used to be silent, and it was reachable two ways. (1) The multi-id fallback
    // iterates `eventIds` -- zero ids means zero flags emitted, then `return`.
    // (2) `--unified-sync-force-mechanism=bufid` stamps MECHANISM::BUFID, which makes
    // `colorEventIds` skip the hazard, while nothing routes a buffer for it -- so the
    // pair arrived here empty and disappeared, with ptoas exiting 0 and every gate
    // reporting clean. Those are one defect, not two.
    //
    // "No id" is never a resting state: a hazard must end on SOME mechanism -- an
    // event id, a buffer token, or a barrier -- which is exactly what
    // `Hazard::SpillToBarrier` exists to guarantee (it converts the hazard AND
    // suppresses its synthesised compensation, because `SetEventId` stamps all four
    // ops alike). This guard is what makes that invariant checked rather than assumed:
    // the synthesised compensation lives in `pipeBefore`/`pipeAfter`, the two containers the
    // incumbent's own degradation ladder does not walk, so nothing else would catch a
    // future path that left one live and unstamped.
    //
    // Reachability on the shipping path was traced and adversarially reviewed:
    // `--enable-insert-sync` cannot arrive here empty, because the backward-match
    // synthetics are always stamped with an id before being published into the sync
    // lists. So this is hardening for the unified path, not a fix to insert-sync.
    //
    // DELIBERATELY NO ASSERT. An assertion ahead of the diagnostic aborts an
    // assertions build at precisely the point this guard exists to report, so the
    // negative test that pins the message sees a crash instead. Failure propagates
    // through `sawUnrealisedHazard_`, which the unified pass turns into
    // signalPassFailure, and that works identically with assertions on or off.
    if (sync->eventIds.empty()) {
          sawUnrealisedHazard_ = true;
          func_.emitError() << "sync codegen: a " << SyncOperation::TypeName(sync->GetType()) << " hazard (src pipe "
                            << int(sync->GetActualSrcPipe()) << " -> dst pipe " << int(sync->GetActualDstPipe())
                            << ", syncIndex " << sync->GetSyncIndex()
                            << ") reached emission with no event id, so no mechanism was realised for it "
                               "and its ordering would be silently dropped. A hazard must end on an "
                               "event id, a buffer token, or a barrier.";
          return;
    }
    if (sync->eventIds.size() == 1) {
      CreateSetWaitOpForSingleBuffer(rewriter, insertAnchorOp, sync, forceBefore);
    } else {
      CreateSetWaitOpForMultiBuffer(rewriter, insertAnchorOp, sync, forceBefore);
    }
  }
}

// [核心修改] 加强版 CreateBarrierOp
void SyncCodegen::CreateBarrierOp(IRRewriter &rewriter, Operation *op,
                                  const SyncOperation *sync, bool beforeInsert) {
  // A5: PIPE_V intra-pipe ordering is guaranteed by hardware; do not emit
  // explicit vector barrier (it is also rejected by backend checks).
  if (isTargetArchA5(func_.getOperation()) &&
      sync->GetActualSrcPipe() == PipelineType::PIPE_V) {
    return;
  }

  // Only the compiler-inserted tail clean barrier is deferred to function tail.
  // Other PIPE_ALL barriers, including event-id-exhaustion fallbacks, must stay
  // at their original program point to preserve local ordering.
  if (sync->IsAutoSyncTailBarrier()) {
    pendingAutoSyncTailBarrier_ = true;
    return;
  }

  bool insertAtPos = beforeInsert || op->hasTrait<OpTrait::IsTerminator>();
  setSyncInsertionPoint(rewriter, op, insertAtPos);
  Block *block = rewriter.getInsertionBlock();
  Block::iterator ip = rewriter.getInsertionPoint();
  auto currentPipeAttr = getPipeAttr(rewriter, sync->GetActualSrcPipe());
  if (hasNeighborBarrier(block, ip, currentPipeAttr, insertAtPos)) {
    return;
  }

  auto barrier = rewriter.create<pto::BarrierOp>(op->getLoc(), currentPipeAttr);

  (void)barrier;
}

void SyncCodegen::AppendAutoSyncTailBarrierIfNeeded(IRRewriter &rewriter) {
  if (!pendingAutoSyncTailBarrier_) {
    return;
  }

  SmallVector<func::ReturnOp, kReturnOpInlineCapacity> returns;
  func_.walk([&](func::ReturnOp ret) { returns.push_back(ret); });
  if (returns.empty()) {
    return;
  }

  auto pipeAllAttr = getPipeAttr(rewriter, PipelineType::PIPE_ALL);
  for (auto ret : returns) {
    rewriter.setInsertionPoint(ret);
    auto barrier = rewriter.create<pto::BarrierOp>(ret.getLoc(), pipeAllAttr);
    barrier->setAttr("pto.auto_sync_tail_barrier", rewriter.getUnitAttr());
    if (auto hintAttr =
            func_->getAttrOfType<mlir::StringAttr>("pto.auto_sync_tail_hint")) {
      barrier->setAttr("pto.auto_sync_tail_hint", hintAttr);
    }
  }

  pendingAutoSyncTailBarrier_ = false;
}

void SyncCodegen::CreateSetWaitOpForSingleBuffer(IRRewriter &rewriter,
                                                 Operation *op,
                                                 SyncOperation *sync,
                                                 bool beforeInsert) const {
  setSyncInsertionPoint(rewriter, op,
                        beforeInsert || op->hasTrait<OpTrait::IsTerminator>());
  auto srcPipe = getPipeAttr(rewriter, sync->GetActualSrcPipe());
  auto dstPipe = getPipeAttr(rewriter, sync->GetActualDstPipe());
  auto eventId = getEventAttr(rewriter, sync->eventIds[0]);
  createSetOrWaitFlagOp(rewriter, op, sync, srcPipe, dstPipe, eventId);
}

void SyncCodegen::CreateSetWaitOpForMultiBuffer(
    IRRewriter& rewriter, Operation* op, SyncOperation* sync, bool beforeInsert) const
{
    auto srcPipe = getPipeAttr(rewriter, sync->GetActualSrcPipe());
    auto dstPipe = getPipeAttr(rewriter, sync->GetActualDstPipe());
    setSyncInsertionPoint(rewriter, op, beforeInsert || op->hasTrait<OpTrait::IsTerminator>());
    Location loc = op->getLoc();

    if (isPlannedSlotBoundary(*sync)) {
        emitSlotBoundary(rewriter, op, sync, srcPipe, dstPipe);
        return;
    }
    // Legacy compensation has no selector and emits one static flag per ID.
    if (!sync->slotSSAExpr || sync->eventIds.empty()) {
        for (int id : sync->eventIds) {
            auto eventId = getEventAttr(rewriter, id);
            createSetOrWaitFlagOp(rewriter, op, sync, srcPipe, dstPipe, eventId);
        }
        return;
    }

    // Emit pto.set_flag_dyn / pto.wait_flag_dyn with a runtime event id chosen
    // from the slot SSA. Specifically, build an N-way select chain over the
    // allocated event ids so the hardware sees event id `eventIds[slot % N]`.
    // For the common N == 2 case this collapses to a single arith.select.
    uint32_t n = sync->slotCount;
#ifndef NDEBUG
    checkCondition(n >= mlir::pto::kPtoMultiBufferMinNum, "multi-buffer codegen requires slotCount >= 2");
    checkCondition(sync->eventIds.size() == n, "multi-buffer codegen expects N event ids");
#endif

    // Compute `slot % N` once and reuse across the chain.
    Value nConst = rewriter.create<arith::ConstantIndexOp>(loc, n);
    Value slot = sync->slotSSAExpr;
    const bool needsIndexCast = slot.getType() != rewriter.getIndexType();
    if (needsIndexCast) {
        slot = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), slot);
    }
    Value slotMod = rewriter.create<arith::RemUIOp>(loc, slot, nConst);

    Value selected = selectEventId(rewriter, loc, slotMod, sync->eventIds);

    if (sync->isSyncWaitType()) {
        rewriter.create<pto::WaitFlagDynOp>(loc, srcPipe, dstPipe, selected);
    } else {
        rewriter.create<pto::SetFlagDynOp>(loc, srcPipe, dstPipe, selected);
    }
}

Value SyncCodegen::GetBufferSelected(IRRewriter &rewriter, Operation *op,
                                     SyncOperation *sync) {
  if (SyncIndex2SelectBuffer.contains(sync->GetSyncIndex())) {
    return SyncIndex2SelectBuffer[sync->GetSyncIndex()];
  }

  auto parentLoop = op->getParentOfType<scf::ForOp>();
  if (!parentLoop) {
    return nullptr;
  }

  Value counter;
  if (loop2BufferCounter.contains(parentLoop)) {
    counter = loop2BufferCounter[parentLoop];
  } else {
    rewriter.setInsertionPointToStart(parentLoop.getBody());
    Value iv = parentLoop.getInductionVar();
    Value c2 = rewriter.create<arith::ConstantIndexOp>(op->getLoc(), 2);
    counter = rewriter.create<arith::RemUIOp>(op->getLoc(), iv, c2);
    loop2BufferCounter[parentLoop] = counter;
  }

  rewriter.setInsertionPointAfter(counter.getDefiningOp());
  Value id0 = rewriter.create<arith::ConstantIndexOp>(op->getLoc(), sync->eventIds[0]);
  Value id1 = rewriter.create<arith::ConstantIndexOp>(op->getLoc(), sync->eventIds[1]);

  Value isZero = rewriter.create<arith::CmpIOp>(op->getLoc(), arith::CmpIPredicate::eq, counter,
      rewriter.create<arith::ConstantIndexOp>(op->getLoc(), 0));

  Value selected = rewriter.create<arith::SelectOp>(op->getLoc(), isZero, id0, id1);

  SyncIndex2SelectBuffer[sync->GetSyncIndex()] = selected;
  return selected;
}
