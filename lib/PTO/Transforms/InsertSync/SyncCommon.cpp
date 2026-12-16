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

#include "PTO/Transforms/InsertSync/SyncCommon.h"

#include <algorithm>
#include <limits>
#include <map>
#include <memory>
#include <utility>

#include "PTO/IR/PTO.h"
#include "PTO/Transforms/SlotAffineAnalysis.h"
#include "SlotEventBoundary.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ErrorHandling.h"


#define DEBUG_TYPE "pto-inject-sync"

using namespace mlir;
using namespace mlir::pto;

namespace {
constexpr size_t kSingleUnitFlagCondition = 1;
constexpr size_t kDualUnitFlagConditions = 2;
constexpr size_t kFirstConditionIndex = 0;
constexpr size_t kSecondConditionIndex = 1;
} // namespace

SmallVector<const void *>
mlir::pto::canonicalizeSyncDepRoots(const SmallVector<Value> &roots) {
  SmallVector<const void *> result;
  result.reserve(roots.size());
  for (Value value : roots) {
    if (!value) {
      continue;
    }
    result.push_back(value.getAsOpaquePointer());
  }
  llvm::sort(result);
  result.erase(std::unique(result.begin(), result.end()), result.end());
  return result;
}

bool mlir::pto::hasSameSyncDepRoots(const SyncOperation *lhs,
                                    const SyncOperation *rhs) {
  if (!lhs || !rhs) {
    return false;
  }
  if (lhs->depRootBuffers.empty() || rhs->depRootBuffers.empty()) {
    return false;
  }
  return canonicalizeSyncDepRoots(lhs->depRootBuffers) ==
         canonicalizeSyncDepRoots(rhs->depRootBuffers);
}

static bool haveDisjointSlotFootprints(const BaseMemInfo& a, const BaseMemInfo& b, unsigned count)
{
    const bool completeRanges = a.baseAddresses.size() == count && b.baseAddresses.size() == count &&
                                a.allocateSize != 0 && b.allocateSize != 0 && a.scope == b.scope;
    if (!completeRanges) {
        return false;
    }
    for (unsigned i = 0; i < count; ++i) {
        uint64_t aBase = a.baseAddresses[i];
        constexpr uint64_t maxAddress = std::numeric_limits<uint64_t>::max();
        const bool representable = aBase <= maxAddress - a.allocateSize &&
                                   b.baseAddresses[i] <= maxAddress - b.allocateSize;
        if (!representable) {
            return false;
        }
        for (unsigned j = 0; j < count; ++j) {
            if (i == j) {
                continue;
            }
            uint64_t bBase = b.baseAddresses[j];
            // Subtract in address order to avoid overflowing an end offset.
            const bool overlap = aBase <= bBase ? bBase - aBase < a.allocateSize : aBase - bBase < b.allocateSize;
            if (overlap) {
                return false;
            }
        }
    }
    return true;
}

bool mlir::pto::haveDisjointMultiTileSlots(
    const BaseMemInfo& a, const BaseMemInfo& b, MultiTileGetOp aGet, MultiTileGetOp bGet, unsigned count)
{
    const bool validCount = count >= kValue2 && count <= kMaxMultiBufferCount;
    const bool matchingSources = validCount && aGet && bGet && aGet.getSource() == bGet.getSource() &&
                                 aGet.getSource().getType().getCount() == count;
    if (!matchingSources || a.scope == AddressSpace::SCALING || b.scope == AddressSpace::SCALING) {
        return false;
    }
    Value source = aGet.getSource();
    return a.rootBuffer == source && b.rootBuffer == source && !a.aliasesUnknownRange && !b.aliasesUnknownRange &&
           haveDisjointSlotFootprints(a, b, count);
}

bool mlir::pto::isSlotValueAvailableAtAnchor(Value slot, Operation* anchor, bool insertBefore, DominanceInfo& dominance)
{
    if (!slot || !anchor) {
        return false;
    }
    return (!insertBefore && slot.getDefiningOp() == anchor) || dominance.properlyDominates(slot, anchor);
}

void mlir::pto::degradeSlotSyncPairToStatic(SyncOperation &setOp, SyncOperation &waitOp)
{
    for (SyncOperation *sync : {&setOp, &waitOp}) {
        sync->hasExplicitSlotProtocol = true;
        sync->originalWaitSyncIRIndex = waitOp.GetInitialSyncIRIndex();
        sync->eventIdNum = 1;
        sync->slotCount = 1;
        sync->slotSSAExpr = Value();
        sync->slotBoundaryMasks.reset();
    }
}

namespace {

Operation* getSyncAnchor(const SyncIRs& syncIR, unsigned index)
{
    if (index >= syncIR.size()) {
        return nullptr;
    }
    auto* element = syncIR[index].get();
    auto* placeholder = dyn_cast<PlaceHolderInstanceElement>(element);
    auto* branch = dyn_cast<BranchInstanceElement>(element);
    const bool isElseMarker = branch && branch->getBranchKind() == KindOfBranch::ELSE_BEGIN;
    const bool isVirtualElse = placeholder && placeholder->isVirtualElse;
    if (isElseMarker || isVirtualElse) {
        return nullptr;
    }
    return element->elementOp;
}

Operation* getProtocolCarrier(const SyncIRs& syncIR, const SyncOperation& set, const SyncOperation& wait)
{
    auto carrier = set.GetForEndIndex();
    const bool invalidCarrier = !carrier || carrier != wait.GetForEndIndex() || *carrier < 0;
    if (invalidCarrier) {
        return nullptr;
    }
    unsigned carrierIndex = static_cast<unsigned>(*carrier);
    const bool validLoop = carrierIndex < syncIR.size() && isa<LoopInstanceElement>(syncIR[carrierIndex].get());
    if (!validLoop) {
        return nullptr;
    }
    return getSyncAnchor(syncIR, carrierIndex);
}

void detachSync(SyncIRs& syncIR, const SyncOperation& sync)
{
    unsigned index = sync.GetSyncIRIndex();
    if (index < syncIR.size()) {
        InstanceElement::RemoveSync(syncIR[index]->pipeBefore, &sync);
        InstanceElement::RemoveSync(syncIR[index]->pipeAfter, &sync);
    }
}

unsigned selectSafeBarrierAnchor(const SyncIRs& syncIR, const SyncOperation& set, const SyncOperation& wait,
                                 unsigned originalWait)
{
    unsigned settledWait = wait.GetSyncIRIndex();
    if (settledWait >= syncIR.size()) {
        return originalWait;
    }
    unsigned beginId = 0;
    unsigned endId = 0;
    bool isRegionBegin = false;
    if (auto* loopBegin = dyn_cast<LoopInstanceElement>(syncIR[settledWait].get())) {
        isRegionBegin = loopBegin->getLoopKind() == KindOfLoop::LOOP_BEGIN;
        beginId = loopBegin->beginId;
        endId = loopBegin->endId;
    } else if (auto* branchBegin = dyn_cast<BranchInstanceElement>(syncIR[settledWait].get())) {
        isRegionBegin = branchBegin->getBranchKind() == KindOfBranch::IF_BEGIN;
        beginId = branchBegin->beginId;
        endId = branchBegin->endId;
    }
    const unsigned setIdx = set.GetSyncIRIndex();
    const bool setInside = setIdx > beginId && setIdx < endId;
    const bool enclosesOriginalOnly =
        isRegionBegin && beginId == settledWait && originalWait > beginId && originalWait < endId && !setInside;
    return enclosesOriginalOnly ? settledWait : originalWait;
}

// A carried ordering belongs to its own loop. Fencing a nested wait
// inside an unrelated inner scan would serialize every row of that scan.
unsigned projectCarriedBarrier(const SyncIRs& ir, const SyncOperation& wait, unsigned target)
{
    auto carrier = wait.GetForEndIndex();
    const bool validCarrier = carrier && *carrier >= 0 && static_cast<size_t>(*carrier) < ir.size();
    if (!validCarrier) {
        return target;
    }
    auto* loop = dyn_cast<LoopInstanceElement>(ir[*carrier].get());
    if (!loop || target >= loop->endId) {
        return target;
    }
    for (unsigned i = loop->beginId + 1; i < target; ++i) {
        auto* inner = dyn_cast<LoopInstanceElement>(ir[i].get());
        if (inner && inner->endId >= target) {
            return inner->beginId;
        }
    }
    return target;
}

LogicalResult replaceStaticProtocolWithBarrier(
    SyncIRs& syncIR, SyncOperation& set, SyncOperation& wait, func::FuncOp func)
{
    unsigned originalWait = wait.originalWaitSyncIRIndex.value_or(wait.GetInitialSyncIRIndex());
    unsigned targetWait = selectSafeBarrierAnchor(syncIR, set, wait, originalWait);
    if (!wait.hasExplicitSlotProtocol) {
        // A static release may also protect an earlier event on this pipe.
        targetWait = projectCarriedBarrier(syncIR, wait, std::min(targetWait, wait.GetSyncIRIndex()));
    }
    Operation* carrier = getProtocolCarrier(syncIR, set, wait);
    Operation* anchor = getSyncAnchor(syncIR, targetWait);
    const bool outsideCarrier = carrier && anchor && !carrier->isProperAncestor(anchor);
    const bool unsafeSettled = targetWait != originalWait && (!anchor || !func->isProperAncestor(anchor) ||
                                                              outsideCarrier);
    if (unsafeSettled) {
        targetWait = originalWait;
        anchor = getSyncAnchor(syncIR, targetWait);
    }
    if (!anchor || !func->isProperAncestor(anchor)) {
        return func.emitError("slot sync: original protected access has no safe barrier anchor");
    }
    detachSync(syncIR, set);
    detachSync(syncIR, wait);
    set.uselessSync = true;
    for (auto* sync : {&set, &wait}) {
        sync->boundaryPolicy = SyncOperation::BoundaryPolicy::NONE;
        sync->ClearForEndIndex();
        sync->eventIds.clear();
    }
    wait.SetPipeAll();
    wait.SetSyncIRIndex(targetWait);
    syncIR[targetWait]->pipeBefore.push_back(&wait);
    return success();
}

SlotEventBoundaryMasks planRotatingSlots(scf::ForOp loop, const SlotRotation& rotation, unsigned count, bool forward)
{
    SlotEventBoundaryMasks plan;
    const unsigned period = count > 0 ? count : 1;
    unsigned distance = (rotation.producerOffset + count - rotation.consumerOffset) % period;
    plan.distance = distance == 0 && !forward ? count : distance;
    plan.prime = getPendingSlots(rotation.lowerPhase, rotation.producerOffset, rotation.consumerOffset, count, forward);
    plan.drain = plan.prime;
    const uint32_t allLanes = (uint32_t{1} << count) - 1;
    if (plan.prime == 0 || plan.prime == allLanes) {
        return plan;
    }

    APInt upper;
    const bool constantUpper = matchPattern(loop.getUpperBound(), m_ConstantInt(&upper));
    if (constantUpper) {
        APInt lower;
        bool knownLower = matchPattern(loop.getLowerBound(), m_ConstantInt(&lower));
        const bool nonempty = knownLower && upper.sgt(lower);
        unsigned phase = nonempty ? static_cast<unsigned>(upper.getLimitedValue() % period) : rotation.lowerPhase;
        plan.drain = getPendingSlots(phase, rotation.producerOffset, rotation.consumerOffset, count, forward);
    } else {
        plan.lowerBound = loop.getLowerBound();
        plan.upperBound = loop.getUpperBound();
    }
    return plan;
}

bool finalizeDynamicSlotPair(SyncOperation& set, SyncOperation& wait, scf::ForOp loop,
                             Operation* setAnchor, Operation* waitAnchor, DominanceInfo& dominance)
{
    const unsigned count = set.slotCount;
    const bool validCounts = count == wait.slotCount && count >= kValue2 && count <= kMaxMultiBufferCount &&
                             set.eventIdNum == static_cast<int>(count) && set.eventIdNum == wait.eventIdNum;
    if (!loop || !validCounts) {
        return false;
    }
    const bool setAvailable = isSlotValueAvailableAtAnchor(set.slotSSAExpr, setAnchor, false, dominance);
    const bool waitAvailable = isSlotValueAvailableAtAnchor(wait.slotSSAExpr, waitAnchor, true, dominance);
    if (!setAvailable || !waitAvailable) {
        return false;
    }
    auto proof = proveEventSlotSelectors(set.slotSSAExpr, wait.slotSSAExpr, loop, count);
    if (!proof) {
        return false;
    }
    const bool forward = setAnchor != waitAnchor && setAnchor->isBeforeInBlock(waitAnchor);
    SlotEventBoundaryMasks plan;
    const bool everyIteration = setAnchor->getBlock() == loop.getBody();
    if (proof->rotation && everyIteration) {
        plan = planRotatingSlots(loop, *proof->rotation, count, forward);
    } else {
        const bool shifted = proof->rotation && proof->rotation->producerOffset != proof->rotation->consumerOffset;
        if (shifted) {
            return false;
        }
        plan.prime = plan.drain = forward ? 0 : (uint32_t{1} << count) - 1;
        if (forward) {
            plan.distance = 0;
        }
    }
    for (auto* sync : {&set, &wait}) {
        sync->hasExplicitSlotProtocol = true;
        sync->slotBoundaryMasks = plan;
        const bool needsBoundary = plan.prime || plan.drain;
        auto policy = needsBoundary ? SyncOperation::BoundaryPolicy::SLOT : SyncOperation::BoundaryPolicy::NONE;
        sync->boundaryPolicy = policy;
    }
    return true;
}

using ReleasePair = std::pair<SyncOperation*, SyncOperation*>;

bool hasSameAccesses(const SyncOperation& a, const SyncOperation& b)
{
    const bool sameRoots = hasSameSyncDepRoots(&a, &b);
    const bool sameSize = a.depMemInfos.size() == b.depMemInfos.size();
    if (!sameRoots || !sameSize) {
        return false;
    }
    return std::is_permutation(a.depMemInfos.begin(), a.depMemInfos.end(), b.depMemInfos.begin());
}

bool isForwardBlockOrder(const SyncIRs& syncIR, const SyncOperation& set, const SyncOperation& wait)
{
    Operation* setAnchor = getSyncAnchor(syncIR, set.GetSyncIRIndex());
    Operation* waitAnchor = getSyncAnchor(syncIR, wait.GetSyncIRIndex());
    return setAnchor && waitAnchor && setAnchor->getBlock() == waitAnchor->getBlock() && setAnchor != waitAnchor &&
           setAnchor->isBeforeInBlock(waitAnchor);
}

bool isLiveInverseStaticForward(
    const SyncOperation& set, const SyncOperation& wait, const SyncOperation& releaseSet,
    const SyncOperation& releaseWait, bool allowForwardDegraded = false)
{
    const bool liveRelease = releaseSet.slotBoundaryMasks && !releaseSet.uselessSync && !releaseWait.uselessSync;
    const bool inversePipes =
        set.GetSrcPipe() == releaseSet.GetDstPipe() && set.GetDstPipe() == releaseSet.GetSrcPipe() &&
        set.GetSrcPipe() == wait.GetSrcPipe() && set.GetDstPipe() == wait.GetDstPipe();
    const bool unprimedForward = allowForwardDegraded
                                     ? (!set.needsLoopCompensation() && !wait.needsLoopCompensation())
                                     : (!set.GetForEndIndex() && !set.hasExplicitSlotProtocol);
    const bool liveStaticForward = unprimedForward && set.compensationOf < 0 && wait.compensationOf < 0 &&
                                   set.eventIdNum == 1 && wait.eventIdNum == 1 && !set.uselessSync &&
                                   !wait.uselessSync && set.GetType() == SyncOperation::TYPE::SET_EVENT &&
                                   wait.GetType() == SyncOperation::TYPE::WAIT_EVENT;
    return liveRelease && inversePipes && liveStaticForward;
}

bool canKeyForwardEvent(const SyncOperation& set, const SyncOperation& wait, const ReleasePair& release)
{
    return isLiveInverseStaticForward(set, wait, *release.first, *release.second) &&
           set.GetSyncIRIndex() < wait.GetSyncIRIndex() &&
           release.second->GetSyncIRIndex() <= set.GetSyncIRIndex() &&
           wait.GetSyncIRIndex() <= release.first->GetSyncIRIndex() && hasSameAccesses(set, *release.first);
}

void degradeReleasePairToStatic(const SyncIRs& syncIR, const ReleasePair& release)
{
    const bool forward = isForwardBlockOrder(syncIR, *release.first, *release.second);
    const auto policy =
        forward ? SyncOperation::BoundaryPolicy::NONE : SyncOperation::BoundaryPolicy::STATIC_PRIME_DRAIN;
    degradeSlotSyncPairToStatic(*release.first, *release.second);
    release.first->boundaryPolicy = policy;
    release.second->boundaryPolicy = policy;
}

bool keyForwardEvent(const SyncIRs& syncIR, SyncOperation& set, SyncOperation& wait, const ReleasePair& release,
                     DominanceInfo& dominance)
{
    const bool inverseStatic = isLiveInverseStaticForward(set, wait, *release.first, *release.second);
    if (!inverseStatic) {
        return false;
    }
    const bool eligible = canKeyForwardEvent(set, wait, release);
    if (!eligible) {
        degradeReleasePairToStatic(syncIR, release);
        return false;
    }
    Operation* setAnchor = getSyncAnchor(syncIR, set.GetSyncIRIndex());
    Operation* waitAnchor = getSyncAnchor(syncIR, wait.GetSyncIRIndex());
    Operation* releaseSetAnchor = getSyncAnchor(syncIR, release.first->GetSyncIRIndex());
    Operation* releaseWaitAnchor = getSyncAnchor(syncIR, release.second->GetSyncIRIndex());
    auto loop = dyn_cast_or_null<scf::ForOp>(getProtocolCarrier(syncIR, *release.first, *release.second));
    Block* domain = releaseSetAnchor ? releaseSetAnchor->getBlock() : nullptr;
    const bool sameDomain = loop && domain && releaseWaitAnchor && releaseWaitAnchor->getBlock() == domain &&
                            loop->isProperAncestor(releaseSetAnchor) && setAnchor && waitAnchor &&
                            setAnchor->getBlock() == domain && waitAnchor->getBlock() == domain &&
                            setAnchor != waitAnchor && setAnchor->isBeforeInBlock(waitAnchor);
    if (!sameDomain) {
        degradeReleasePairToStatic(syncIR, release);
        return false;
    }
    Value producerSlot = release.second->slotSSAExpr;
    Value consumerSlot = release.first->slotSSAExpr;
    const bool setAvailable = isSlotValueAvailableAtAnchor(producerSlot, setAnchor, false, dominance);
    const bool waitAvailable = isSlotValueAvailableAtAnchor(consumerSlot, waitAnchor, true, dominance);
    if (!setAvailable || !waitAvailable) {
        degradeReleasePairToStatic(syncIR, release);
        return false;
    }
    // Match the ready channel to the lane that the reverse event protects.
    // A single ready ID could be raised by the next iteration's other slot.
    set.slotSSAExpr = producerSlot;
    wait.slotSSAExpr = consumerSlot;
    for (auto* sync : {&set, &wait}) {
        sync->SetForEndIndex(release.first->GetForEndIndex());
        sync->slotCount = release.first->slotCount;
        sync->eventIdNum = release.first->eventIdNum;
        sync->hasExplicitSlotProtocol = true;
        SlotEventBoundaryMasks plan;
        plan.distance = 0;
        sync->slotBoundaryMasks = plan;
        sync->boundaryPolicy = SyncOperation::BoundaryPolicy::NONE;
    }
    return true;
}

bool bracketsForward(const SyncIRs& syncIR, const SyncOperation& revSet, const SyncOperation& revWait,
                     const SyncOperation& fwdSet, const SyncOperation& fwdWait, bool cyclicForward)
{
    Operation* revSetAnchor = getSyncAnchor(syncIR, revSet.GetSyncIRIndex());
    Operation* revWaitAnchor = getSyncAnchor(syncIR, revWait.GetSyncIRIndex());
    Operation* fwdSetAnchor = getSyncAnchor(syncIR, fwdSet.GetSyncIRIndex());
    Operation* fwdWaitAnchor = getSyncAnchor(syncIR, fwdWait.GetSyncIRIndex());
    Block* domain = revSetAnchor ? revSetAnchor->getBlock() : nullptr;
    const bool hasAnchors =
        domain && revWaitAnchor && revWaitAnchor->getBlock() == domain && fwdSetAnchor && fwdWaitAnchor;
    if (!hasAnchors) {
        return false;
    }
    Operation* fwdSetOp = domain->findAncestorOpInBlock(*fwdSetAnchor);
    Operation* fwdWaitOp = domain->findAncestorOpInBlock(*fwdWaitAnchor);
    if (!fwdSetOp || !fwdWaitOp) {
        return false;
    }
    const bool waitBefore = revWaitAnchor == fwdSetOp || revWaitAnchor->isBeforeInBlock(fwdSetOp);
    const bool setAfter = fwdWaitOp == revSetAnchor || fwdWaitOp->isBeforeInBlock(revSetAnchor);
    return cyclicForward ? (waitBefore || setAfter) : (waitBefore && setAfter);
}

void revertKeyedForwardToStatic(const ReleasePair& forward)
{
    for (SyncOperation* sync : {forward.first, forward.second}) {
        sync->slotSSAExpr = Value();
        sync->slotCount = 1;
        sync->eventIdNum = 1;
        sync->slotBoundaryMasks.reset();
        sync->hasExplicitSlotProtocol = false;
        sync->boundaryPolicy = SyncOperation::BoundaryPolicy::NONE;
        sync->ClearForEndIndex();
    }
}

bool isEmittedSyncSlot(const SyncIRs& syncIR, unsigned idx, const SyncOperation* op, bool before);

bool hasBracketingStaticReverse(
    const SyncIRs& syncIR, const SyncOperations& operations, const SyncOperation& releaseSet, int carrierIdx,
    const LoopInstanceElement& loopEl, const SyncOperation& fwdSet, const SyncOperation& fwdWait)
{
    for (const auto& pair : operations) {
        const bool isPair = pair.size() == kValue2;
        if (!isPair) {
            continue;
        }
        const auto& set = *pair[0];
        const auto& wait = *pair[1];
        const bool baseStatic = set.eventIdNum == 1 && wait.eventIdNum == 1 && !set.uselessSync && !wait.uselessSync &&
                                set.compensationOf < 0 && wait.compensationOf < 0 &&
                                set.GetType() == SyncOperation::TYPE::SET_EVENT &&
                                wait.GetType() == SyncOperation::TYPE::WAIT_EVENT &&
                                set.GetSrcPipe() == releaseSet.GetSrcPipe() &&
                                set.GetDstPipe() == releaseSet.GetDstPipe() && set.GetSrcPipe() == wait.GetSrcPipe() &&
                                set.GetDstPipe() == wait.GetDstPipe() &&
                                isEmittedSyncSlot(syncIR, set.GetSyncIRIndex(), &set, false) &&
                                isEmittedSyncSlot(syncIR, wait.GetSyncIRIndex(), &wait, true);
        if (!baseStatic) {
            continue;
        }
        const bool forwardRev = isForwardBlockOrder(syncIR, set, wait);
        const bool carriedCover = !forwardRev && set.GetForEndIndex() == carrierIdx &&
                                  wait.GetForEndIndex() == carrierIdx && set.needsLoopCompensation() &&
                                  wait.needsLoopCompensation() &&
                                  bracketsForward(syncIR, set, wait, fwdSet, fwdWait, false);
        const bool inBody = set.GetSyncIRIndex() > loopEl.beginId && wait.GetSyncIRIndex() < loopEl.endId;
        const bool forwardCover = forwardRev && inBody && !set.needsLoopCompensation() &&
                                  !wait.needsLoopCompensation() &&
                                  bracketsForward(syncIR, set, wait, fwdSet, fwdWait, true);
        if (carriedCover || forwardCover) {
            return true;
        }
    }
    return false;
}

bool isPrimedRotatingRelease(const SyncIRs& syncIR, const SyncOperation& set, const SyncOperation& wait,
                             bool& cyclicForward)
{
    const bool hasPrime = set.slotBoundaryMasks && !set.uselessSync && !wait.uselessSync && set.compensationOf < 0 &&
                          wait.compensationOf < 0 && set.GetForEndIndex().has_value() &&
                          set.GetForEndIndex() == wait.GetForEndIndex() &&
                          set.GetType() == SyncOperation::TYPE::SET_EVENT &&
                          wait.GetType() == SyncOperation::TYPE::WAIT_EVENT &&
                          set.GetSrcPipe() == wait.GetSrcPipe() && set.GetDstPipe() == wait.GetDstPipe() &&
                          set.slotBoundaryMasks->prime != 0;
    if (!hasPrime) {
        return false;
    }
    Operation* setAnchor = getSyncAnchor(syncIR, set.GetSyncIRIndex());
    Operation* waitAnchor = getSyncAnchor(syncIR, wait.GetSyncIRIndex());
    const bool sameBlock = setAnchor && waitAnchor && setAnchor->getBlock() == waitAnchor->getBlock();
    if (!sameBlock) {
        return false;
    }
    cyclicForward = setAnchor != waitAnchor && setAnchor->isBeforeInBlock(waitAnchor);
    return cyclicForward || llvm::popcount(set.slotBoundaryMasks->prime) >= kValue2;
}

bool needsDegradeForInverseForward(
    const SyncIRs& syncIR, const SyncOperations& operations, const SyncOperation& releaseSet,
    const SyncOperation& releaseWait)
{
    bool cyclicForward = false;
    if (!isPrimedRotatingRelease(syncIR, releaseSet, releaseWait, cyclicForward)) {
        return false;
    }
    const int carrierIdx = *releaseSet.GetForEndIndex();
    const bool inRange = carrierIdx >= 0 && static_cast<size_t>(carrierIdx) < syncIR.size();
    auto* loopEl = inRange ? dyn_cast<LoopInstanceElement>(syncIR[carrierIdx].get()) : nullptr;
    if (!loopEl) {
        return false;
    }
    constexpr bool kAllowForwardDegraded = true;
    for (const auto& pair : operations) {
        const bool isPair = pair.size() == kValue2;
        if (!isPair) {
            continue;
        }
        const auto& set = *pair[0];
        const auto& wait = *pair[1];
        const unsigned setIdx = set.GetSyncIRIndex();
        const unsigned waitIdx = wait.GetSyncIRIndex();
        const bool inBody = setIdx > loopEl->beginId && setIdx < loopEl->endId && waitIdx > loopEl->beginId &&
                            waitIdx < loopEl->endId;
        const bool bracketedFwd =
            inBody && isLiveInverseStaticForward(set, wait, releaseSet, releaseWait, kAllowForwardDegraded) &&
            setIdx < waitIdx && bracketsForward(syncIR, releaseSet, releaseWait, set, wait, cyclicForward);
        const bool uncovered =
            bracketedFwd && !hasBracketingStaticReverse(syncIR, operations, releaseSet, carrierIdx, *loopEl, set, wait);
        if (uncovered) {
            return true;
        }
    }
    return false;
}

using KeyedForwardMap = DenseMap<SyncOperation*, SmallVector<ReleasePair, kValue2>>;

void revertKeyedForwardsForRelease(SyncOperation* releaseSet, KeyedForwardMap& keyedForwards)
{
    auto keyedIt = keyedForwards.find(releaseSet);
    if (keyedIt == keyedForwards.end()) {
        return;
    }
    for (const ReleasePair& forward : keyedIt->second) {
        revertKeyedForwardToStatic(forward);
    }
    keyedForwards.erase(keyedIt);
}

void degradeReleasesWithUnkeyedInverseForward(
    const SyncIRs& syncIR, SyncOperations& operations, KeyedForwardMap& keyedForwards)
{
    const size_t maxPasses = operations.size();
    for (size_t pass = 0; pass <= maxPasses; ++pass) {
        SmallVector<ReleasePair> toDegrade;
        for (auto& pair : operations) {
            const bool degrade = pair.size() == kValue2 &&
                                 needsDegradeForInverseForward(syncIR, operations, *pair[0], *pair[1]);
            if (degrade) {
                toDegrade.push_back({pair[0].get(), pair[1].get()});
            }
        }
        if (toDegrade.empty()) {
            break;
        }
        for (const ReleasePair& release : toDegrade) {
            degradeReleasePairToStatic(syncIR, release);
            revertKeyedForwardsForRelease(release.first, keyedForwards);
        }
    }
}

void keyMatchingForwardEvents(
    const SyncIRs& syncIR, SyncOperations& operations, DominanceInfo& dominance, KeyedForwardMap& keyedForwards)
{
    DenseMap<std::pair<unsigned, unsigned>, ReleasePair> releasing;
    for (const auto& pair : operations) {
        const bool hasPair = pair.size() == kValue2;
        if (!hasPair) {
            continue;
        }
        auto& set = *pair[0];
        const unsigned count = set.slotCount;
        const bool planned = set.slotBoundaryMasks && count >= kValue2 && count <= kMaxMultiBufferCount;
        const auto allLanes = planned ? (uint32_t{1} << count) - 1 : 0;
        const bool fullyPrimed = planned && set.slotBoundaryMasks->prime == allLanes;
        if (!fullyPrimed || set.uselessSync) {
            continue;
        }
        auto inverse = std::make_pair(pair[1]->GetInitialSyncIRIndex(), set.GetInitialSyncIRIndex());
        releasing.try_emplace(inverse, &set, pair[1].get());
    }
    for (auto& pair : operations) {
        const bool hasPair = pair.size() == kValue2;
        if (!hasPair) {
            continue;
        }
        auto endpoints = std::make_pair(pair[0]->GetInitialSyncIRIndex(), pair[1]->GetInitialSyncIRIndex());
        auto found = releasing.find(endpoints);
        if (found == releasing.end()) {
            continue;
        }
        const bool wasDynamic = found->second.first->slotBoundaryMasks.has_value();
        if (keyForwardEvent(syncIR, *pair[0], *pair[1], found->second, dominance)) {
            keyedForwards[found->second.first].push_back({pair[0].get(), pair[1].get()});
        } else {
            const bool degraded = wasDynamic && !found->second.first->slotBoundaryMasks.has_value();
            if (degraded) {
                revertKeyedForwardsForRelease(found->second.first, keyedForwards);
            }
        }
    }
    degradeReleasesWithUnkeyedInverseForward(syncIR, operations, keyedForwards);
}

struct ForwardAckHop {
    int srcPipe = -1;
    int dstPipe = -1;
    unsigned setIdx = 0;
    unsigned waitIdx = 0;
    Operation* setAnchor = nullptr;
    Operation* waitAnchor = nullptr;
    const SyncOperation* setOp = nullptr;
    const SyncOperation* waitOp = nullptr;
};

struct PipeReachPoint {
    unsigned idx = 0;
    Operation* anchor = nullptr;
    const SyncOperation* op = nullptr;
};

bool isBeforeOrEqualInBlock(Operation* first, Operation* second)
{
    return first && second && first->getBlock() == second->getBlock() &&
           (first == second || first->isBeforeInBlock(second));
}

bool isEmittedSyncSlot(const SyncIRs& syncIR, unsigned idx, const SyncOperation* op, bool before)
{
    const bool invalid = idx >= syncIR.size() || !op;
    if (invalid) {
        return false;
    }
    const auto& element = syncIR[idx];
    if (auto* loop = dyn_cast<LoopInstanceElement>(element.get())) {
        const bool allowed = (loop->getLoopKind() == KindOfLoop::LOOP_BEGIN && before) ||
                             (loop->getLoopKind() == KindOfLoop::LOOP_END && !before);
        if (!allowed) {
            return false;
        }
    } else if (auto* branch = dyn_cast<BranchInstanceElement>(element.get())) {
        const bool allowed = (branch->getBranchKind() == KindOfBranch::IF_BEGIN && before) ||
                             (branch->getBranchKind() == KindOfBranch::IF_END && !before);
        if (!allowed) {
            return false;
        }
    }
    const SyncOps& list = before ? element->pipeBefore : element->pipeAfter;
    return llvm::is_contained(list, op);
}

bool waitReachesSetInBlock(
    const SyncIRs& syncIR, const PipeReachPoint& waitPt, unsigned setIdx, Operation* setAnchor,
    const SyncOperation* setOp)
{
    const bool ordered = isBeforeOrEqualInBlock(waitPt.anchor, setAnchor) && waitPt.idx <= setIdx;
    if (!ordered) {
        return false;
    }
    const bool emitted = isEmittedSyncSlot(syncIR, waitPt.idx, waitPt.op, true) &&
                         isEmittedSyncSlot(syncIR, setIdx, setOp, false);
    return emitted;
}

bool hasSeparatingFullBarrier(
    const SyncIRs& syncIR, const SyncOperations& operations, Block* domain,
    const PipeReachPoint& start, const PipeReachPoint& end)
{
    for (const auto& pair : operations) {
        for (const auto& opPtr : pair) {
            const bool fullBarrier = opPtr && !opPtr->uselessSync && !opPtr->IsAutoSyncTailBarrier() &&
                                     opPtr->GetType() == SyncOperation::TYPE::PIPE_BARRIER &&
                                     opPtr->GetSrcPipe() == PipelineType::PIPE_ALL &&
                                     opPtr->GetDstPipe() == PipelineType::PIPE_ALL;
            if (!fullBarrier) {
                continue;
            }
            const unsigned barIdx = opPtr->GetSyncIRIndex();
            Operation* barAnchor = getSyncAnchor(syncIR, barIdx);
            const bool wrongBlock = !barAnchor || barAnchor->getBlock() != domain;
            if (wrongBlock) {
                continue;
            }
            const bool inBefore = isEmittedSyncSlot(syncIR, barIdx, opPtr.get(), true) && barIdx > start.idx &&
                                  barIdx <= end.idx && start.anchor->isBeforeInBlock(barAnchor) &&
                                  isBeforeOrEqualInBlock(barAnchor, end.anchor);
            const bool inAfter = isEmittedSyncSlot(syncIR, barIdx, opPtr.get(), false) && barIdx >= start.idx &&
                                 barIdx < end.idx && isBeforeOrEqualInBlock(start.anchor, barAnchor) &&
                                 barAnchor->isBeforeInBlock(end.anchor);
            if (inBefore || inAfter) {
                return true;
            }
        }
    }
    return false;
}

bool hasMatchingEqualSlotLane(Value lhs, Value rhs, scf::ForOp loop, unsigned count)
{
    if (!lhs || !rhs) {
        return false;
    }
    if (lhs == rhs) {
        return true;
    }
    if (!loop) {
        return false;
    }
    auto proof = proveEventSlotSelectors(lhs, rhs, loop, count);
    return proof && (!proof->rotation || proof->rotation->producerOffset == proof->rotation->consumerOffset);
}

bool isSymmetricSlotBackPair(const SyncOperation& backSet, const SyncOperation& backWait)
{
    const bool validMasks = backSet.slotBoundaryMasks && backWait.slotBoundaryMasks &&
                            backSet.slotBoundaryMasks->prime == backWait.slotBoundaryMasks->prime &&
                            backSet.slotBoundaryMasks->drain == backWait.slotBoundaryMasks->drain;
    return backSet.boundaryPolicy == SyncOperation::BoundaryPolicy::SLOT &&
           backWait.boundaryPolicy == SyncOperation::BoundaryPolicy::SLOT && validMasks &&
           backSet.slotCount == backWait.slotCount && backSet.slotCount >= kValue2 &&
           backSet.slotCount <= kMaxMultiBufferCount &&
           backSet.eventIdNum == static_cast<int>(backSet.slotCount) &&
           backWait.eventIdNum == backSet.eventIdNum;
}

bool isSameLoopStaticReversePair(const SyncOperation& rSet, const SyncOperation& rWait, std::optional<int> forEnd)
{
    return forEnd.has_value() && !rSet.uselessSync && !rWait.uselessSync &&
           rSet.GetType() == SyncOperation::TYPE::SET_EVENT && rWait.GetType() == SyncOperation::TYPE::WAIT_EVENT &&
           rSet.eventIdNum == 1 && rWait.eventIdNum == 1 &&
           rSet.boundaryPolicy == SyncOperation::BoundaryPolicy::STATIC_PRIME_DRAIN &&
           rWait.boundaryPolicy == SyncOperation::BoundaryPolicy::STATIC_PRIME_DRAIN && rSet.compensationOf < 0 &&
           rWait.compensationOf < 0 && rSet.GetForEndIndex() == forEnd && rWait.GetForEndIndex() == forEnd &&
           rSet.GetSrcPipe() == rWait.GetSrcPipe() && rSet.GetDstPipe() == rWait.GetDstPipe();
}

bool hasEmittedStaticReverseBracket(
    const SyncIRs& syncIR, const SyncOperations& operations, Block* domain, const SyncOperation& backSet,
    const SyncOperation& backWait, const PipeReachPoint& start, const PipeReachPoint& end, const ForwardAckHop& hop)
{
    std::optional<int> forEnd =
        backSet.GetForEndIndex() == backWait.GetForEndIndex() ? backSet.GetForEndIndex() : std::nullopt;
    PipeReachPoint fWaitPt{hop.waitIdx, hop.waitAnchor, hop.waitOp};
    for (const auto& pair : operations) {
        const bool isPair = pair.size() == kValue2;
        if (!isPair || !isSameLoopStaticReversePair(*pair[0], *pair[1], forEnd)) {
            continue;
        }
        const auto& rSet = *pair[0];
        const auto& rWait = *pair[1];
        const unsigned rSetIdx = rSet.GetSyncIRIndex();
        const unsigned rWaitIdx = rWait.GetSyncIRIndex();
        Operation* rSetAnchor = getSyncAnchor(syncIR, rSetIdx);
        Operation* rWaitAnchor = getSyncAnchor(syncIR, rWaitIdx);
        const bool inDomain = rSetAnchor && rWaitAnchor && rSetAnchor->getBlock() == domain &&
                              rWaitAnchor->getBlock() == domain;
        if (!inDomain) {
            continue;
        }
        PipeReachPoint rWaitPt{rWaitIdx, rWaitAnchor, &rWait};
        const bool matchesHop = rSet.GetSrcPipe() == hop.setOp->GetDstPipe() &&
                                rSet.GetDstPipe() == hop.setOp->GetSrcPipe();
        const bool wrapsHop = matchesHop &&
                              waitReachesSetInBlock(syncIR, rWaitPt, hop.setIdx, hop.setAnchor, hop.setOp) &&
                              waitReachesSetInBlock(syncIR, fWaitPt, rSetIdx, rSetAnchor, &rSet);
        const bool matchesBack = rSet.GetSrcPipe() == backSet.GetSrcPipe() && rSet.GetDstPipe() == backSet.GetDstPipe();
        const bool wrapsWindow = matchesBack && rWaitIdx <= start.idx && end.idx <= rSetIdx &&
                                 isBeforeOrEqualInBlock(rWaitAnchor, start.anchor) &&
                                 isBeforeOrEqualInBlock(end.anchor, rSetAnchor) &&
                                 isEmittedSyncSlot(syncIR, rWaitIdx, &rWait, true) &&
                                 isEmittedSyncSlot(syncIR, rSetIdx, &rSet, false);
        if (wrapsHop || wrapsWindow) {
            return true;
        }
    }
    return false;
}

bool isCompatibleForwardAckHop(
    const SyncOperation& fSet, const SyncOperation& fWait, const SyncOperation& backSet,
    const SyncOperation& backWait, scf::ForOp carrierLoop)
{
    const bool liveUnprimed = !fSet.uselessSync && !fWait.uselessSync &&
                              fSet.GetType() == SyncOperation::TYPE::SET_EVENT &&
                              fWait.GetType() == SyncOperation::TYPE::WAIT_EVENT &&
                              fSet.GetSrcPipe() == fWait.GetSrcPipe() && fSet.GetDstPipe() == fWait.GetDstPipe() &&
                              !fSet.needsLoopCompensation() && !fWait.needsLoopCompensation() &&
                              fSet.compensationOf < 0 && fWait.compensationOf < 0;
    if (!liveUnprimed) {
        return false;
    }
    const bool backIsStatic = backSet.boundaryPolicy == SyncOperation::BoundaryPolicy::STATIC_PRIME_DRAIN &&
                              backWait.boundaryPolicy == SyncOperation::BoundaryPolicy::STATIC_PRIME_DRAIN &&
                              backSet.eventIdNum == 1 && backWait.eventIdNum == 1;
    const bool backIsSlot = isSymmetricSlotBackPair(backSet, backWait);
    if (!backIsStatic && !backIsSlot) {
        return false;
    }
    if (fSet.eventIdNum == 1 && fWait.eventIdNum == 1) {
        return true;
    }
    const bool sameArity = backIsSlot && fSet.slotCount == backSet.slotCount && fWait.slotCount == backSet.slotCount &&
                           fSet.eventIdNum == backSet.eventIdNum && fWait.eventIdNum == backSet.eventIdNum;
    if (!sameArity) {
        return false;
    }
    const unsigned count = backSet.slotCount;
    const bool bothEqual = hasMatchingEqualSlotLane(backSet.slotSSAExpr, backWait.slotSSAExpr, carrierLoop, count) &&
                           hasMatchingEqualSlotLane(fSet.slotSSAExpr, fWait.slotSSAExpr, carrierLoop, count);
    if (!bothEqual) {
        return false;
    }
    if (fSet.slotSSAExpr == backWait.slotSSAExpr) {
        return true;
    }
    return carrierLoop && proveEventSlotSelectors(fSet.slotSSAExpr, backWait.slotSSAExpr, carrierLoop, count);
}

llvm::SmallVector<ForwardAckHop> collectForwardAckHops(
    const SyncIRs& syncIR, const SyncOperations& operations, Block* domain, const SyncOperation& backSet,
    const SyncOperation& backWait, const PipeReachPoint& start, const PipeReachPoint& end)
{
    llvm::SmallVector<ForwardAckHop> hops;
    Operation* carrier = getProtocolCarrier(syncIR, backSet, backWait);
    auto carrierLoop = dyn_cast_or_null<scf::ForOp>(carrier);
    const bool backIsSlot = isSymmetricSlotBackPair(backSet, backWait);
    for (const auto& pair : operations) {
        const bool isPair = pair.size() == kValue2;
        if (!isPair || !isCompatibleForwardAckHop(*pair[0], *pair[1], backSet, backWait, carrierLoop)) {
            continue;
        }
        const auto& fSet = *pair[0];
        const auto& fWait = *pair[1];
        const unsigned fSetIdx = fSet.GetSyncIRIndex();
        const unsigned fWaitIdx = fWait.GetSyncIRIndex();
        Operation* fSetAnchor = getSyncAnchor(syncIR, fSetIdx);
        Operation* fWaitAnchor = getSyncAnchor(syncIR, fWaitIdx);
        PipeReachPoint waitPt{fWaitIdx, fWaitAnchor, &fWait};
        const bool inBlock = fSetIdx < fWaitIdx && fSetAnchor && fWaitAnchor && fSetAnchor->getBlock() == domain &&
                             fWaitAnchor->getBlock() == domain && fSetAnchor->isBeforeInBlock(fWaitAnchor);
        const bool inWindow = inBlock && waitReachesSetInBlock(syncIR, start, fSetIdx, fSetAnchor, &fSet) &&
                              waitReachesSetInBlock(syncIR, waitPt, end.idx, end.anchor, end.op);
        if (!inWindow) {
            continue;
        }
        ForwardAckHop hop{static_cast<int>(fSet.GetSrcPipe()), static_cast<int>(fSet.GetDstPipe()), fSetIdx, fWaitIdx,
                          fSetAnchor, fWaitAnchor, &fSet, &fWait};
        if (backIsSlot && fSet.eventIdNum == 1) {
            const bool bracketed = hasEmittedStaticReverseBracket(
                syncIR, operations, domain, backSet, backWait, start, end, hop);
            if (!bracketed) {
                continue;
            }
        }
        hops.push_back(hop);
    }
    return hops;
}

bool canReachTargetPipe(
    const SyncIRs& syncIR, llvm::ArrayRef<ForwardAckHop> hops, int startPipe, int targetPipe,
    const PipeReachPoint& start)
{
    DenseMap<int, PipeReachPoint> earliest;
    earliest.try_emplace(startPipe, start);
    bool changed = true;
    while (changed) {
        changed = false;
        for (const ForwardAckHop& hop : hops) {
            auto srcIt = earliest.find(hop.srcPipe);
            if (srcIt == earliest.end()) {
                continue;
            }
            const bool canStep = waitReachesSetInBlock(syncIR, srcIt->second, hop.setIdx, hop.setAnchor, hop.setOp);
            if (!canStep) {
                continue;
            }
            PipeReachPoint nextPt{hop.waitIdx, hop.waitAnchor, hop.waitOp};
            auto [dstIt, inserted] = earliest.try_emplace(hop.dstPipe, nextPt);
            if (inserted || hop.waitIdx < dstIt->second.idx) {
                dstIt->second = nextPt;
                changed = true;
            }
        }
    }
    return earliest.contains(targetPipe);
}

SmallVector<ReleasePair> collectUnackedPrimedSlotPairs(const SyncIRs& syncIR, SyncOperations& operations)
{
    SmallVector<ReleasePair> toBarrier;
    for (auto& pair : operations) {
        const bool isPair = pair.size() == kValue2;
        if (!isPair) {
            continue;
        }
        auto& set = *pair[0];
        auto& wait = *pair[1];
        const bool unacked = isFullyPrimedExplicitSlotPair(set, wait) &&
                             !hasSameIterationForwardAck(syncIR, operations, set, wait);
        if (unacked) {
            toBarrier.push_back({&set, &wait});
        }
    }
    return toBarrier;
}

LogicalResult degradeUnackedPrimedSlotPairs(
    SyncIRs& syncIR, SyncOperations& operations, KeyedForwardMap& keyedForwards, func::FuncOp func)
{
    const size_t maxPasses = operations.size();
    for (size_t pass = 0; pass <= maxPasses; ++pass) {
        SmallVector<ReleasePair> toBarrier = collectUnackedPrimedSlotPairs(syncIR, operations);
        if (toBarrier.empty()) {
            break;
        }
        for (const ReleasePair& item : toBarrier) {
            const bool slotKeyed = isSlotKeyedSync(item.first) || isSlotKeyedSync(item.second);
            if (slotKeyed) {
                degradeSlotSyncPairToStatic(*item.first, *item.second);
                revertKeyedForwardsForRelease(item.first, keyedForwards);
            }
            if (failed(replaceStaticProtocolWithBarrier(syncIR, *item.first, *item.second, func))) {
                return failure();
            }
        }
    }
    return success();
}

} // namespace

LogicalResult mlir::pto::enforcePrimedSlotForwardAcks(
    SyncIRs& syncIR, SyncOperations& syncOperations, func::FuncOp func)
{
    KeyedForwardMap emptyKeyed;
    return degradeUnackedPrimedSlotPairs(syncIR, syncOperations, emptyKeyed, func);
}

// A conditional handshake is unconditional at the join only when both
// arms acknowledge the same direction inside the release bracket.
static bool bothArmsAcknowledge(const SyncIRs& ir, const SyncOperations& operations, Block* domain,
                                const SyncOperation& backSet, const SyncOperation& backWait)
{
    DenseMap<Operation*, Block*> seen;
    for (const auto& pair : operations) {
        const bool staticPair = pair.size() == kValue2 && pair[0]->isStaticEvent() && pair[1]->isStaticEvent();
        if (!staticPair) {
            continue;
        }
        auto& set = *pair[0];
        auto& wait = *pair[1];
        unsigned s = set.GetSyncIRIndex();
        unsigned w = wait.GetSyncIRIndex();
        const bool inverse = set.GetSrcPipe() == backSet.GetDstPipe() && set.GetDstPipe() == backSet.GetSrcPipe();
        const bool inside = backWait.GetSyncIRIndex() < s && s < w && w < backSet.GetSyncIRIndex();
        if (!inverse || !inside || set.needsLoopCompensation()) {
            continue;
        }
        auto* src = getSyncAnchor(ir, s);
        auto* dst = getSyncAnchor(ir, w);
        auto branch = dyn_cast_or_null<scf::IfOp>(src ? src->getParentOp() : nullptr);
        const bool local = branch && branch->getBlock() == domain && dst && dst->getBlock() == src->getBlock();
        const bool emitted = isEmittedSyncSlot(ir, s, &set, false) && isEmittedSyncSlot(ir, w, &wait, true);
        if (!local || !emitted) {
            continue;
        }
        auto [it, inserted] = seen.try_emplace(branch.getOperation(), src->getBlock());
        if (!inserted && it->second != src->getBlock()) {
            return true;
        }
    }
    return false;
}

static LogicalResult enforceStaticForwardAck(SyncIRs& ir, const SyncOperations& operations,
                                             SyncOperation& set, SyncOperation& wait, func::FuncOp func)
{
    if (hasSameIterationForwardAck(ir, operations, set, wait)) {
        return success();
    }
    // A reader can precede the overwrite in static order. Its release
    // wait may then sit *after* the forward signal. Extend the
    // bracket to that signal, so re-setting the release bit causally
    // follows consumption of the previous bit on every trip.
    auto* anchor = getSyncAnchor(ir, wait.GetSyncIRIndex());
    if (!anchor) {
        return replaceStaticProtocolWithBarrier(ir, set, wait, func);
    }
    Block* domain = getSyncExecutionBlock(anchor);
    std::optional<unsigned> latest;
    for (const auto& pair : operations) {
        const bool isPair = pair.size() == kValue2;
        if (!isPair) {
            continue;
        }
        const auto& ready = *pair[0];
        const auto& use = *pair[1];
        const bool inverse = ready.GetSrcPipe() == set.GetDstPipe() && ready.GetDstPipe() == set.GetSrcPipe();
        if (!inverse || !isCompatibleForwardAckHop(ready, use, set, wait, {})) {
            continue;
        }
        unsigned s = ready.GetSyncIRIndex();
        unsigned w = use.GetSyncIRIndex();
        // The flattened order is also valid through a single-block
        // fusion region. Exclude optional branches and nested loops.
        const bool ordered = s < w && w <= set.GetSyncIRIndex() && isa<CompoundInstanceElement>(ir[s].get());
        const bool emitted = ordered && isEmittedSyncSlot(ir, s, &ready, false) && isEmittedSyncSlot(ir, w, &use, true);
        if (!emitted) {
            continue;
        }
        Operation* producer = getSyncAnchor(ir, s);
        Operation* reader = getSyncAnchor(ir, w);
        const bool inDomain = producer && reader && getSyncExecutionBlock(producer) == domain &&
                              getSyncExecutionBlock(reader) == domain;
        if (inDomain) {
            latest = std::max(s, latest.value_or(0));
        }
    }
    if (!latest) {
        // In particular, a forward handshake in just one arm cannot
        // acknowledge an unconditional release on the other arm.
        return replaceStaticProtocolWithBarrier(ir, set, wait, func);
    }
    if (*latest < wait.GetSyncIRIndex()) {
        detachSync(ir, wait);
        wait.SetSyncIRIndex(*latest);
        ir[*latest]->pipeBefore.push_back(&wait);
    }
    return success();
}

bool mlir::pto::needsDegradeForUnkeyedInverseForward(
    const SyncIRs& syncIR, const SyncOperations& operations, const SyncOperation& set, const SyncOperation& wait)
{
    return needsDegradeForInverseForward(syncIR, operations, set, wait);
}

bool mlir::pto::isFullyPrimedExplicitSlotPair(const SyncOperation& set, const SyncOperation& wait)
{
    const bool liveExplicit = set.hasExplicitSlotProtocol && wait.hasExplicitSlotProtocol && !set.uselessSync &&
                              !wait.uselessSync && set.GetType() == SyncOperation::TYPE::SET_EVENT &&
                              wait.GetType() == SyncOperation::TYPE::WAIT_EVENT && set.compensationOf < 0 &&
                              wait.compensationOf < 0 && set.boundaryPolicy == wait.boundaryPolicy;
    if (!liveExplicit) {
        return false;
    }
    if (set.boundaryPolicy == SyncOperation::BoundaryPolicy::STATIC_PRIME_DRAIN) {
        return set.eventIdNum == 1 && wait.eventIdNum == 1;
    }
    return isSymmetricSlotBackPair(set, wait) && set.slotBoundaryMasks->prime == (uint32_t{1} << set.slotCount) - 1;
}

bool mlir::pto::hasSameIterationForwardAck(
    const SyncIRs& syncIR, const SyncOperations& operations, const SyncOperation& backSet,
    const SyncOperation& backWait)
{
    const bool samePipes = backSet.GetSrcPipe() == backWait.GetSrcPipe() &&
                           backSet.GetDstPipe() == backWait.GetDstPipe();
    const int targetPipe = static_cast<int>(backSet.GetSrcPipe());
    const int startPipe = static_cast<int>(backSet.GetDstPipe());
    if (!samePipes || targetPipe == startPipe) {
        return false;
    }
    const unsigned startIdx = backWait.GetSyncIRIndex();
    const unsigned endIdx = backSet.GetSyncIRIndex();
    Operation* startAnchor = getSyncAnchor(syncIR, startIdx);
    Operation* endAnchor = getSyncAnchor(syncIR, endIdx);
    Block* domain = startAnchor ? startAnchor->getBlock() : nullptr;
    const bool emittedEndpoints = isEmittedSyncSlot(syncIR, startIdx, &backWait, true) &&
                                  isEmittedSyncSlot(syncIR, endIdx, &backSet, false);
    const bool validSpan = domain && emittedEndpoints && isBeforeOrEqualInBlock(startAnchor, endAnchor);
    if (!validSpan) {
        return false;
    }
    PipeReachPoint start{startIdx, startAnchor, &backWait};
    PipeReachPoint end{endIdx, endAnchor, &backSet};
    if (hasSeparatingFullBarrier(syncIR, operations, domain, start, end)) {
        return true;
    }
    auto hops = collectForwardAckHops(syncIR, operations, domain, backSet, backWait, start, end);
    if (canReachTargetPipe(syncIR, hops, startPipe, targetPipe, start)) {
        return true;
    }
    return backSet.isStaticEvent() && !backSet.hasExplicitSlotProtocol &&
           bothArmsAcknowledge(syncIR, operations, domain, backSet, backWait);
}

std::optional<uint64_t> mlir::pto::getSyncTripCount(Operation *op)
{
    auto loop = dyn_cast_or_null<scf::ForOp>(op);
    APInt lower, upper, step;
    if (!loop ||
        !matchPattern(loop.getLowerBound(), m_ConstantInt(&lower)) ||
        !matchPattern(loop.getUpperBound(), m_ConstantInt(&upper)) ||
        !matchPattern(loop.getStep(), m_ConstantInt(&step)) || !step.isStrictlyPositive()) {
        return std::nullopt;
    }
    if (lower.sge(upper)) {
        return 0;
    }
    // The positive span fits the unsigned width even for opposite-signed
    // bounds. Avoid adding step - 1 to the span before division.
    return ((upper - lower - 1).udiv(step) + 1).tryZExtValue();
}

bool SyncOperation::hasTPopDependency() const
{
    return llvm::any_of(depMemInfos, [](const BaseMemInfo* info) { return info && info->tpop.pop; });
}

bool SyncOperation::isStaticEvent() const
{
    const bool event = type_ == TYPE::SET_EVENT || type_ == TYPE::WAIT_EVENT;
    return event && !uselessSync && eventIdNum == 1 && mechanism_ == MECHANISM::EVENT &&
           compensationOf < 0 && !slotBoundaryMasks;
}

namespace {

bool isForwardEvent(const SyncOperation& op)
{
    return op.isStaticEvent() && !op.needsLoopCompensation();
}

// A wait completes on the destination pipe. Propagate that fact through
// unconditional handshakes. A carried signal can reach a wait only across
// the backedge of its own loop, never earlier in the same iteration.
class StaticEventReach {
public:
    StaticEventReach(Block* domain, PipelineType src, PipelineType dst) : block(domain), target(src)
    {
        reached.insert(static_cast<unsigned>(dst));
    }

    // Visit a suffix starting just after a wait, or the next trip's
    // prefix ending just before a set. At an equal anchor waits precede sets.
    unsigned scan(const SyncIRs& ir, unsigned begin, unsigned end, bool prefix = false)
    {
        for (unsigned i = begin; i < end; ++i) {
            auto* op = getSyncAnchor(ir, i);
            const bool local = op && getSyncExecutionBlock(op) == block;
            if (!local) {
                continue;
            }
            if (prefix || i > begin) {
                for (const auto* wait : ir[i]->pipeBefore) {
                    if (consume(*wait, prefix)) {
                        return i;
                    }
                }
            }
            for (const auto* set : ir[i]->pipeAfter) {
                const bool signal = set->isStaticEvent() && set->isSyncSetType() &&
                                    reached.contains(static_cast<unsigned>(set->GetActualSrcPipe()));
                if (signal && !set->needsLoopCompensation()) {
                    signals.insert(set->GetSyncIndex());
                } else if (signal && set->GetForEndIndex() == static_cast<int>(end) && !prefix) {
                    carried.insert(set->GetSyncIndex());
                }
            }
        }
        return end;
    }

private:
    bool consume(const SyncOperation& wait, bool prefix)
    {
        const bool barrier = !wait.uselessSync && wait.isBarrierType() && wait.GetSrcPipe() == PipelineType::PIPE_ALL;
        if (barrier) {
            return true;
        }
        const bool returned = wait.needsLoopCompensation() ? prefix && carried.contains(wait.GetSyncIndex())
                                                           : signals.contains(wait.GetSyncIndex());
        const bool consumed = returned && wait.isStaticEvent() && wait.isSyncWaitType();
        if (consumed) {
            reached.insert(static_cast<unsigned>(wait.GetActualDstPipe()));
            return wait.GetActualDstPipe() == target;
        }
        return false;
    }

    Block* block;
    PipelineType target;
    llvm::SmallDenseSet<unsigned> reached;
    llvm::SmallDenseSet<unsigned> signals;
    llvm::SmallDenseSet<unsigned> carried;
};

// A single reverse handshake per execution block and direction suffices.
// Keep independent return paths when they already cover every flag.
struct ReadySpan {
    PipelineType src;
    PipelineType dst;
    Block* block;
    unsigned first;
    unsigned last;
    unsigned earliestAck;
    SmallVector<unsigned> unacked;
};

using ReadySpans = SmallVector<ReadySpan>;

void includeReady(ReadySpans& spans, const SyncIRs& ir, const LoopInstanceElement& loop,
                  const SyncOperation& set, Block* block, unsigned first, unsigned last, unsigned waitIndex)
{
    auto src = set.GetActualSrcPipe();
    auto dst = set.GetActualDstPipe();
    auto it = llvm::find_if(spans, [&](const ReadySpan& span) {
        return span.src == src && span.dst == dst && span.block == block;
    });
    if (it == spans.end()) {
        spans.push_back({src, dst, block, first, last, loop.endId, {}});
        it = std::prev(spans.end());
    }
    it->first = std::min(it->first, first);
    it->last = std::max(it->last, last);
    // A conditional site can release its ID inside the arm. Its local
    // return is invisible when scanning from the unconditional join.
    if (waitIndex < last) {
        it->earliestAck = std::min(it->earliestAck, last);
    }
    StaticEventReach reach(block, src, dst);
    unsigned ack = reach.scan(ir, last, loop.endId);
    if (ack < loop.endId) {
        it->earliestAck = std::min(it->earliestAck, ack);
        return;
    }
    // If an earlier flag may share this ID, guard the first possible
    // set of the next trip. Otherwise only this set can reuse its ID.
    unsigned limit = (it->earliestAck <= first ? it->first : first) + 1;
    const unsigned returned = reach.scan(ir, loop.beginId + 1, limit, true);
    if (returned == limit) {
        it->unacked.push_back(set.GetSyncIndex());
    }
}

// Project conditional endpoints onto the outer structured operation. The
// enclosing block executes once per trip, even when the arm is skipped.
// A nested repeating loop owns its own handshake.
ReadySpans collectReadySpans(const SyncIRs& ir, const SyncOperations& operations, const LoopInstanceElement& loop)
{
    ReadySpans spans;
    llvm::DenseMap<unsigned, unsigned> starts;
    unsigned first = 0;
    unsigned last = 0;
    for (unsigned i = loop.beginId + 1; i < loop.endId; ++i) {
        auto* inner = dyn_cast<LoopInstanceElement>(ir[i].get());
        const bool beginsLoop = inner && inner->getLoopKind() == KindOfLoop::LOOP_BEGIN;
        if (i > last) {
            first = last = i;
            if (auto* branch = dyn_cast<BranchInstanceElement>(ir[i].get())) {
                first = branch->beginId;
                last = branch->endId;
            } else if (inner) {
                first = inner->beginId;
                last = inner->endId;
            }
        }
        starts[i] = first;
        auto* anchor = getSyncAnchor(ir, first);
        for (auto* wait : ir[i]->pipeBefore) {
            const bool forward = isForwardEvent(*wait) && wait->isSyncWaitType();
            if (!anchor || !forward) {
                continue;
            }
            const auto& pair = operations[wait->GetSyncIndex()];
            const bool simplePair = pair.size() == kValue2 && isForwardEvent(*pair.front());
            if (!simplePair) {
                continue;
            }
            const auto& set = *pair.front();
            unsigned s = set.GetSyncIRIndex();
            const bool inside = s > loop.beginId && s < i && starts.count(s) && isEmittedSyncSlot(ir, s, &set, false);
            if (!inside) {
                continue;
            }
            includeReady(spans, ir, loop, set, getSyncExecutionBlock(anchor), starts.lookup(s), last, i);
        }
        const bool skipBody = beginsLoop && getSyncTripCount(inner->elementOp).value_or(kValue2) != 1;
        if (skipBody) {
            i = inner->endId - 1;
        }
    }
    return spans;
}

ReleasePair findStaticRelease(const SyncIRs& ir, const SyncOperations& operations, const LoopInstanceElement& loop,
                              const ReadySpan& span)
{
    for (const auto& pair : operations) {
        const bool isPair = pair.size() == kValue2;
        if (!isPair || !isSameLoopStaticReversePair(*pair[0], *pair[1], loop.endId)) {
            continue;
        }
        auto& set = *pair[0];
        auto& wait = *pair[1];
        auto* s = getSyncAnchor(ir, set.GetSyncIRIndex());
        auto* w = getSyncAnchor(ir, wait.GetSyncIRIndex());
        const bool local = s && w && getSyncExecutionBlock(s) == span.block && getSyncExecutionBlock(w) == span.block;
        const bool inverse = set.GetActualSrcPipe() == span.dst && set.GetActualDstPipe() == span.src;
        if (local && inverse && !set.hasExplicitSlotProtocol) {
            return {&set, &wait};
        }
    }
    return {};
}

void completeReturnPath(SyncIRs& ir, SyncOperations& operations, const LoopInstanceElement& loop, const ReadySpan& span)
{
    if (span.unacked.empty()) {
        return;
    }
    auto [set, wait] = findStaticRelease(ir, operations, loop, span);
    if (set) {
        detachSync(ir, *set);
        detachSync(ir, *wait);
        wait->SetSyncIRIndex(std::min(wait->GetSyncIRIndex(), span.first));
        set->SetSyncIRIndex(std::max(set->GetSyncIRIndex(), span.last));
    } else {
        // This pair protects an event bit. It is independent of aliasing
        // and must not manufacture a memory witness for the WAR oracle.
        auto signal = std::make_unique<SyncOperation>(
            SyncOperation::TYPE::SET_EVENT, span.dst, span.src, operations.size(), span.last, loop.endId);
        auto consume = signal->GetMatchSync(span.first);
        set = signal.get();
        wait = consume.get();
        auto& pair = operations.emplace_back();
        pair.push_back(std::move(signal));
        pair.push_back(std::move(consume));
    }
    ir[wait->GetSyncIRIndex()]->pipeBefore.push_back(wait);
    ir[set->GetSyncIRIndex()]->pipeAfter.push_back(set);
}

bool isRepeatingLoopEnd(const LoopInstanceElement* loop)
{
    return loop && loop->getLoopKind() == KindOfLoop::LOOP_END &&
           getSyncTripCount(loop->elementOp).value_or(kValue2) > 1;
}

} // namespace

llvm::DenseSet<unsigned> mlir::pto::findUnacknowledgedLoopEvents(const SyncIRs& ir, const SyncOperations& operations)
{
    llvm::DenseSet<unsigned> result;
    for (const auto& node : ir) {
        auto* loop = dyn_cast<LoopInstanceElement>(node.get());
        if (!isRepeatingLoopEnd(loop)) {
            continue;
        }
        for (const auto& span : collectReadySpans(ir, operations, *loop)) {
            result.insert(span.unacked.begin(), span.unacked.end());
        }
    }
    return result;
}

LogicalResult mlir::pto::finalizeStaticEventProtocols(SyncIRs& ir, SyncOperations& operations, func::FuncOp func)
{
    for (const auto& node : ir) {
        auto* loop = dyn_cast<LoopInstanceElement>(node.get());
        if (!isRepeatingLoopEnd(loop)) {
            continue;
        }
        for (const auto& span : collectReadySpans(ir, operations, *loop)) {
            completeReturnPath(ir, operations, *loop, span);
        }
    }
    // The reverse flag is itself primed. It needs a same-trip return
    // before the next set, even when the carried edge came from a WAR.
    for (auto& pair : operations) {
        const bool primed = pair.size() == kValue2 && pair.front()->isStaticEvent() &&
                            pair.front()->needsLoopCompensation() && !pair.front()->hasExplicitSlotProtocol;
        if (primed && failed(enforceStaticForwardAck(ir, operations, *pair.front(), *pair.back(), func))) {
            return failure();
        }
    }
    return success();
}

unsigned mlir::pto::getForwardEventLifetimeEnd(const SyncIRs& syncIR, const SyncOperation& wait)
{
    const unsigned index = wait.GetSyncIRIndex();
    const bool inRange = index < syncIR.size();
    const bool eventWait = wait.GetType() == SyncOperation::TYPE::WAIT_EVENT;
    if (!inRange || !eventWait) {
        return index;
    }
    if (isForwardEvent(wait)) {
        Operation* anchor = getSyncAnchor(syncIR, index);
        Block* block = anchor ? getSyncExecutionBlock(anchor) : nullptr;
        StaticEventReach reach(block, wait.GetActualSrcPipe(), wait.GetActualDstPipe());
        return reach.scan(syncIR, index, syncIR.size());
    }
    auto* loop = dyn_cast<LoopInstanceElement>(syncIR[index].get());
    const bool sharedEntry = loop && loop->getLoopKind() == KindOfLoop::LOOP_BEGIN;
    // An entry prime can use the same marker, while the hoisted wait still runs on the other pipe.
    return sharedEntry ? index + 1 : index;
}

LogicalResult mlir::pto::finalizeSlotSyncProtocols(SyncIRs& syncIR, SyncOperations& syncOperations, func::FuncOp func)
{
    DominanceInfo dominance(func);
    for (auto& pair : syncOperations) {
        const bool hasPair = pair.size() == kValue2;
        if (!hasPair) {
            continue;
        }
        auto& set = *pair[0];
        auto& wait = *pair[1];
        const bool slotKeyed = isSlotKeyedSync(&set) || isSlotKeyedSync(&wait);
        const bool affected = (set.hasExplicitSlotProtocol || slotKeyed) && !set.uselessSync && !wait.uselessSync &&
                              set.isSyncSetType() && wait.isSyncWaitType() && set.compensationOf < 0;
        if (!affected) {
            continue;
        }
        Operation* carrier = getProtocolCarrier(syncIR, set, wait);
        Operation* setAnchor = getSyncAnchor(syncIR, set.GetSyncIRIndex());
        Operation* waitAnchor = getSyncAnchor(syncIR, wait.GetSyncIRIndex());
        const bool sameDomain = carrier && setAnchor && waitAnchor && setAnchor->getBlock() == waitAnchor->getBlock() &&
                                carrier->isProperAncestor(setAnchor) && carrier->isProperAncestor(waitAnchor);
        if (slotKeyed) {
            auto loop = dyn_cast_or_null<scf::ForOp>(carrier);
            const bool planned =
                sameDomain && finalizeDynamicSlotPair(set, wait, loop, setAnchor, waitAnchor, dominance);
            if (planned) {
                continue;
            }
            degradeSlotSyncPairToStatic(set, wait);
        }
        if (!sameDomain) {
            if (failed(replaceStaticProtocolWithBarrier(syncIR, set, wait, func))) {
                return failure();
            }
            continue;
        }
        bool forward = setAnchor != waitAnchor && setAnchor->isBeforeInBlock(waitAnchor);
        auto policy = forward ? SyncOperation::BoundaryPolicy::NONE : SyncOperation::BoundaryPolicy::STATIC_PRIME_DRAIN;
        set.boundaryPolicy = policy;
        wait.boundaryPolicy = policy;
    }
    KeyedForwardMap keyedForwards;
    keyMatchingForwardEvents(syncIR, syncOperations, dominance, keyedForwards);
    return degradeUnackedPrimedSlotPairs(syncIR, syncOperations, keyedForwards, func);
}

bool SyncOperation::operator==(const SyncOperation &other) const {
  if (this->GetDstPipe() == other.GetDstPipe()) {
    if (this->GetSrcPipe() == other.GetSrcPipe()) {
      if (this->GetType() == other.GetType()) {
        return this->GetEventIDs().empty() && other.GetEventIDs().empty();
      }
    }
  }
  return false;
}

std::string SyncOperation::TypeName(SyncOperation::TYPE t) {
  static std::map<TYPE, std::string> typeNameMap = {
      {TYPE::SET_EVENT, "set_flag"},
      {TYPE::WAIT_EVENT, "wait_flag"},
      {TYPE::PIPE_BARRIER, "pipe_barrier"},
      // 保留这些名称以防将来需要扩展
      {TYPE::PIPE_BARRIER_CUBE, "pipe_barrier_cube"},
      {TYPE::PIPE_BARRIER_VECTOR, "pipe_barrier_vector"},
      {TYPE::SYNC_BLOCK_SET, "sync_block_set"},
      {TYPE::SYNC_BLOCK_WAIT, "sync_block_wait"},
      {TYPE::SYNC_BLOCK_ALL, "sync_block_all"}};
  auto typeIt = typeNameMap.find(t);
  if (typeIt != typeNameMap.cend()) {
    return typeIt->second;
  }
  llvm_unreachable("Not supported sync type");
  return "";
}

SyncOperation::MECHANISM SyncOperation::DefaultMechanismFor(SyncOperation::TYPE t) {
  switch (t) {
  case TYPE::SET_EVENT:
  case TYPE::WAIT_EVENT:
    return MECHANISM::EVENT;
  case TYPE::PIPE_BARRIER:
  case TYPE::PIPE_BARRIER_CUBE:
  case TYPE::PIPE_BARRIER_VECTOR:
    return MECHANISM::BARRIER;
  case TYPE::SYNC_BLOCK_SET:
  case TYPE::SYNC_BLOCK_WAIT:
  case TYPE::SYNC_BLOCK_ALL:
    return MECHANISM::BLOCK;
  }
  llvm_unreachable("Not supported sync type");
  return MECHANISM::EVENT;
}

std::string SyncOperation::MechanismName(SyncOperation::MECHANISM m) {
  switch (m) {
  case MECHANISM::EVENT:
    return "event";
  case MECHANISM::BUFID:
    return "bufid";
  case MECHANISM::BARRIER:
    return "barrier";
  case MECHANISM::BLOCK:
    return "block";
  }
  llvm_unreachable("Not supported sync mechanism");
  return "";
}

std::string SyncOperation::GetCoreTypeName(TCoreType t) const {
  static std::map<TCoreType, std::string> coreTypeNameMap = {
      {TCoreType::CUBE, "CUBE"},
      {TCoreType::VECTOR, "VECTOR"},
      {TCoreType::CUBE_OR_VECTOR, "CUBE_OR_VECTOR"},
      {TCoreType::CUBE_AND_VECTOR, "CUBE_AND_VECTOR"}};
  auto typeIt = coreTypeNameMap.find(t);
  if (typeIt != coreTypeNameMap.cend()) {
    return typeIt->second;
  }
  llvm_unreachable("Not supported sync type");
  return "";
}

std::unique_ptr<SyncOperation> SyncOperation::GetMatchSync(unsigned index) const
{
    TYPE newType{TYPE::PIPE_BARRIER};
    static std::map<TYPE, TYPE> syncPair = {
        {TYPE::SET_EVENT, TYPE::WAIT_EVENT},           {TYPE::WAIT_EVENT, TYPE::SET_EVENT},
        {TYPE::PIPE_BARRIER, TYPE::PIPE_BARRIER},      {TYPE::SYNC_BLOCK_SET, TYPE::SYNC_BLOCK_WAIT},
        {TYPE::SYNC_BLOCK_WAIT, TYPE::SYNC_BLOCK_SET}, {TYPE::SYNC_BLOCK_ALL, TYPE::SYNC_BLOCK_ALL},
    };
    auto syncIt = syncPair.find(this->type_);
    if (syncIt != syncPair.cend()) {
        newType = syncIt->second;
    }

    auto res = std::make_unique<SyncOperation>(
        newType, this->srcPipe_, this->dstPipe_, kSyncIndex_, index, this->forEndIndex_);
    // The matched half must sit in the SAME resource class -- a BUFID set with an
    // EVENT wait is not a pair, it is two unrelated syncs. The constructor derived
    // a default from `newType`, which is right for EVENT/BARRIER/BLOCK and WRONG
    // for BUFID (not derivable from TYPE), so it must be propagated explicitly.
    res->mechanism_ = this->mechanism_;
    res->eventIds = this->eventIds;
    res->depRootBuffers = this->depRootBuffers;
    res->depMemInfos = this->depMemInfos;
    res->eventIdNum = this->eventIdNum;
    res->isCompensation = this->isCompensation;
    res->compensationOf = this->compensationOf;
    res->autoSyncTailBarrier = this->autoSyncTailBarrier;
    res->SetDepSyncIRIndex(this->GetDepSyncIRIndex());
    // Slot info: propagate as a default; callers that know the matched side's
    // slot SSA (e.g. wait-side gets the consumer slot rather than the
    // producer slot) overwrite after GetMatchSync.
    res->slotSSAExpr = this->slotSSAExpr;
    res->slotCount = this->slotCount;
    res->slotBoundaryMasks = this->slotBoundaryMasks;
    res->boundaryPolicy = this->boundaryPolicy;
    res->hasExplicitSlotProtocol = this->hasExplicitSlotProtocol;
    res->originalWaitSyncIRIndex = this->originalWaitSyncIRIndex;
    return res;
}

void SyncOperation::SetPipeAll()
{
    if (hasExplicitSlotProtocol) {
        // A barrier owns no event lanes or loop boundary operations.
        eventIds.clear();
        eventIdNum = 1;
        slotCount = 1;
        slotSSAExpr = Value();
        slotBoundaryMasks.reset();
        boundaryPolicy = BoundaryPolicy::NONE;
        ClearForEndIndex();
    }
    type_ = TYPE::PIPE_BARRIER;
    mechanism_ = DefaultMechanismFor(type_);
    srcPipe_ = PipelineType::PIPE_ALL;
    dstPipe_ = PipelineType::PIPE_ALL;
}

bool SyncOperation::isSyncSetType() const {
  auto type = this->GetType();
  return type == TYPE::SET_EVENT || type == TYPE::SYNC_BLOCK_SET;
}

bool SyncOperation::isSyncWaitType() const {
  auto type = this->GetType();
  return type == TYPE::WAIT_EVENT || type == TYPE::SYNC_BLOCK_WAIT;
}

bool SyncOperation::isBarrierType() const {
  auto type = this->GetType();
  return type == TYPE::PIPE_BARRIER || type == TYPE::PIPE_BARRIER_CUBE ||
         type == TYPE::PIPE_BARRIER_VECTOR;
}

bool InstanceElement::RemoveSync(SyncOps &syncVector,
                                 const SyncOperation *sync) {
  auto it = std::find(syncVector.begin(), syncVector.end(), sync);
  if (it == syncVector.end()) {
    return false;
  }
  syncVector.erase(it);
  return true;
}

std::unique_ptr<InstanceElement>
LoopInstanceElement::CloneFor(KindOfLoop loopKind) const {
  unsigned index =
      loopKind == KindOfLoop::LOOP_BEGIN ? this->beginId : this->endId;
  checkCondition(this->beginId != this->endId,
                 "LoopInstanceElement clone failed.");
  auto res =
      std::make_unique<LoopInstanceElement>(index, beginId, endId, loopKind);
  res->elementOp = elementOp;
  return res;
}

std::unique_ptr<BranchInstanceElement>
BranchInstanceElement::CloneBranch(KindOfBranch branchKind) const {
  if (branchKind == KindOfBranch::ELSE_BEGIN) {
    auto res = std::make_unique<BranchInstanceElement>(
        branchId, beginId, branchId, endId, KindOfBranch::ELSE_BEGIN);
    res->elementOp = elementOp;
    return res;
  }
  if (branchKind == KindOfBranch::IF_END) {
    auto res = std::make_unique<BranchInstanceElement>(
        endId, beginId, branchId, endId, KindOfBranch::IF_END);
    res->elementOp = elementOp;
    return res;
  }
  checkCondition(branchKind == KindOfBranch::IF_BEGIN,
                 "element expected to be of kind IF_BEGIN");
  auto res = std::make_unique<BranchInstanceElement>(
      beginId, beginId, branchId, endId, KindOfBranch::IF_BEGIN);
  res->elementOp = elementOp;
  return res;
}

std::unique_ptr<PlaceHolderInstanceElement>
PlaceHolderInstanceElement::Clone() const {
  return std::make_unique<PlaceHolderInstanceElement>(this->kIndex,
                                                      this->parentScopeId);
}

bool LoopInstanceElement::classof(const InstanceElement *e) {
  checkCondition(e != nullptr,
                 "give a nullptr for LoopInstanceElement'sconst classof");
  return e->GetKind() == KindTy::LOOP;
}

bool CompoundInstanceElement::classof(const InstanceElement *e) {
  checkCondition(e != nullptr,
                 "give a nullptr for CompoundInstanceElement's classof");
  return e->GetKind() == KindTy::COMPOUND;
}

bool BranchInstanceElement::classof(const InstanceElement *e) {
  checkCondition(e != nullptr,
                 "give a nullptr for BranchInstanceElement's classof");
  return e->GetKind() == KindTy::BRANCH;
}

bool PlaceHolderInstanceElement::classof(const InstanceElement *e) {
  checkCondition(e != nullptr,
                 "give a nullptr for PlaceHolderInstanceElement's classof");
  return e->GetKind() == KindTy::PLACE_HOLDER;
}

UNIT_FLAG CompoundInstanceElement::getUnitFlagMode() const {
  static DenseMap<std::pair<UNIT_FLAG, UNIT_FLAG>, UNIT_FLAG> possibleStates = {
      {std::make_pair(UNIT_FLAG::DISABLED, UNIT_FLAG::DISABLED),
       UNIT_FLAG::DISABLED},
      {std::make_pair(UNIT_FLAG::ENABLED_WITH_UPDATE,
                      UNIT_FLAG::ENABLED_WITH_UPDATE),
       UNIT_FLAG::ENABLED_WITH_UPDATE},
      {std::make_pair(UNIT_FLAG::ENABLED_WITH_UPDATE, UNIT_FLAG::DISABLED),
       UNIT_FLAG::ENABLED_WITH_UPDATE},
      {std::make_pair(UNIT_FLAG::DISABLED, UNIT_FLAG::ENABLED_WITH_UPDATE),
       UNIT_FLAG::ENABLED_WITH_UPDATE},
      {std::make_pair(UNIT_FLAG::ENABLED_WITH_UPDATE,
                      UNIT_FLAG::ENABLED_ONLY_FIRST_ITER),
       UNIT_FLAG::ENABLED_WITH_UPDATE},
      {std::make_pair(UNIT_FLAG::DISABLED, UNIT_FLAG::ENABLED_ONLY_FIRST_ITER),
       UNIT_FLAG::ENABLED_ONLY_FIRST_ITER},
      {std::make_pair(UNIT_FLAG::ENABLED_ONLY_LAST_ITER,
                      UNIT_FLAG::ENABLED_WITH_UPDATE),
       UNIT_FLAG::ENABLED_WITH_UPDATE},
      {std::make_pair(UNIT_FLAG::ENABLED_ONLY_LAST_ITER, UNIT_FLAG::DISABLED),
       UNIT_FLAG::ENABLED_ONLY_LAST_ITER},
      {std::make_pair(UNIT_FLAG::ENABLED_ONLY_LAST_ITER,
                      UNIT_FLAG::ENABLED_ONLY_FIRST_ITER),
       UNIT_FLAG::ENABLED_ONLY_FIRST_AND_LAST_ITERS},
  };
  auto it = possibleStates.find(
      std::make_pair(unitFlagModeAsSet, unitFlagModeAsWait));
  if (it == possibleStates.end()) {
    llvm_unreachable("unit-flag state not handled");
  }
  return it->second;
}

static Value getIsNotDeadLoopValue(scf::ForOp forOp, Location loc,
                                   OpBuilder &rewriter) {
  Value upperBound = forOp.getUpperBound();
  Value lowerBound = forOp.getLowerBound();
  return rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                        lowerBound, upperBound);
}

std::optional<mlir::Value>
CompoundInstanceElement::getUnitFlagCond(Location loc,
                                         OpBuilder &rewriter) const {
  OpBuilder::InsertionGuard guard(rewriter);
  SmallVector<Value> conditions;

  if (linkedUnitFlagCompAsWait &&
      (linkedUnitFlagCompAsWait->unitFlagModeAsSet ==
           UNIT_FLAG::ENABLED_ONLY_LAST_ITER ||
       linkedUnitFlagCompAsWait->unitFlagModeAsSet ==
           UNIT_FLAG::ENABLED_ONLY_FIRST_AND_LAST_ITERS)) {
    if (auto forOp = dyn_cast<scf::ForOp>(
            linkedUnitFlagCompAsWait->elementOp->getParentOp())) {
      rewriter.setInsertionPoint(forOp);
      Value cond = getIsNotDeadLoopValue(forOp, loc, rewriter);
      conditions.push_back(cond);
    }
  }
  if (linkedUnitFlagCompAsSet &&
      (linkedUnitFlagCompAsSet->unitFlagModeAsWait ==
           UNIT_FLAG::ENABLED_ONLY_FIRST_ITER ||
       linkedUnitFlagCompAsSet->unitFlagModeAsWait ==
           UNIT_FLAG::ENABLED_ONLY_FIRST_AND_LAST_ITERS)) {
    if (auto forOp = dyn_cast<scf::ForOp>(
            linkedUnitFlagCompAsSet->elementOp->getParentOp())) {
      rewriter.setInsertionPoint(elementOp);
      Value cond = getIsNotDeadLoopValue(forOp, loc, rewriter);
      conditions.push_back(cond);
    }
  }

  if (conditions.empty()) {
    return nullptr;
  } else if (conditions.size() == kSingleUnitFlagCondition) {
    return conditions[kFirstConditionIndex];
  } else if (conditions.size() == kDualUnitFlagConditions) {
    rewriter.setInsertionPoint(elementOp);
    return rewriter.create<arith::OrIOp>(
        loc, conditions[kFirstConditionIndex], conditions[kSecondConditionIndex]);
  } else {
    llvm_unreachable("unexpected/unhandled number of unit-flag conditions.");
  }
}

namespace mlir::pto {

bool checkAllParentLoopsAreForLoops(Operation *op) {
  // This helper guards counted-loop-only unit-flag logic. Generic while
  // synchronization is handled by the loop translator and must not enter
  // this IV-based path.
  while ((op = op->getParentOfType<LoopLikeOpInterface>())) {
    if (!isa<scf::ForOp>(op)) {
      return false;
    }
  }
  return true;
}

void checkSyncIRIndex(const SyncIRs &syncIR, int index) {
  if (index < 0 || index >= static_cast<int>(syncIR.size())) {
    llvm_unreachable("index out of bounds when accessing syncIR");
  }
}

void checkCondition(bool condition, const std::string &message) {
  if (!condition) {
    llvm_unreachable(message.c_str());
  }
}

bool hasExplicitSyncOps(func::FuncOp func) {
  bool hasExplicitSync = false;
  func.walk([&](Operation *op) {
    if (isa<pto::SetFlagOp, pto::WaitFlagOp, pto::RecordEventOp,
            pto::WaitEventOp>(op)) {
      hasExplicitSync = true;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return hasExplicitSync;
}

Operation* findExplicitIntraCoreSyncOp(Operation* root)
{
    if (!root) {
        return nullptr;
    }
    Operation* found = nullptr;
    root->walk([&](Operation* op) {
        if (isa<pto::GetBufOp, pto::RlsBufOp, pto::GetBufDynOp, pto::RlsBufDynOp, pto::SetFlagOp, pto::WaitFlagOp,
                pto::SetFlagDynOp, pto::WaitFlagDynOp, pto::RecordEventOp, pto::WaitEventOp, pto::BarrierOp,
                pto::BarrierSyncOp, pto::TSyncOp>(op)) {
            found = op;
            return WalkResult::interrupt();
        }
        return WalkResult::advance();
    });
    return found;
}

} // namespace mlir::pto
