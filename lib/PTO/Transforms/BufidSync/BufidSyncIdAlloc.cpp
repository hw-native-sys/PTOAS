// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include <algorithm>
#include <climits>
#include <cstddef>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <tuple>

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/ADT/STLExtras.h"
#include "BufidSyncIdAlloc.h"


#define DEBUG_TYPE "pto-bufid-sync"

namespace {
constexpr size_t kMinimumReusableIdGroupSize = 2;

// A get_buf/rls_buf occurrence in emitted IR order for legality validation.
struct Event {
    unsigned syncIRIndex;
    unsigned phase;
    mlir::pto::BufSyncType type;
    int logicId;
    int physicalId;
    mlir::pto::PipelineType pipe;
    mlir::Block* block;
};

struct SyncEventCollectContext {
    const mlir::DenseMap<int, int>& logicToPhysical;
    mlir::SmallVector<Event>& events;
    std::string* error = nullptr;
};

static bool validateSyncListMapped(
    const mlir::SmallVector<mlir::pto::BufSyncOperation>& syncs, const mlir::DenseMap<int, int>& logicToPhysical,
    std::string* error)
{
    for (const auto& sync : syncs) {
        if (!logicToPhysical.contains(sync.logicId)) {
            if (error) {
                *error = "missing physical bufid for logic id " + std::to_string(sync.logicId);
            }
            return false;
        }
    }
    return true;
}

static void appendZeroSpanFenceEvents(
    const mlir::SmallVector<mlir::pto::BufSyncOperation>& fences, unsigned phase, mlir::Block* block,
    SyncEventCollectContext& ctx)
{
    for (const auto& sync : fences) {
        int physicalId = ctx.logicToPhysical.lookup(sync.logicId);
        ctx.events.push_back(
            {sync.syncIRIndex, phase, mlir::pto::BufSyncType::GET_BUF, sync.logicId, physicalId, sync.pipe, block});
        ctx.events.push_back(
            {sync.syncIRIndex, phase, mlir::pto::BufSyncType::RLS_BUF, sync.logicId, physicalId, sync.pipe, block});
    }
}

static bool appendBuildSyncEvents(
    mlir::Operation* const op, const mlir::pto::BufSyncPipeBuild& build, SyncEventCollectContext& ctx)
{
    constexpr unsigned kPhaseBeforeFence = 0;
    constexpr unsigned kPhaseBeforeOp = 1;
    constexpr unsigned kPhaseAfterOp = 2;
    constexpr unsigned kPhaseAfterFence = 3;
    for (const auto* list : {&build.beforeFence, &build.pipeBefore, &build.pipeAfter, &build.afterFence}) {
        if (!validateSyncListMapped(*list, ctx.logicToPhysical, ctx.error)) {
            return false;
        }
    }

    mlir::SmallVector<mlir::pto::BufSyncOperation> beforeFence(build.beforeFence.begin(), build.beforeFence.end());
    mlir::SmallVector<mlir::pto::BufSyncOperation> pipeBefore(build.pipeBefore.begin(), build.pipeBefore.end());
    mlir::SmallVector<mlir::pto::BufSyncOperation> pipeAfter(build.pipeAfter.begin(), build.pipeAfter.end());
    mlir::SmallVector<mlir::pto::BufSyncOperation> afterFence(build.afterFence.begin(), build.afterFence.end());
    const bool isTerminator = op && op->hasTrait<mlir::OpTrait::IsTerminator>();
    mlir::pto::sortBufSyncListByKey(ctx.logicToPhysical, beforeFence);
    mlir::pto::sortBufSyncListByKey(ctx.logicToPhysical, pipeBefore);
    mlir::pto::sortBufSyncListByKey(ctx.logicToPhysical, pipeAfter, isTerminator);
    mlir::pto::sortBufSyncListByKey(ctx.logicToPhysical, afterFence);

    mlir::Block* block = op ? op->getBlock() : nullptr;
    appendZeroSpanFenceEvents(beforeFence, kPhaseBeforeFence, block, ctx);
    for (const auto& sync : pipeBefore) {
        int physicalId = ctx.logicToPhysical.lookup(sync.logicId);
        ctx.events.push_back(
            {sync.syncIRIndex, kPhaseBeforeOp, sync.type, sync.logicId, physicalId, sync.pipe, block});
    }
    for (const auto& sync : pipeAfter) {
        int physicalId = ctx.logicToPhysical.lookup(sync.logicId);
        ctx.events.push_back({sync.syncIRIndex, kPhaseAfterOp, sync.type, sync.logicId, physicalId, sync.pipe, block});
    }
    appendZeroSpanFenceEvents(afterFence, kPhaseAfterFence, block, ctx);
    return true;
}

// Flatten every sync in exact BufidSyncCodegen PreOrder emission order.
static bool collectEmittedSyncEvents(
    mlir::func::FuncOp func, const mlir::DenseMap<mlir::Operation*, mlir::pto::BufSyncPipeBuild>& op2BufSync,
    const mlir::DenseMap<int, int>& logicToPhysical, mlir::SmallVector<Event>& events, std::string* error)
{
    bool ok = true;
    mlir::DenseSet<mlir::Operation*> visited;
    SyncEventCollectContext ctx{logicToPhysical, events, error};
    func.walk<mlir::WalkOrder::PreOrder>([&op2BufSync, &visited, &ctx, &ok](mlir::Operation* op) {
        auto it = op2BufSync.find(op);
        if (it == op2BufSync.end()) {
            return mlir::WalkResult::advance();
        }
        visited.insert(op);
        if (!appendBuildSyncEvents(op, it->second, ctx)) {
            ok = false;
            return mlir::WalkResult::interrupt();
        }
        return mlir::WalkResult::advance();
    });
    if (!ok) {
        return false;
    }
    if (visited.size() != op2BufSync.size()) {
        if (error) {
            *error = "unvisited bufid_sync operation outside target function";
        }
        return false;
    }
    return true;
}

static bool verifyMatchingRelease(const Event& active, const Event& release, std::string* error)
{
    if (active.pipe != release.pipe) {
        if (error) {
            std::string msg = "rls_buf pipe mismatch for physical bufid " + std::to_string(release.physicalId);
            msg += " at SyncIR " + std::to_string(release.syncIRIndex);
            msg += " (acquired on pipe " + std::to_string(static_cast<int>(active.pipe));
            msg += ", released on pipe " + std::to_string(static_cast<int>(release.pipe)) + ")";
            *error = std::move(msg);
        }
        return false;
    }
    const bool blockMismatch = active.block && release.block && active.block != release.block;
    if (blockMismatch) {
        if (error) {
            std::string msg = "rls_buf block mismatch for physical bufid " + std::to_string(release.physicalId);
            msg += " at SyncIR " + std::to_string(release.syncIRIndex);
            *error = std::move(msg);
        }
        return false;
    }
    return true;
}

static bool processSingleNestingEvent(
    const Event& event, mlir::DenseMap<int, Event>& activeByPhysicalId, std::string* error)
{
    auto activeIt = activeByPhysicalId.find(event.physicalId);
    if (event.type == mlir::pto::BufSyncType::GET_BUF) {
        if (activeIt != activeByPhysicalId.end()) {
            if (error) {
                const Event& active = activeIt->second;
                std::string msg = "nested get_buf for physical bufid " + std::to_string(event.physicalId);
                msg += " at SyncIR " + std::to_string(event.syncIRIndex);
                msg += " while logic id " + std::to_string(active.logicId);
                msg += " from SyncIR " + std::to_string(active.syncIRIndex) + " is still active";
                *error = std::move(msg);
            }
            return false;
        }
        activeByPhysicalId[event.physicalId] = event;
        return true;
    }

    if (activeIt == activeByPhysicalId.end()) {
        if (error) {
            std::string msg = "rls_buf without active get_buf for physical bufid ";
            msg += std::to_string(event.physicalId) + " at SyncIR " + std::to_string(event.syncIRIndex);
            *error = std::move(msg);
        }
        return false;
    }
    if (!verifyMatchingRelease(activeIt->second, event, error)) {
        return false;
    }
    activeByPhysicalId.erase(activeIt);
    return true;
}

// Scan ordered events, enforcing that a physical bufid is never re-acquired
// while still active and is released on the acquiring pipe and block.
static bool checkNoNestedGetBuf(const mlir::SmallVector<Event>& events, std::string* error)
{
    mlir::DenseMap<int, Event> activeByPhysicalId;
    for (const Event& event : events) {
        if (!processSingleNestingEvent(event, activeByPhysicalId, error)) {
            return false;
        }
    }
    if (!activeByPhysicalId.empty()) {
        if (error) {
            const Event& active = activeByPhysicalId.begin()->second;
            std::string msg = "unclosed get_buf for physical bufid " + std::to_string(active.physicalId);
            msg += " from SyncIR " + std::to_string(active.syncIRIndex);
            *error = std::move(msg);
        }
        return false;
    }
    return true;
}
}

using namespace mlir;
using namespace mlir::pto;

void BufidSyncIdAlloc::collectPipeSignature(int logicId, SmallVector<PipelineType>& pipes) const
{
    DenseSet<PipelineType> seen;
    for (const auto& entry : op2BufSync_) {
        const BufSyncPipeBuild& build = entry.second;
        for (const auto* syncs : {&build.pipeBefore, &build.pipeAfter, &build.beforeFence, &build.afterFence}) {
            for (const auto& sync : *syncs) {
                if (sync.logicId == logicId && seen.insert(sync.pipe).second) {
                    pipes.push_back(sync.pipe);
                }
            }
        }
    }
}

unsigned BufidSyncIdAlloc::getOutermostLoopBegin(Operation *op) const {
  unsigned begin = UINT_MAX;
  Operation *current = op;
  while (auto loop = current->getParentOfType<LoopLikeOpInterface>()) {
    Operation *loopOp = loop.getOperation();
    for (auto &e : syncIR_) {
      auto *loop = dyn_cast<LoopInstanceElement>(e.get());
      if (loop && loop->getLoopKind() == KindOfLoop::LOOP_BEGIN &&
          loop->elementOp == loopOp) {
        begin = std::min(begin, loop->beginId);
        break;
      }
    }
    current = loopOp;
  }
  return begin;
}

unsigned BufidSyncIdAlloc::getOutermostLoopEnd(Operation *op) const {
  unsigned end = 0;
  Operation *current = op;
  while (auto loop = current->getParentOfType<LoopLikeOpInterface>()) {
    Operation *loopOp = loop.getOperation();
    for (auto &e : syncIR_) {
      auto *loop = dyn_cast<LoopInstanceElement>(e.get());
      if (loop && loop->getLoopKind() == KindOfLoop::LOOP_END &&
          loop->elementOp == loopOp) {
        end = std::max(end, loop->endId);
        break;
      }
    }
    current = loopOp;
  }
  return end;
}

using OpSyncBoundsMap = DenseMap<const Operation*, std::pair<unsigned, unsigned>>;

static OpSyncBoundsMap computeOpSyncBounds(const SyncIRs& syncIR)
{
    OpSyncBoundsMap bounds;
    for (const auto& element : syncIR) {
        const auto* comp = dyn_cast<CompoundInstanceElement>(element.get());
        if (!comp || !comp->elementOp) {
            continue;
        }
        unsigned idx = comp->GetIndex();
        auto [it, inserted] = bounds.try_emplace(comp->elementOp, idx, idx);
        if (!inserted) {
            it->second.first = std::min(it->second.first, idx);
            it->second.second = std::max(it->second.second, idx);
        }
    }
    return bounds;
}

static void updateMinBound(DenseMap<int, unsigned>& boundsMap, int logicId, unsigned pos)
{
    auto [it, inserted] = boundsMap.try_emplace(logicId, pos);
    if (!inserted) {
        it->second = std::min(it->second, pos);
    }
}

static void updateMaxBound(DenseMap<int, unsigned>& boundsMap, int logicId, unsigned pos)
{
    auto [it, inserted] = boundsMap.try_emplace(logicId, pos);
    if (!inserted) {
        it->second = std::max(it->second, pos);
    }
}

struct LogicIdLifeBounds {
    DenseMap<int, unsigned> startPos;
    DenseMap<int, unsigned> endPos;
};

static unsigned resolveStartBound(
    const BufSyncOperation& sync, const std::pair<unsigned, unsigned>* opBounds, unsigned loopBegin, bool inLoop)
{
    if (inLoop) {
        return loopBegin;
    }
    return opBounds ? std::min(opBounds->first, sync.syncIRIndex) : sync.syncIRIndex;
}

static unsigned resolveEndBound(
    const BufSyncOperation& sync, const std::pair<unsigned, unsigned>* opBounds, unsigned loopEnd, bool inLoop)
{
    if (inLoop) {
        return loopEnd;
    }
    return opBounds ? std::max(opBounds->second, sync.syncIRIndex) : sync.syncIRIndex;
}

static void recordBuildLifeBounds(
    const BufSyncPipeBuild& build, const std::pair<unsigned, unsigned>* opBounds, unsigned loopBegin, unsigned loopEnd,
    LogicIdLifeBounds& lifeBounds)
{
    const bool inLoop = (loopBegin != UINT_MAX && loopEnd > 0);
    for (const auto* syncs : {&build.beforeFence, &build.pipeBefore, &build.afterFence}) {
        for (const auto& sync : *syncs) {
            updateMinBound(lifeBounds.startPos, sync.logicId, resolveStartBound(sync, opBounds, loopBegin, inLoop));
        }
    }
    for (const auto* syncs : {&build.beforeFence, &build.pipeAfter, &build.afterFence}) {
        for (const auto& sync : *syncs) {
            updateMaxBound(lifeBounds.endPos, sync.logicId, resolveEndBound(sync, opBounds, loopEnd, inLoop));
        }
    }
}

bool BufidSyncIdAlloc::computeLifeIntervals(std::string* error)
{
    intervals_.clear();
    LogicIdLifeBounds lifeBounds;
    const OpSyncBoundsMap opSyncBounds = computeOpSyncBounds(syncIR_);

    for (const auto& [op, build] : op2BufSync_) {
        auto boundsIt = opSyncBounds.find(op);
        const std::pair<unsigned, unsigned>* opBounds = (boundsIt != opSyncBounds.end()) ? &boundsIt->second : nullptr;
        recordBuildLifeBounds(build, opBounds, getOutermostLoopBegin(op), getOutermostLoopEnd(op), lifeBounds);
    }

    for (const auto& vbid : virtualBufIds_) {
        auto itStart = lifeBounds.startPos.find(vbid.logicId);
        auto itEnd = lifeBounds.endPos.find(vbid.logicId);
        const bool hasStart = (itStart != lifeBounds.startPos.end());
        const bool hasEnd = (itEnd != lifeBounds.endPos.end());
        if (!hasStart && !hasEnd) {
            continue;
        }
        if (hasStart != hasEnd) {
            if (error) {
                *error = "inconsistent life interval bounds for logic id " + std::to_string(vbid.logicId);
            }
            return false;
        }
        BufIdInterval interval;
        interval.logicId = vbid.logicId;
        interval.startPos = itStart->second;
        interval.endPos = itEnd->second;
        collectPipeSignature(vbid.logicId, interval.pipes);
        intervals_.push_back(std::move(interval));
    }

    llvm::sort(intervals_, [](const BufIdInterval& a, const BufIdInterval& b) {
        return std::make_tuple(a.startPos, a.endPos, a.logicId) < std::make_tuple(b.startPos, b.endPos, b.logicId);
    });

    if (debugEnabled_) {
        printLifeIntervals(llvm::outs(), intervals_);
    }
    return true;
}

static bool fitsTwoPipeLimit(
    const DenseMap<int, DenseSet<int>>& physicalPipes, int physicalId, ArrayRef<PipelineType> intervalPipes)
{
    constexpr size_t kMaxPipesPerPhysicalBufId = 2;
    DenseSet<int> combined;
    auto it = physicalPipes.find(physicalId);
    if (it != physicalPipes.end()) {
        combined = it->second;
    }
    for (PipelineType pipe : intervalPipes) {
        combined.insert(static_cast<int>(pipe));
    }
    return combined.size() <= kMaxPipesPerPhysicalBufId;
}

static int selectNextPhysicalBufId(
    std::set<int>& freeIds, const DenseMap<int, DenseSet<int>>& physicalPipes, ArrayRef<PipelineType> intervalPipes,
    int& nextPhysicalId, int physicalLimit)
{
    for (auto it = freeIds.begin(); it != freeIds.end(); ++it) {
        if (fitsTwoPipeLimit(physicalPipes, *it, intervalPipes)) {
            int chosen = *it;
            freeIds.erase(it);
            return chosen;
        }
    }
    if (nextPhysicalId < physicalLimit || freeIds.empty()) {
        return nextPhysicalId++;
    }
    auto fallbackIt = freeIds.begin();
    int fallback = *fallbackIt;
    freeIds.erase(fallbackIt);
    return fallback;
}

void BufidSyncIdAlloc::linearScanAllocate()
{
    logicToPhysical_.clear();
    SmallVector<unsigned> active;
    std::set<int> freeIds;
    DenseMap<int, DenseSet<int>> physicalPipes;

    int nextPhysicalId = 0;
    maxPhysicalIdUsed_ = -1;
    const int physicalLimit = static_cast<int>(physicalBufIdCount_);

    for (unsigned intervalIdx = 0; intervalIdx < intervals_.size(); ++intervalIdx) {
        auto& interval = intervals_[intervalIdx];
        SmallVector<unsigned> newActive;

        for (unsigned idx : active) {
            if (intervals_[idx].endPos < interval.startPos) {
                auto it = logicToPhysical_.find(intervals_[idx].logicId);
                if (it != logicToPhysical_.end()) {
                    freeIds.insert(it->second);
                }
            } else {
                newActive.push_back(idx);
            }
        }
        active = std::move(newActive);

        int physicalId = selectNextPhysicalBufId(freeIds, physicalPipes, interval.pipes, nextPhysicalId, physicalLimit);
        for (PipelineType pipe : interval.pipes) {
            physicalPipes[physicalId].insert(static_cast<int>(pipe));
        }
        logicToPhysical_[interval.logicId] = physicalId;
        maxPhysicalIdUsed_ = std::max(maxPhysicalIdUsed_, physicalId);
        active.push_back(intervalIdx);
    }

    if (debugEnabled_) {
        llvm::outs() << "[bufid_sync] LinearScan result: maxPhysicalIdUsed=" << maxPhysicalIdUsed_ << "\n";
        printLogicToPhysical(llvm::outs(), logicToPhysical_, "LinearScan logicId->physicalId");
    }
}

static void collectBuildActivePositions(
    const BufSyncPipeBuild& build, DenseSet<int>& activeLogicIds, DenseMap<int, unsigned>& logicIdFirstPos)
{
    for (const auto* syncs : {&build.beforeFence, &build.pipeBefore, &build.pipeAfter, &build.afterFence}) {
        for (const auto& sync : *syncs) {
            activeLogicIds.insert(sync.logicId);
            updateMinBound(logicIdFirstPos, sync.logicId, sync.syncIRIndex);
        }
    }
}

void BufidSyncIdAlloc::compactPhysicalIds()
{
    DenseMap<int, unsigned> logicIdFirstPos;
    DenseSet<int> activeLogicIds;
    for (const auto& entry : op2BufSync_) {
        collectBuildActivePositions(entry.second, activeLogicIds, logicIdFirstPos);
    }

  SmallVector<int> logicIdsByPos;
  for (auto &[lid, pid] : logicToPhysical_) {
    if (activeLogicIds.contains(lid)) {
      logicIdsByPos.push_back(lid);
    }
  }
  std::sort(logicIdsByPos.begin(), logicIdsByPos.end(),
            [&logicIdFirstPos](int a, int b) {
    return logicIdFirstPos[a] < logicIdFirstPos[b];
  });

  DenseMap<int, int> oldPidToNew;
  for (unsigned i = 0; i < logicIdsByPos.size(); ++i) {
    int lid = logicIdsByPos[i];
    int oldPid = logicToPhysical_[lid];
    if (!oldPidToNew.contains(oldPid)) {
      oldPidToNew[oldPid] = static_cast<int>(oldPidToNew.size());
    }
  }

  for (auto &[lid, pid] : logicToPhysical_) {
    if (oldPidToNew.contains(pid)) {
      pid = oldPidToNew[pid];
    }
  }

  maxPhysicalIdUsed_ = static_cast<int>(oldPidToNew.size()) - 1;

  if (debugEnabled_) {
    llvm::outs() << "[bufid_sync] After compactPhysicalIds: maxPhysicalIdUsed="
                 << maxPhysicalIdUsed_ << "\n";
    printLogicToPhysical(llvm::outs(), logicToPhysical_, "compactPhysicalIds logicId->physicalId");
  }
}

namespace {

// Encode a set of pipeline types as a sorted, comma-joined key string.
static std::string encodeSig(const SmallVector<PipelineType> &sig) {
  SmallVector<PipelineType> s = sig;
  std::sort(s.begin(), s.end());
  std::string key;
  for (auto p : s) {
    if (!key.empty()) {
      key += ",";
    }
    key += std::to_string(static_cast<int>(p));
  }
  return key;
}

// Inverse of encodeSig.
static SmallVector<PipelineType> decodeSig(const std::string &key) {
  SmallVector<PipelineType> pipes;
  std::string token;
  std::istringstream iss(key);
  while (std::getline(iss, token, ',')) {
    if (!token.empty()) {
      pipes.push_back(static_cast<PipelineType>(std::stoi(token)));
    }
  }
  return pipes;
}

// Lower score == more contended pipe (prefer merging on it).
static int getPipeScore(PipelineType p) {
  constexpr int kPipeScoreMte2 = 1;
  constexpr int kPipeScoreMte3Fix = 2;
  constexpr int kPipeScoreDefault = 3;
  switch (p) {
  case PipelineType::PIPE_MTE2:
    return kPipeScoreMte2;
  case PipelineType::PIPE_MTE3:
  case PipelineType::PIPE_FIX:
    return kPipeScoreMte3Fix;
  default:
    return kPipeScoreDefault;
  }
}

static int getMinPipeScore(const SmallVector<PipelineType> &pipes) {
  // Sentinel larger than any real score; real scores come from getPipeScore.
  constexpr int kMinPipeScoreSentinel = 99;
  int minScore = kMinPipeScoreSentinel;
  for (auto p : pipes) {
    minScore = std::min(minScore, getPipeScore(p));
  }
  return minScore;
}

// The pipe within a signature with the lowest score; used as the consecutivity
// check pipe.
static PipelineType pickCheckPipe(const SmallVector<PipelineType> &sigPipes) {
  PipelineType checkPipe = sigPipes[0];
  int minPipeScore = getPipeScore(sigPipes[0]);
  for (auto p : sigPipes) {
    if (getPipeScore(p) < minPipeScore) {
      minPipeScore = getPipeScore(p);
      checkPipe = p;
    }
  }
  return checkPipe;
}

static void sortLogicIdsByFirstPos(SmallVector<int> &ids,
                                   const DenseMap<int, unsigned> &firstPos) {
  std::sort(ids.begin(), ids.end(), [&firstPos](int a, int b) {
    auto itA = firstPos.find(a);
    auto itB = firstPos.find(b);
    if (itA == firstPos.end() || itB == firstPos.end()) {
      return a < b;
    }
    return itA->second < itB->second;
  });
}

static void assignDonorForTarget(
    int targetLid, int primaryDonorLid, const SmallVector<int>& groupIds,
    const DenseMap<Operation*, BufSyncPipeBuild>& op2BufSync, DenseMap<int, int>& mergeMap)
{
    if (canMergeBufSyncLogicIds(op2BufSync, mergeMap, targetLid, primaryDonorLid)) {
        mergeMap[targetLid] = primaryDonorLid;
        return;
    }
    for (int candidateDonor : groupIds) {
        if (candidateDonor == targetLid || mergeMap.contains(candidateDonor)) {
            continue;
        }
        if (canMergeBufSyncLogicIds(op2BufSync, mergeMap, targetLid, candidateDonor)) {
            mergeMap[targetLid] = candidateDonor;
            return;
        }
    }
}

static void tryFallbackSingleMerge(
    const SmallVector<int>& groupIds, const DenseMap<Operation*, BufSyncPipeBuild>& op2BufSync,
    DenseMap<int, int>& mergeMap)
{
    for (size_t targetIdx = 1; targetIdx < groupIds.size(); ++targetIdx) {
        int targetLid = groupIds[targetIdx];
        for (size_t donorIdx = 0; donorIdx < targetIdx; ++donorIdx) {
            int donorLid = groupIds[donorIdx];
            if (canMergeBufSyncLogicIds(op2BufSync, mergeMap, targetLid, donorLid)) {
                mergeMap[targetLid] = donorLid;
                return;
            }
        }
    }
}

// Pair off the group's logic ids into a target->donor merge map, falling back
// to alternative non-conflicting donors when a primary pair collides.
static DenseMap<int, int> buildMergeMap(
    const SmallVector<int>& groupIds, bool consecutive, const DenseMap<Operation*, BufSyncPipeBuild>& op2BufSync)
{
    constexpr unsigned kPairStride = 2;
    DenseMap<int, int> mergeMap;
    unsigned halfSize = groupIds.size() / kPairStride;
    for (unsigned i = 0; i < halfSize; ++i) {
        int targetLid = consecutive ? groupIds[(kPairStride * i) + 1U] : groupIds[i + halfSize];
        int donorLid = consecutive ? groupIds[kPairStride * i] : groupIds[i];
        assignDonorForTarget(targetLid, donorLid, groupIds, op2BufSync, mergeMap);
    }
    if (mergeMap.empty()) {
        tryFallbackSingleMerge(groupIds, op2BufSync, mergeMap);
    }
    for (auto& entry : mergeMap) {
        while (mergeMap.contains(entry.second)) {
            entry.second = mergeMap[entry.second];
        }
    }
    return mergeMap;
}

static void debugSigGroups(bool enabled, int iteration,
                           const std::map<std::string, SmallVector<int>> &sigGroups) {
  if (!enabled) {
    return;
  }
  llvm::outs() << "[bufid_sync] reuseIds iteration=" << iteration
               << " sigGroups=" << sigGroups.size() << "\n";
  for (auto &[sigKey, ids] : sigGroups) {
    llvm::outs() << "  sig=" << sigKey << " count=" << ids.size() << "\n";
  }
}

static void debugSelection(bool enabled, const std::string &bestSigKey,
                           size_t groupSize, PipelineType checkPipe,
                           bool consecutive) {
  if (!enabled) {
    return;
  }
  llvm::outs() << "[bufid_sync] reuseIds: bestSig=" << bestSigKey
               << " groupSize=" << groupSize
               << " checkPipe=" << static_cast<int>(checkPipe)
               << " consecutive=" << consecutive << "\n";
}

static void debugIterationResult(bool enabled, int iteration,
                                 int maxPhysicalIdUsed,
                                 const DenseMap<int, int> &mergeMap,
                                 const DenseMap<int, int> &logicToPhysical) {
  if (!enabled) {
    return;
  }
  llvm::outs() << "[bufid_sync] reuseIds: iteration=" << iteration
               << " maxPhysicalIdUsed=" << maxPhysicalIdUsed << "\n";
  for (auto &[lid, donorLid] : mergeMap) {
    llvm::outs() << "  merge logicId=" << lid << " -> donor logicId="
                 << donorLid << " physicalId=" << logicToPhysical.lookup(lid)
                 << "\n";
  }
}

static void debugReuseBreak(bool enabled, const char *msg) {
  if (enabled) {
    llvm::outs() << msg;
  }
}

} // namespace

void BufidSyncIdAlloc::collectLogicIdPipes(
    DenseMap<int, SmallVector<PipelineType>>& logicIdPipes, DenseMap<int, unsigned>& logicIdFirstPos) const
{
    DenseMap<int, DenseSet<PipelineType>> logicIdSeenPipes;
    for (const auto& entry : op2BufSync_) {
        const BufSyncPipeBuild& build = entry.second;
        for (const auto* syncs : {&build.beforeFence, &build.pipeBefore, &build.pipeAfter, &build.afterFence}) {
            for (const auto& sync : *syncs) {
                if (logicIdSeenPipes[sync.logicId].insert(sync.pipe).second) {
                    logicIdPipes[sync.logicId].push_back(sync.pipe);
                }
                auto [it, inserted] = logicIdFirstPos.try_emplace(sync.logicId, sync.syncIRIndex);
                if (!inserted) {
                    it->second = std::min(it->second, sync.syncIRIndex);
                }
            }
        }
    }
}

SmallVector<std::string> BufidSyncIdAlloc::rankReusableSigGroups(
    const std::map<std::string, SmallVector<int>>& sigGroups) const
{
    SmallVector<std::pair<int, std::string>> scoredGroups;
    for (const auto& entry : sigGroups) {
        if (entry.second.size() < kMinimumReusableIdGroupSize) {
            continue;
        }
        SmallVector<PipelineType> sigPipes = decodeSig(entry.first);
        int pipeScore = getMinPipeScore(sigPipes);
        int idNum = static_cast<int>(entry.second.size());
        int score = pipeScore * idNum * idNum;
        scoredGroups.push_back({score, entry.first});
    }
    llvm::sort(scoredGroups, [](const auto& lhs, const auto& rhs) {
        if (lhs.first != rhs.first) {
            return lhs.first > rhs.first;
        }
        return lhs.second < rhs.second;
    });
    SmallVector<std::string> rankedKeys;
    rankedKeys.reserve(scoredGroups.size());
    for (const auto& item : scoredGroups) {
        rankedKeys.push_back(item.second);
    }
    return rankedKeys;
}

static void expandLogicIdRangeOnPipe(
    const BufSyncPipeBuild& build, int lid, PipelineType pipe, unsigned& minIdx, unsigned& maxIdx)
{
    for (const auto* syncs : {&build.beforeFence, &build.pipeBefore, &build.pipeAfter, &build.afterFence}) {
        for (const auto& sync : *syncs) {
            if (sync.logicId == lid && sync.pipe == pipe) {
                minIdx = std::min(minIdx, sync.syncIRIndex);
                maxIdx = std::max(maxIdx, sync.syncIRIndex);
            }
        }
    }
}

static bool buildHasSyncInsideGap(const BufSyncPipeBuild& build, unsigned gapStart, unsigned gapEnd)
{
    for (const auto* syncs : {&build.beforeFence, &build.pipeBefore, &build.pipeAfter, &build.afterFence}) {
        for (const auto& sync : *syncs) {
            if (sync.syncIRIndex > gapStart && sync.syncIRIndex < gapEnd) {
                return true;
            }
        }
    }
    return false;
}

bool BufidSyncIdAlloc::isConsecutiveOnPipe(const SmallVector<int>& ids, PipelineType pipe) const
{
    SmallVector<std::pair<unsigned, unsigned>> idRanges;
    for (int lid : ids) {
        unsigned minIdx = UINT_MAX;
        unsigned maxIdx = 0;
        for (const auto& entry : op2BufSync_) {
            expandLogicIdRangeOnPipe(entry.second, lid, pipe, minIdx, maxIdx);
        }
        if (minIdx != UINT_MAX) {
            idRanges.push_back({minIdx, maxIdx});
        }
    }
    std::sort(idRanges.begin(), idRanges.end());
    for (unsigned i = 1; i < idRanges.size(); ++i) {
        if (idRanges[i].first <= idRanges[i - 1].second) {
            return false;
        }
    }
    for (unsigned i = 1; i < idRanges.size(); ++i) {
        unsigned gapStart = idRanges[i - 1].second;
        unsigned gapEnd = idRanges[i].first;
        for (const auto& entry : op2BufSync_) {
            if (buildHasSyncInsideGap(entry.second, gapStart, gapEnd)) {
                return false;
            }
        }
    }
    return true;
}

bool BufidSyncIdAlloc::applyMerges(const DenseMap<int, int>& mergeMap, std::string* error)
{
    DenseMap<Operation*, BufSyncPipeBuild> newOp2BufSync;
    for (const auto& entry : op2BufSync_) {
        auto& remapped = newOp2BufSync[entry.first];
        remapSyncList(entry.second.pipeBefore, mergeMap, remapped.pipeBefore);
        remapSyncList(entry.second.pipeAfter, mergeMap, remapped.pipeAfter);
        remapSyncList(entry.second.beforeFence, mergeMap, remapped.beforeFence);
        remapSyncList(entry.second.afterFence, mergeMap, remapped.afterFence);
    }
    op2BufSync_ = std::move(newOp2BufSync);
    llvm::erase_if(virtualBufIds_, [&mergeMap](const VirtualBufId& vbid) {
        return mergeMap.contains(vbid.logicId);
    });

    // A donor now spans its merged uses and may overlap a former ID sharer.
    if (!computeLifeIntervals(error)) {
        return false;
    }
    linearScanAllocate();
    compactPhysicalIds();
    return true;
}

bool BufidSyncIdAlloc::reuseIdsStep(int iteration, std::string* error)
{
    DenseMap<int, SmallVector<PipelineType>> logicIdPipes;
    DenseMap<int, unsigned> logicIdFirstPos;
    collectLogicIdPipes(logicIdPipes, logicIdFirstPos);

    std::map<std::string, SmallVector<int>> sigGroups;
    for (const auto& entry : logicIdPipes) {
        sigGroups[encodeSig(entry.second)].push_back(entry.first);
    }
    debugSigGroups(debugEnabled_, iteration, sigGroups);

    SmallVector<std::string> rankedKeys = rankReusableSigGroups(sigGroups);
    if (rankedKeys.empty()) {
        debugReuseBreak(debugEnabled_, "[bufid_sync] reuseIds: no group with >=2 IDs to reuse, breaking\n");
        return false;
    }

    for (const std::string& sigKey : rankedKeys) {
        auto& groupIds = sigGroups[sigKey];
        sortLogicIdsByFirstPos(groupIds, logicIdFirstPos);
        SmallVector<PipelineType> sigPipes = decodeSig(sigKey);
        PipelineType checkPipe = pickCheckPipe(sigPipes);
        bool consecutive = isConsecutiveOnPipe(groupIds, checkPipe);
        debugSelection(debugEnabled_, sigKey, groupIds.size(), checkPipe, consecutive);

        DenseMap<int, int> mergeMap = buildMergeMap(groupIds, consecutive, op2BufSync_);
        if (mergeMap.empty()) {
            continue;
        }
        if (!applyMerges(mergeMap, error)) {
            return false;
        }
        debugIterationResult(debugEnabled_, iteration, maxPhysicalIdUsed_, mergeMap, logicToPhysical_);
        return true;
    }

    debugReuseBreak(debugEnabled_, "[bufid_sync] reuseIds: no non-conflicting merges in any group, breaking\n");
    return false;
}

bool BufidSyncIdAlloc::reuseIds(std::string* error)
{
    int iteration = 0;
    while (maxPhysicalIdUsed_ >= static_cast<int>(physicalBufIdCount_)) {
        ++iteration;
        std::string stepError;
        if (!reuseIdsStep(iteration, &stepError)) {
            if (!stepError.empty()) {
                if (error) {
                    *error = std::move(stepError);
                }
                return false;
            }
            break;
        }
    }
    return true;
}

bool mlir::pto::validateEmittedPhysicalIdNesting(
    func::FuncOp func, const DenseMap<Operation*, BufSyncPipeBuild>& op2BufSync,
    const DenseMap<int, int>& logicToPhysical, std::string* error)
{
    if (!func) {
        if (error) {
            *error = "null target function for physical bufid validation";
        }
        return false;
    }
    SmallVector<Event> events;
    if (!collectEmittedSyncEvents(func, op2BufSync, logicToPhysical, events, error)) {
        return false;
    }
    return checkNoNestedGetBuf(events, error);
}
