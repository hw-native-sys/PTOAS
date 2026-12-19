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

#include "PTO/Support/CodeConstants.h"
#include "PTO/Transforms/InsertSync/RemoveRedundantSync.h"

#include <algorithm>
#include <array>
#include <limits>
#include <vector>

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Process.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#define DEBUG_TYPE "pto-inject-sync"

using namespace mlir;
using namespace mlir::pto;

namespace {

constexpr size_t kSetWaitSyncPairSize = 2;

void sortSyncPairsForRemoval(std::vector<std::pair<SyncOperation*, SyncOperation*>>& syncOps)
{
    std::sort(
        syncOps.begin(), syncOps.end(),
        [](std::pair<SyncOperation*, SyncOperation*> syncPair1, std::pair<SyncOperation*, SyncOperation*> syncPair2) {
            auto* syncOp1 = syncPair1.first;
            auto* syncOp2 = syncPair2.first;
            bool hasLoop1 = syncOp1->needsLoopCompensation() && syncOp1->GetForEndIndex().has_value();
            bool hasLoop2 = syncOp2->needsLoopCompensation() && syncOp2->GetForEndIndex().has_value();
            if (hasLoop1 && hasLoop2) {
                const bool differentLoopEnds = syncOp1->GetForEndIndex().value() != syncOp2->GetForEndIndex().value();
                if (differentLoopEnds) {
                    return syncOp1->GetForEndIndex().value() > syncOp2->GetForEndIndex().value();
                } else {
                    return syncOp1->GetSyncIndex() > syncOp2->GetSyncIndex();
                }
            }
            if (hasLoop1 || hasLoop2) {
                return hasLoop1 && !hasLoop2;
            }
            return syncOp1->GetSyncIndex() > syncOp2->GetSyncIndex();
        });
}

} // namespace

void RemoveRedundantSync::Run()
{
    // 1. 收集所有成对的同步指令 (Set/Wait)
    std::vector<std::pair<SyncOperation*, SyncOperation*>> syncOps;
    for (auto& syncPair : syncOperations_) {
        // 只有成对的 (Set, Wait) 才能进行此类消除，Barrier 不适用
        const bool isSetWaitPair = syncPair.size() == kSetWaitSyncPairSize;
        if (isSetWaitPair) {
            auto* setFlag = syncPair[0].get();
            auto* waitFlag = syncPair[1].get();
            const bool livePair = !setFlag->uselessSync && !waitFlag->uselessSync && setFlag->isSyncSetType() &&
                                  waitFlag->isSyncWaitType();
            if (!livePair) {
                continue;
            }
            syncOps.push_back(std::make_pair(setFlag, waitFlag));
        }
    }

    // 2. 排序：优先处理范围较小的或者是 Loop 内部的，
    // 这样如果它们被保留，可以用来消除外部更大的。
    // (这里采用简单且稳定的排序策略，确保处理顺序可预测)
    sortSyncPairsForRemoval(syncOps);

    // 3. 逐个检查并移除冗余
    for (auto [setFlag, waitFlag] : syncOps) {
        if (setFlag->isCompensation || waitFlag->isCompensation) {
            continue;
        }

        bool useless = CheckAllSync(setFlag, waitFlag);
        if (useless) {
            // 标记为冗余 (虽然这里是物理移除)

            // 从 SyncIR 中移除 Set
            auto& pipeAfter = syncIR_[setFlag->GetSyncIRIndex()]->pipeAfter;
            auto it0 = std::find(pipeAfter.begin(), pipeAfter.end(), setFlag);
            if (it0 != pipeAfter.end()) {
                pipeAfter.erase(it0);
            }

            // 从 SyncIR 中移除 Wait
            auto& pipeBefore = syncIR_[waitFlag->GetSyncIRIndex()]->pipeBefore;
            auto it1 = std::find(pipeBefore.begin(), pipeBefore.end(), waitFlag);
            if (it1 != pipeBefore.end()) {
                pipeBefore.erase(it1);
            }

            // 标记对象本身，避免 EventID 分配时分配给它
            setFlag->uselessSync = true;
            waitFlag->uselessSync = true;
        }
    }
    RemoveSlotRedundantSync();
    const auto pruneBarriers = llvm::sys::Process::GetEnv("PTOAS_SYNC_PRUNE_PIPE_BARRIERS");
    if (syncAnalysisMode_ == SyncAnalysisMode::NORMALSYNC && pruneBarriers && *pruneBarriers == "1") {
        removeCoveredPipeBarriers();
    }
}

namespace {

constexpr unsigned kMaxPipeBarrierPruneWindow = mlir::pto::kValue64;

bool isDataPipe(PipelineType pipe)
{
    switch (pipe) {
        case PipelineType::PIPE_M:
        case PipelineType::PIPE_MTE1:
        case PipelineType::PIPE_MTE2:
        case PipelineType::PIPE_MTE3:
        case PipelineType::PIPE_FIX:
        case PipelineType::PIPE_V:
            return true;
        default:
            return false;
    }
}

// A static set issued after the last operation on the candidate pipe
// orders that operation before a matching wait on another pipe. We only
// use it to replace a barrier when another complete ordered edge returns
// to the candidate pipe, or when a retained barrier already drains that pipe.
bool hasStraightLineDrain(const SyncIRs& ir, const SyncOperation& barrier, size_t syncCount)
{
    const unsigned first = barrier.GetDepSyncIRIndex();
    const unsigned end = barrier.GetSyncIRIndex();
    const PipelineType pipe = barrier.GetSrcPipe();
    if (first >= end || end >= ir.size() || end - first > kMaxPipeBarrierPruneWindow ||
        ir.size() > std::numeric_limits<unsigned>::max()) {
        return false;
    }

    auto* producer = dyn_cast<CompoundInstanceElement>(ir[first].get());
    auto* consumer = dyn_cast<CompoundInstanceElement>(ir[end].get());
    if (!producer || !consumer || !producer->elementOp || !consumer->elementOp || producer->kPipeValue != pipe ||
        consumer->kPipeValue != pipe || producer->elementOp->getBlock() != consumer->elementOp->getBlock() ||
        producer->elementOp == consumer->elementOp || !producer->elementOp->isBeforeInBlock(consumer->elementOp)) {
        return false;
    }

    // Do not reason across a branch, region, back edge or an opaque skipped op.
    // Requiring the latest operation on the same pipe as the starting anchor
    // also preserves earlier dependencies that used this barrier transitively.
    unsigned last = first;
    SmallVector<Operation*> modeled;
    for (unsigned i = first; i <= end; ++i) {
        auto* element = dyn_cast<CompoundInstanceElement>(ir[i].get());
        if (!element || !element->elementOp || element->macroOpInstanceId != -1 ||
            element->elementOp->getNumRegions() != 0 ||
            element->elementOp->getBlock() != producer->elementOp->getBlock() ||
            (!modeled.empty() && !modeled.back()->isBeforeInBlock(element->elementOp))) {
            return false;
        }
        modeled.push_back(element->elementOp);
        if (i != end && element->kPipeValue == pipe) {
            last = i;
        }
    }
    for (Operation* op = producer->elementOp->getNextNode(); op && op != consumer->elementOp; op = op->getNextNode()) {
        if (!llvm::is_contained(modeled, op) && (op->getNumRegions() != 0 || !isMemoryEffectFree(op))) {
            return false;
        }
    }

    SmallVector<const SyncOperation*> posted(syncCount, nullptr);
    std::array<bool, static_cast<unsigned>(PipelineType::PIPE_NUM)> ordered{};
    const auto pipeIndex = static_cast<unsigned>(pipe);
    auto visit = [&](const SyncOperation* sync) {
        if (!sync || sync->uselessSync || sync->isCompensation || sync->IsAutoSyncTailBarrier() ||
            sync->GetForEndIndex() || sync->needsLoopCompensation() || sync->hasExplicitSlotProtocol ||
            sync->slotBoundaryMasks) {
            return;
        }
        if (sync->GetType() == SyncOperation::TYPE::PIPE_BARRIER && sync->GetSrcPipe() == sync->GetDstPipe() &&
            (sync->GetSrcPipe() == PipelineType::PIPE_ALL || sync->GetSrcPipe() == pipe)) {
            ordered[pipeIndex] = true;
            return;
        }
        if (sync->eventIdNum != 1 || isSlotKeyedSync(sync) || sync->GetMechanism() != SyncOperation::MECHANISM::EVENT ||
            sync->GetSrcPipe() == sync->GetDstPipe() || !isDataPipe(sync->GetSrcPipe()) ||
            !isDataPipe(sync->GetDstPipe()) || sync->GetSyncIndex() >= posted.size()) {
            return;
        }
        const unsigned key = sync->GetSyncIndex();
        const unsigned from = static_cast<unsigned>(sync->GetSrcPipe());
        const unsigned to = static_cast<unsigned>(sync->GetDstPipe());
        if (sync->GetType() == SyncOperation::TYPE::SET_EVENT) {
            if (from == pipeIndex || ordered[from]) {
                posted[key] = sync;
            }
        } else if (
            sync->GetType() == SyncOperation::TYPE::WAIT_EVENT && posted[key] &&
            posted[key]->GetSrcPipe() == sync->GetSrcPipe() && posted[key]->GetDstPipe() == sync->GetDstPipe()) {
            ordered[to] = true;
            posted[key] = nullptr;
        }
    };
    for (const auto* sync : ir[last]->pipeAfter) {
        visit(sync);
    }
    for (unsigned i = last + 1; i <= end; ++i) {
        for (const auto* sync : ir[i]->pipeBefore) {
            if (sync == &barrier) {
                break;
            }
            visit(sync);
        }
        if (i != end) {
            for (const auto* sync : ir[i]->pipeAfter) {
                visit(sync);
            }
        }
    }
    return ordered[pipeIndex];
}

} // namespace

void RemoveRedundantSync::removeCoveredPipeBarriers()
{
    for (auto& group : syncOperations_) {
        if (group.size() != 1) {
            continue;
        }
        auto* barrier = group.front().get();
        if (!barrier || barrier->uselessSync || barrier->isCompensation || barrier->IsAutoSyncTailBarrier() ||
            barrier->GetForEndIndex() || barrier->needsLoopCompensation() ||
            barrier->GetType() != SyncOperation::TYPE::PIPE_BARRIER || barrier->GetSrcPipe() != barrier->GetDstPipe()) {
            continue;
        }
        switch (barrier->GetSrcPipe()) {
            case PipelineType::PIPE_MTE1:
            case PipelineType::PIPE_MTE2:
            case PipelineType::PIPE_MTE3:
            case PipelineType::PIPE_FIX:
                break;
            default:
                continue;
        }
        if (!hasStraightLineDrain(syncIR_, *barrier, syncOperations_.size())) {
            continue;
        }
        auto& before = syncIR_[barrier->GetSyncIRIndex()]->pipeBefore;
        auto iter = std::find(before.begin(), before.end(), barrier);
        if (iter != before.end()) {
            before.erase(iter);
            barrier->uselessSync = true;
        }
    }
}

bool RemoveRedundantSync::CheckAllSync(const SyncOperation *setFlag,
                                       const SyncOperation *waitFlag) {
    if (setFlag->slotBoundaryMasks) {
        // Planned slot edges need an alternate path at their exact iteration
        // distance. RemoveSlotRedundantSync checks that distance.
        return false;
    }
  // syncFinder 用于跟踪在当前范围内，哪些 SyncIndex 的 Set 已经被看到了。
  // 如果随后看到了对应的 Wait，说明找到了一对完整的内部同步。
  SmallVector<bool> syncFinder(syncOperations_.size(), false);

  unsigned int begin = setFlag->GetSyncIRIndex();
  unsigned int end = waitFlag->GetSyncIRIndex();
  auto forEndIndex = setFlag->GetForEndIndex();

  bool forward = setFlag->hasExplicitSlotProtocol ? !setFlag->needsLoopCompensation() : begin < end;
  if (forward) {
    // 普通的前向依赖
    return CheckRepeatSync(begin, end, syncFinder, setFlag);
  } else {
    checkCondition(forEndIndex.has_value(),
                   "setFlag expected to have forEndIndex for back-edge sync");
    auto *loopElement =
        dyn_cast<LoopInstanceElement>(syncIR_[forEndIndex.value()].get());
    checkCondition(loopElement != nullptr, "Invalid loop element for sync");
    // Back-edge pairs are still removable if the loop body or the tail span
    // already contains a complete inner pair on the same pipe dependency.
    return CheckRepeatSync(begin, loopElement->endId, syncFinder, setFlag) ||
           CheckRepeatSync(loopElement->beginId, end, syncFinder, setFlag);
  }
}

bool RemoveRedundantSync::CheckRepeatSync(unsigned int begin, unsigned int end,
                                          SmallVector<bool> &syncFinder,
                                          const SyncOperation *setFlag) {
  checkCondition(begin <= end, "expected begin <= end");
  checkSyncIRIndex(syncIR_, end);

  bool res = false;

  // 1. 检查起始节点的 Post (Set)
  for (auto &relatedSync : syncIR_[begin]->pipeAfter) {
    res = res || CanMatchedSync(syncFinder, relatedSync, setFlag);
  }

  // 2. 遍历中间节点
  for (unsigned i = begin + 1; i <= end - 1; i++) {
    checkSyncIRIndex(syncIR_, i);

    // Check Pre (Wait)
    for (auto &relatedSync : syncIR_[i]->pipeBefore) {
      res = res || CanMatchedSync(syncFinder, relatedSync, setFlag);
    }

    // Recursion into Branch
    if (auto *branchElement = dyn_cast<BranchInstanceElement>(syncIR_[i].get())) {
      if (CheckBranchBetween(branchElement, syncFinder, setFlag, end, i)) {
        return true;
      }
    }

    // Recursion into Loop
    if (auto *forElement = dyn_cast<LoopInstanceElement>(syncIR_[i].get())) {
      if (CheckLoopBetween(forElement, i)) {
        return true;
      }
    }

    // Check Post (Set)
    for (auto &relatedSync : syncIR_[i]->pipeAfter) {
      res = res || CanMatchedSync(syncFinder, relatedSync, setFlag);
    }
  }

  // 3. 检查结束节点的 Pre (Wait)
  for (auto &relatedSync : syncIR_[end]->pipeBefore) {
    res = res || CanMatchedSync(syncFinder, relatedSync, setFlag);
  }

  return res;
}

bool RemoveRedundantSync::CheckBranchBetween(
    BranchInstanceElement *branchElement, SmallVector<bool> syncFinder,
    const SyncOperation *setFlag, unsigned endId, unsigned &i) {
  // 只处理 IF_BEGIN
  if (branchElement->getBranchKind() != KindOfBranch::IF_BEGIN) {
    i = branchElement->endId;
    return false;
  }

  bool hasElseBranch = branchElement->branchId < branchElement->endId;

  // 检查 waitFlag (endId) 是否在分支内部。如果是，我们不能简单跳过分支。
  // 这里逻辑是：如果当前的冗余检查范围跨越了整个分支（即 begin 在 if 前，end 在 if 后），
  // 那么我们需要检查是否在 THEN 和 ELSE 两个路径上都找到了内部同步。
  bool endIsInsideThenBranch =
      (!hasElseBranch && endId < branchElement->endId) ||
      (hasElseBranch && endId < branchElement->branchId);
  if (endIsInsideThenBranch) {
    return false;
  }

  bool endIsInsideElseBranch = hasElseBranch &&
                               endId >= branchElement->branchId &&
                               endId < branchElement->endId;
  if (endIsInsideElseBranch) {
    i = branchElement->branchId;
    return false;
  }

  // 核心：如果两个分支都存在内部覆盖，则整体覆盖
  if (hasElseBranch) {
    bool coveredInThen = CheckRepeatSync(branchElement->beginId, branchElement->branchId, syncFinder, setFlag);
    bool coveredInElse = CheckRepeatSync(branchElement->branchId, branchElement->endId, syncFinder, setFlag);
    if (coveredInThen && coveredInElse) {
      return true;
    }
  }
  // 如果只有 Then 分支 (Implicit Else)，除非我们在 Else (空路径) 上也能找到同步（不可能），
  // 否则无法断定冗余。所以单 If 分支通常无法帮助消除跨越它的外部同步。

  i = branchElement->endId; // 跳过整个分支块
  return false;
}

bool RemoveRedundantSync::CheckLoopBetween(LoopInstanceElement *loopElement,
                                           unsigned &i) const {
  // 对于循环，保守起见暂时不深入检查内部是否覆盖外部。
  // 因为循环可能执行 0 次，如果循环内有同步，但循环不执行，外部依赖就没法满足。
  // 除非通过 Range Analysis 证明循环至少执行一次，否则这里返回 false 是安全的。
  i = loopElement->endId;
  return false;
}

bool RemoveRedundantSync::CanMatchedSync(
    SmallVector<bool>& syncFinder, SyncOperation* relatedSync, const SyncOperation* setFlag) const
{
    // STATIC set/wait flags serialize a pipe pair, not a particular root buffer.
    // A complete inner pair on the same pipe pair can cover an outer pair even
    // when the memory dependency roots differ.
    //
    // A slot-keyed pair (set_flag_dyn / wait_flag_dyn) is the exception: it
    // rendezvouses on the event lane `slotSSAExpr % slotCount`, so it orders only
    // the accesses that land on that lane. It may therefore BE covered by a
    // whole-pipe pair -- which is strictly stronger -- but it may never PROVIDE
    // coverage for another pair. Letting it do so drops the guard on every access
    // that resolves to a different slot (issue #1118).
    const bool carriedProtocol = relatedSync->hasExplicitSlotProtocol && relatedSync->needsLoopCompensation();
    const bool cannotProvideCoverage = relatedSync->uselessSync || isSlotKeyedSync(relatedSync) || carriedProtocol;
    if (cannotProvideCoverage) {
        return false;
    }

    bool isWait = (relatedSync->GetType() == SyncOperation::TYPE::WAIT_EVENT);
    bool isSet = (relatedSync->GetType() == SyncOperation::TYPE::SET_EVENT);

    // 支持 BlockSync 模式的检查
    if (syncAnalysisMode_ == SyncAnalysisMode::BLOCKSYNC) {
        isWait = isWait || (relatedSync->GetType() == SyncOperation::TYPE::SYNC_BLOCK_WAIT);
        isSet = isSet || (relatedSync->GetType() == SyncOperation::TYPE::SYNC_BLOCK_SET);
    }

    if (!isWait && !isSet) {
        return false;
    }
    const bool sameSyncIndex = relatedSync->GetSyncIndex() == setFlag->GetSyncIndex();
    if (sameSyncIndex) {
        return false;
    }
    if (relatedSync->eventIdNum > setFlag->eventIdNum) {
        return false;
    }
    if (relatedSync->isCompensation || setFlag->isCompensation) {
        return false;
    }

    // Pipe 检查：内部同步必须也是解决同样的 Src -> Dst 依赖
    const bool differentSrcPipe = relatedSync->GetSrcPipe() != setFlag->GetSrcPipe();
    if (differentSrcPipe) {
        return false;
    }
    const bool differentDstPipe = relatedSync->GetDstPipe() != setFlag->GetDstPipe();
    if (differentDstPipe) {
        return false;
    }

    // 2. 状态机逻辑
    // 如果遇到了 Set，记录下来
    if (isSet) {
        checkCondition(relatedSync->GetSyncIndex() < syncFinder.size(), "Index OOB");
        syncFinder[relatedSync->GetSyncIndex()] = true;
    }

    // 如果遇到了 Wait，且对应的 Set 之前已经遇到过 (syncFinder=true)
    // 说明我们在 [Begin, End] 范围内找到了一对完整的、同 Pipe 的同步 (Inner Pair)。
    // 这对 Inner Pair 保证了顺序，因此外部的 Pair 是冗余的。
    if (isWait) {
        checkCondition(relatedSync->GetSyncIndex() < syncFinder.size(), "Index OOB");
        if (syncFinder[relatedSync->GetSyncIndex()]) {
            return true; // Found redundant!
        }
    }

    return false;
}
