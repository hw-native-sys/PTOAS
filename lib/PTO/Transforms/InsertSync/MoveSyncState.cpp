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

#include "PTO/Transforms/InsertSync/MoveSyncState.h"
#include "llvm/ADT/STLExtras.h" // For llvm::reverse

#define DEBUG_TYPE "pto-inject-sync"

using namespace mlir;
using namespace mlir::pto;

void MoveSyncState::Run() {
  MoveOutBranchSync();
  MoveForSync();
}

void MoveSyncState::MoveSyncToAnchor(SyncOperation *s, unsigned targetIndex, bool insertBefore)
{
    checkSyncIRIndex(syncIR_, targetIndex);
    if (insertBefore) {
        syncIR_[targetIndex]->pipeBefore.push_back(s);
    } else {
        syncIR_[targetIndex]->pipeAfter.push_front(s);
    }
    s->SetSyncIRIndex(targetIndex);

    auto &syncPair = syncOperations_[s->GetSyncIndex()];
    const bool hasPair = syncPair.size() >= 2;
    if (!hasPair) {
        return;
    }
    auto *setOp = syncPair[0].get();
    auto *waitOp = syncPair[1].get();
    const bool slotKeyedPair = isSlotKeyedSync(setOp) || isSlotKeyedSync(waitOp);
    if (slotKeyedPair &&
        !isSlotValueAvailableAtAnchor(s->slotSSAExpr, syncIR_[targetIndex]->elementOp, insertBefore, dominance_)) {
        // Keep motion so both endpoints execute equally often on every path.
        // Use the updated indices to decide whether loop priming is still safe.
        degradeSlotSyncPairToStatic(*setOp, *waitOp);
    }
}

// ============================================================================
// Branch (If/Else) Logic
// ============================================================================

void MoveSyncState::MoveOutBranchSync() {
  for (auto &e : syncIR_) {
    if (auto *branchElement = dyn_cast<BranchInstanceElement>(e.get())) {
      // 只处理 IF_BEGIN，它是整个 Block 的入口
      if (branchElement->getBranchKind() == KindOfBranch::IF_BEGIN) {
        std::pair<unsigned, unsigned> bound = {branchElement->beginId,
                                               branchElement->endId};

        // 1. 遍历 THEN 分支内的指令
        for (unsigned i = branchElement->beginId + 1;
             i < branchElement->branchId; i++) {
          PlanMoveOutBranchSync(
              syncIR_[i].get(),
              {branchElement->beginId, branchElement->branchId}, bound);
        }

        // 如果没有 ELSE 分支，跳过
        if (branchElement->endId == branchElement->branchId) {
          continue;
        }

        // 2. 遍历 ELSE 分支内的指令
        for (unsigned i = branchElement->branchId + 1; i < branchElement->endId;
             i++) {
          PlanMoveOutBranchSync(syncIR_[i].get(),
                                {branchElement->branchId, branchElement->endId},
                                bound);
        }
      }
    }
  }
}

void MoveSyncState::PlanMoveOutBranchSync(
    InstanceElement *e, std::pair<unsigned int, unsigned int> pair,
    std::pair<unsigned int, unsigned int> bound) {
  // 处理 PipeBefore (Wait/Barrier) - 保持优化 (Hoist Wait)
  SyncOps newPipeBefore;
  for (auto &s : e->pipeBefore) {
    PlanMoveOutIfWaitSync(newPipeBefore, s, pair, bound);
  }
  e->pipeBefore = newPipeBefore;

  // 处理 PipeAfter (Set) - Sink Set out of If/Else when the matched Wait is
  // outside the branch region.
  //
  // This avoids branch-local event production followed by waits after the join
  // point, which can deadlock if a wait consumes a flag that was not produced
  // on the taken branch. Sinking the conditional sets to IF_END makes the join
  // point behave like a single merged signal.
  SyncOps newPipeAfter;
  for (auto &s : llvm::reverse(e->pipeAfter)) {
    PlanMoveOutIfSetSync(newPipeAfter, s, pair, bound);
  }
  e->pipeAfter = newPipeAfter;
}

void MoveSyncState::PlanMoveOutIfWaitSync(
    SyncOps& newPipeBefore, SyncOperation* s, std::pair<unsigned int, unsigned int> pair,
    std::pair<unsigned int, unsigned int> bound)
{
    // 只处理 WaitEvent
    const bool isOtherSyncType =
        s->GetType() != SyncOperation::TYPE::WAIT_EVENT && s->GetType() != SyncOperation::TYPE::SYNC_BLOCK_WAIT;
    if (isOtherSyncType) {
        newPipeBefore.push_back(s);
        return;
    }

    auto& syncPair = syncOperations_[s->GetSyncIndex()];
    checkCondition(!syncPair.empty(), "expected syncPair not to be empty");

    // 找到配对的 Set 操作
    auto* setSync = syncPair[0].get();

    // 如果 Set 操作在 If 块的外部 (index < pair.first 或 index > pair.second)
    // 那么这个 Wait 可以被提至 If 之前 (bound.first)
    const bool setOutsideBranch =
        (setSync->GetSyncIRIndex() >= pair.second) || (setSync->GetSyncIRIndex() <= pair.first);
    if (setOutsideBranch) {
        // [Optimization]: Hoist Wait out of If
        MoveSyncToAnchor(s, bound.first, true);
    } else {
        // 无法移动，保留在原地
        newPipeBefore.push_back(s);
    }
}

void MoveSyncState::PlanMoveOutIfSetSync(
    SyncOps& newPipeAfter, SyncOperation* s, std::pair<unsigned int, unsigned int> pair,
    std::pair<unsigned int, unsigned int> bound)
{
    const bool isOtherSyncType =
        s->GetType() != SyncOperation::TYPE::SET_EVENT && s->GetType() != SyncOperation::TYPE::SYNC_BLOCK_SET;
    if (isOtherSyncType) {
        newPipeAfter.push_back(s);
        return;
    }

    auto& syncPair = syncOperations_[s->GetSyncIndex()];
    checkCondition(syncPair.size() > 1, "expected syncPair size > 1");

    // 找到配对的 Wait 操作
    auto* waitSync = syncPair[1].get();

    // 如果 Wait 操作在 If 块的外部
    // 那么这个 Set 可以沉降到 If 之后 (bound.second)
    const bool waitOutsideBranch =
        (waitSync->GetSyncIRIndex() >= pair.second) || (waitSync->GetSyncIRIndex() <= pair.first);
    if (waitOutsideBranch) {
        // [Optimization]: Sink Set out of If
        MoveSyncToAnchor(s, bound.second, false);
    } else {
        newPipeAfter.push_back(s);
    }
}

// ============================================================================
// Loop Optimization Logic
// ============================================================================

void MoveSyncState::MoveForSync() {
  for (auto &e : syncIR_) {
    if (auto *forCompound = dyn_cast<LoopInstanceElement>(e.get())) {
      // 找到 Loop End 节点（代表循环体的结束）
      if (forCompound->getLoopKind() == KindOfLoop::LOOP_END) {
        if (forCompound->ignore_block_sync_move_out) {
          continue;
        }
        // 遍历循环体内的所有指令
        for (unsigned i = forCompound->beginId + 1; i < forCompound->endId; i++) {
          MoveOutSync(syncIR_[i].get(),
                      {forCompound->beginId, forCompound->endId});
        }
      }
    }
  }
}

void MoveSyncState::MoveOutSync(InstanceElement *e,
                                std::pair<unsigned int, unsigned int> pair) {
  checkCondition(pair.first < e->GetIndex() && e->GetIndex() < pair.second,
                 "MoveOutSync expected element to be within pair bounds");

  // 处理 PipeBefore (Wait/Barrier)
  SyncOps newPipeBefore;
  for (auto &s : e->pipeBefore) {
    PlanMoveOutWaitSync(newPipeBefore, s, pair);
  }
  e->pipeBefore = newPipeBefore;

  // 处理 PipeAfter (Set)
  SyncOps newPipeAfter;
  for (auto &s : llvm::reverse(e->pipeAfter)) {
    PlanMoveOutSetSync(newPipeAfter, s, pair);
  }
  e->pipeAfter = newPipeAfter;
}

void MoveSyncState::PlanMoveOutWaitSync(
    SyncOps& newPipeBefore, SyncOperation* s, std::pair<unsigned int, unsigned int> pair)
{
    const bool isOtherSyncType =
        s->GetType() != SyncOperation::TYPE::WAIT_EVENT && s->GetType() != SyncOperation::TYPE::SYNC_BLOCK_WAIT;
    if (isOtherSyncType) {
        newPipeBefore.push_back(s);
        return;
    }

    // Loop-carried wait must stay in the loop body; hoisting it to loop-head
    // can break the per-iteration handshake when later passes rewrite IDs.
    const bool carriedByCurrentLoop =
        s->GetForEndIndex().has_value() && static_cast<unsigned>(s->GetForEndIndex().value()) == pair.second;
    if (carriedByCurrentLoop) {
        newPipeBefore.push_back(s);
        return;
    }

    auto& syncPair = syncOperations_[s->GetSyncIndex()];
    checkCondition(!syncPair.empty(), "expected syncPair not to be empty");
    auto* setSync = syncPair[0].get();

    // 如果 Set 操作在 Loop 外部 (index > loop_end 或 index < loop_begin)
    // 说明依赖不来自循环内部（非 Loop-Carried Dependency）
    // 可以将 Wait 提至 Loop Begin 之前
    const bool setOutsideLoop = (setSync->GetSyncIRIndex() > pair.second) || (setSync->GetSyncIRIndex() < pair.first);
    if (setOutsideLoop) {
        // [Optimization]: Hoist Wait out of Loop
        MoveSyncToAnchor(s, pair.first, true);
        return;
    }

    // 否则依赖来自循环内部，必须在循环内等待
    newPipeBefore.push_back(s);
}

void MoveSyncState::PlanMoveOutSetSync(
    SyncOps& newPipeAfter, SyncOperation* s, const std::pair<unsigned int, unsigned int> pair)
{
    const bool isOtherSyncType =
        s->GetType() != SyncOperation::TYPE::SET_EVENT && s->GetType() != SyncOperation::TYPE::SYNC_BLOCK_SET;
    if (isOtherSyncType) {
        newPipeAfter.push_back(s);
        return;
    }

    // Loop-carried set participates in the loop head/tail schedule and must not
    // be sunk out of the loop by local motion rules.
    const bool carriedByCurrentLoop =
        s->GetForEndIndex().has_value() && static_cast<unsigned>(s->GetForEndIndex().value()) == pair.second;
    if (carriedByCurrentLoop) {
        newPipeAfter.push_back(s);
        return;
    }

    auto& syncPair = syncOperations_[s->GetSyncIndex()];
    checkCondition(syncPair.size() > 1, "expected syncPair size > 1");
    auto* waitSync = syncPair[1].get();

    // 如果 Wait 操作在 Loop 外部
    // 说明循环内产生的信号，只在循环外被消费
    // 可以将 Set 沉降到 Loop End 之后
    const bool waitOutsideLoop =
        (waitSync->GetSyncIRIndex() > pair.second) || (waitSync->GetSyncIRIndex() < pair.first);
    if (waitOutsideLoop) {
        // [Optimization]: Sink Set out of Loop
        MoveSyncToAnchor(s, pair.second, false);
        return;
    }

    newPipeAfter.push_back(s);
}
