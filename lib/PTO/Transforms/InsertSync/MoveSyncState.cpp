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
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/ADT/DenseMap.h"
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

namespace {

// SyncCodegen emits a wait on a structured op's begin marker and a set
// on its end marker. The other sides of those markers are never emitted.
Operation *eventAnchor(const SyncIRs &ir, unsigned index, bool before) {
  if (index >= ir.size()) {
    return nullptr;
  }
  auto *node = ir[index].get();
  if (auto *loop = dyn_cast<LoopInstanceElement>(node)) {
    auto expected = before ? KindOfLoop::LOOP_BEGIN : KindOfLoop::LOOP_END;
    if (expected != loop->getLoopKind()) {
      return nullptr;
    }
  } else if (auto *branch = dyn_cast<BranchInstanceElement>(node)) {
    auto expected = before ? KindOfBranch::IF_BEGIN : KindOfBranch::IF_END;
    if (expected != branch->getBranchKind()) {
      return nullptr;
    }
  } else if (!isa<CompoundInstanceElement>(node)) {
    return nullptr;
  }
  return node->elementOp;
}

StringRef checkTPopPair(const SyncIRs &ir, const SyncOperation &set,
                        const SyncOperation &wait) {
  bool staticPair = set.GetType() == SyncOperation::TYPE::SET_EVENT &&
                    wait.GetType() == SyncOperation::TYPE::WAIT_EVENT &&
                    set.eventIdNum == 1 && wait.eventIdNum == 1;
  if (!staticPair ||
      set.GetSrcPipe() != wait.GetSrcPipe() || set.GetDstPipe() != wait.GetDstPipe() ||
      set.GetForEndIndex() != wait.GetForEndIndex()) {
    return "expected a matching static set/wait pair";
  }

  unsigned s = set.GetSyncIRIndex();
  unsigned w = wait.GetSyncIRIndex();
  Operation *setOp = eventAnchor(ir, s, false);
  Operation *waitOp = eventAnchor(ir, w, true);
  if (!setOp || !waitOp ||
      getSyncExecutionBlock(setOp) != getSyncExecutionBlock(waitOp)) {
    return "set and wait must execute on the same control-flow path";
  }

  // Across a fusion boundary the flattened SyncIR defines the order.
  // Within one block also check the original MLIR operation order.
  bool sameBlock = setOp->getBlock() == waitOp->getBlock();
  if (!set.GetForEndIndex()) {
    if (s >= w || setOp == waitOp || (sameBlock && !setOp->isBeforeInBlock(waitOp))) {
      return "forward set must precede wait";
    }
    return {};
  }

  unsigned end = static_cast<unsigned>(*set.GetForEndIndex());
  auto *loop = end < ir.size() ? dyn_cast<LoopInstanceElement>(ir[end].get()) : nullptr;
  if (!loop || loop->endId != end || loop->beginId >= end ||
      loop->getLoopKind() != KindOfLoop::LOOP_END || !loop->elementOp ||
      !isa<scf::ForOp, scf::WhileOp>(loop->elementOp)) {
    return "invalid carrying loop";
  }
  auto *begin = dyn_cast<LoopInstanceElement>(ir[loop->beginId].get());
  if (!begin || begin->beginId != loop->beginId ||
      begin->getLoopKind() != KindOfLoop::LOOP_BEGIN ||
      begin->endId != end || begin->elementOp != loop->elementOp ||
      getSyncExecutionBlock(setOp)->getParentOp() != loop->elementOp ||
      std::min(s, w) <= loop->beginId || std::max(s, w) >= end) {
    return "both endpoints must execute directly in the carrying loop";
  }

  // The loop is primed once. At a shared anchor, pipeBefore still consumes
  // that token strictly before pipeAfter replenishes it.
  if (w > s || (sameBlock && waitOp != setOp && !waitOp->isBeforeInBlock(setOp))) {
    return "loop-carried wait must precede set";
  }
  return {};
}

// Check the deques used by codegen independently of the indices used by
// allocation. A retired pair must be detached at both ends.
using Attachments = llvm::DenseMap<const SyncOperation *, bool>;

LogicalResult checkAttachments(func::FuncOp func, const SyncIRs &ir,
                               Attachments &attached) {
  if (attached.empty()) {
    return success();
  }
  for (auto [index, node] : llvm::enumerate(ir)) {
    for (bool before : {true, false}) {
      for (const auto *sync : before ? node->pipeBefore : node->pipeAfter) {
        auto it = attached.find(sync);
        if (it == attached.end()) {
          continue;
        }
        if (it->second || sync->uselessSync ||
            sync->GetSyncIRIndex() != index || sync->isSyncWaitType() != before) {
          return func.emitError() << "invalid TPOP event attachment #" << sync->GetSyncIndex();
        }
        it->second = true;
      }
    }
  }
  for (const auto &[sync, found] : attached) {
    if (!found && !sync->uselessSync) {
      return func.emitError() << "missing TPOP event attachment #" << sync->GetSyncIndex();
    }
  }
  return success();
}

} // namespace

LogicalResult MoveSyncState::FinalizeTPopEventPlacement(func::FuncOp func) {
  Attachments attached;
  SmallVector<std::pair<SyncOperation *, SyncOperation *>> releases;
  for (auto [id, group] : llvm::enumerate(syncOperations_)) {
    bool fifo = llvm::any_of(group, [](const auto &sync) {
      return llvm::any_of(sync->depMemInfos, [](const BaseMemInfo *info) {
        return info && info->tpop.pop;
      });
    });
    if (!fifo) {
      continue;
    }
    bool complete = group.size() == kValue2 && group[0]->GetSyncIndex() == id &&
                    group[1]->GetSyncIndex() == id && group[0]->uselessSync == group[1]->uselessSync;
    if (!complete) {
      return func.emitError() << "incomplete TPOP event pair #" << id;
    }
    auto &set = *group[0];
    auto &wait = *group[1];
    if (!set.uselessSync) {
      StringRef error = checkTPopPair(syncIR_, set, wait);
      if (!error.empty()) {
        return func.emitError() << "invalid TPOP event pair #" << id << " (set @"
                                << set.GetSyncIRIndex() << ", wait @" << wait.GetSyncIRIndex()
                                << "): " << error;
      }
      if (set.GetForEndIndex()) {
        releases.emplace_back(&set, &wait);
      }
    }
    attached.try_emplace(&set, false);
    attached.try_emplace(&wait, false);
  }
  if (failed(checkAttachments(func, syncIR_, attached))) {
    return failure();
  }
  for (auto [set, wait] : releases) {
    if (failed(enforceTPopForwardAck(syncIR_, syncOperations_, *set, *wait, func))) {
      return failure();
    }
  }
  return success();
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
