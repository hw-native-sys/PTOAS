// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include <algorithm>

#include "PTO/IR/PTO.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "BufidSyncCodegen.h"


#define DEBUG_TYPE "pto-bufid-sync"

using namespace mlir;
using namespace mlir::pto;

namespace {

std::optional<pto::SyncOpType> lookupPipelineSyncOpType(PipelineType pipe)
{
    switch (pipe) {
        case PipelineType::PIPE_MTE2:
            return pto::SyncOpType::TLOAD;
        case PipelineType::PIPE_MTE3:
            return pto::SyncOpType::TSTORE_VEC;
        case PipelineType::PIPE_FIX:
            return pto::SyncOpType::TSTORE_ACC;
        case PipelineType::PIPE_MTE1:
            return pto::SyncOpType::TMOV_M2L;
        case PipelineType::PIPE_V:
            return pto::SyncOpType::TVEC;
        case PipelineType::PIPE_M:
            return pto::SyncOpType::TMATMUL;
        default:
            return std::nullopt;
    }
}

LogicalResult emitSingleFencePair(
    Operation* op, IRRewriter& rewriter, const DenseMap<int, int>& logicToPhysical, const BufSyncOperation& fence,
    Operation*& afterCursor)
{
    auto syncOpType = lookupPipelineSyncOpType(fence.pipe);
    if (!syncOpType) {
        op->emitError("bufid_sync cannot encode fence for unsupported pipe ") << static_cast<int>(fence.pipe);
        return failure();
    }
    uint32_t physicalId = static_cast<uint32_t>(logicToPhysical.lookup(fence.logicId));
    auto opTypeAttr = pto::PipeEventTypeAttr::get(rewriter.getContext(), *syncOpType);
    if (!afterCursor) {
        rewriter.setInsertionPoint(op);
        rewriter.create<pto::GetBufOp>(op->getLoc(), opTypeAttr, physicalId, 0);
        rewriter.create<pto::RlsBufOp>(op->getLoc(), opTypeAttr, physicalId, 0);
        return success();
    }
    rewriter.setInsertionPointAfter(afterCursor);
    afterCursor = rewriter.create<pto::GetBufOp>(op->getLoc(), opTypeAttr, physicalId, 0).getOperation();
    rewriter.setInsertionPointAfter(afterCursor);
    afterCursor = rewriter.create<pto::RlsBufOp>(op->getLoc(), opTypeAttr, physicalId, 0).getOperation();
    return success();
}

LogicalResult emitFencePairsBefore(
    Operation* op, IRRewriter& rewriter, const DenseMap<int, int>& logicToPhysical, ArrayRef<BufSyncOperation> fences)
{
    Operation* noCursor = nullptr;
    for (const auto& fence : fences) {
        if (failed(emitSingleFencePair(op, rewriter, logicToPhysical, fence, noCursor))) {
            return failure();
        }
    }
    return success();
}

LogicalResult emitFencePairsAfter(
    Operation* op, IRRewriter& rewriter, const DenseMap<int, int>& logicToPhysical, size_t emittedAfterCount,
    ArrayRef<BufSyncOperation> fences)
{
    if (fences.empty()) {
        return success();
    }
    if (op->hasTrait<OpTrait::IsTerminator>()) {
        return emitFencePairsBefore(op, rewriter, logicToPhysical, fences);
    }
    Operation* cursor = op;
    for (size_t idx = 0; idx < emittedAfterCount && cursor->getNextNode(); ++idx) {
        cursor = cursor->getNextNode();
    }
    for (const auto& fence : fences) {
        if (failed(emitSingleFencePair(op, rewriter, logicToPhysical, fence, cursor))) {
            return failure();
        }
    }
    return success();
}

} // namespace

std::optional<pto::SyncOpType> BufidSyncCodegen::mapPipelineToSyncOpType(PipelineType pipe) const
{
    return lookupPipelineSyncOpType(pipe);
}

pto::PipeEventTypeAttr
BufidSyncCodegen::getOpTypeAttr(Builder &builder,
                                pto::SyncOpType opType) const {
  return pto::PipeEventTypeAttr::get(builder.getContext(), opType);
}

LogicalResult BufidSyncCodegen::emitGetBufs(Operation *op, IRRewriter &rewriter,
                                            ArrayRef<BufSyncOperation> pipeBefore) {
  for (auto &syncBefore : pipeBefore) {
    int physicalId = idAlloc_.getLogicToPhysical().lookup(syncBefore.logicId);
    auto syncOpType = mapPipelineToSyncOpType(syncBefore.pipe);
    if (!syncOpType) {
      op->emitError("bufid_sync cannot encode get_buf for unsupported pipe ")
          << static_cast<int>(syncBefore.pipe);
      return failure();
    }

    rewriter.setInsertionPoint(op);
    auto opTypeAttr = getOpTypeAttr(rewriter, *syncOpType);
    rewriter.create<pto::GetBufOp>(op->getLoc(), opTypeAttr,
                                   static_cast<uint32_t>(physicalId), 0);
  }
  return success();
}

LogicalResult BufidSyncCodegen::emitRlsBufs(Operation *op, IRRewriter &rewriter,
                                            ArrayRef<BufSyncOperation> pipeAfter) {
  for (auto &syncAfter : pipeAfter) {
    int physicalId = idAlloc_.getLogicToPhysical().lookup(syncAfter.logicId);
    auto syncOpType = mapPipelineToSyncOpType(syncAfter.pipe);
    if (!syncOpType) {
      op->emitError("bufid_sync cannot encode rls_buf for unsupported pipe ")
          << static_cast<int>(syncAfter.pipe);
      return failure();
    }

    if (op->hasTrait<OpTrait::IsTerminator>()) {
      rewriter.setInsertionPoint(op);
    } else {
      rewriter.setInsertionPointAfter(op);
    }
    Attribute opTypeAttr = getOpTypeAttr(rewriter, *syncOpType);
    rewriter.create<pto::RlsBufOp>(op->getLoc(), opTypeAttr,
                                   static_cast<uint32_t>(physicalId), 0);
  }
  return success();
}

LogicalResult BufidSyncCodegen::run()
{
    MLIRContext* ctx = func_->getContext();
    IRRewriter rewriter(ctx);
    const DenseMap<int, int>& logicToPhysical = idAlloc_.getLogicToPhysical();

    WalkResult walkResult = func_->walk<WalkOrder::PreOrder>([this, &rewriter, &logicToPhysical](Operation* op) {
        auto it = op2BufSync_.find(op);
        if (it == op2BufSync_.end()) {
            return WalkResult::advance();
        }

        const auto& build = it->second;
        SmallVector<BufSyncOperation> beforeFence(build.beforeFence.begin(), build.beforeFence.end());
        SmallVector<BufSyncOperation> pipeBefore(build.pipeBefore.begin(), build.pipeBefore.end());
        SmallVector<BufSyncOperation> pipeAfter(build.pipeAfter.begin(), build.pipeAfter.end());
        SmallVector<BufSyncOperation> afterFence(build.afterFence.begin(), build.afterFence.end());
        sortBufSyncListByKey(logicToPhysical, beforeFence);
        sortBufSyncListByKey(logicToPhysical, pipeBefore);
        sortBufSyncListByKey(logicToPhysical, pipeAfter, true);
        sortBufSyncListByKey(logicToPhysical, afterFence);

        if (failed(emitFencePairsBefore(op, rewriter, logicToPhysical, beforeFence))) {
            return WalkResult::interrupt();
        }
        if (failed(emitGetBufs(op, rewriter, pipeBefore)) || failed(emitRlsBufs(op, rewriter, pipeAfter))) {
            return WalkResult::interrupt();
        }
        if (failed(emitFencePairsAfter(op, rewriter, logicToPhysical, pipeAfter.size(), afterFence))) {
            return WalkResult::interrupt();
        }
        return WalkResult::advance();
    });
    return failure(walkResult.wasInterrupted());
}
