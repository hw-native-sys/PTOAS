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

#ifndef MLIR_DIALECT_PTO_TRANSFORMS_INJECTSYNC_SYNCCODEGEN_H
#define MLIR_DIALECT_PTO_TRANSFORMS_INJECTSYNC_SYNCCODEGEN_H
 
#include "PTO/Transforms/InsertSync/SyncCommon.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Support/LogicalResult.h"
 
namespace mlir {
namespace pto {
 
/// 记录每个 Op 前后需要插入的同步指令
struct SyncPipeBuild {
  SyncOps pipeBefore;
  SyncOps pipeAfter;
};
 
class SyncCodegen {
public:
    SyncCodegen(SyncIRs& syncIR, func::FuncOp func, SyncAnalysisMode syncAnalysisMode)
        : syncIR_(syncIR), func_(func), syncAnalysisMode_(syncAnalysisMode) {};

    ~SyncCodegen() = default;

    /// 入口函数：执行代码生成
    LogicalResult Run();

    /// True if a set/wait hazard reached emission with NO event id, i.e. with no
    /// mechanism realised. `Run()` emits a diagnostic for each such hazard; the caller
    /// decides whether that fails the pass. See the guard in `SyncInsert`.
    bool sawUnrealisedHazard() const { return sawUnrealisedHazard_; }

private:
    bool sawUnrealisedHazard_ = false;

    // --- 核心插入逻辑 ---
    void SyncInsert(IRRewriter& rewriter, Operation* op, SyncOperation* sync, bool beforeInsert);

    // --- 预处理：构建 op2InsertSync 映射 ---
    void UpdateOpInsertSync();
    void UpdateCompoundOpInsertSync(CompoundInstanceElement* nowCompound);
    void updatePlaceHolderOpInsertSync(PlaceHolderInstanceElement* placeHolder);
    void UpdateLoopOpInsertSync(LoopInstanceElement* nowElement);
    void UpdateBranchOpInsertSync(BranchInstanceElement* nowElement);

    // --- 指令生成 ---
    void CreateBarrierOp(IRRewriter& rewriter, Operation* op, const SyncOperation* sync, bool beforeInsert);

    // Insert the compiler tail-clean barrier right before function return.
    void AppendAutoSyncTailBarrierIfNeeded(IRRewriter& rewriter);

    void CreateSetWaitOpForSingleBuffer(
        IRRewriter& rewriter, Operation* op, SyncOperation* sync, bool beforeInsert) const;

    void CreateSetWaitOpForMultiBuffer(
        IRRewriter& rewriter, Operation* op, SyncOperation* sync, bool beforeInsert) const;

    void CreateBlockSyncBarrierOp(IRRewriter& rewriter, Operation* op, const SyncOperation* sync, bool beforeInsert);

    // --- 辅助函数 ---

    // 生成用于多缓冲 ID 选择的 Value (e.g., select(cond, id0, id1))
    Value GetBufferSelected(IRRewriter& rewriter, Operation* op, SyncOperation* sync);

    // 生成嵌套循环的计数器 (用于多缓冲切换)
    Value createNestedIndexModular(IRRewriter& rewriter, Operation* defineOp);
    void emitSyncListWithFence(
        IRRewriter& rewriter, Operation* op, const SyncOps& ops, bool before, bool withFence);

private:
    SyncIRs& syncIR_;
    func::FuncOp func_;
    SyncAnalysisMode syncAnalysisMode_;

    // 记录 Op -> Sync 的映射
    DenseMap<const Operation*, SyncPipeBuild> op2InsertSync;

    // 记录 Loop -> Counter 的映射 (缓存)
    DenseMap<Operation*, Value> loop2BufferCounter;

    // 记录 SyncIndex -> EventID Value 的映射 (缓存)
    DenseMap<unsigned, Value> SyncIndex2SelectBuffer;

    // Deferred tail-clean barrier requested by sync analysis.
    bool pendingAutoSyncTailBarrier_ = false;
};
 
} // namespace pto
} // namespace mlir
 
#endif // MLIR_DIALECT_PTO_TRANSFORMS_INJECTSYNC_SYNCCODEGEN_HN_H
