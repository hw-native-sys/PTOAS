// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

//===- PTOInsertSync.cpp - PTO Insert Synchronization for PTO Pipeline ----===//
//===----------------------------------------------------------------------===//
#include "PTO/Transforms/Passes.h"
#include "PTO/IR/PTO.h"
#include "PTO/Transforms/InsertSync/SyncCommon.h"
#include "PTO/Transforms/InsertSync/SyncMacroModel.h"
#include "PTO/Transforms/InsertSync/MemoryDependentAnalyzer.h"
#include "PTO/Transforms/InsertSync/PTOIRTranslator.h"
#include "PTO/Transforms/InsertSync/InsertSyncAnalysis.h"
#include "PTO/Transforms/InsertSync/InsertSyncDebug.h"
#include "PTO/Transforms/InsertSync/MoveSyncState.h"
#include "PTO/Transforms/InsertSync/RemoveRedundantSync.h"
#include "PTO/Transforms/InsertSync/DeduplicateSlotSync.h"
#include "PTO/Transforms/InsertSync/SyncEventIdAllocation.h"
#include "PTO/Transforms/InsertSync/SyncCodegen.h"
#include "VectorWriteCompletion.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/Dialect/Func/IR/FuncOps.h" // [FIX] 确保 FuncOp 定义可见

// [CRITICAL FIX] 必须在包含 .inc 之前设置好命名空间环境
// 将 Passes.h.inc 生成的声明包裹在 namespace mlir 中
// 此外，为了确保 Passes.h.inc 中生成的 func::FuncOp 能被解析，
// 我们需要在 pto 命名空间内给 func 做一个别名。

namespace mlir {
namespace pto {
  // [FIX] 给 mlir::func 起别名为 func，这样 .inc 文件里的 func::FuncOp 就能找到了
  namespace func = ::mlir::func;

  #define GEN_PASS_DEF_PTOINSERTSYNC
  #include "PTO/Transforms/Passes.h.inc"
} // namespace pto
} // namespace mlir

using namespace mlir;
using namespace mlir::pto;

namespace {

// ==============================================================================
// Main Pass Implementation
// ==============================================================================

static bool hasGatherScatterLikeOps(func::FuncOp func) {
  bool found = false;
  func.walk([&](Operation *op) {
    if (isa<pto::TGatherOp, pto::TGatherBOp, pto::TScatterOp, pto::MGatherOp,
            pto::MScatterOp>(op)) {
      found = true;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return found;
}

struct PTOInsertSyncPass : public mlir::pto::impl::PTOInsertSyncBase<PTOInsertSyncPass> {
    PTOInsertSyncPass() = default;
    PTOInsertSyncPass(bool enableDedup, bool inspectHelperBodies) : inspectHelperBodies(inspectHelperBodies)
    {
        deduplicateSlotEvents = enableDedup;
    }

    static bool shouldSkip(func::FuncOp func)
    {
        // Backend-partitioned PTODSL containers carry private func declarations
        // in the outer child module to model cross-child calls. Those declaration
        // funcs have a function type but no entry block arguments, so the
        // translator's argument walk must not run on them.
        // Prepared VF calls are PIPE_V anchors of their callers. Inserting
        // the outer sync protocol in the helper would count the accesses twice.
        if (func.isDeclaration() || func->hasAttr("pto.cv.prepared_vf")) {
            return true;
        }

        // If the function already contains explicit synchronization ops, do not
        // run the automatic insertion pass again (see hasExplicitSyncOps).
        return hasExplicitSyncOps(func);
    }

    void runOnOperation() override
    {
        func::FuncOp func = getOperation();
        if (shouldSkip(func)) {
            return;
        }
        if (insertConservativeBarriersForMxCFG(func, inspectHelperBodies)) {
            return;
        }

        // This pass now owns this function's automatic synchronization, so its
        // gathers may use the async overload whose completion it will emit.
        markAsyncA2A3RowMGathers(func);

        // 0. 数据结构准备
        MemoryDependentAnalyzer memAnalyzer;
        SyncIRs syncIR;
        SyncOperations syncOpsStorage;
        Buffer2MemInfoMap buffer2MemInfoMap;
        OpAccessMemInfos opAccessMemInfos;

        // 1. Translator: 构建 SyncIR
        PTOIRTranslator translator(
            syncIR, memAnalyzer, buffer2MemInfoMap, opAccessMemInfos, func, SyncAnalysisMode::NORMALSYNC);
        translator.Build(PTOIRTranslator::FusionRegionModel::AtomicVector, inspectHelperBodies);

        // One operation can still leave an asynchronous GM write outstanding.
        if (translator.getUnaggregatedSyncIRSize() <= 1) {
            completeVectorWrites(func, syncIR, isInsertSyncDebugEnabled());
            return;
        }

        dumpInsertSyncPhase("After Translator", syncIR, syncOpsStorage, func.getOperation());

        // 2. Analyzer: 依赖分析与插入逻辑 Sync
        InsertSyncAnalysis analyzer(syncIR, memAnalyzer, syncOpsStorage, func, SyncAnalysisMode::NORMALSYNC);
        // Keep the final PIPE_ALL completion barrier enabled.
        analyzer.Run(true);

        dumpInsertSyncPhase("After Analysis", syncIR, syncOpsStorage, func.getOperation());

        // [NEW] 3. Optimization: Sync Motion
        // 将不必要的 Wait 提至 Loop 外，将不必要的 Set 沉降到 Loop 后
        MoveSyncState syncMove(syncIR, syncOpsStorage);
        syncMove.Run(); // 执行优化
        if (failed(finalizeSlotSyncProtocols(syncIR, syncOpsStorage, func))) {
            signalPassFailure();
            return;
        }

        dumpInsertSyncPhase("After Sync Motion", syncIR, syncOpsStorage, func.getOperation());

        // 4. [NEW] Optimization 2: Remove Redundant Sync
        // 消除由于 Motion 或 Analysis 产生的冗余同步对。
        //
        // NOTE:
        // Current redundancy matching is pipe-pair based and may over-remove
        // set/wait around gather/scatter-like ops on A5, causing runtime mismatch
        // or vector exceptions. Keep correctness-first behavior here by skipping
        // this optimization for those kernels until dependency-aware matching is
        // added.
        if (failed(runSyncOptimizations(syncIR, syncOpsStorage, func))) {
            signalPassFailure();
            return;
        }

        SyncEventIdAllocation eventIdAllocation(syncIR, syncOpsStorage);
        eventIdAllocation.Allocate();

        dumpInsertSyncPhase("After EventId Allocation", syncIR, syncOpsStorage, func.getOperation());

        SyncCodegen codegen(syncIR, func, SyncAnalysisMode::NORMALSYNC);
        if (failed(codegen.Run())) {
            signalPassFailure();
        }
    }

    LogicalResult runSyncOptimizations(SyncIRs& syncIR, SyncOperations& syncOpsStorage, func::FuncOp func) const
    {
        if (!hasGatherScatterLikeOps(func)) {
            RemoveRedundantSync removeRedundant(syncIR, syncOpsStorage, SyncAnalysisMode::NORMALSYNC);
            removeRedundant.Run();
        }
        dumpInsertSyncPhase("After Remove Redundant Sync", syncIR, syncOpsStorage, func.getOperation());
        if (deduplicateSlotEvents) {
            deduplicateSlotEventFamilies(syncIR, syncOpsStorage);
        }
        dumpInsertSyncPhase("After Slot Event Deduplication", syncIR, syncOpsStorage, func.getOperation());
        return enforcePrimedSlotForwardAcks(syncIR, syncOpsStorage, func);
    }

    bool inspectHelperBodies = false;
};

} // namespace

std::unique_ptr<Pass> mlir::pto::createPTOInsertSyncPass(bool deduplicateSlotEvents, bool inspectHelperBodies)
{
    return std::make_unique<PTOInsertSyncPass>(deduplicateSlotEvents, inspectHelperBodies);
}
