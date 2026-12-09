// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include <string>
#include "BufidSyncAnalysis.h"
#include "BufidSyncCodegen.h"
#include "BufidSyncIdAlloc.h"
#include "PTO/IR/PTO.h"
#include "PTO/Support/CodeConstants.h"
#include "PTO/Transforms/InsertSync/MemoryDependentAnalyzer.h"
#include "PTO/Transforms/InsertSync/PTOIRTranslator.h"
#include "PTO/Transforms/InsertSync/SyncCommon.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/Support/Debug.h"


#define DEBUG_TYPE "pto-bufid-sync"

namespace mlir {
namespace pto {

#define GEN_PASS_DECL_PTOBUFIDSYNC
#define GEN_PASS_DEF_PTOBUFIDSYNC
#include "PTO/Transforms/Passes.h.inc"

namespace {
// Linear-scan physical id allocation with reuse. Returns failure if the
// function still needs more than the available physical buf ids after reuse.
static LogicalResult allocatePhysicalBufIds(BufidSyncIdAlloc &idAlloc) {
  idAlloc.computeLifeIntervals();
  idAlloc.linearScanAllocate();
  idAlloc.compactPhysicalIds();
  if (idAlloc.needsReuse()) {
    idAlloc.reuseIds();
    idAlloc.compactPhysicalIds();
  }
  return failure(idAlloc.needsReuse());
}

struct PTOBufidSyncPass
    : public impl::PTOBufidSyncBase<PTOBufidSyncPass> {
    PTOBufidSyncPass() = default;
    PTOBufidSyncPass(const PTOBufidSyncOptions& options, bool inspectHelperBodies)
        : inspectHelperBodies(inspectHelperBodies)
    {
        enableBufidSyncDebug = options.enableBufidSyncDebug;
    }
    void runOnOperation() override;

private:
    bool inspectHelperBodies = false;
    // Allocate physical buf ids for the collected syncs and emit the get_buf /
    // rls_buf ops. Returns failure (with an emitted diagnostic) on id overflow,
    // invalid nesting, or a codegen error; the caller signals pass failure.
    LogicalResult allocateAndEmit(func::FuncOp func, BufidSyncAnalysis& analysis, SyncIRs& syncIR);
};
} // namespace

void PTOBufidSyncPass::runOnOperation()
{
    func::FuncOp func = getOperation();
    if (func.isDeclaration()) {
        return;
    }
    if (Operation* syncOp = findExplicitIntraCoreSyncOp(func)) {
        syncOp->emitError() << "bufid_sync cannot run on function '@" << func.getSymName()
                            << "' containing manual intra-core synchronization op '" << syncOp->getName()
                            << "'; mixing manual and automatic synchronization is not supported "
                               "(remove manual intra-core sync to use --enable-bufid_sync, or "
                               "disable --enable-bufid_sync for manual synchronization)";
        signalPassFailure();
        return;
    }
    if (insertConservativeBarriersForMxCFG(func, inspectHelperBodies)) {
        return;
    }
    if (enableBufidSyncDebug) {
        llvm::outs() << "[bufid_sync] STEP 0: Build SyncIR...\n";
    }
    SyncIRs syncIR;
    Buffer2MemInfoMap buffer2MemInfoMap;
    OpAccessMemInfos opAccessMemInfos;
    MemoryDependentAnalyzer memAnalyzer;
    PTOIRTranslator translator(
        syncIR, memAnalyzer, buffer2MemInfoMap, opAccessMemInfos, func, SyncAnalysisMode::NORMALSYNC);
    translator.Build(PTOIRTranslator::FusionRegionModel::PerOperation, inspectHelperBodies);
    if (enableBufidSyncDebug) {
        llvm::outs() << "[bufid_sync] STEP 0 done: syncIR size=" << syncIR.size() << "\n";
    }
    if (syncIR.empty()) {
        LLVM_DEBUG(llvm::dbgs() << "bufid_sync: SyncIR is empty, nothing to do.\n");
        return;
    }

    BufidSyncAnalysis analysis(syncIR, memAnalyzer, func, enableBufidSyncDebug);
    analysis.collectDependencies();
    analysis.classifyTiles();
    analysis.allocateVirtualBufIds();
    analysis.insertSyncOperations();
    analysis.optimizeSamePipeMerge();
    if (analysis.getOp2BufSync().empty()) {
        if (enableBufidSyncDebug) {
            llvm::outs() << "[bufid_sync] No sync operations to insert, done.\n";
        }
        return;
    }

    if (failed(allocateAndEmit(func, analysis, syncIR))) {
        signalPassFailure();
    }
}

LogicalResult PTOBufidSyncPass::allocateAndEmit(func::FuncOp func,
                                                BufidSyncAnalysis &analysis,
                                                SyncIRs &syncIR) {
  BufidSyncIdAlloc idAlloc(analysis.getVirtualBufIds(), analysis.getOp2BufSync(),
                           syncIR, mlir::pto::kValue32, enableBufidSyncDebug);
  if (failed(allocatePhysicalBufIds(idAlloc))) {
    return func.emitError("bufid_sync requires more than 32 physical buf ids "
                          "after reuse");
  }

  analysis.setLogicToPhysicalId(idAlloc.getLogicToPhysical());
  analysis.mergeGetRls();

  std::string validationError;
  if (!idAlloc.validateNoSamePhysicalIdNesting(&validationError)) {
    return func.emitError("bufid_sync produced invalid physical bufid nesting: ")
           << validationError;
  }

  BufidSyncCodegen codegen(func, analysis.getOp2BufSync(), idAlloc);
  return codegen.run();
}

std::unique_ptr<Pass> createPTOBufidSyncPass(const PTOBufidSyncOptions& options, bool inspectHelperBodies)
{
    return std::make_unique<PTOBufidSyncPass>(options, inspectHelperBodies);
}

} // namespace pto
} // namespace mlir
