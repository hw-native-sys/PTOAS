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
#include "../InsertSync/SyncHelperCall.h"
#include "PTO/IR/PTO.h"
#include "PTO/Transforms/InsertSync/MemoryDependentAnalyzer.h"
#include "PTO/Transforms/InsertSync/PTOIRTranslator.h"
#include "PTO/Transforms/InsertSync/SyncCommon.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir {
namespace pto {

#define GEN_PASS_DECL_PTOBUFIDSYNC
#define GEN_PASS_DEF_PTOBUFIDSYNC
#include "PTO/Transforms/Passes.h.inc"

namespace {
static bool ownsExitBarrier(func::FuncOp func)
{
    const bool helper = func->hasAttr(kPTOSimtEntryAttrName) || func->hasAttr("pto.tileop.helper") ||
        func->hasAttr("pto.ptodsl.subkernel_helper") || func->hasAttr("pto.tilelang.inline_proc") ||
        func->hasAttr("pto.oplib.instance.variant_id");
    const bool privateInstance =
        func.isPrivate() && (func->hasAttr("pto.tilelang.instance") || func->hasAttr("pto.softlib.instance"));
    if (helper || privateInstance) {
        return false;
    }
    return isPTOEntryFunction(func) || !func.isPrivate();
}

static bool hasPendingAsyncWork(const SyncIRs& syncIR)
{
    for (const auto& node : syncIR) {
        if (auto* compound = dyn_cast<CompoundInstanceElement>(node.get())) {
            auto pipe = compound->kPipeValue;
            if (pipe != PipelineType::PIPE_S && pipe != PipelineType::PIPE_UNASSIGNED) {
                return true;
            }
        } else if (isa<PlaceHolderInstanceElement>(node.get()) && isa_and_nonnull<CallOpInterface>(node->elementOp)) {
            return true;
        }
    }
    return false;
}

struct MatMte3Write {
    Operation* op;
    Operation* outerLoop;
    SmallVector<const BaseMemInfo*> defs;
};

static SmallVector<MatMte3Write> collectMatMte3Writes(const SyncIRs& syncIR)
{
    SmallVector<MatMte3Write> writes;
    for (const auto& node : syncIR) {
        const auto* cp = dyn_cast<CompoundInstanceElement>(node.get());
        if (!cp || cp->kPipeValue != PipelineType::PIPE_MTE3) {
            continue;
        }
        MatMte3Write write{cp->elementOp, nullptr, {}};
        for (const auto* info : cp->defVec) {
            if (info && info->scope == AddressSpace::MAT) {
                write.defs.push_back(info);
            }
        }
        if (write.defs.empty()) {
            continue;
        }
        for (auto* op = write.op; op; op = op->getParentOp()) {
            if (isa<LoopLikeOpInterface>(op)) {
                write.outerLoop = op;
            }
        }
        writes.push_back(std::move(write));
    }
    return writes;
}

// A later write can also precede dst on the next iteration of a shared loop.
static bool hasMatWritePredecessor(ArrayRef<MatMte3Write> writes, size_t dst,
                                   const MemoryDependentAnalyzer& memAnalyzer)
{
    for (size_t src = 0; src < writes.size(); ++src) {
        if (src == dst) {
            continue;
        }
        const bool carried = writes[dst].outerLoop && writes[dst].outerLoop == writes[src].outerLoop;
        if (src > dst && !carried) {
            continue;
        }
        DepBaseMemInfoPairVec deps;
        if (memAnalyzer.DepBetween(writes[src].defs, writes[dst].defs, deps)) {
            return true;
        }
    }
    return false;
}

// mergeGetRls erases intermediate entries while the token remains held.
static DenseSet<Operation*> collectTokenCoveredOps(const DenseMap<Operation*, BufSyncPipeBuild>& op2BufSync)
{
    DenseSet<Operation*> covered;
    for (const auto& entry : op2BufSync) {
        covered.insert(entry.first);
    }
    return covered;
}

// Cross-pipe tokens need not cover a WAW between two MTE3 writes. A loop
// without a token also needs to order a write against its own next iteration.
static void insertMatMte3WawBarriers(const SyncIRs& syncIR, const MemoryDependentAnalyzer& memAnalyzer,
                                     const DenseSet<Operation*>& tokenCovered)
{
    auto writes = collectMatMte3Writes(syncIR);
    for (auto [index, dst] : llvm::enumerate(writes)) {
        if (!dst.op) {
            continue;
        }
        const bool selfWaw = dst.outerLoop && !tokenCovered.contains(dst.op);
        if (!selfWaw && !hasMatWritePredecessor(writes, index, memAnalyzer)) {
            continue;
        }
        auto previous = dyn_cast_or_null<BarrierOp>(dst.op->getPrevNode());
        const bool ordered = previous && previous.getPipe().getPipe() == PIPE::PIPE_MTE3;
        if (ordered) {
            continue;
        }
        OpBuilder builder(dst.op);
        builder.create<BarrierOp>(dst.op->getLoc(), PipeAttr::get(builder.getContext(), PIPE::PIPE_MTE3));
    }
}

static void appendBufidExitBarriers(func::FuncOp func, const SyncIRs& syncIR)
{
    const bool needsExitBarrier = ownsExitBarrier(func) && hasPendingAsyncWork(syncIR);
    if (!needsExitBarrier) {
        return;
    }
    SmallVector<func::ReturnOp> returns;
    func.walk([&returns](func::ReturnOp ret) { returns.push_back(ret); });
    if (returns.empty()) {
        return;
    }
    OpBuilder builder(func.getContext());
    auto pipeAll = PipeAttr::get(func.getContext(), PIPE::PIPE_ALL);
    for (auto ret : returns) {
        if (isPipeAllBarrier(ret->getPrevNode())) {
            continue;
        }
        builder.setInsertionPoint(ret);
        auto barrier = builder.create<BarrierOp>(ret.getLoc(), pipeAll);
        barrier->setAttr("pto.auto_sync_tail_barrier", builder.getUnitAttr());
        // A function-level MTE3-only hint cannot drain FIX or vector work.
        barrier->setAttr("pto.auto_sync_tail_hint", builder.getStringAttr("barrier_all"));
    }
}

// Linear-scan physical id allocation with reuse. Returns failure if an
// internal sync plan invariant is broken or more than 32 physical ids remain.
static LogicalResult allocatePhysicalBufIds(func::FuncOp func, BufidSyncIdAlloc& idAlloc)
{
    std::string allocError;
    if (!idAlloc.computeLifeIntervals(&allocError)) {
        return func.emitError("bufid_sync failed life-interval construction: ") << allocError;
    }
    idAlloc.linearScanAllocate();
    idAlloc.compactPhysicalIds();
    if (idAlloc.needsReuse()) {
        if (!idAlloc.reuseIds(&allocError)) {
            return func.emitError("bufid_sync failed id reuse: ") << allocError;
        }
        idAlloc.compactPhysicalIds();
    }
    if (idAlloc.needsReuse()) {
        return func.emitError("bufid_sync requires more than 32 physical buf ids after reuse");
    }
    return success();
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
        return;
    }
    BufidSyncAnalysis analysis(syncIR, memAnalyzer, func, enableBufidSyncDebug);
    analysis.collectDependencies();
    analysis.classifyTiles();
    analysis.allocateVirtualBufIds();
    analysis.insertSyncOperations();
    analysis.optimizeSamePipeMerge();
    const auto tokenCovered = collectTokenCoveredOps(analysis.getOp2BufSync());
    const bool needsBufIds = !tokenCovered.empty();
    if (needsBufIds && failed(allocateAndEmit(func, analysis, syncIR))) {
        return signalPassFailure();
    }
    insertMatMte3WawBarriers(syncIR, memAnalyzer, tokenCovered);
    appendBufidExitBarriers(func, syncIR);
}

LogicalResult PTOBufidSyncPass::allocateAndEmit(func::FuncOp func, BufidSyncAnalysis& analysis, SyncIRs& syncIR)
{
    constexpr unsigned kMaxPhysicalBufIdCount = 32;
    BufidSyncIdAlloc idAlloc(
        analysis.getVirtualBufIds(), analysis.getOp2BufSync(), syncIR, kMaxPhysicalBufIdCount, enableBufidSyncDebug);
    if (failed(allocatePhysicalBufIds(func, idAlloc))) {
        return failure();
    }

    const auto& logicToPhysical = idAlloc.getLogicToPhysical();
    analysis.setLogicToPhysicalId(logicToPhysical);
    analysis.mergeGetRls();

    std::string validationError;
    const auto& op2BufSync = analysis.getOp2BufSync();
    const bool validNesting = validateEmittedPhysicalIdNesting(func, op2BufSync, logicToPhysical, &validationError);
    if (!validNesting) {
        return func.emitError("bufid_sync produced invalid physical bufid nesting: ") << validationError;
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
