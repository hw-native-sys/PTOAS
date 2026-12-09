// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

//===- PTOInjectBarrierAllSync.cpp - Conservative sync barriers -----------===//
//===----------------------------------------------------------------------===//

#include "PTO/Transforms/Passes.h"
#include "../InsertSync/SyncHelperCall.h"
#include "PTO/IR/PTO.h"
#include "PTO/Transforms/InsertSync/PTOIRTranslator.h"
#include "PTO/Transforms/InsertSync/SyncCommon.h"
#include "PTO/Transforms/InsertSync/SyncMacroModel.h"
#include "llvm/ADT/DenseSet.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include <iterator>

namespace mlir {
namespace pto {
namespace func = ::mlir::func;

#define GEN_PASS_DEF_PTOINJECTBARRIERALLSYNC
#include "PTO/Transforms/Passes.h.inc"

} // namespace pto
} // namespace mlir

using namespace mlir;
using namespace mlir::pto;

namespace {

static bool hasReadOrWriteMemoryEffect(Operation* op)
{
    auto memEffect = dyn_cast<MemoryEffectOpInterface>(op);
    return memEffect && (memEffect.hasEffect<MemoryEffects::Read>() || memEffect.hasEffect<MemoryEffects::Write>());
}

static bool hasPreviousPipeAllBarrier(Operation *op) {
  Block *block = op->getBlock();
  if (!block) {
    return false;
  }
  auto it = op->getIterator();
  if (it == block->begin()) {
    return false;
  }
  return isPipeAllBarrier(&*std::prev(it));
}

static bool shouldInjectBarrierAllBefore(Operation *op) {
  Dialect *dialect = op->getDialect();
  if (!dialect ||
      dialect->getNamespace() != pto::PTODialect::getDialectNamespace()) {
    return false;
  }

  return isa<pto::OpPipeInterface>(op) && hasReadOrWriteMemoryEffect(op);
}

static llvm::DenseSet<Operation*> getAtomicVectorFusions(func::FuncOp func)
{
    if (!func.walk([](FusionRegionOp) { return WalkResult::interrupt(); }).wasInterrupted()) {
        return {};
    }

    SyncIRs syncIR;
    Buffer2MemInfoMap bufferInfo;
    OpAccessMemInfos accessInfo;
    MemoryDependentAnalyzer analyzer;
    PTOIRTranslator translator(syncIR, analyzer, bufferInfo, accessInfo, func, SyncAnalysisMode::NORMALSYNC);
    translator.Build(PTOIRTranslator::FusionRegionModel::AtomicVector);

    llvm::DenseSet<Operation*> regions;
    for (const auto& node : syncIR) {
        const bool foldedRegion = isa<CompoundInstanceElement>(node.get()) &&
            isa_and_nonnull<FusionRegionOp>(node->elementOp);
        if (foldedRegion) {
            regions.insert(node->elementOp);
        }
    }
    return regions;
}

static void insertBarrierAll(func::FuncOp func, bool cfgFallback)
{
    // PIPE_ALL orders consecutive accesses and the final completion. For a
    // multi-block CFG it needs no set/wait pair to cross a conditional edge.
    markAsyncA2A3RowMGathers(func);
    const auto atomicFusions = cfgFallback ? getAtomicVectorFusions(func) : llvm::DenseSet<Operation*>{};
    SmallVector<Operation*> insertionPoints;
    bool hasAccess = false;
    func.walk<WalkOrder::PreOrder>([&](Operation* op) {
        const bool atomicFusion = atomicFusions.contains(op);
        const bool hasOpaquePipe = isa<OpPipeInterface>(op) && !isa<MemoryEffectOpInterface>(op);
        const bool opaque = cfgFallback && (hasOpaquePipe || hasImplicitMxScaleAccess(op) ||
            isa<CallOpInterface>(op) || getSyncMacroModel(op));
        if (atomicFusion || opaque || shouldInjectBarrierAllBefore(op)) {
            hasAccess = true;
            if (!hasPreviousPipeAllBarrier(op)) {
                insertionPoints.push_back(op);
            }
        }
        // A folded vector group is fenced at its boundary. Other groups still
        // need ordering between their own accesses.
        return atomicFusion ? WalkResult::skip() : WalkResult::advance();
    });
    if (!hasAccess) {
        return;
    }
    func.walk([&](func::ReturnOp ret) {
        if (!hasPreviousPipeAllBarrier(ret)) {
            insertionPoints.push_back(ret);
        }
    });
    OpBuilder builder(func.getContext());
    auto pipeAll = PipeAttr::get(func.getContext(), PIPE::PIPE_ALL);
    for (Operation* op : insertionPoints) {
        builder.setInsertionPoint(op);
        builder.create<BarrierOp>(op->getLoc(), pipeAll);
    }
}

static void fenceOpaqueMxAccesses(func::FuncOp func, ArrayRef<Operation*> accesses)
{
    OpBuilder builder(func.getContext());
    auto pipeAll = PipeAttr::get(func.getContext(), PIPE::PIPE_ALL);
    for (Operation* access : accesses) {
        if (!hasPreviousPipeAllBarrier(access)) {
            builder.setInsertionPoint(access);
            builder.create<BarrierOp>(access->getLoc(), pipeAll);
        }
        const bool canFenceAfter =
            !access->hasTrait<OpTrait::IsTerminator>() && !isPipeAllBarrier(access->getNextNode());
        if (canFenceAfter) {
            builder.setInsertionPointAfter(access);
            builder.create<BarrierOp>(access->getLoc(), pipeAll);
        }
    }
}

struct PTOInjectBarrierAllSyncPass
    : public mlir::pto::impl::PTOInjectBarrierAllSyncBase<PTOInjectBarrierAllSyncPass> {
    void runOnOperation() override
    {
        constexpr bool cfgFallback = false;
        insertBarrierAll(getOperation(), cfgFallback);
    }
};

} // namespace

bool mlir::pto::insertConservativeBarriersForMxCFG(func::FuncOp func, bool inspectHelperBodies)
{
    const bool candidate = !func.isDeclaration() && isTargetArchA5(func);
    if (!candidate) {
        return false;
    }
    bool hasCfg = false;
    bool hasMxRead = false;
    bool hasScaleAccess = false;
    bool hasOpaqueAccessInLoop = false;
    SmallVector<Operation*> opaqueAccesses;
    func.walk([&](Operation* op) {
        hasCfg |= llvm::any_of(op->getRegions(), [](Region& region) {
            return !region.empty() && !region.hasOneBlock();
        });
        bool opaque = hasImplicitMxScaleAccess(op);
        hasMxRead |= isMxTileOp(op) || opaque;
        hasScaleAccess |= llvm::any_of(op->getOperands(), isScaleStorage);
        if (isa<CallOpInterface>(op)) {
            const auto kind = classifyA5MxScaleCall(op, inspectHelperBodies);
            const bool inspectedHelper = inspectHelperBodies && isa<func::CallOp>(op);
            hasMxRead |= kind == A5MxScaleCallKind::Modeled || (inspectedHelper && kind == A5MxScaleCallKind::Opaque);
            opaque |= kind == A5MxScaleCallKind::Opaque;
        }
        if (opaque) {
            opaqueAccesses.push_back(op);
            hasOpaqueAccessInLoop |= static_cast<bool>(op->getParentOfType<LoopLikeOpInterface>());
        }
    });
    // An opaque access may reuse its own implicit scale storage across iterations.
    const bool opaqueScaleAccess = !opaqueAccesses.empty() &&
        (opaqueAccesses.size() >= kValue2 || hasCfg || hasScaleAccess || hasOpaqueAccessInLoop);
    if (!hasMxRead && !opaqueScaleAccess) {
        return false;
    }
    if (hasCfg) {
        constexpr bool cfgFallback = true;
        insertBarrierAll(func, cfgFallback);
        return true;
    }
    fenceOpaqueMxAccesses(func, opaqueAccesses);
    return false;
}

std::unique_ptr<Pass> mlir::pto::createPTOInjectBarrierAllSyncPass() {
  return std::make_unique<PTOInjectBarrierAllSyncPass>();
}
