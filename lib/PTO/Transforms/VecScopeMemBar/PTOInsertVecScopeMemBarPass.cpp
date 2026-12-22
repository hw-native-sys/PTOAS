// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "PTO/Support/CodeConstants.h"
#include "PTO/Transforms/CVVF.h"
#include "PTO/Transforms/Passes.h"
#include "PTO/Transforms/VecScopeMemBar/VecScopeMemBarAnalysis.h"
#include "PTO/Transforms/VecScopeMemBar/VecScopeMemBarCodegen.h"
#include "PTO/Transforms/VecScopeMemBar/VecScopeMemBarVersioning.h"
#include "PTO/Transforms/VecScopeMemBar/VecScopeMemBarPlacement.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir {
namespace pto {
#define GEN_PASS_DEF_PTOINSERTVECSCOPEMEMBAR
#include "PTO/Transforms/Passes.h.inc"
} // namespace pto
} // namespace mlir

using namespace mlir;
using namespace mlir::pto;
using namespace mlir::pto::vecscopemembar;

namespace {

static LogicalResult insertBarriers(func::FuncOp func, const PlannedUBBases& plannedUBBases)
{
    versionDynamicStoreStreams(func);

    SmallVector<Operation*, mlir::pto::kValue4> scopes;
    func.walk([&](Operation* op) {
        if (isa<pto::VecScopeOp, pto::StrictVecScopeOp>(op)) {
            scopes.push_back(op);
        }
    });

    auto analyzeAndApply = [](FailureOr<VecScopeMemBarAnalysisResult> result) {
        if (failed(result)) {
            return failure();
        }
        auto plan = solveVecScopeMemBarPlacement(*result);
        if (failed(plan)) {
            return failure();
        }
        return applyVecScopeMemBarPlan(*result, *plan);
    };

    for (Operation* scope : scopes) {
        if (failed(analyzeAndApply(runVecScopeMemBarAnalysis(scope, plannedUBBases)))) {
            return failure();
        }
    }

    // Cross-vecscope RAW/WAW hazards between sibling vecscopes are NOT handled
    // here. pto.mem_bar (SMEM_BAR) is an intra-vecscope primitive (see
    // docs/vpto-spec.md, "Intra-Pipeline Memory Barriers (within __VEC_SCOPE__)"):
    // it only orders vector ops within a single vecscope and cannot make a
    // producer vecscope's writes visible to a later sibling vecscope, whose
    // execution ordering/visibility must instead be managed by the host with
    // pto.set_flag / pto.wait_flag (or pto.get_buf / pto.rls_buf).
    return success();
}

struct PTOInsertVecScopeMemBarPass : pto::impl::PTOInsertVecScopeMemBarBase<PTOInsertVecScopeMemBarPass> {
    void runOnOperation() override
    {
        if (failed(insertBarriers(getOperation(), PlannedUBBases())))
            signalPassFailure();
    }
};

// Summarize users once at module scope. A function pass must never inspect
// sibling functions, which the pass manager can mutate in parallel.
static DenseMap<StringAttr, Operation*> getUniqueUsers(ModuleOp module)
{
    DenseMap<StringAttr, Operation*> users;
    auto uses = SymbolTable::getSymbolUses(&module.getBodyRegion());
    if (!uses)
        return users;
    for (const auto& use : *uses) {
        auto entry = users.try_emplace(use.getSymbolRef().getRootReference(), use.getUser());
        if (!entry.second)
            entry.first->second = nullptr;
    }
    return users;
}

static bool isVectorFunction(func::FuncOp func)
{
    auto kind = func->getAttrOfType<FunctionKernelKindAttr>("pto.kernel_kind");
    return kind && kind.getKernelKind() == FunctionKernelKind::Vector;
}

static PlannedUBBases getPlannedUBBases(func::FuncOp vf, Operation* user)
{
    auto call = dyn_cast_or_null<func::CallOp>(user);
    auto prepared = vf->getAttrOfType<StringAttr>("pto.cv.prepared_vf");
    if (!call || !prepared || prepared.getValue() != "1.0" || !vf.isPrivate() || vf.isDeclaration() ||
        !vf->hasAttr("no_inline") || !isVectorFunction(vf) || vf->hasAttr("pto.entry") ||
        SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(call, call.getCalleeAttr()) != vf)
        return PlannedUBBases();
    auto entry = call->getParentOfType<func::FuncOp>();
    if (!entry || !entry->hasAttr("pto.entry") || !isVectorFunction(entry) ||
        entry->getParentOp() != vf->getParentOp() || call.getNumOperands() != vf.getNumArguments())
        return PlannedUBBases();

    // Trust only the actual lowered operands, never a distinct-buffers hint.
    // Reused addresses must compare equal even for distinct formal arguments.
    PlannedUBBases bases;
    for (auto [formal, actual] : llvm::zip(vf.getArguments(), call.getOperands())) {
        auto ptr = dyn_cast<pto::PtrType>(formal.getType());
        if (!ptr || ptr.getMemorySpace().getAddressSpace() != AddressSpace::VEC)
            continue;
        auto cast = actual.getDefiningOp<pto::CastPtrOp>();
        APInt address;
        if (!cast || actual.getType() != ptr || !cast.getInput().getType().isSignlessInteger(kValue64) ||
            !matchPattern(cast.getInput(), m_ConstantInt(&address)) || address.isNegative())
            return PlannedUBBases();
        bases.try_emplace(formal, address.getZExtValue());
    }
    return bases;
}

struct CVInsertVecScopeMemBarPass : PassWrapper<CVInsertVecScopeMemBarPass, OperationPass<ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CVInsertVecScopeMemBarPass)

    void runOnOperation() override
    {
        ModuleOp module = getOperation();
        // Collect all bindings before mutating any caller. Stream versioning
        // may clone or erase operations while processing a function.
        auto users = getUniqueUsers(module);
        bool isA5 = getTargetArch(module) == PTOArch::A5;
        SmallVector<std::pair<func::FuncOp, PlannedUBBases>> bindings;
        for (auto func : module.getOps<func::FuncOp>()) {
            auto* user = isA5 ? users.lookup(func.getSymNameAttr()) : nullptr;
            bindings.emplace_back(func, getPlannedUBBases(func, user));
        }
        for (const auto& [func, bases] : bindings) {
            if (failed(insertBarriers(func, bases)))
                return signalPassFailure();
        }
    }
};

} // namespace

std::unique_ptr<Pass> mlir::pto::createPTOInsertVecScopeMemBarPass()
{
    return std::make_unique<PTOInsertVecScopeMemBarPass>();
}

std::unique_ptr<Pass> mlir::pto::createCVInsertVecScopeMemBarPass()
{
    return std::make_unique<CVInsertVecScopeMemBarPass>();
}
