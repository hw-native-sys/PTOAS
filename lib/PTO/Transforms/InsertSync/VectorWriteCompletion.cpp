// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "VectorWriteCompletion.h"
#include "SyncHelperCall.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include <utility>

namespace mlir::pto {
namespace {

bool ownsCompletion(func::FuncOp func)
{
    const bool privateInstance =
        func.isPrivate() && (func->hasAttr("pto.tilelang.instance") || func->hasAttr("pto.softlib.instance"));
    const bool internal = func->hasAttr(kPTOSimtEntryAttrName) || func->hasAttr("pto.tileop.helper") ||
                          func->hasAttr("pto.ptodsl.subkernel_helper") || func->hasAttr("pto.tilelang.inline_proc") ||
                          func->hasAttr("pto.oplib.instance.variant_id") || privateInstance;
    if (internal) {
        return false;
    }
    // Match backend linkage precedence, including private + pto.visibility = "external".
    if (isPTOEntryFunction(func)) {
        return true;
    }
    if (func.isPrivate()) {
        return false;
    }
    auto kind = func->getAttrOfType<FunctionKernelKindAttr>(FunctionKernelKindAttr::name);
    return hasExternalArtifactVisibility(func) ||
           (func.isPublic() && kind && kind.getKernelKind() == FunctionKernelKind::Vector);
}

bool isGlobalMemory(Value value)
{
    if (!value) {
        return false;
    }
    if (auto ptr = dyn_cast<PtrType>(value.getType())) {
        return ptr.getMemorySpace().getAddressSpace() == AddressSpace::GM;
    }
    if (auto ptr = dyn_cast<LLVM::LLVMPointerType>(value.getType())) {
        return ptr.getAddressSpace() == static_cast<unsigned>(AddressSpace::GM);
    }
    if (auto memref = dyn_cast<MemRefType>(value.getType())) {
        auto space = memref.getMemorySpace();
        if (auto attr = dyn_cast_or_null<AddressSpaceAttr>(space)) {
            return attr.getAddressSpace() == AddressSpace::GM;
        }
        auto number = dyn_cast_or_null<IntegerAttr>(space);
        return number && number.getValue() == static_cast<unsigned>(AddressSpace::GM);
    }
    return isa<TensorViewType, PartitionTensorViewType>(value.getType());
}

// Opaque SIMT callees may take a GM address as an integer via pto.castptr.
bool mayCarryGMAddress(Value value)
{
    return isGlobalMemory(value) || value.getType().isInteger(kValue64) || value.getType().isIndex();
}

bool helperWritesGM(func::CallOp call)
{
    auto callee = lookupVectorSyncHelper(call);
    if (!callee) {
        return false;
    }
    return llvm::any_of(call->getOpOperands(), [callee](OpOperand& operand) {
        if (!isGlobalMemory(operand.get())) {
            return false;
        }
        StringRef effect = getSyncHelperEffect(callee, operand);
        return effect == "write" || effect == "readwrite";
    });
}

bool hasGMWriteEffect(Operation& op)
{
    auto memory = dyn_cast<MemoryEffectOpInterface>(op);
    if (!memory) {
        return false;
    }
    SmallVector<MemoryEffects::EffectInstance> effects;
    memory.getEffects(effects);
    return llvm::any_of(effects, [](const MemoryEffects::EffectInstance& effect) {
        return isa<MemoryEffects::Write>(effect.getEffect()) && isGlobalMemory(effect.getValue());
    });
}

// A block argument can be missing from the translator's address map. Recover
// only the write effect, without adding aliases or changing other sync modes.
bool writesVectorGM(const InstanceElement& node)
{
    Operation* op = node.elementOp;
    const bool inVectorDomain = op && !op->getParentOfType<SectionSimtOp>() && !op->getParentOfType<SectionCubeOp>();
    if (!inVectorDomain) {
        return false;
    }
    if (isa<PlaceHolderInstanceElement>(node)) {
        // Only launches with a possible GM write get a translator node.
        if (isa<SimtLaunchOp>(op)) {
            return true;
        }
        auto call = dyn_cast<func::CallOp>(op);
        return call && helperWritesGM(call);
    }
    auto* compound = dyn_cast<CompoundInstanceElement>(&node);
    if (!compound || compound->kPipeValue != PipelineType::PIPE_V) {
        return false;
    }
    auto isGM = [](const BaseMemInfo* def) { return def && def->scope == AddressSpace::GM; };
    if (llvm::any_of(compound->defVec, isGM)) {
        return true;
    }
    if (auto call = dyn_cast<func::CallOp>(op)) {
        return helperWritesGM(call);
    }
    // Atomic fusion keeps the region as its insertion anchor. Only the
    // members expose the original memory effects.
    if (auto fusion = dyn_cast<FusionRegionOp>(op)) {
        return llvm::any_of(fusion.getBody().front(), hasGMWriteEffect);
    }
    return hasGMWriteEffect(*op);
}

struct PendingWrites {
    enum class Boundary { VectorSection, FunctionReturn };

    Boundary boundary;
    llvm::SmallPtrSet<Operation*, 4> writes;
    llvm::SmallSetVector<Operation*, 4> domains;
    PendingVectorReturns returns;
    llvm::SmallDenseMap<Block*, bool, 4> inputs;
    llvm::SmallPtrSet<Region*, 4> pendingExits;

    PendingWrites(const SyncIRs& syncIR, Boundary target) : boundary(target)
    {
        for (const auto& node : syncIR) {
            if (writesVectorGM(*node)) {
                addWrite(node->elementOp);
            }
        }
    }

    void addWrite(Operation* op)
    {
        // Fold a write inside an opaque region into the enclosing operation.
        // Only regions with known control flow can discharge an incoming write.
        Operation* anchor = op;
        for (Operation* parent = op->getParentOp(); parent; parent = parent->getParentOp()) {
            const bool sectionExit = boundary == Boundary::VectorSection && isa<SectionVectorOp>(parent);
            if (sectionExit || isa<func::FuncOp>(parent)) {
                domains.insert(parent);
                writes.insert(anchor);
                return;
            }
            if (!isa<scf::ExecuteRegionOp, scf::IndexSwitchOp, SectionVectorOp>(parent)) {
                anchor = parent;
            }
        }
    }

    bool transfer(Operation& op, bool pending)
    {
        if (writes.contains(&op)) {
            return true;
        }
        // EmitC can turn a marked tail into an MTE3-only wait. A high-level
        // fence also does not guarantee a Vector drain after section lowering.
        if (isPipeAllBarrier(&op)) {
            return pending && op.hasAttr("pto.auto_sync_tail_barrier");
        }
        // Sections can have different subblock guards. A barrier inside one
        // section can only discharge writes from that same section.
        if (boundary == Boundary::FunctionReturn && isa<SectionVectorOp>(op)) {
            const bool sectionPending = analyze(cast<SectionVectorOp>(op).getBody(), false);
            return pending || sectionPending;
        }
        if (isa<scf::ExecuteRegionOp, scf::IndexSwitchOp>(op)) {
            return llvm::any_of(op.getRegions(), [this, pending](Region& region) { return analyze(region, pending); });
        }
        return pending;
    }

    // Join by OR. Remember the state across nested CFG visits so that even
    // inside loops each block runs at most once per incoming value.
    bool mergeInput(Block* block, bool pending)
    {
        auto [it, first] = inputs.try_emplace(block, pending);
        if (!first && (it->second || !pending)) {
            return false;
        }
        it->second = pending;
        return true;
    }

    void recordPendingExit(Block& block)
    {
        pendingExits.insert(block.getParent());
        const bool isReturn = !block.empty() && isa<func::ReturnOp>(block.back());
        if (isReturn) {
            returns.insert(&block.back());
        }
    }

    bool analyze(Region& region, bool incoming)
    {
        if (region.empty()) {
            return incoming;
        }
        llvm::SmallVector<std::pair<Block*, bool>> worklist{{&region.front(), incoming}};
        while (!worklist.empty()) {
            auto [block, pending] = worklist.pop_back_val();
            if (!mergeInput(block, pending)) {
                continue;
            }
            for (Operation& op : *block) {
                pending = transfer(op, pending);
            }
            const bool exitsRegion = block->empty() || block->back().getNumSuccessors() == 0;
            if (exitsRegion) {
                if (pending) {
                    recordPendingExit(*block);
                }
                continue;
            }
            for (Block* successor : block->back().getSuccessors()) {
                worklist.emplace_back(successor, pending);
            }
        }
        return pendingExits.contains(&region);
    }
};

bool isReachableSection(SectionVectorOp section, func::FuncOp func, DominanceInfo& dom)
{
    for (Operation* op = section; op != func.getOperation(); op = op->getParentOp()) {
        if (!dom.isReachableFromEntry(op->getBlock())) {
            return false;
        }
    }
    return true;
}

size_t insertPendingWriteBarriers(func::FuncOp func, PendingWrites& state)
{
    OpBuilder builder(func.getContext());
    auto pipeAll = PipeAttr::get(func.getContext(), PIPE::PIPE_ALL);
    DominanceInfo dom;
    size_t inserted = 0;
    for (Operation* domain : state.domains) {
        if (auto section = dyn_cast<SectionVectorOp>(domain)) {
            // An outer barrier would also be cloned to Cube after C/V splitting.
            const bool needsBarrier = isReachableSection(section, func, dom) && state.analyze(section.getBody(), false);
            if (needsBarrier) {
                builder.setInsertionPointToEnd(&section.getBody().front());
                builder.create<BarrierOp>(section.getLoc(), pipeAll);
                ++inserted;
            }
        } else {
            state.analyze(func.getBody(), false);
        }
    }
    for (Operation* ret : state.returns) {
        builder.setInsertionPoint(ret);
        builder.create<BarrierOp>(ret->getLoc(), pipeAll);
    }
    return inserted + state.returns.size();
}

} // namespace

bool needsVectorLaunchSync(SimtLaunchOp launch, bool inspectHelperBodies)
{
    auto caller = launch->getParentOfType<func::FuncOp>();
    const bool entry = caller && isTargetArchA5(caller) && ownsCompletion(caller);
    if (!entry || launch->getParentOfType<SectionCubeOp>()) {
        return false;
    }
    // Standalone function passes cannot inspect a sibling being transformed
    // concurrently. A declaration likewise has no body to prove read-only.
    func::FuncOp callee;
    if (inspectHelperBodies) {
        callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(launch, launch.getCalleeAttr());
    }
    if (!callee || callee.isDeclaration()) {
        return llvm::any_of(launch.getArgs(), mayCarryGMAddress);
    }
    return callee.walk([](Operation* op) {
        const bool opaqueCall = isa<CallOpInterface>(op) && llvm::any_of(op->getOperands(), mayCarryGMAddress);
        return opaqueCall || hasGMWriteEffect(*op) ? WalkResult::interrupt() : WalkResult::advance();
    }).wasInterrupted();
}

PendingVectorReturns getPendingVectorReturns(func::FuncOp func, const SyncIRs& syncIR)
{
    PendingWrites state(syncIR, PendingWrites::Boundary::FunctionReturn);
    if (!state.writes.empty()) {
        state.analyze(func.getBody(), false);
    }
    return std::move(state.returns);
}

void completeVectorWrites(func::FuncOp func, const SyncIRs& syncIR, bool debug)
{
    const bool candidate = !syncIR.empty() && isTargetArchA5(func);
    if (!candidate) {
        return;
    }
    const bool owner = ownsCompletion(func);
    PendingWrites state(syncIR, PendingWrites::Boundary::VectorSection);
    const size_t inserted = owner && !state.writes.empty() ? insertPendingWriteBarriers(func, state) : 0;
    if (debug) {
        auto* op = syncIR.front()->elementOp;
        StringRef reason = inserted == 0 ? "no-pending-exit" : "pending";
        if (!owner || state.writes.empty()) {
            reason = owner ? "no-vector-gm-write" : "internal";
        }
        const bool section = op && op->getParentOfType<SectionVectorOp>();
        llvm::errs() << "[single-write] func=" << func.getSymName() << " nodes=" << syncIR.size()
                     << " op=" << (op ? op->getName().getStringRef() : "none") << " reason=" << reason
                     << " boundary=" << (section ? "section.vector" : "return") << " inserted=" << inserted << "\n";
    }
}

} // namespace mlir::pto
