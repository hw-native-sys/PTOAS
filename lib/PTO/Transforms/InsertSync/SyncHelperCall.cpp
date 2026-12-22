// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "SyncHelperCall.h"
#include "PTO/IR/TileProvenance.h"
#include "PTO/Transforms/InsertSync/PTOIRTranslator.h"
#include "PTO/Transforms/InsertSync/SyncCommon.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/StringSwitch.h"

using namespace mlir;
using namespace mlir::pto;

bool mlir::pto::isMxTileOp(Operation* op)
{
    return isa<TMatmulMxOp, TMatmulMxAccOp, TMatmulMxBiasOp, TGemvMxOp, TGemvMxAccOp, TGemvMxBiasOp>(op);
}

bool mlir::pto::hasImplicitMxScaleAccess(Operation* op)
{
    if (isa<MteL1L0aMxOp, MteL1L0bMxOp, LoadCbufToCaMxOp, LoadCbufToCbMxOp>(op)) {
        return true;
    }
    if (auto semantic = dyn_cast<MadSemanticOpInterface>(op)) {
        return semantic.isMadMxFamily();
    }
    auto raw = dyn_cast<MadRawOpInterface>(op);
    return raw && raw.isMadMxFamily();
}

bool mlir::pto::isScaleStorage(Value value)
{
    if (!value) {
        return false;
    }
    if (auto pointer = dyn_cast<PtrType>(value.getType())) {
        return pointer.getMemorySpace().getAddressSpace() == AddressSpace::SCALING;
    }
    return isScalingTile(value);
}

bool mlir::pto::isPipeAllBarrier(Operation* op)
{
    auto barrier = dyn_cast_or_null<BarrierOp>(op);
    return barrier && barrier.getPipe().getPipe() == PIPE::PIPE_ALL;
}

bool mlir::pto::hasHelperCallFences(Operation* call)
{
    return isPipeAllBarrier(call->getPrevNode()) && isPipeAllBarrier(call->getNextNode());
}

func::FuncOp mlir::pto::lookupSyncHelper(func::CallOp call)
{
    auto module = call->getParentOfType<ModuleOp>();
    if (!module || call.getCallee().empty()) {
        return {};
    }
    auto callee = module.lookupSymbol<func::FuncOp>(call.getCallee());
    const bool isHelper = callee && (callee->hasAttr("pto.cv.prepared_vf") || callee->hasAttr("pto.tileop.helper") ||
                                     callee->hasAttr("pto.ptodsl.subkernel_helper"));
    return isHelper ? callee : func::FuncOp();
}

std::optional<PipelineType> mlir::pto::getSyncHelperPipe(func::FuncOp callee)
{
    if (callee->hasAttr("pto.cv.prepared_vf")) {
        return PipelineType::PIPE_V;
    }
    if (auto role = callee->getAttrOfType<StringAttr>("pto.ptodsl.subkernel_helper")) {
        return llvm::StringSwitch<std::optional<PipelineType>>(role.getValue())
            .Case("cube", PipelineType::PIPE_M)
            .Case("simd", PipelineType::PIPE_V)
            .Default(std::nullopt);
    }
    auto kind = callee->getAttrOfType<StringAttr>("pto.tileop.kind");
    if (!kind) {
        return std::nullopt;
    }
    return llvm::StringSwitch<std::optional<PipelineType>>(kind.getValue())
        .Case("cube", PipelineType::PIPE_M)
        .Case("vector", PipelineType::PIPE_V)
        .Default(std::nullopt);
}

func::FuncOp mlir::pto::lookupVectorSyncHelper(func::CallOp call)
{
    auto callee = lookupSyncHelper(call);
    return callee && getSyncHelperPipe(callee) == PipelineType::PIPE_V ? callee : func::FuncOp();
}

StringRef mlir::pto::getSyncHelperEffect(func::FuncOp callee, OpOperand& operand)
{
    auto effects = callee->getAttrOfType<ArrayAttr>("pto.tileop.effects");
    const bool precise = effects && effects.size() == operand.getOwner()->getNumOperands();
    if (precise) {
        if (auto effect = dyn_cast<StringAttr>(effects[operand.getOperandNumber()])) {
            return effect.getValue();
        }
    }
    return "readwrite";
}

static bool hasScaleMemoryEffect(Operation* op)
{
    auto memory = dyn_cast<MemoryEffectOpInterface>(op);
    if (!memory) {
        return false;
    }
    SmallVector<MemoryEffects::EffectInstance> effects;
    memory.getEffects(effects);
    return llvm::any_of(effects, [](const auto& effect) {
        return isa<MemoryEffects::Read, MemoryEffects::Write>(effect.getEffect()) && isScaleStorage(effect.getValue());
    });
}

static A5MxScaleCallKind classifyHelperBody(func::FuncOp callee)
{
    const bool cube = getSyncHelperPipe(callee) == PipelineType::PIPE_M;
    bool hasMxRead = false;
    const auto walk = callee.walk([cube, &hasMxRead](Operation* op) {
        if (isMxTileOp(op)) {
            hasMxRead = true;
            return cube ? WalkResult::advance() : WalkResult::interrupt();
        }
        const bool opaque = isa<CallOpInterface>(op) || hasImplicitMxScaleAccess(op) || hasScaleMemoryEffect(op);
        return opaque ? WalkResult::interrupt() : WalkResult::advance();
    });
    if (walk.wasInterrupted()) {
        return A5MxScaleCallKind::Opaque;
    }
    return hasMxRead ? A5MxScaleCallKind::Modeled : A5MxScaleCallKind::Unrelated;
}

A5MxScaleCallKind mlir::pto::classifyA5MxScaleCall(Operation* call, bool inspectHelperBodies)
{
    if (!isTargetArchA5(call)) {
        return A5MxScaleCallKind::Unrelated;
    }
    auto direct = dyn_cast<func::CallOp>(call);
    if (!direct) {
        return isa<CallOpInterface>(call) ? A5MxScaleCallKind::Opaque : A5MxScaleCallKind::Unrelated;
    }
    auto callee = lookupSyncHelper(direct);
    if (!callee) {
        return A5MxScaleCallKind::Unrelated;
    }
    if (!inspectHelperBodies || callee.isDeclaration()) {
        return A5MxScaleCallKind::Opaque;
    }
    return classifyHelperBody(callee);
}

bool mlir::pto::mayReadA5MxScaleInCall(Operation* call, bool inspectHelperBodies)
{
    return classifyA5MxScaleCall(call, inspectHelperBodies) != A5MxScaleCallKind::Unrelated;
}
