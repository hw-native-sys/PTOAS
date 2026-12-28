// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "SyncHelperCall.h"
#include "PTO/IR/PTO.h"
#include "PTO/IR/TileProvenance.h"
#include "PTO/Transforms/InsertSync/PTOIRTranslator.h"
#include "PTO/Transforms/InsertSync/SyncCommon.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallPtrSet.h"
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
    const bool isHelper = callee && (callee->hasAttr("pto.tileop.helper") ||
        callee->hasAttr("pto.ptodsl.subkernel_helper"));
    return isHelper ? callee : func::FuncOp();
}

std::optional<PipelineType> mlir::pto::getSyncHelperPipe(func::FuncOp callee)
{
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

static bool isPlainScalarType(Type type)
{
    return isa<IntegerType, IndexType, FloatType>(type);
}

static bool isPureValueRegisterType(Type type)
{
    if (isPlainScalarType(type)) {
        return true;
    }
    if (auto vecType = dyn_cast<VectorType>(type)) {
        return isa<IntegerType, FloatType>(vecType.getElementType());
    }
    return false;
}

static bool isVecTileBufType(Type type)
{
    auto tileType = dyn_cast<TileBufType>(type);
    if (!tileType) {
        return false;
    }
    auto space = dyn_cast_or_null<AddressSpaceAttr>(tileType.getMemorySpace());
    return space && space.getAddressSpace() == AddressSpace::VEC;
}

static bool isUbPtrOrTileType(Type type)
{
    if (isVecTileBufType(type)) {
        return true;
    }
    if (auto ptrType = dyn_cast<PtrType>(type)) {
        auto space = ptrType.getMemorySpace();
        return space && space.getAddressSpace() == AddressSpace::VEC;
    }
    return false;
}

static bool isTrackedReadWriteEffect(Attribute attr)
{
    auto effect = dyn_cast_or_null<StringAttr>(attr);
    if (!effect) {
        return false;
    }
    StringRef value = effect.getValue();
    return value == "read" || value == "write" || value == "readwrite";
}

static bool isValidUbAdapterArgument(BlockArgument arg, Attribute effectAttr, bool& isTrackedUbOut)
{
    isTrackedUbOut = false;
    Type argType = arg.getType();
    if (isPlainScalarType(argType)) {
        return true;
    }
    if (!isVecTileBufType(argType)) {
        return false;
    }
    if (isTrackedReadWriteEffect(effectAttr)) {
        isTrackedUbOut = true;
        return true;
    }
    return arg.use_empty();
}

static bool hasVerifiedUbOnlyVectorSignature(func::FuncOp callee, ArrayAttr& effectsOut)
{
    const bool isSingleBlockVec =
        getSyncHelperPipe(callee) == PipelineType::PIPE_V && !callee.isDeclaration() && callee.getBody().hasOneBlock();
    if (!isSingleBlockVec || !llvm::all_of(callee.getResultTypes(), isPlainScalarType)) {
        return false;
    }
    effectsOut = callee->getAttrOfType<ArrayAttr>("pto.tileop.effects");
    if (!effectsOut || effectsOut.size() != callee.getNumArguments()) {
        return false;
    }
    bool hasTrackedUbArg = false;
    for (BlockArgument arg : callee.getArguments()) {
        bool trackedArg = false;
        if (!isValidUbAdapterArgument(arg, effectsOut[arg.getArgNumber()], trackedArg)) {
            return false;
        }
        hasTrackedUbArg = hasTrackedUbArg || trackedArg;
    }
    return hasTrackedUbArg;
}

static Value peelSingleUbProjection(Operation* defOp)
{
    if (auto addrOp = dyn_cast<TileBufAddrOp>(defOp)) {
        return addrOp->getOperand(0);
    }
    if (auto addPtr = dyn_cast<AddPtrOp>(defOp)) {
        return matchPattern(addPtr->getOperand(1), m_Zero()) ? addPtr->getOperand(0) : Value{};
    }
    return {};
}

static bool tracesToFormalUbArgument(Value value, func::FuncOp callee, ArrayAttr effects)
{
    constexpr unsigned kMaxProjectionDepth = 32;
    Value current = value;
    for (unsigned depth = 0; depth < kMaxProjectionDepth && current; ++depth) {
        if (!isUbPtrOrTileType(current.getType())) {
            return false;
        }
        if (auto blockArg = dyn_cast<BlockArgument>(current)) {
            const bool isEntryArg = blockArg.getOwner() == &callee.getBody().front();
            if (!isEntryArg) {
                return false;
            }
            if (!effects) {
                return isUbPtrOrTileType(blockArg.getType());
            }
            return isVecTileBufType(blockArg.getType()) && isTrackedReadWriteEffect(effects[blockArg.getArgNumber()]);
        }
        Operation* defOp = current.getDefiningOp();
        current = defOp ? peelSingleUbProjection(defOp) : Value{};
    }
    return false;
}

static bool isSafePureValueOp(Operation* op)
{
    if (!op || op->getNumRegions() != 0 || op->getNumResults() == 0) {
        return false;
    }
    if (isa<CallOpInterface, CastPtrOp, UnrealizedConversionCastOp, TAssignOp>(op) || !isMemoryEffectFree(op)) {
        return false;
    }
    if (llvm::any_of(op->getOperands(), isScaleStorage) || llvm::any_of(op->getResults(), isScaleStorage)) {
        return false;
    }
    return llvm::all_of(op->getResultTypes(), isPureValueRegisterType);
}

struct ScalarTraceContext {
    func::FuncOp callee;
    ArrayAttr effects;
    llvm::DenseSet<Value> visited;
};

static bool tracesOnlyThroughSafeScalars(Value value, ScalarTraceContext& ctx, unsigned depth)
{
    constexpr unsigned kMaxScalarTraceDepth = 32;
    if (!value || depth >= kMaxScalarTraceDepth || !isPureValueRegisterType(value.getType())) {
        return false;
    }
    if (!ctx.visited.insert(value).second) {
        return true;
    }
    if (auto blockArg = dyn_cast<BlockArgument>(value)) {
        return blockArg.getOwner() == &ctx.callee.getBody().front() && isPureValueRegisterType(blockArg.getType());
    }
    Operation* defOp = value.getDefiningOp();
    if (!isSafePureValueOp(defOp)) {
        return false;
    }
    if (isa<TileValidRowsOp, TileValidColsOp>(defOp)) {
        return tracesToFormalUbArgument(defOp->getOperand(0), ctx.callee, ctx.effects);
    }
    const unsigned nextDepth = depth + 1U;
    return llvm::all_of(defOp->getOperands(), [&ctx, nextDepth](Value operand) {
        return tracesOnlyThroughSafeScalars(operand, ctx, nextDepth);
    });
}

static bool isVerifiedValueOperand(Value value, func::FuncOp callee, ArrayAttr effects)
{
    if (!isPlainScalarType(value.getType())) {
        return false;
    }
    ScalarTraceContext ctx{callee, effects, {}};
    return tracesOnlyThroughSafeScalars(value, ctx, 0);
}

static func::FuncOp resolveNonCubeScalarReturnCallee(Operation* callOp, ModuleOp module)
{
    auto call = dyn_cast<func::CallOp>(callOp);
    if (!call || !module || call.getCallee().empty()) {
        return {};
    }
    auto callee = module.lookupSymbol<func::FuncOp>(call.getCallee());
    if (!callee || getSyncHelperPipe(callee) == PipelineType::PIPE_M) {
        return {};
    }
    return llvm::all_of(callee.getResultTypes(), isPlainScalarType) ? callee : func::FuncOp{};
}

static bool isVerifiedWhitelistedBody(
    func::FuncOp callee, ArrayAttr effects, llvm::SmallPtrSetImpl<Operation*>& activeCallees);

static bool isVerifiedForwardedCall(
    Operation* op, func::FuncOp caller, ArrayAttr callerEffects, llvm::SmallPtrSetImpl<Operation*>& activeCallees)
{
    auto nestedCallee = resolveNonCubeScalarReturnCallee(op, caller->getParentOfType<ModuleOp>());
    if (!nestedCallee) {
        return false;
    }
    bool hasForwardedUbArg = false;
    for (Value operand : op->getOperands()) {
        if (isUbPtrOrTileType(operand.getType())) {
            if (!tracesToFormalUbArgument(operand, caller, callerEffects)) {
                return false;
            }
            hasForwardedUbArg = true;
            continue;
        }
        if (!isVerifiedValueOperand(operand, caller, callerEffects)) {
            return false;
        }
    }
    if (!hasForwardedUbArg) {
        return false;
    }
    return nestedCallee.isDeclaration() || isVerifiedWhitelistedBody(nestedCallee, ArrayAttr{}, activeCallees);
}

static bool isWhitelistedSimdBodyOp(
    Operation* op, func::FuncOp callee, ArrayAttr effects, llvm::SmallPtrSetImpl<Operation*>& activeCallees)
{
    if (op->getNumRegions() != 0) {
        return false;
    }
    if (auto retOp = dyn_cast<func::ReturnOp>(op)) {
        return llvm::all_of(retOp.getOperands(), [callee, effects](Value val) {
            return isVerifiedValueOperand(val, callee, effects);
        });
    }
    if (Value projected = peelSingleUbProjection(op)) {
        const bool baseOk = tracesToFormalUbArgument(projected, callee, effects);
        return baseOk && tracesToFormalUbArgument(op->getResult(0), callee, effects);
    }
    if (isa<func::CallOp>(op)) {
        return isVerifiedForwardedCall(op, callee, effects, activeCallees);
    }
    if (!isSafePureValueOp(op)) {
        return false;
    }
    if (isa<TileValidRowsOp, TileValidColsOp>(op)) {
        return tracesToFormalUbArgument(op->getOperand(0), callee, effects);
    }
    return llvm::all_of(op->getOperands(), [callee, effects](Value operand) {
        ScalarTraceContext ctx{callee, effects, {}};
        return tracesOnlyThroughSafeScalars(operand, ctx, 0);
    });
}

static bool isVerifiedWhitelistedBody(
    func::FuncOp callee, ArrayAttr effects, llvm::SmallPtrSetImpl<Operation*>& activeCallees)
{
    if (callee.isDeclaration() || !callee.getBody().hasOneBlock()) {
        return false;
    }
    const bool validParams = llvm::all_of(callee.getArgumentTypes(), [](Type argType) {
        return isUbPtrOrTileType(argType) || isPlainScalarType(argType);
    });
    if (!validParams || !activeCallees.insert(callee.getOperation()).second) {
        return false;
    }
    bool allValid = true;
    for (Operation& op : callee.getBody().front()) {
        if (!isWhitelistedSimdBodyOp(&op, callee, effects, activeCallees)) {
            allValid = false;
            break;
        }
    }
    activeCallees.erase(callee.getOperation());
    return allValid;
}

static bool isVerifiedUbOnlySimdAdapter(func::FuncOp callee)
{
    constexpr unsigned kInlineActiveCalleeCapacity = 4;
    ArrayAttr verifiedEffects;
    if (!hasVerifiedUbOnlyVectorSignature(callee, verifiedEffects)) {
        return false;
    }
    llvm::SmallPtrSet<Operation*, kInlineActiveCalleeCapacity> activeCallees;
    return isVerifiedWhitelistedBody(callee, verifiedEffects, activeCallees);
}

static bool scanCallFreeHelperBody(func::FuncOp callee, bool cube, bool& hasMxRead, bool& hasNestedCall)
{
    const auto walk = callee.walk([cube, &hasMxRead, &hasNestedCall](Operation* op) {
        if (isMxTileOp(op)) {
            hasMxRead = true;
            return cube ? WalkResult::advance() : WalkResult::interrupt();
        }
        if (isa<CallOpInterface>(op)) {
            hasNestedCall = true;
            return WalkResult::interrupt();
        }
        const bool opaque = hasImplicitMxScaleAccess(op) || hasScaleMemoryEffect(op);
        return opaque ? WalkResult::interrupt() : WalkResult::advance();
    });
    return !walk.wasInterrupted();
}

static A5MxScaleCallKind classifyHelperBody(func::FuncOp callee)
{
    const bool cube = getSyncHelperPipe(callee) == PipelineType::PIPE_M;
    bool hasMxRead = false;
    bool hasNestedCall = false;
    if (scanCallFreeHelperBody(callee, cube, hasMxRead, hasNestedCall)) {
        return hasMxRead ? A5MxScaleCallKind::Modeled : A5MxScaleCallKind::Unrelated;
    }
    if (!cube && !hasMxRead && hasNestedCall && isVerifiedUbOnlySimdAdapter(callee)) {
        return A5MxScaleCallKind::Unrelated;
    }
    return A5MxScaleCallKind::Opaque;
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
