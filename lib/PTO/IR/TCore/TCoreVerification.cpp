// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// State verification for the initial straight-line local-tile profile.
#include "PTO/IR/TCore/TCoreDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::pto::tcore {

constexpr unsigned kControlBitWidth = 64;
constexpr unsigned kAllPes = 0xf;

static LogicalResult checkFunctionSignature(func::FuncOp func)
{
    if (func.isDeclaration() || !llvm::hasSingleElement(func.getBody()) || func.getNumResults() != 0) {
        return func.emitError("TCore requires a defined straight-line void function");
    }
    for (Value arg : func.getArguments()) {
        Type type = arg.getType();
        bool scalar = type.isSignlessInteger(8) || type.isF16() || type.isBF16() || type.isF32() ||
                      isInteger16Or32(type) || type.isSignlessInteger(kControlBitWidth) ||
                      type.isUnsignedInteger(kControlBitWidth);
        bool external = isa<GMViewType>(type);
        if (!external && !scalar) {
            return func.emitError("TCore entry arguments must be GM views or supported scalars");
        }
    }
    for (NamedAttribute attr : func->getAttrs()) {
        StringRef name = attr.getName().strref();
        if (name != "sym_name" && name != "function_type" && name != "sym_visibility") {
            return func.emitError("unsupported TCore function attribute: ") << name;
        }
    }
    return success();
}

static LogicalResult checkTileOrigins(Operation& op, const llvm::DenseSet<Value>& allocated)
{
    for (Value value : op.getOperands()) {
        if (isa<TileRegType>(value.getType()) && !allocated.contains(value)) {
            return op.emitError("tile must originate from TCore alloc_tile in this function");
        }
    }
    return success();
}

struct TileState {
    llvm::DenseSet<Value> allocated;
    llvm::DenseSet<Value> definedCellTails;
    llvm::DenseMap<Value, unsigned> initialized;
};

static LogicalResult checkTileInput(Operation& op, Value value, const TileState& state, unsigned readers)
{
    value = getTileBacking(value);
    if (!isa<TileRegType>(value.getType()) || (state.initialized.lookup(value) & readers) == readers) {
        return success();
    }
    return op.emitError("reads an uninitialized TCore tile");
}

// A byte index can address any byte of its source CELL, including the last
// partial CELL in an otherwise initialized valid row.
bool hasPartialCell(TileRegType type)
{
    constexpr int64_t kM16RowBits = 64;
    constexpr int64_t kM32RowBits = 32;
    int64_t cellBits = type.getLayout() == TileLayout::M4 ? 256 : type.getLayout() == TileLayout::M8 ? 128 :
                       type.getLayout() == TileLayout::M16 ? kM16RowBits : kM32RowBits;
    int64_t rowBits = type.getValidCols() * getElementBitWidth(type.getElementType());
    return (rowBits & (cellBits - 1)) != 0;
}

static LogicalResult checkPermuteTails(TPermuteOp op, const TileState& state)
{
    bool defined = state.definedCellTails.contains(getTileBacking(op.getSrc0())) &&
                   state.definedCellTails.contains(getTileBacking(op.getSrc1()));
    if (!defined && hasPartialCell(getTileType(op.getDst().getType()))) {
        return op.emitOpError("can select an undefined source CELL tail; initialize both sources with defined padding");
    }
    return success();
}

static void recordCellTail(Operation& op, Value output, TileState& state)
{
    auto load = dyn_cast<TLoadOp>(op);
    auto move = dyn_cast<TMovOp>(op);
    bool padded = load && load.getPadAttr() && load.getPad() != TmaPad::Null;
    bool copied = move && state.definedCellTails.contains(getTileBacking(move.getSrc()));
    if (padded || copied) {
        state.definedCellTails.insert(output);
    } else {
        state.definedCellTails.erase(output);
    }
}

static LogicalResult checkTileReads(Operation& op, ArrayRef<MemoryEffects::EffectInstance> effects,
                                    const TileState& state, unsigned readers)
{
    for (const auto& effect : effects) {
        Value value = effect.getValue();
        bool reads = value && isa<MemoryEffects::Read>(effect.getEffect());
        if (reads && failed(checkTileInput(op, value, state, readers))) {
            return failure();
        }
    }
    if (auto permute = dyn_cast<TPermuteOp>(op)) {
        return checkPermuteTails(permute, state);
    }
    return success();
}

static LogicalResult checkTileAccess(Operation& op, TileState& state)
{
    auto access = dyn_cast<MemoryEffectOpInterface>(&op);
    auto* dialect = op.getContext()->getLoadedDialect<PTODialect>();
    if (!access || dialect != op.getDialect()) {
        return op.emitError("unsupported TCore operation");
    }
    if (failed(checkTileOrigins(op, state.allocated))) {
        return failure();
    }
    SmallVector<MemoryEffects::EffectInstance> effects;
    access.getEffects(effects);
    if (failed(checkTileReads(op, effects, state, kAllPes))) {
        return failure();
    }
    for (const auto& effect : effects) {
        Value value = effect.getValue();
        bool writes = value && isa<MemoryEffects::Write>(effect.getEffect());
        if (writes && isa<TileRegType>(value.getType())) {
            recordCellTail(op, value, state);
            state.initialized[value] |= kAllPes;
        }
    }
    return success();
}

static bool isAdvancedAttribute(Operation& op, StringRef name)
{
    return llvm::TypeSwitch<Operation*, bool>(&op)
        .Case<TLoadOp>([&](auto) { return name == "pad"; })
        .Default([](Operation*) { return false; });
}

static LogicalResult checkAttributes(Operation& op)
{
    for (NamedAttribute attr : op.getAttrs()) {
        StringRef name = attr.getName().strref();
        if (isa<arith::ConstantOp>(op) && name == "value") {
            continue;
        }
        if (isAdvancedAttribute(op, name)) {
            continue;
        }
        return op.emitError("unsupported TCore operation attribute: ") << name;
    }
    return success();
}

static LogicalResult checkFunctionBody(func::FuncOp func)
{
    TileState state;
    for (Operation& op : func.getBody().front()) {
        if (failed(checkAttributes(op))) {
            return failure();
        }
        if (isa<func::ReturnOp, ReinterpretTileOp>(op)) {
            continue;
        }
        if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
            auto fp = dyn_cast<FloatAttr>(constant.getValue());
            if (fp && !fp.getValue().isFinite()) {
                return op.emitError("TCore scalar constant must be finite");
            }
            Type type = constant.getType();
            bool legalScalar = type.isF16() || type.isBF16() || type.isF32() || type.isSignlessInteger(8) ||
                               type.isSignlessInteger(16) || type.isSignlessInteger(32) ||
                                type.isSignlessInteger(kControlBitWidth);
            if (!legalScalar) {
                return op.emitError("unsupported TCore scalar constant");
            }
        } else if (auto alloc = dyn_cast<AllocTileOp>(op)) {
            state.allocated.insert(alloc.getTile());
        } else if (failed(checkTileAccess(op, state))) {
            return failure();
        }
    }
    return success();
}

LogicalResult verifyModule(ModuleOp module)
{
    auto arch = module->getAttrOfType<StringAttr>("pto.target_arch");
    if (!arch || arch.getValue() != "tcore") {
        return module.emitError("expected pto.target_arch = tcore");
    }
    if (module->hasAttr("pto.tcore_profile") && !module->getAttrOfType<StringAttr>("pto.tcore_profile")) {
        return module.emitError("TCore profile must be a string");
    }
    for (NamedAttribute attr : module->getAttrs()) {
        StringRef name = attr.getName().strref();
        if (name != "pto.target_arch" && name != "pto.tcore_profile") {
            return module.emitError("unsupported TCore module attribute: ") << name;
        }
    }
    auto profile = module->getAttrOfType<StringAttr>("pto.tcore_profile");
    if (profile && profile.getValue() != "cpu-sim") {
        return module.emitError("unsupported TCore profile");
    }
    for (Operation& op : module.getBody()->getOperations()) {
        auto func = dyn_cast<func::FuncOp>(op);
        if (!func) {
            return op.emitError("TCore module supports only function definitions");
        }
        if (failed(checkFunctionSignature(func)) || failed(checkFunctionBody(func))) {
            return failure();
        }
    }
    return success();
}

} // namespace mlir::pto::tcore
