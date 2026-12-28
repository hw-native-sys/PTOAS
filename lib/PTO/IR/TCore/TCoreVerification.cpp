// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// State verification for the initial straight-line local-tile profile.
#include "PTO/IR/TCore/TCoreDialect.h"
#include "PTO/IR/TCore/TCoreMatrix.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <array>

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
        bool scalar = isInteger16Or32(type) || type.isSignlessInteger(kControlBitWidth) ||
                      type.isUnsignedInteger(kControlBitWidth);
        bool external = isa<GMViewType, WeightViewType, PredicateRefType>(type);
        if (!external && !scalar) {
            return func.emitError("TCore entry arguments must be GM views or i16/i32/i64/ui16/ui32/ui64 scalars, "
                                  "borrowed predicates, or contiguous weight views");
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

constexpr unsigned kPe0 = 8;
constexpr unsigned kCoreSize = 4;

// Cooperative writes define a prefix of the local M dimension on each PE.
using PeRows = std::array<int64_t, kCoreSize>;

static void recordRows(PeRows& initialized, const PeRows& written)
{
    for (unsigned pe = 0; pe < kCoreSize; ++pe) {
        initialized[pe] = std::max(initialized[pe], written[pe]);
    }
}

static PeRows selectedRows(unsigned mask, int64_t rows)
{
    PeRows counts{};
    for (unsigned pe = 0; pe < kCoreSize; ++pe) {
        if (mask & (kPe0 >> pe)) {
            counts[pe] = rows;
        }
    }
    return counts;
}

static LogicalResult checkTileOrigins(Operation& op, const llvm::DenseSet<Value>& allocated)
{
    for (Value value : op.getOperands()) {
        if (isa<TileBufType>(value.getType()) && !allocated.contains(value)) {
            return op.emitError("tile must originate from TCore alloc_tile in this function");
        }
    }
    return success();
}

enum class SharedTileState {
    Unwritten,
    Published,
};

struct TileState {
    llvm::DenseSet<Value> allocated;
    llvm::DenseMap<Value, CellPadding> padding;
    llvm::DenseMap<Value, PeRows> initialized;
    llvm::DenseMap<Value, unsigned> writerMasks;
    llvm::DenseMap<Value, unsigned> writerLimited;
    llvm::DenseMap<Value, SharedTileState> shared;
};

static unsigned getOpPeMask(Operation& op)
{
    auto mask = op.getAttrOfType<IntegerAttr>("pe_mask");
    return mask ? static_cast<unsigned>(mask.getInt()) : kAllPes;
}

static unsigned localReadMask(Operation& op)
{
    if (getOpPeMask(op) == 0 || op.hasTrait<OpTrait::TCoreMaskedRead>()) {
        return getOpPeMask(op);
    }
    return kAllPes;
}

static unsigned localWriteMask(Operation& op)
{
    if (op.hasTrait<OpTrait::TCoreMaskedWrite>()) {
        return getOpPeMask(op);
    }
    return kAllPes;
}

static PeRows shardRows(int64_t group, int64_t shard, int64_t height)
{
    PeRows rows{};
    for (unsigned pe = 0; pe < kCoreSize; ++pe) {
        rows[pe] = std::clamp<int64_t>(group - pe * shard, 0, height);
    }
    return rows;
}

static unsigned peMaskWithRows(const PeRows& written, int64_t required)
{
    unsigned mask = 0;
    for (unsigned pe = 0; pe < kCoreSize; ++pe) {
        if (written[pe] >= required) {
            mask |= kPe0 >> pe;
        }
    }
    return mask;
}

static unsigned firstMissingPe(const PeRows& initialized, const PeRows& needed)
{
    unsigned pe = 0;
    while (pe < kCoreSize && initialized[pe] >= needed[pe]) {
        ++pe;
    }
    return pe;
}

static LogicalResult checkTileInput(Operation& op, Value value, const TileState& state, unsigned readers,
                                    const PeRows* shardRows = nullptr)
{
    Value operand = value;
    value = getTileBacking(value);
    auto type = dyn_cast<TileBufType>(value.getType());
    if (type && type.getLocation() == TileLocation::Shared) {
        if (readers && state.shared.lookup(value) != SharedTileState::Published) {
            return op.emitError("reads an unpublished TCore shared tile");
        }
        return success();
    }
    PeRows needed{};
    if (type) {
        needed = shardRows ? *shardRows : selectedRows(readers, type.getValidRows());
    }
    unsigned pe = firstMissingPe(state.initialized.lookup(value), needed);
    bool writerLimited = (state.writerLimited.lookup(value) & readers) != 0;
    if (readers && failed(verifyFragmentRead(op, operand, writerLimited, state.padding.lookup(value)))) {
        return failure();
    }
    if (pe == kCoreSize) {
        return success();
    }
    return op.emitError("reads an uninitialized TCore tile on PE")
           << pe << ": requires " << needed[pe] << " valid rows, but only "
           << state.initialized.lookup(value)[pe] << " defined";
}

static LogicalResult setSharedOutput(Operation& op, Value output, TileState& state)
{
    if (getOpPeMask(op) != 0) {
        state.shared[output] = SharedTileState::Published;
    }
    return success();
}

static void recordLocalOutput(Value value, const PeRows& written, TileState& state)
{
    recordRows(state.initialized[value], written);
    state.writerLimited[value] &= ~peMaskWithRows(written, getTileType(value.getType()).getValidRows());
}

static PeRows localRowsWritten(Operation& op, TileBufType type)
{
    if (op.hasTrait<OpTrait::TCoreMaskedWrite>()) {
        return selectedRows(localWriteMask(op), type.getValidRows());
    }
    return selectedRows(kAllPes, type.getValidRows());
}

static LogicalResult setTileOutput(Operation& op, Value value, TileState& state)
{
    auto type = dyn_cast<TileBufType>(value.getType());
    if (!type) {
        return success();
    }
    if (type.getLocation() == TileLocation::Shared) {
        return setSharedOutput(op, value, state);
    }
    recordLocalOutput(value, localRowsWritten(op, type), state);
    return success();
}

// A byte index can address any byte of its source CELL, including the last
// partial CELL in an otherwise initialized valid row.
bool hasPartialCell(TileBufType type)
{
    constexpr int64_t kM16RowBits = 64;
    constexpr int64_t kM32RowBits = 32;
    int64_t cellBits = type.getLayout() == TileLayout::M16 ? kM16RowBits : kM32RowBits;
    int64_t rowBits = type.getValidCols() * getElementBitWidth(type.getElementType());
    return (rowBits & (cellBits - 1)) != 0;
}

static void recordCellTail(Operation& op, Value output, TileState& state)
{
    // Only Local CUBE sources can be selected by TPERMUTE. A masked-off
    // operation leaves the existing allocation, including its tail, intact.
    auto tile = getTileType(output.getType());
    if (getOpPeMask(op) == 0 || tile.getLocation() != TileLocation::Local || tile.getLayout() == TileLayout::RowMajor) {
        return;
    }
    auto load = dyn_cast<TLoadOp>(op);
    auto move = dyn_cast<TMovOp>(op);
    // Indexed loads define the entire destination, including Null padding.
    bool padded = isa<MGatherOp, MGatherMaskOp>(op) || (load && load.getPad() != TmaPad::Null);
    // TMOV copies only the valid window and its final partial CELL, never
    // unused rows or whole capacity CELLs beyond that window.
    if (padded) {
        state.padding[output] = CellPadding::Full;
    } else if (move && hasPartialCell(tile) && getTileType(move.getSrc().getType()) == tile &&
               isa<TileBufType>(move.getSrc().getType()) && state.padding.count(move.getSrc())) {
        state.padding[output] = CellPadding::RowTail;
    } else {
        state.padding.erase(output);
    }
}

struct MatrixRows {
    unsigned readers;
    PeRows read;
    PeRows written;
};

static MatrixRows matrixRows(Operation& op, const MatrixOperands& matrix)
{
    int64_t rows = cast<TileBufType>(matrix.dst.getType()).getValidRows();
    PeRows full = selectedRows(kAllPes, rows);
    auto rhsLocation = cast<TileBufType>(matrix.rhs.getType()).getLocation();
    if (rhsLocation == TileLocation::Local) {
        return {kAllPes, full, full};
    }
    int64_t groupRows = getDefaultMatrixGroupRows(&op, matrix);
    if (matrix.groupM) {
        auto constant = matrix.groupM.getDefiningOp<arith::ConstantOp>();
        if (!constant) {
            return {kAllPes, full, {}};
        }
        groupRows = cast<IntegerAttr>(constant.getValue()).getInt();
    }
    PeRows active = shardRows(groupRows, rows, rows);
    return {peMaskWithRows(active, 1), active, active};
}

static LogicalResult checkMatrixAccess(Operation& op, TileState& state)
{
    auto m = getMatrixOperands(&op);
    auto rows = matrixRows(op, m);
    // Local A and per-M-row inputs advance with the output shard.
    for (Value input : {m.lhs, m.scaleA, m.acc, m.rowIn, m.cscale}) {
        if (input && failed(checkTileInput(op, input, state, rows.readers, &rows.read))) {
            return failure();
        }
    }
    // Every active PE consumes the full K/N dimensions of its other inputs.
    for (Value input : {m.rhs, m.scaleB, m.bias, m.quant, m.activation}) {
        if (input && failed(checkTileInput(op, input, state, rows.readers))) {
            return failure();
        }
    }
    for (Value output : {m.dst, m.rowOut, m.groupOut}) {
        if (output) {
            state.padding.erase(output);
            recordLocalOutput(output, rows.written, state);
        }
    }
    return success();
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
    if (isMatrixOp(&op)) {
        return checkMatrixAccess(op, state);
    }
    SmallVector<MemoryEffects::EffectInstance> effects;
    access.getEffects(effects);
    if (failed(checkTileReads(op, effects, state, localReadMask(op)))) {
        return failure();
    }
    for (const auto& effect : effects) {
        Value value = effect.getValue();
        bool writes = value && isa<MemoryEffects::Write>(effect.getEffect());
        if (writes && isa<WriteViewType>(value.getType())) {
            Value writer = value.getDefiningOp()->getOperand(0);
            auto entry = state.writerMasks.try_emplace(writer, kAllPes).first;
            entry->second &= localWriteMask(op);
        } else if (writes && isa<TileBufType>(value.getType())) {
            recordCellTail(op, value, state);
            if (failed(setTileOutput(op, value, state))) {
                return failure();
            }
        }
    }
    return success();
}

static bool isAdvancedAttribute(Operation& op, StringRef name)
{
    if (isMatrixOp(&op)) {
        auto registered = op.getName().getRegisteredInfo();
        return llvm::any_of(registered->getAttributeNames(), [&](StringAttr attr) { return attr == name; });
    }
    return llvm::TypeSwitch<Operation*, bool>(&op)
        .Case<WriterCore4Op>([&](auto) { return name == "stages" || name == "cell_offsets"; })
        .Case<TLoadOp>([&](auto) { return name == "pe_mask" || name == "weight_layout" || name == "pad"; })
        .Case<TLoadSharedOp, TStoreOp>([&](auto) { return name == "pe_mask"; })
        .Case<TCIOp>([&](auto) { return name == "descending"; })
        .Case<MGatherOp, MGatherMaskOp>([&](auto) { return name == "pad"; })
        .Default([](Operation*) { return false; });
}

static LogicalResult checkAttributes(Operation& op)
{
    for (NamedAttribute attr : op.getAttrs()) {
        StringRef name = attr.getName().strref();
        if (isa<arith::ConstantOp>(op) && name == "value") {
            continue;
        }
        if (name == "pe_mask" && isa<GMovOp, TMovOp>(op)) {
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
    if (failed(verifyFragmentState(func.getBody().front()))) {
        return failure();
    }
    TileState state;
    for (Operation& op : func.getBody().front()) {
        if (failed(checkAttributes(op))) {
            return failure();
        }
        if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
            Type type = constant.getType();
            bool legalInteger = type.isSignlessInteger(16) || type.isSignlessInteger(32) ||
                                type.isSignlessInteger(kControlBitWidth);
            if (!legalInteger) {
                return op.emitError("TCore supports only i16/i32/i64 scalar constants");
            }
        } else if (auto alloc = dyn_cast<AllocTileOp>(op)) {
            state.allocated.insert(alloc.getTile());
        } else if (auto load = dyn_cast<TLoadSharedOp>(op)) {
            state.allocated.insert(load.getTile());
            state.shared[load.getTile()] = SharedTileState::Published;
        } else if (auto finish = dyn_cast<WriterFinishOp>(op)) {
            state.allocated.insert(finish.getTile());
            auto type = getTileType(finish.getTile().getType());
            if (TileLocation::Shared == type.getLocation()) {
                state.shared[finish.getTile()] = SharedTileState::Published;
            } else {
                unsigned mask = state.writerMasks.lookup(finish.getWriter());
                state.initialized[finish.getTile()] = selectedRows(mask, type.getValidRows());
                state.writerLimited[finish.getTile()] = mask;
            }
        } else if (!isa<
                       func::ReturnOp, IndexedByteRangeOp, ReinterpretTileOp, TileReaderOp, TileReadOp, TileWriterOp,
                       WriterFirstOp, WriterMiddleOp, WriterLastOp, WriterSingleOp>(op)) {
            if (failed(checkTileAccess(op, state))) {
                return failure();
            }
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
