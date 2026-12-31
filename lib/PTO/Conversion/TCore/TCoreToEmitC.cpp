// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Validate the supported straight-line subset, then construct target-independent EmitC.
#include "PTO/Conversion/TCore/TCoreToEmitC.h"
#include "PTO/IR/TCore/TCoreDialect.h"
#include "PTO/Analysis/TCore/TCoreTileRoleAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/EmitC/IR/EmitC.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Target/Cpp/CppEmitter.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/EquivalenceClasses.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/MathExtras.h"
#include <limits>

namespace mlir::pto::tcore {

static std::string elementName(Type type)
{
    if (auto integer = dyn_cast<IntegerType>(type)) {
        std::string prefix = integer.isUnsigned() ? "uint" : "int";
        return prefix + std::to_string(integer.getWidth()) + "_t";
    }
    return llvm::TypeSwitch<Type, const char*>(type)
        .Case<Float64Type>([](auto) { return "double"; })
        .Case<FloatTF32Type>([](auto) { return "__tf32"; })
        .Case<HF32Type>([](auto) { return "__hf32"; })
        .Case<F6E3M2Type>([](auto) { return "__fp6_e3m2"; })
        .Case<F6E2M3Type>([](auto) { return "__fp6_e2m3"; })
        .Case<U4x2Type>([](auto) { return "__uint4x2"; })
        .Case<Float32Type>([](auto) { return "float"; })
        .Case<Float16Type>([](auto) { return "__half"; })
        .Case<BFloat16Type>([](auto) { return "__bf16"; })
        .Case<Float8E4M3FNType>([](auto) { return "__fp8_e4m3"; })
        .Case<Float8E5M2Type>([](auto) { return "__fp8_e5m2"; })
        .Case<HiF4x2Type>([](auto) { return "__fp4_hif4x2"; })
        .Case<S4x2Type>([](auto) { return "__int4x2"; })
        .Case<HiF8Type>([](auto) { return "__hif8"; })
        .Case<F8E6M2Type>([](auto) { return "__fp8_e6m2"; })
        .Case<RcpE6M2Type>([](auto) { return "__fp8_rcpe6m2"; })
        .Case<F8E8M0Type>([](auto) { return "__fp8_e8m0"; })
        .Case<F4E2M1x2Type>([](auto) { return "__fp4_e2m1x2"; })
        .Case<F4E1M2x2Type>([](auto) { return "__fp4_e1m2x2"; })
        .Default([](Type) -> const char* { llvm_unreachable("verified TCore element type"); });
}

static StringRef layoutName(TileLayout layout)
{
    switch (layout) {
        case TileLayout::RowMajor:
            return "RowMajor";
        case TileLayout::M4:
            return "CubeM4";
        case TileLayout::M8:
            return "CubeM8";
        case TileLayout::M16:
            return "CubeM16";
        case TileLayout::M32:
            return "CubeM32";
        case TileLayout::N8:
            return "CubeN8";
    }
    llvm_unreachable("verified TCore layout");
}

static StringRef roleName(TileRole role)
{
    switch (role) {
        case TileRole::Matrix:
        case TileRole::Vec:
            return "Vec";
        case TileRole::Left:
            return "Left";
        case TileRole::Right:
            return "Right";
    }
    llvm_unreachable("verified TCore role");
}

static std::string tileName(TileRegType type, TileRole role)
{
    int64_t rows = type.getRows();
    if (type.getLayout() == TileLayout::N8 && type.getValidRows() == 1) {
        // CubeBias declares the full N8 CELL height, with one valid row.
        constexpr int64_t kN8BitsPerColumn = 128;
        int64_t bitWidth = getElementBitWidth(type.getElementType());
        int64_t cellRows = kN8BitsPerColumn >> llvm::Log2_64(bitWidth);
        rows = std::max(rows, cellRows);
    }
    auto layout = role == TileRole::Vec ? type.getLayout() : matrixLayout(type);
    std::string bank = type.getSplit() ? "Split" : "Contiguous";
    auto local = "pto::Tile<pto::TileType::" + roleName(role).str() + ", " + elementName(type.getElementType()) + ", " +
           std::to_string(rows) + ", " + std::to_string(type.getCols()) +
           ", PTOAS_TCORE_BANK(" + bank + ") pto::BLayout::" + layoutName(layout).str() + ", " +
           std::to_string(type.getValidRows()) + ", " + std::to_string(type.getValidCols()) +
           ", pto::SLayout::NoneBox, 512, pto::PadValue::Null, pto::CompactMode::Null>";
    auto location = type.getLocation();
    if (type.getSlot() > 0) {
        return "pto::SharedTileSlot<" + std::to_string(type.getSlot()) + ", " + local + ">";
    }
    return location == TileLocation::Shared ? "pto::SharedTile<" + local + ">" : local;
}

static Type lowerElementType(Type type)
{
    if (type.isF32()) {
        return type;
    }
    return emitc::OpaqueType::get(type.getContext(), elementName(type));
}

static Value call(OpBuilder& b, Location loc, StringRef name, TypeRange results, ValueRange args)
{
    auto op = b.create<emitc::CallOpaqueOp>(loc, results, name, ArrayAttr{}, ArrayAttr{}, args);
    return results.empty() ? Value{} : op.getResult(0);
}

static Value buildGM(OpBuilder& b, Location loc, GMViewType type, Value ptr, Value stride)
{
    std::string shape =
        "pto::Shape<1, 1, 1, " + std::to_string(type.getRows()) + ", " + std::to_string(type.getCols()) + ">";
    std::string strides = "pto::Stride<-1, -1, -1, -1, -1>";
    auto opaque = [&](StringRef text) { return emitc::OpaqueType::get(b.getContext(), text); };
    Value shapeValue = call(b, loc, shape, {opaque(shape)}, {});
    auto i32 = b.getI32Type();
    Value one = b.create<emitc::ConstantOp>(loc, i32, b.getI32IntegerAttr(1));
    // Singleton outer dimensions are never indexed; their strides can be one.
    Value strideValue = call(b, loc, strides, {opaque(strides)}, {one, one, one, stride, one});
    std::string gm = "pto::GlobalTensor<" + elementName(type.getElementType()) + ", " + shape + ", " + strides +
                     ", pto::Layout::ND>";
    return call(b, loc, gm, {opaque(gm)}, {ptr, shapeValue, strideValue});
}

static StringRef apiName(Operation& op)
{
    return llvm::TypeSwitch<Operation*, StringRef>(&op)
        .Case<TCIOp>([](auto) { return "TCI"; })
        .Case<TLoadOp>([](auto) { return "TLOAD"; })
        .Case<TStoreOp>([](auto) { return "TSTORE"; })
        .Case<TMovOp>([](auto) { return "TMOV"; })
        .Case<TLeaOp>([](auto) { return "TLEA"; })
        .Case<TAddOp>([](auto) { return "TADD"; })
        .Case<TMatmulOp>([](auto) { return "TMATMUL"; })
        .Case<TPackOp>([](auto) { return "TPACK"; })
        .Case<TUnpackOp>([](auto) { return "TUNPACK"; })
        .Case<TPermuteOp>([](auto) { return "TPERMUTE"; })
        .Case<TShuffleOp>([](auto) { return "ptoas_tcore::TSHUFFLE"; })
        .Case<TExpOp>([](auto) { return "TEXP"; })
        .Case<TRowMaxOp>([](auto) { return "TROWMAX"; })
        .Case<TRowSumOp>([](auto) { return "TROWSUM"; })
        .Case<TRowExpandSubOp>([](auto) { return "TROWEXPANDSUB"; })
        .Case<TRowExpandDivOp>([](auto) { return "TROWEXPANDDIV"; })
        .Default([](Operation*) -> StringRef { llvm_unreachable("verified TCore operation"); });
}

static bool needsGlobalTensor(Value arg)
{
    return llvm::any_of(arg.getUsers(), [](Operation* user) {
        return !isa<TPrefetchOp, PartitionViewOp>(user);
    });
}

static Value lowerIndexedDimension(OpBuilder& b, Location loc, int64_t dimension)
{
    auto type = emitc::OpaqueType::get(b.getContext(), "uint32_t");
    auto literal = emitc::OpaqueAttr::get(b.getContext(), std::to_string(dimension) + "u");
    return b.create<emitc::ConstantOp>(loc, type, literal);
}

static void lowerPrefetch(TPrefetchOp op, OpBuilder& b, Value pointer, Value stride, Value cols, Value rows)
{
    auto loc = op.getLoc();
    auto type = op.getSrc().getType();
    auto r = type.getRows();
    auto c = type.getCols();
    cols = cols ? cols : lowerIndexedDimension(b, loc, 1);
    rows = rows ? rows : lowerIndexedDimension(b, loc, 1);
    std::string params = elementName(type.getElementType()) + ", " + std::to_string(r) + ", " + std::to_string(c) + ">";
    if (r > kMaxTCoreDimension || c > kMaxTCoreDimension || !llvm::isPowerOf2_64(c)) {
        call(b, loc, "ptoas_tcore::prefetchRectangle<" + params, {}, {pointer, stride, cols, rows});
        return;
    }
    std::string bounds = "ptoas_tcore::checkPrefetch<" + std::to_string(r) + ", " + std::to_string(c) + ">";
    call(b, loc, bounds, {}, {stride, cols, rows});
    std::string name = "ptoas_tcore::PrefetchView<" + params;
    Value view = call(b, loc, name, {emitc::OpaqueType::get(b.getContext(), name)}, {pointer, stride});
    call(b, loc, "TPREFETCH", {}, {view, cols, rows});
}

static Value lowerConstant(arith::ConstantOp constant, OpBuilder& b)
{
    if (auto fp = dyn_cast<FloatAttr>(constant.getValue())) {
        SmallString<32> text;
        fp.getValue().toString(text);
        auto type = lowerElementType(fp.getType());
        return b.create<emitc::ConstantOp>(constant.getLoc(), type, emitc::OpaqueAttr::get(b.getContext(), text));
    }
    auto attr = cast<IntegerAttr>(constant.getValue());
    constexpr unsigned kControlBitWidth = 64;
    bool controlWord = attr.getType().isSignlessInteger(kControlBitWidth);
    auto type = controlWord ? emitc::OpaqueType::get(b.getContext(), "uint64_t") : lowerElementType(attr.getType());
    auto literal = controlWord ? std::to_string(attr.getValue().getZExtValue()) + "ULL" : std::to_string(attr.getInt());
    return b.create<emitc::ConstantOp>(constant.getLoc(), type, emitc::OpaqueAttr::get(b.getContext(), literal));
}

using LoweredValues = llvm::DenseMap<Value, Value>;

struct LoweredGmArguments {
    LoweredValues pointers;
    LoweredValues strides;
};

static bool lowerRawGmOperation(Operation& op, OpBuilder& b, const LoweredValues& values,
                                const LoweredGmArguments& gm)
{
    if (auto prefetch = dyn_cast<TPrefetchOp>(op)) {
        auto src = prefetch.getSrc();
        auto dims = prefetch.getDimensions();
        Value cols = dims.empty() ? Value{} : values.lookup(dims.front());
        Value rows = dims.size() < 2 ? Value{} : values.lookup(dims.back());
        lowerPrefetch(prefetch, b, gm.pointers.lookup(src), gm.strides.lookup(src), cols, rows);
        return true;
    }
    return false;
}

static void checkDynamicSelection(Operation& op, OpBuilder& b, const LoweredValues& values)
{
    auto tail = [](Value src) { return std::to_string(getLastWordBytes(getTileType(src.getType()))); };
    if (auto seq = dyn_cast<TCIOp>(op); seq && seq.getParams().size() == 2) {
        auto steps = seq.getParams().back();
        if (!steps.getDefiningOp<arith::ConstantOp>()) {
            call(b, op.getLoc(), "ptoas_tcore::checkSteps", {}, {values.lookup(steps)});
        }
    }
    if (auto pack = dyn_cast<TPackOp>(op)) {
        if (!pack.getControl().getDefiningOp<arith::ConstantOp>()) {
            std::string check = "ptoas_tcore::checkPack<" + tail(pack.getSrc0()) + ", " + tail(pack.getSrc1()) + ">";
            call(b, op.getLoc(), check, {}, {values.lookup(pack.getControl())});
        }
    } else if (auto unpack = dyn_cast<TUnpackOp>(op)) {
        if (!unpack.getControl().getDefiningOp<arith::ConstantOp>()) {
            std::string check = "ptoas_tcore::checkUnpack<" + tail(unpack.getSrc()) + ">";
            call(b, op.getLoc(), check, {}, {values.lookup(unpack.getControl())});
        }
    }
}

static std::string padName(TmaPadAttr pad)
{
    std::string mode = stringifyTmaPad(pad.getValue()).str();
    mode.front() = llvm::toUpper(mode.front());
    return "ptoas_tcore::TmaPadValue::" + mode;
}

static void lowerReinterpretView(ReinterpretTileOp view, OpBuilder& b, LoweredValues& values)
{
    auto source = values.lookup(view.getSource());
    auto sourceName = cast<emitc::OpaqueType>(source.getType()).getValue();
    std::string callee = "pto::reinterpret_tile<" + elementName(view.getView().getType().getElementType()) + ">";
    auto type = emitc::OpaqueType::get(
        b.getContext(), "decltype(" + callee + "(std::declval<" + sourceName.str() + "&>()))");
    values[view.getView()] = call(b, view.getLoc(), callee, {type}, {source});
}

static void lowerTileCall(Operation& op, OpBuilder& b, LoweredValues& values,
                          const TCoreTileRoleAnalysis& roles)
{
    if (isa<TMovOp>(op) && op.getNumOperands() == 0) {
        call(b, op.getLoc(), "TMOV_PAD", {}, {});
        return;
    }
    checkDynamicSelection(op, b, values);
    // TCore IR is destination-last; the public C++ API is destination-first.
    SmallVector<Value> args{values.lookup(op.getOperands().back())};
    for (Value input : op.getOperands().drop_back()) {
        args.push_back(values.lookup(input));
    }
    if (auto load = dyn_cast<TLoadOp>(op)) {
        auto type = load.getDst().getType();
        bool cube = type.getLocation() == TileLocation::Local &&
                    (type.getLayout() != TileLayout::RowMajor || roles.getRole(load.getDst()) != TileRole::Vec);
        if (cube && !load.getPadAttr() && !type.getSplit()) {
            call(b, op.getLoc(), "ptoas_tcore::defaultTLOAD", {}, args);
            return;
        }
    }
    if (auto load = dyn_cast<TLoadOp>(op); load && load.getPadAttr()) {
        call(b, op.getLoc(), "ptoas_tcore::loadCube<" + padName(load.getPadAttr()) + ">", {}, args);
        return;
    }
    if (isa<TShuffleOp>(op)) {
        auto control = args.back();
        args.back() = call(b, op.getLoc(), "ptoas_tcore::shuffleControl", {control.getType()}, {control});
    }
    call(b, op.getLoc(), apiName(op), {}, args);
    if (auto move = dyn_cast<TMovOp>(op)) {
        auto dst = getTileType(move.getDst().getType());
        if (dst.getLayout() != TileLayout::RowMajor && dst == getTileType(move.getSrc().getType()) &&
            hasPartialCell(dst)) {
            call(b, op.getLoc(), "ptoas_tcore::copyCellTail", {}, args);
        }
    }
}

static void lowerPartition(PartitionViewOp op, OpBuilder& b, LoweredValues& values, LoweredGmArguments& gm)
{
    auto src = op.getBase();
    auto dst = op.getView();
    auto type = dst.getType();
    Value base = gm.pointers.lookup(src);
    Value parentPitch = gm.strides.lookup(src);
    Value pitch = parentPitch;
    if (op.getPitch()) {
        pitch = call(b, op.getLoc(), "ptoas_tcore::partitionPitch", {b.getI32Type()},
                     {parentPitch, values.lookup(op.getPitch())});
    }
    std::string name = "ptoas_tcore::partition<" + std::to_string(src.getType().getRows()) + ", " +
                       std::to_string(src.getType().getCols()) + ", " + std::to_string(type.getRows()) + ", " +
                       std::to_string(type.getCols()) + ", " +
                       (getElementBitWidth(type.getElementType()) == 4 ? "true>" : "false>");
    Value ptr = call(b, op.getLoc(), name, {base.getType()},
                     {base, parentPitch, values.lookup(op.getRow()), values.lookup(op.getCol()),
                      values.lookup(op.getRows()), values.lookup(op.getCols())});
    gm.pointers[dst] = ptr;
    gm.strides[dst] = pitch;
    if (needsGlobalTensor(dst)) {
        values[dst] = buildGM(b, op.getLoc(), type, ptr, pitch);
    }
}

static void lowerOperation(Operation& op, OpBuilder& b, LoweredValues& values, LoweredGmArguments& gm,
                           const TCoreTileRoleAnalysis& roles)
{
    if (auto part = dyn_cast<PartitionViewOp>(op)) {
        lowerPartition(part, b, values, gm);
        return;
    }
    if (auto view = dyn_cast<ReinterpretTileOp>(op)) {
        lowerReinterpretView(view, b, values);
        return;
    }
    if (auto alloc = dyn_cast<AllocTileOp>(op)) {
        auto tileType = cast<TileRegType>(alloc.getTile().getType());
        auto type = emitc::OpaqueType::get(b.getContext(), tileName(tileType, roles.getRole(alloc.getTile())));
        values[alloc.getTile()] = b.create<emitc::VariableOp>(op.getLoc(), type,
                                                          emitc::OpaqueAttr::get(b.getContext(), ""));
        return;
    }
    if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
        values[constant.getResult()] = lowerConstant(constant, b);
        return;
    }
    if (isa<func::ReturnOp>(op)) {
        b.create<emitc::ReturnOp>(op.getLoc(), Value{});
        return;
    }
    if (lowerRawGmOperation(op, b, values, gm)) {
        return;
    }
    lowerTileCall(op, b, values, roles);
}

static void lowerFunction(func::FuncOp source, OpBuilder& b, const TCoreTileRoleAnalysis& roles)
{
    Location loc = source.getLoc();
    SmallVector<Type> arguments;
    for (Type type : source.getArgumentTypes()) {
        if (auto gm = dyn_cast<GMViewType>(type)) {
            arguments.push_back(emitc::PointerType::get(lowerElementType(gm.getElementType())));
            arguments.push_back(b.getI32Type());
        } else {
            arguments.push_back(lowerElementType(type));
        }
    }
    auto func = b.create<emitc::FuncOp>(loc, source.getName(), b.getFunctionType(arguments, {}));
    func.setSpecifiersAttr(b.getStrArrayAttr({"extern \"C\""}));
    Block* body = func.addEntryBlock();
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(body);
    LoweredValues values;
    LoweredGmArguments gmArguments;
    unsigned argIndex = 0;
    for (Value arg : source.getArguments()) {
        Value lowered = body->getArgument(argIndex++);
        if (auto gm = dyn_cast<GMViewType>(arg.getType())) {
            Value stride = body->getArgument(argIndex++);
            gmArguments.pointers[arg] = lowered;
            gmArguments.strides[arg] = stride;
            // Check all rectangular transfers before the first memory operation.
            if (llvm::any_of(arg.getUsers(), [](Operation* user) { return isa<TLoadOp, TStoreOp>(user); })) {
                call(b, loc, "ptoas_tcore::checkStride<" + std::to_string(gm.getCols()) + ">", {}, {stride});
            }
            if (needsGlobalTensor(arg)) {
                values[arg] = buildGM(b, loc, gm, lowered, stride);
            }
        } else {
            values[arg] = lowered;
        }
    }
    for (Operation& op : source.getBody().front()) {
        lowerOperation(op, b, values, gmArguments, roles);
    }
}

static constexpr char kArgumentChecks[] = R"cpp(
#ifndef PTOAS_TCORE_ARGUMENT_CHECKS_DEFINED
#define PTOAS_TCORE_ARGUMENT_CHECKS_DEFINED
#if defined(__CPU_SIM) && defined(__cpp_exceptions)
#include <stdexcept>
#endif
namespace ptoas_tcore {
inline void require(bool ok, const char* message) {
    if (!ok) {
#if defined(__CPU_SIM) && defined(__cpp_exceptions)
        throw std::invalid_argument(message);
#else
        (void)message;
        __builtin_trap();
#endif
    }
}
inline void checkSteps(uint64_t steps) {
    auto valid = [](uint32_t step) { return step <= 1 || step == UINT32_MAX; };
    require(valid(steps >> 32) && valid(steps), "TCI row and column steps must be -1, 0 or 1");
}
inline uint64_t shuffleControl(uint64_t word) {
    require((word >> 32) == 0, "reserved TSHUFFLE control");
    return word & 0x00ffffffULL;
}
inline int partitionPitch(int parentPitch, int64_t pitch) {
    // A partition preserves the parent's row mapping, except for a broadcast of its first selected row.
    require(pitch == 0 || pitch == parentPitch, "partition row stride must be zero or match the parent GM view");
    return pitch == 0 ? 0 : parentPitch;
}
template <unsigned R, unsigned C, unsigned Rows, unsigned Cols, bool Packed, class T>
T* partition(T* base, int pitch, uint64_t row, uint64_t col, uint64_t rows, uint64_t cols) {
    require(rows == Rows && cols == Cols && row <= R - Rows && col <= C - Cols,
            "partition outside GM view");
    require(pitch == 0 || pitch >= static_cast<int>(C), "invalid GM stride");
    require(!Packed || !(col & 1), "packed partition is not byte aligned");
    return base + row * (Packed ? (uint64_t(pitch) + 1) / 2 : pitch) + (Packed ? col / 2 : col);
}
template <int Cols>
void checkStride(int stride) {
    require(stride == 0 || stride >= Cols, "GM row stride is smaller than the logical column count");
}
template <unsigned LeftBytes, unsigned RightBytes>
void checkPack(uint64_t word) {
    unsigned left = word & 255;
    unsigned right = (word >> 8) & 255;
    require((word >> 32) == 0 && left && right && left + right <= 4, "invalid TPACK byte selection");
    require(left <= LeftBytes && right <= RightBytes, "TPACK prefix extends beyond the valid source bytes");
}
template <unsigned Bytes>
void checkUnpack(uint64_t word) {
    unsigned offset = word & 255;
    unsigned count = (word >> 8) & 255;
    require((word >> 32) == 0 && count && offset + count <= 4, "invalid TUNPACK byte selection");
    require(offset + count <= Bytes, "TUNPACK selection extends beyond the valid source bytes");
}
} // namespace ptoas_tcore
#endif
)cpp";

// Keep compatibility with the pinned CPU-SIM and device SDK local to EmitC.
// Neither backend needs a separate IR op for explicit padding or 64-bit shuffles.
static constexpr char kCubeSupport[] = R"cpp(
#ifndef PTOAS_TCORE_CUBE_SUPPORT_DEFINED
#define PTOAS_TCORE_CUBE_SUPPORT_DEFINED
#ifndef __linx
#include <cstring>
#endif
namespace ptoas_tcore {
namespace pad {
using namespace pto;
using Value = TmaPadValue;
}
using TmaPadValue = pad::Value;
template <TmaPadValue Pad, class D, class G>
void loadCube(D& dst, G& src) {
    if constexpr (requires { TLOAD<Pad>(dst, src); }) {
        TLOAD<Pad>(dst, src);
    } else {
#ifdef __CPU_SIM
        // PTO-ISA !2202 has the padding implementation but no public overload.
        // Negative infinity converts to NaN in E8M0. Its minimum is raw 0.
        using T = typename D::DType;
        constexpr auto mode = std::is_same_v<T, __fp8_e8m0> && Pad == TmaPadValue::Min
                                  ? TmaPadValue::Zero : Pad;
        pto::linx_cpu::load<15, static_cast<int>(mode)>(dst, src);
#else
        TLOAD_CUBE<Pad>(dst, src);
#endif
    }
}
template <class D, class S>
void copyCellTail(D& dst, S& src) {
#ifdef __CPU_SIM
    // The pinned TMOV copies valid elements only. Do not overwrite its payload.
    constexpr int width = D::CubeCellCols;
    constexpr int end = (D::ValidCol + width - 1) / width * width;
    for (int r = 0; r < D::ValidRow; ++r)
        for (int c = D::ValidCol; c < end; ++c)
            pto::linx_cpu::writeBits(dst, r, c, pto::linx_cpu::readBits(src, r, c));
#else
    (void)dst;
    (void)src;
#endif
}
#ifdef __CPU_SIM
// The previous simulator selects a row per element. Expose the two independent
// CELL words of each M32 64-bit element to its word-wise shuffle implementation.
template <class D, class S, class C>
void TSHUFFLE(D& dst, S& src, C& controls, uint64_t word) {
    if constexpr (sizeof(typename D::DType) == 8) {
        using Words = pto::VecTileM32<uint32_t, 32, 2 * D::Cols, D::ValidRow, 2 * D::ValidCol>;
        Words input;
        Words output;
        static_assert(sizeof(input.data()) == sizeof(src.data()));
        static_assert(sizeof(output.data()) == sizeof(dst.data()));
        std::memcpy(&input.data(), &src.data(), sizeof(input.data()));
        TSHUF(output, input, controls, word);
        std::memcpy(&dst.data(), &output.data(), sizeof(output.data()));
    } else {
        TSHUF(dst, src, controls, word);
    }
}
#else
using ::TSHUFFLE;
#endif
// The SDK default for a CUBE load is Zero. TCoreIR defaults to Null.
template <class D, class G>
void defaultTLOAD(D& dst, G& src) {
    loadCube<TmaPadValue::Null>(dst, src);
}
} // namespace ptoas_tcore
#endif
)cpp";

// The pinned TPREFETCH reads View::Cols for LB2 and GetStrideBytes for B.IOR.
static constexpr char kPrefetchSupport[] = R"cpp(
#ifndef PTOAS_TCORE_PREFETCH_VIEW_DEFINED
#define PTOAS_TCORE_PREFETCH_VIEW_DEFINED
namespace ptoas_tcore {
template <typename T, int Rows, int Width>
using PrefetchTensor = pto::GlobalTensor<T, pto::Shape<1, 1, 1, Rows, Width>, pto::Stride<1, 1, 1, pto::DYNAMIC, 1>>;
template <typename T, int Rows, int Width>
struct PrefetchView : PrefetchTensor<T, Rows, Width> {
    using Base = PrefetchTensor<T, Rows, Width>;
    static constexpr int Cols = Width;
    PrefetchView(T* pointer, int stride) : Base(pointer, {}, typename Base::Stride(stride)) {}
};
} // namespace ptoas_tcore

#ifdef __linx
// The device API recognizes GM views through is_global rather than their members.
template <typename T, int Rows, int Width>
struct pto::is_global<ptoas_tcore::PrefetchView<T, Rows, Width>>
    : pto::is_global<ptoas_tcore::PrefetchTensor<T, Rows, Width>> {};
#endif

namespace ptoas_tcore {
constexpr unsigned kPrefetchWidth = 1u << 15;
constexpr unsigned kPrefetchHeight = UINT16_MAX;
template <unsigned Width, typename T>
void prefetchColumns(T* ptr, int stride, unsigned physical, unsigned cols, unsigned rows) {
    while (physical >= Width && cols != 0) {
        PrefetchView<T, kPrefetchHeight, Width> part(ptr, stride);
        unsigned count = cols < Width ? cols : Width;
        TPREFETCH(part, count, rows);
        cols -= count;
        physical -= Width;
        if (cols) {
            ptr += Width;
        }
    }
    if constexpr (Width > 1) {
        if (cols) {
            prefetchColumns<Width / 2>(ptr, stride, physical, cols, rows);
        }
    }
}
template <unsigned Rows, unsigned Cols>
void checkPrefetch(int stride, unsigned cols, unsigned rows) {
    require(cols && rows && cols <= Cols && rows <= Rows &&
                (stride == 0 || (stride > 0 && static_cast<unsigned>(stride) >= cols)),
            "invalid prefetch rectangle or row stride");
}
template <typename T, unsigned Rows, unsigned Cols>
void prefetchRectangle(T* ptr, int stride, unsigned cols, unsigned rows) {
    checkPrefetch<Rows, Cols>(stride, cols, rows);
    for (size_t row = 0; row < rows; row += kPrefetchHeight) {
        unsigned height = rows - row < kPrefetchHeight ? rows - row : kPrefetchHeight;
        prefetchColumns<kPrefetchWidth>(ptr + row * stride, stride, Cols, cols, height);
    }
}
} // namespace ptoas_tcore
#endif
)cpp";

static void emitPrefetchView(ModuleOp module, OpBuilder& b)
{
    auto used = module.walk([](TPrefetchOp) { return WalkResult::interrupt(); });
    if (!used.wasInterrupted()) {
        return;
    }
    b.create<emitc::VerbatimOp>(module.getLoc(), kPrefetchSupport);
}

// The public C symbol is emitted verbatim. Reject invalid C++20 identifiers
// here so IR-only users can still round-trip the original MLIR symbol.
static bool isCppEntryName(StringRef name)
{
    if (name.empty() || llvm::isDigit(name.front()) ||
        !llvm::all_of(name, [](char c) { return llvm::isAlnum(c) || c == '_'; })) {
        return false;
    }
    static constexpr StringRef reserved[] = {
        "alignas", "alignof", "and", "and_eq", "asm", "auto", "bitand", "bitor", "bool", "break", "case",
        "catch", "char", "char8_t", "char16_t", "char32_t", "class", "compl", "concept", "const", "consteval",
        "constexpr", "constinit", "const_cast", "continue", "co_await", "co_return", "co_yield", "decltype",
        "default", "delete", "do", "double", "dynamic_cast", "else", "enum", "explicit", "export", "extern",
        "false", "float", "for", "friend", "goto", "if", "inline", "int", "long", "mutable", "namespace",
        "new", "noexcept", "not", "not_eq", "nullptr", "operator", "or", "or_eq", "private", "protected",
        "public", "register", "reinterpret_cast", "requires", "return", "short", "signed", "sizeof", "static",
        "static_assert", "static_cast", "struct", "switch", "template", "this", "thread_local", "throw", "true",
        "try", "typedef", "typeid", "typename", "union", "unsigned", "using", "virtual", "void", "volatile",
        "wchar_t", "while", "xor", "xor_eq"};
    // A void kernel cannot be the C++ program entry point. The generated
    // namespaces and include guards also occupy names in every translation unit.
    static constexpr StringRef supportNames[] = {
        "main", "std", "pto", "ptoas_tcore", "PTOAS_TCORE_API_TYPES", "PTOAS_TCORE_ARGUMENT_CHECKS_DEFINED",
        "PTOAS_TCORE_PREFETCH_VIEW_DEFINED", "PTOAS_TCORE_CUBE_SUPPORT_DEFINED"};
    return !llvm::is_contained(reserved, name) && !llvm::is_contained(supportNames, name);
}

static LogicalResult verifyCppCapabilities(ModuleOp module, const TCoreTileRoleAnalysis& roles)
{
    for (auto func : module.getOps<func::FuncOp>()) {
        if (!isCppEntryName(func.getName())) {
            return func.emitError("invalid or reserved TCore C++ entry name: ") << func.getName();
        }
    }
    auto result = module.walk([&](Operation* op) {
        if (auto alloc = dyn_cast<AllocTileOp>(op)) {
            auto type = alloc.getTile().getType();
            if (type.getLocation() == TileLocation::Local && type.getRows() > 32 &&
                roles.getRole(alloc.getTile()) != TileRole::Vec) {
                op->emitOpError("PTO-C 0.60 Local matrix registers support at most 32 rows");
                return WalkResult::interrupt();
            }
        }
        if (isa<TLoadOp, TStoreOp>(op)) {
            for (Value operand : op->getOperands()) {
                auto tile = getTileType(operand.getType());
                if (tile && getElementBitWidth(tile.getElementType()) == 4) {
                    op->emitOpError("PTO-C 0.60 regular transfers exclude logical 4-bit elements");
                    return WalkResult::interrupt();
                }
                if (tile && tile.getLayout() == TileLayout::N8) {
                    op->emitOpError("PTO-C 0.60 transfers require row_major or M layout");
                    return WalkResult::interrupt();
                }
            }
        }
        if (isa<TAddOp, TLoadOp, TStoreOp>(op)) {
            for (Value operand : op->getOperands()) {
                auto tile = getTileType(operand.getType());
                bool shared = tile && tile.getLocation() == TileLocation::Shared;
                if (shared) {
                    op->emitOpError("shared tile C++ lowering is not implemented for this operation");
                    return WalkResult::interrupt();
                }
            }
        }
        return WalkResult::advance();
    });
    return failure(result.wasInterrupted());
}

LogicalResult emitCpp(ModuleOp module, llvm::raw_ostream& output)
{
    TCoreTileRoleAnalysis roles;
    if (failed(roles.verify(module))) {
        return failure();
    }
    if (failed(verifyCppCapabilities(module, roles))) {
        return failure();
    }
    module.getContext()->getOrLoadDialect<emitc::EmitCDialect>();
    OwningOpRef<ModuleOp> converted = ModuleOp::create(module.getLoc());
    OpBuilder b(module.getContext());
    b.setInsertionPointToStart(converted->getBody());
    b.create<emitc::VerbatimOp>(module.getLoc(),
                                "#ifndef PTOAS_TCORE_API_TYPES\n"
                                "#define PTOAS_TCORE_API_TYPES\n"
                                "#include <utility>\n"
                                "#ifdef __linx\n"
                                "#include <common/pto_tileop.hpp>\n"
                                "#define PTOAS_TCORE_BANK(value) pto::BankDistribution::value,\n"
                                "#else\n"
                                "#include <pto/pto-inst.hpp>\n"
                                "#define PTOAS_TCORE_BANK(value) PTOAS_TCORE_BANK_##value\n"
                                "#define PTOAS_TCORE_BANK_Contiguous\n"
                                "#endif\n"
                                "#endif");
    b.create<emitc::VerbatimOp>(module.getLoc(), kArgumentChecks);
    auto cube = module.walk([](Operation* op) {
        bool needsSupport = isa<TLoadOp, TMovOp, TShuffleOp>(op) ||
                            op->hasAttr("pad");
        return needsSupport ? WalkResult::interrupt() : WalkResult::advance();
    });
    if (cube.wasInterrupted()) {
        b.create<emitc::VerbatimOp>(module.getLoc(), kCubeSupport);
    }
    emitPrefetchView(module, b);
    for (auto func : module.getOps<func::FuncOp>()) {
        lowerFunction(func, b, roles);
    }
    if (failed(verify(*converted))) {
        return failure();
    }
    return emitc::translateToCpp(*converted, output);
}

} // namespace mlir::pto::tcore
