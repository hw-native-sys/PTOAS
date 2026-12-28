// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Matrix and GEMV share the CUBE primary, MX scale and Fixp operand contracts.
#include "PTO/IR/TCore/TCoreMatrix.h"
#include "PTO/IR/TCore/TCoreDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include <optional>

namespace mlir::pto::tcore {

namespace {
constexpr int64_t kScaleA = 1;
constexpr int64_t kScaleB = 2;
constexpr int64_t kBothScales = kScaleA | kScaleB;
constexpr int64_t kSmallShard = 16;
constexpr int64_t kLargeShard = 32;
constexpr int64_t kPeCount = 4;
constexpr unsigned kByteBits = 8;
constexpr unsigned kHalfBits = 16;
constexpr unsigned kWordBits = 32;
constexpr unsigned kDescriptorBits = 64;
constexpr unsigned kNibbleBits = 4;
constexpr int64_t kMaxGroup = kPeCount * kLargeShard;
constexpr unsigned kScaleShift = 5;
constexpr unsigned kHiFScaleShift = 6;

TileBufType tile(Value value) { return cast<TileBufType>(value.getType()); }

bool isShared(Value value) { return tile(value).getLocation() == TileLocation::Shared; }

StringRef option(Operation* op, StringRef key)
{
    auto attr = op->getAttrOfType<StringAttr>(key);
    return attr ? attr.getValue() : "None";
}

template <typename Op>
MatrixOperands decodeMatrix(Op op)
{
    MatrixOperands m;
    m.gemv = isa<TGemvOp, TGemvAccOp, TGemvBiasOp, TGemvMxOp, TGemvMxAccOp, TGemvMxBiasOp>(*op);
    m.mx = isa<TGemvMxOp, TGemvMxAccOp, TGemvMxBiasOp, TMatmulMxOp, TMatmulMxAccOp, TMatmulMxBiasOp>(*op);
    bool acc = isa<TMatmulAccOp, TMatmulMxAccOp, TGemvAccOp, TGemvMxAccOp>(*op);
    bool bias = isa<TMatmulBiasOp, TMatmulMxBiasOp, TGemvBiasOp, TGemvMxBiasOp>(*op);
    auto attr = op.getScaleMaskAttr();
    int64_t mask = attr ? attr.getInt() : (m.mx ? kBothScales : 0);
    bool misplacedMask = !m.mx && attr;
    if (misplacedMask || mask < 0 || mask > kBothScales) {
        return m;
    }
    bool scaleA = (mask & kScaleA) != 0;
    bool scaleB = (mask & kScaleB) != 0;
    auto primaries = op.getPrimaries();
    constexpr unsigned kPrimaryPair = 2;
    unsigned expectedCount = kPrimaryPair + acc + bias + scaleA + scaleB;
    if (expectedCount != primaries.size()) {
        return m;
    }
    unsigned index = 0;
    m.acc = acc ? primaries[index++] : Value{};
    m.lhs = primaries[index++];
    m.scaleA = scaleA ? primaries[index++] : Value{};
    m.rhs = primaries[index++];
    m.scaleB = scaleB ? primaries[index++] : Value{};
    m.bias = bias ? primaries[index] : Value{};
    m.dst = op.getDst();
    m.groupM = op.getGroupM();
    m.quant = op.getQuant();
    m.activation = op.getActivation();
    m.cscale = op.getCscale();
    m.rowIn = op.getRowIn();
    m.rowOut = op.getRowOut();
    m.groupOut = op.getGroupOut();
    return m;
}
} // namespace

bool isMatrixOp(Operation* op)
{
    return isa<TMatmulOp, TMatmulAccOp, TMatmulBiasOp, TMatmulMxOp, TMatmulMxAccOp, TMatmulMxBiasOp,
               TGemvOp, TGemvAccOp, TGemvBiasOp, TGemvMxOp, TGemvMxAccOp, TGemvMxBiasOp>(op);
}

MatrixOperands getMatrixOperands(Operation* op)
{
    return llvm::TypeSwitch<Operation*, MatrixOperands>(op)
        .Case<TMatmulOp, TMatmulAccOp, TMatmulBiasOp, TMatmulMxOp, TMatmulMxAccOp, TMatmulMxBiasOp,
              TGemvOp, TGemvAccOp, TGemvBiasOp, TGemvMxOp, TGemvMxAccOp, TGemvMxBiasOp>(
        [](auto matrix) { return decodeMatrix(matrix); })
        .Default([](Operation*) { return MatrixOperands{}; });
}

int64_t getDefaultMatrixGroupRows(Operation* op, const MatrixOperands& operands)
{
    auto a = tile(operands.lhs);
    if (isShared(operands.lhs)) {
        return op->hasAttr("transpose_a") ? a.getValidCols() : a.getValidRows();
    }
    return (isShared(operands.rhs) ? kPeCount : 1) * a.getValidRows();
}

namespace {
std::optional<uint64_t> unsignedConstant(Value value)
{
    if (auto constant = value.getDefiningOp<arith::ConstantOp>()) {
        if (auto word = dyn_cast<IntegerAttr>(constant.getValue())) {
            return word.getValue().getZExtValue();
        }
    }
    return std::nullopt;
}

struct Geometry {
    int64_t m;
    int64_t n;
    int64_t k;
    int64_t rightK;
};

Geometry getGeometry(Operation* op, const MatrixOperands& m)
{
    auto a = tile(m.lhs);
    auto b = tile(m.rhs);
    bool ta = op->hasAttr("transpose_a");
    bool nk = isShared(m.rhs) && !op->hasAttr("transpose_b");
    return {ta ? a.getValidCols() : a.getValidRows(), nk ? b.getValidRows() : b.getValidCols(),
            ta ? a.getValidRows() : a.getValidCols(), nk ? b.getValidCols() : b.getValidRows()};
}

LogicalResult verifyStorage(Operation* op, const MatrixOperands& m)
{
    bool sharedA = isShared(m.lhs);
    bool sharedB = isShared(m.rhs);
    bool sharedGemv = m.gemv && (sharedA || sharedB);
    bool loneSharedA = sharedA && !sharedB;
    if (sharedGemv || loneSharedA) {
        return op->emitOpError("requires local GEMV inputs or a supported matmul Local/Local, Local/Shared, "
                               "Shared/Shared pair");
    }
    bool transposedLocal = (!sharedA && op->hasAttr("transpose_a")) || (!sharedB && op->hasAttr("transpose_b"));
    if (transposedLocal) {
        return op->emitOpError("transpose requires the corresponding primary to be Shared");
    }
    auto layout = tile(m.dst).getLayout();
    bool cubeDst = !isShared(m.dst) && (layout == TileLayout::M16 || layout == TileLayout::M32);
    bool cubeA = sharedA || tile(m.lhs).getLayout() == layout;
    bool cubeB = sharedB || tile(m.rhs).getLayout() == TileLayout::N8;
    if (!cubeDst || !cubeA || !cubeB) {
        return op->emitOpError("requires lhs/dst with matching m16 or m32 layout and rhs with n8 layout "
                               "for local tiles");
    }
    if (m.groupM && !isControlWord(m.groupM)) {
        return op->emitOpError("group_m requires a ui64 argument or i64 constant");
    }
    if (m.groupM && (sharedA || !sharedB)) {
        return op->emitOpError("group_m requires Local A and Shared B");
    }
    return success();
}

LogicalResult verifyShardRows(Operation* op, const MatrixOperands& m, int64_t mRows, int64_t& dstM)
{
    dstM = mRows;
    if (isShared(m.lhs)) {
        if (mRows > kMaxGroup) {
            return op->emitOpError("Shared A group_M must be in 1..128");
        }
        dstM = mRows <= kPeCount * kSmallShard ? kSmallShard : kLargeShard;
    } else if (isShared(m.rhs)) {
        if (mRows != kSmallShard && mRows != kLargeShard) {
            return op->emitOpError("Local A must provide a 16- or 32-row cooperative shard");
        }
        auto group = m.groupM ? unsignedConstant(m.groupM) : std::optional<uint64_t>(getDefaultMatrixGroupRows(op, m));
        if (group && (*group == 0 || *group > kMaxGroup ||
                      (*group <= kPeCount * kSmallShard ? kSmallShard : kLargeShard) != mRows)) {
            return op->emitOpError("group_m must be in 1..128 and match the per-PE shard height");
        }
    }
    return success();
}

LogicalResult verifyGeometry(Operation* op, const MatrixOperands& m, Geometry g)
{
    auto dst = tile(m.dst);
    int64_t rows = dst.getValidRows();
    int64_t cols = dst.getValidCols();
    if (m.gemv && (g.m != 1 || rows != 1)) {
        return op->emitOpError("requires lhs 1xK and dst 1xN valid shapes for GEMV");
    }
    int64_t dstM;
    if (failed(verifyShardRows(op, m, g.m, dstM))) {
        return failure();
    }
    if (g.k != g.rightK || g.n != cols || dstM != rows) {
        return op->emitOpError("requires lhs MxK, rhs KxN and dst MxN shapes with per-PE rows for Shared inputs");
    }
    for (Value primary : {m.lhs, m.rhs}) {
        auto t = tile(primary);
        bool packedShared = isShared(primary) && getElementBitWidth(t.getElementType()) == kNibbleBits;
        bool oddStride = (t.getCols() & 1) != 0;
        if (packedShared && (oddStride || (g.k & 1))) {
            return op->emitOpError("packed Shared primary requires even K and physical column stride");
        }
    }
    return success();
}

bool scaledPrimary(Type type)
{
    return isa<Float8E4M3FNType, Float8E5M2Type, F4E2M1x2Type, F4E1M2x2Type, HiF4x2Type>(type);
}

Type accumulator(Type type, bool mx)
{
    auto* ctx = type.getContext();
    if (mx) {
        return (type.isF16() || type.isBF16() || scaledPrimary(type)) ? Float32Type::get(ctx) : Type{};
    }
    bool floating = type.isF16() || type.isBF16() || type.isF32() ||
                    isa<FloatTF32Type, HF32Type, HiF8Type, F6E3M2Type, F6E2M3Type>(type) ||
                    (scaledPrimary(type) && !isa<HiF4x2Type>(type));
    if (floating) {
        return Float32Type::get(ctx);
    }
    bool signedPrimary = type.isSignlessInteger(kByteBits) || type.isSignlessInteger(kHalfBits) || isa<S4x2Type>(type);
    if (signedPrimary) {
        return IntegerType::get(ctx, kWordBits);
    }
    bool unsignedPrimary =
        type.isUnsignedInteger(kByteBits) || type.isUnsignedInteger(kHalfBits) || isa<U4x2Type>(type);
    if (unsignedPrimary) {
        return IntegerType::get(ctx, kWordBits, IntegerType::Unsigned);
    }
    return {};
}

LogicalResult verifyScale(Operation* op, Value scale, Value primary, int64_t rows, int64_t k)
{
    Type dtype = tile(primary).getElementType();
    bool needsScale = scaledPrimary(dtype);
    if (needsScale != static_cast<bool>(scale)) {
        return op->emitOpError("MX scale presence must match the primary element type");
    }
    if (!scale) {
        return success();
    }
    auto type = tile(scale);
    bool sharedScale = isShared(scale);
    bool sameStorage = sharedScale == isShared(primary);
    bool supportedLayout = sharedScale || type.getLayout() == TileLayout::M32;
    if (!sameStorage || !supportedLayout) {
        return op->emitOpError("MX scale must match primary storage and use local m32 or Shared row_major");
    }
    if (!sharedScale && rows > kLargeShard) {
        return op->emitOpError("requires N <= 32 for a local MX B scale");
    }
    bool hi = isa<HiF4x2Type>(dtype);
    Type carrier = type.getElementType();
    bool validCarrier = hi ? carrier.isUnsignedInteger(kWordBits) : isa<F8E8M0Type>(carrier);
    if (!validCarrier) {
        return op->emitOpError("requires an E8M0 MX scale, or a ui32 scale for HiF4x2");
    }
    unsigned shift = hi ? kHiFScaleShift : kScaleShift;
    int64_t groups = ((k - 1) >> shift) + 1;
    bool matchingShape = type.getValidRows() == rows && type.getValidCols() == groups;
    if (!matchingShape) {
        return op->emitOpError("requires A scale Mxceil(K/group) and B scale Nxceil(K/group) valid shapes");
    }
    return success();
}

enum class QuantResult { F16, BF16, F32, HiF8, F8, S4, S8, S16 };

struct QuantMode {
    StringLiteral scalar;
    StringLiteral vector;
    QuantResult result;
    bool signedAccumulator;
};

// These are the accumulator and destination pairs accepted by pto-isa #424.
// In particular its QF322S4/S16 families require S32 accumulation.
constexpr QuantMode kQuantModes[] = {
    {"REQS8Pre", "VREQS8Pre", QuantResult::S8, true},
    {"DEQF16", "VDEQF16", QuantResult::F16, true},
    {"SHIFTS322S16", "VSHIFTS322S16", QuantResult::S16, true},
    {"QF322S4Pre", "VQF322S4Pre", QuantResult::S4, true},
    {"QF322S16Pre", "VQF322S16Pre", QuantResult::S16, true},
    {"QS322BF16Pre", "VQS322BF16Pre", QuantResult::BF16, true},
    {"QF322S8Pre", "VQF322S8Pre", QuantResult::S8, false},
    {"QF322HIF8Pre", "VQF322HIF8Pre", QuantResult::HiF8, false},
    {"QF322FP8Pre", "VQF322FP8Pre", QuantResult::F8, false},
    {"QF322F32Pre", "VQF322F32Pre", QuantResult::F32, false},
    {"QF322F16Pre", "VQF322F16Pre", QuantResult::F16, false},
    {"QF322BF16Pre", "VQF322BF16Pre", QuantResult::BF16, false},
};

bool isQuantResult(Type type, QuantResult result)
{
    switch (result) {
        case QuantResult::F16: return type.isF16();
        case QuantResult::BF16: return type.isBF16();
        case QuantResult::F32: return type.isF32();
        case QuantResult::HiF8: return isa<HiF8Type>(type);
        case QuantResult::F8: return isa<Float8E4M3FNType>(type);
        case QuantResult::S4: return isa<S4x2Type>(type);
        case QuantResult::S8: return type.isSignlessInteger(kByteBits);
        case QuantResult::S16: return type.isSignlessInteger(kHalfBits);
    }
    llvm_unreachable("invalid matrix conversion result");
}

bool validDescriptorParam(Value value, bool vector, int64_t n)
{
    if (!value) {
        return false;
    }
    Type type = value.getType();
    if (!vector) {
        return isControlWord(value);
    }
    auto t = dyn_cast<TileBufType>(type);
    return t && t.getLocation() == TileLocation::Local && t.getLayout() == TileLayout::N8 &&
           t.getElementType().isUnsignedInteger(kDescriptorBits) && t.getValidRows() == 1 && t.getValidCols() == n;
}

constexpr unsigned kFractionBits = 10;
constexpr unsigned kExponentMax = 255;
constexpr unsigned kFp19Bits = 19;
constexpr uint64_t kFp19Mask = (uint64_t{1} << kFp19Bits) - 1;

bool validFp19(uint64_t word)
{
    uint64_t exponent = word >> kFractionBits;
    return exponent > 0 && exponent < kExponentMax;
}

bool validQuantDescriptor(const QuantMode& mode, uint64_t word)
{
    constexpr unsigned kScalePosition = 13;
    constexpr unsigned kOffsetPosition = 37;
    constexpr unsigned kShiftPosition = 32;
    constexpr uint64_t kShiftCodeMask = 0xf;
    if (mode.scalar == "SHIFTS322S16") {
        return (word & ~(kShiftCodeMask << kShiftPosition)) == 0;
    }
    constexpr uint64_t kS4OffsetMask = 0x1f;
    constexpr uint64_t kS8OffsetMask = 0x1ff;
    constexpr uint64_t kS16OffsetMask = 0x1ffff;
    uint64_t offsetMask = 0;
    if (mode.result == QuantResult::S4) {
        offsetMask = kS4OffsetMask;
    } else if (mode.result == QuantResult::S8) {
        offsetMask = kS8OffsetMask;
    } else if (mode.result == QuantResult::S16) {
        offsetMask = kS16OffsetMask;
    }
    uint64_t allowed = (kFp19Mask << kScalePosition) | (offsetMask << kOffsetPosition);
    return (word & ~allowed) == 0 && validFp19((word >> kScalePosition) & kFp19Mask);
}

LogicalResult verifyPreQuant(Operation* op, const MatrixOperands& m, Type acc)
{
    StringRef name = option(op, "pre_quant");
    auto dst = tile(m.dst);
    Type out = dst.getElementType();
    if (name == "None" || name == "F322F16" || name == "F322BF16") {
        if (m.quant) {
            return op->emitOpError("parameter-free pre_quant forbids a quant operand");
        }
        bool match = name == "None" ? out == acc : acc.isF32() && (name == "F322F16" ? out.isF16() : out.isBF16());
        if (!match) {
            return op->emitOpError("destination dtype must match the accumulator and pre_quant mode");
        }
        return success();
    }
    for (const auto& mode : kQuantModes) {
        bool vector = name == mode.vector;
        if (!vector && name != mode.scalar) {
            continue;
        }
        bool validAccumulator = mode.signedAccumulator ? acc.isSignlessInteger(kWordBits) : acc.isF32();
        if (!validAccumulator || !isQuantResult(out, mode.result)) {
            return op->emitOpError("incompatible accumulator or destination dtype for pre_quant mode ") << name;
        }
        if (!validDescriptorParam(m.quant, vector, dst.getValidCols())) {
            return op->emitOpError("quant requires a ui64 scalar or a local n8 ui64 1xN tile matching pre_quant");
        }
        auto word = unsignedConstant(m.quant);
        if (word && !validQuantDescriptor(mode, *word)) {
            return op->emitOpError("invalid quant descriptor bits or FP19 scale");
        }
        return success();
    }
    return op->emitOpError("unknown matrix pre_quant mode ") << name;
}

LogicalResult verifyActivation(Operation* op, const MatrixOperands& m)
{
    StringRef name = option(op, "relu");
    if (name == "None" || name == "Relu") {
        if (m.activation) {
            return op->emitOpError("parameter-free activation forbids an activation operand");
        }
        return success();
    }
    if (name != "LRelu" && name != "PRelu") {
        return op->emitOpError("unknown matrix relu mode ") << name;
    }
    if (!validDescriptorParam(m.activation, name == "PRelu", tile(m.dst).getValidCols())) {
        return op->emitOpError("LRelu requires a ui64 scalar and PRelu a local n8 ui64 1xN tile");
    }
    auto word = unsignedConstant(m.activation);
    if (word && *word != 0 && !validFp19(*word)) {
        return op->emitOpError("invalid LRelu descriptor bits or FP19 slope");
    }
    return success();
}

LogicalResult verifyAccBias(Operation* op, const MatrixOperands& m, Type accType)
{
    auto dst = tile(m.dst);
    if (m.acc) {
        auto acc = tile(m.acc);
        bool sameSchema = acc.getLayout() == dst.getLayout() && acc.getElementType() == accType;
        bool sameShape = acc.getValidRows() == dst.getValidRows() && acc.getValidCols() == dst.getValidCols();
        bool capacityMatches = option(op, "pre_quant") != "None" || getTileCapacity(acc) == getTileCapacity(dst);
        if (!sameSchema || !sameShape || !capacityMatches || isShared(m.acc)) {
            return op->emitOpError("requires a local accumulator with matching M layout, accumulator dtype, valid "
                                   "shape and, without conversion, destination capacity");
        }
    }
    if (m.bias) {
        auto bias = tile(m.bias);
        bool localN8 = !isShared(m.bias) && bias.getLayout() == TileLayout::N8;
        bool rowVector = bias.getValidRows() == 1 && bias.getValidCols() == dst.getValidCols();
        if (!localN8 || !rowVector || accType != bias.getElementType()) {
            return op->emitOpError("requires bias with n8 layout, accumulator dtype and local 1xN valid shape");
        }
    }
    if (m.cscale) {
        auto cs = tile(m.cscale);
        bool eligible = m.acc && !m.gemv && accType.isF32();
        bool localM32 = !isShared(m.cscale) && cs.getLayout() == TileLayout::M32;
        bool column = cs.getValidCols() == 1 && cs.getValidRows() == dst.getValidRows();
        if (!eligible || !localM32 || !column || !cs.getElementType().isUnsignedInteger(kByteBits)) {
            return op->emitOpError("cscale requires FP32 matmul ACC and a local m32 ui8 Mx1 tile");
        }
    }
    return success();
}

bool validGroupN(int64_t group)
{
    constexpr int64_t kFirstGroup = 8;
    constexpr int64_t kGroupStep = 16;
    return group == kFirstGroup || (group > 0 && group <= kMaxGroup && (group & (kGroupStep - 1)) == 0);
}

LogicalResult verifyReductions(Operation* op, const MatrixOperands& m)
{
    auto attr = op->getAttrOfType<IntegerAttr>("group_n");
    bool pairedGroup = static_cast<bool>(attr) == static_cast<bool>(m.groupOut);
    if (!pairedGroup || (attr && !validGroupN(attr.getInt()))) {
        return op->emitOpError("group_out requires group_n of 8 or a multiple of 16 through 128");
    }
    bool missingReduction = !m.rowOut && !m.groupOut && op->hasAttr("max_abs");
    if (missingReduction || (m.rowIn && !m.rowOut)) {
        return op->emitOpError("row_in requires row_out and max_abs requires a reduction output");
    }
    auto dst = tile(m.dst);
    for (Value value : {m.rowIn, m.rowOut, m.groupOut}) {
        if (!value) {
            continue;
        }
        auto t = tile(value);
        Type dtype = dst.getElementType();
        bool sameFloat = (dtype.isF16() || dtype.isF32() || dtype.isBF16()) && t.getElementType() == dtype;
        bool sameRows = t.getValidRows() == dst.getValidRows() && t.getLayout() == dst.getLayout();
        if (!sameFloat || !sameRows || isShared(value)) {
            return op->emitOpError("reduction tiles require the local destination M layout, rows and "
                                   "f16/bf16/f32 dtype");
        }
        // All tile extents are bounded by verifyShape, and group_n is at most 128.
        auto cols = t.getValidCols();
        auto group = value == m.groupOut ? attr.getInt() : dst.getValidCols();
        bool fitsLastGroup = (cols - 1) * group < dst.getValidCols() && cols * group >= dst.getValidCols();
        if (!fitsLastGroup) {
            return op->emitOpError("requires one row maximum or ceil(N/group_n) group maxima per row");
        }
    }
    return success();
}

LogicalResult verifyOptionControls(Operation* op, const MatrixOperands& m)
{
    if (!m.acc && op->hasAttr("acc_hint")) {
        return op->emitOpError("acc_hint requires an ACC form");
    }
    bool postprocess = option(op, "pre_quant") != "None" || option(op, "relu") != "None" || m.rowOut || m.groupOut;
    if (postprocess && op->hasAttr("raw_acc")) {
        return op->emitOpError("raw_acc forbids conversion, activation and reduction outputs");
    }
    for (Value out : {m.dst, m.rowOut, m.groupOut}) {
        bool aliased = out && llvm::count(op->getOperands(), out) != 1;
        if (aliased) {
            if (out == m.dst && isa<TMatmulOp>(op)) {
                return op->emitOpError("destination must not alias either matrix input or an auxiliary output");
            }
            return op->emitOpError("destination must not alias any matrix input or another output");
        }
    }
    return success();
}

LogicalResult verifyMatrix(Operation* op)
{
    auto m = getMatrixOperands(op);
    if (!m.dst) {
        return op->emitOpError("primary tile count must match the matrix form and its MX-only 0..3 scale_mask");
    }
    if (failed(verifyOptionControls(op, m))) {
        return failure();
    }
    if (failed(verifyStorage(op, m))) {
        return failure();
    }
    auto geometry = getGeometry(op, m);
    if (failed(verifyGeometry(op, m, geometry))) {
        return failure();
    }
    auto lhs = tile(m.lhs).getElementType();
    auto rhs = tile(m.rhs).getElementType();
    Type accType = accumulator(lhs, m.mx);
    if (!accType || accType != accumulator(rhs, m.mx)) {
        return op->emitOpError("requires matrix inputs in the same numeric class supported by the matrix form");
    }
    if (m.mx) {
        bool hierarchical = isa<HiF4x2Type>(lhs) || isa<HiF4x2Type>(rhs);
        if (m.gemv && hierarchical) {
            return op->emitOpError("HiF4x2 is a matmul MX primary only");
        }
        if (failed(verifyScale(op, m.scaleA, m.lhs, geometry.m, geometry.k))) {
            return failure();
        }
        if (failed(verifyScale(op, m.scaleB, m.rhs, geometry.n, geometry.k))) {
            return failure();
        }
    }
    if (failed(verifyPreQuant(op, m, accType))) {
        return failure();
    }
    if (failed(verifyActivation(op, m))) {
        return failure();
    }
    if (failed(verifyAccBias(op, m, accType))) {
        return failure();
    }
    return verifyReductions(op, m);
}
} // namespace

LogicalResult TMatmulOp::verify() { return verifyMatrix(*this); }

LogicalResult TMatmulAccOp::verify() { return verifyMatrix(*this); }

LogicalResult TMatmulBiasOp::verify() { return verifyMatrix(*this); }

LogicalResult TMatmulMxOp::verify() { return verifyMatrix(*this); }

LogicalResult TMatmulMxAccOp::verify() { return verifyMatrix(*this); }

LogicalResult TMatmulMxBiasOp::verify() { return verifyMatrix(*this); }

LogicalResult TGemvOp::verify() { return verifyMatrix(*this); }

LogicalResult TGemvAccOp::verify() { return verifyMatrix(*this); }

LogicalResult TGemvBiasOp::verify() { return verifyMatrix(*this); }

LogicalResult TGemvMxOp::verify() { return verifyMatrix(*this); }

LogicalResult TGemvMxAccOp::verify() { return verifyMatrix(*this); }

LogicalResult TGemvMxBiasOp::verify() { return verifyMatrix(*this); }

} // namespace mlir::pto::tcore
