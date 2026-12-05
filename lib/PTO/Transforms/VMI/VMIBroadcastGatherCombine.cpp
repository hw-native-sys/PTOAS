// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "VMIBroadcastGatherCombine.h"

#include "PTO/Analysis/PTOIntegerRange.h"
#include "PTO/IR/PTO.h"
#include "PTO/IR/PTOTypeUtils.h"
#include "VMIIndexUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"

#include <limits>
#include <optional>

using namespace mlir;
using namespace mlir::pto;

namespace {

constexpr unsigned kLanes = 128;
constexpr unsigned kWideBits = 32;
constexpr unsigned kIndexBits = 16;

Value getBroadcastScalar(Value value)
{
    if (auto cast = value.getDefiningOp<VMIBitcastOp>()) {
        auto dst = mlir::cast<VMIVRegType>(value.getType());
        auto src = mlir::cast<VMIVRegType>(cast.getSource().getType());
        if (src.getElementCount() != dst.getElementCount() || src.getLayoutAttr() ||
            !src.getElementType().isInteger(kWideBits)) {
            return {};
        }
        value = cast.getSource();
    }
    auto broadcast = value.getDefiningOp<VMIBroadcastOp>();
    if (!broadcast || !isa<IntegerType>(broadcast.getValue().getType())) {
        return {};
    }
    return broadcast.getValue();
}

std::optional<int64_t> getBroadcastConstant(Value value)
{
    Value scalar = getBroadcastScalar(value);
    if (!scalar) {
        return std::nullopt;
    }
    if (auto cast = scalar.getDefiningOp<UnrealizedConversionCastOp>()) {
        if (cast->getNumOperands() == 1 && cast.getOperand(0).getType().isSignlessInteger(kWideBits)) {
            scalar = cast.getOperand(0);
        }
    }
    if (scalar.getType().isSignlessInteger(kWideBits)) {
        return getConstantIndexValue(scalar);
    }
    return integer_range::getConstantInt(scalar);
}

bool isAllActive(Value mask)
{
    auto type = dyn_cast<VMIMaskType>(mask.getType());
    if (!type || type.getElementCount() != kLanes || type.getLayoutAttr() || !type.isPred()) {
        return false;
    }
    if (auto create = mask.getDefiningOp<VMICreateMaskOp>()) {
        auto count = getConstantIndexValue(create.getActiveLanes());
        return count && *count == kLanes;
    }
    auto pset = mask.getDefiningOp<VMIPsetOp>();
    return pset && pset.getPattern() == "PAT_ALL" && pset.getGroup().value_or(1) == 1;
}

bool coversAllLanes(ValueRange masks, Value allActive)
{
    return masks.empty() || (masks.size() == 1 && masks.front() == allActive);
}

bool isAlignedRampBase(Value base, int64_t groupSize)
{
    auto isAlignedConstant = [groupSize](Value value) {
        auto constant = getConstantIndexValue(value);
        return groupSize > 0 && constant && (*constant % groupSize == 0);
    };
    if (auto mul = base.getDefiningOp<arith::MulIOp>()) {
        return isAlignedConstant(mul.getLhs()) || isAlignedConstant(mul.getRhs());
    }
    return isAlignedConstant(base);
}

struct BroadcastIndices {
    Value base;
    Value offset;
    int64_t shift;
    int64_t stride;
};

bool hasBroadcastGatherTypes(VMIGatherOp gather)
{
    auto type = cast<VMIVRegType>(gather.getIndices().getType());
    auto pointer = dyn_cast<PtrType>(gather.getSource().getType());
    return pointer && pointer.getMemorySpace().getAddressSpace() == AddressSpace::VEC &&
           getPTOStorageElemBitWidth(pointer.getElementType()) == kIndexBits && type.getElementCount() == kLanes &&
           !type.getLayoutAttr() && type.getElementType().isUnsignedInteger(kIndexBits);
}

struct ScaledRamp {
    Value ramp;
    int64_t stride;
};

std::optional<ScaledRamp> matchScaledRamp(Value ramp, Value mask)
{
    auto mul = ramp.getDefiningOp<VMIVmulOp>();
    if (!mul) {
        return ScaledRamp{ramp, 1};
    }
    if (!coversAllLanes(mul.getMask(), mask)) {
        return std::nullopt;
    }
    auto factor = getBroadcastConstant(mul.getRhs());
    Value input = mul.getLhs();
    if (!factor) {
        factor = getBroadcastConstant(mul.getLhs());
        input = mul.getRhs();
    }
    if (!factor || *factor <= 0) {
        return std::nullopt;
    }
    return ScaledRamp{input, *factor};
}

struct ShiftedIota {
    Value base;
    int64_t shift;
};

std::optional<ShiftedIota> matchShiftedIota(Value ramp, Value mask)
{
    auto shift = ramp.getDefiningOp<VMIShrSOp>();
    if (!shift || shift.getMask() != mask) {
        return std::nullopt;
    }
    auto shiftAmount = getConstantIndexValue(shift.getScalar());
    if (!shiftAmount || *shiftAmount <= 0 || *shiftAmount >= kIndexBits || (int64_t{1} << *shiftAmount) >= kLanes) {
        return std::nullopt;
    }

    auto cast = shift.getSrc().getDefiningOp<VMIBitcastOp>();
    Value rampSource = cast ? cast.getSource() : shift.getSrc();
    auto rampType = mlir::cast<VMIVRegType>(rampSource.getType());
    auto iota = rampSource.getDefiningOp<VMIIotaOp>();
    if (!iota || iota.getOrder().value_or("ASC") != "ASC" || rampType.getLayoutAttr() ||
        !rampType.getElementType().isSignlessInteger(kWideBits) || rampType.getElementCount() != kLanes ||
        !iota.getBase().getType().isSignlessInteger(kWideBits) ||
        !isAlignedRampBase(iota.getBase(), int64_t{1} << *shiftAmount)) {
        return std::nullopt;
    }
    return ShiftedIota{iota.getBase(), *shiftAmount};
}

bool fitsBroadcastGatherOffsets(VMIGatherOp gather, const BroadcastIndices& indices)
{
    auto baseRange = integer_range::getSignedRangeAt(indices.base, gather);
    auto offsetRange = integer_range::getSignedRangeAt(indices.offset, gather);
    if (!baseRange || !offsetRange || baseRange->lo < 0 || offsetRange->lo < 0 ||
        baseRange->hi > std::numeric_limits<int32_t>::max() - (kLanes - 1)) {
        return false;
    }
    // With a group-aligned base, the shift separates into a scalar shift of
    // the base and a shift of the lane ID. Prove that neither the old wide
    // computation nor its final 16-bit gather offset can wrap.
    using Wide = __int128;
    Wide largestGroup = (static_cast<Wide>(baseRange->hi) + kLanes - 1) >> indices.shift;
    return largestGroup * indices.stride + offsetRange->hi <= std::numeric_limits<int16_t>::max();
}

Value getUnsaturatedIndexInput(Value indices, Value mask)
{
    auto getInput = [mask](auto conversion) -> Value {
        const Value conversionMask = conversion.getMask();
        const bool preservesAllLanes = !conversionMask || conversionMask == mask;
        const bool isNonSaturating = conversion.getSaturate().value_or("SAT") == "NOSAT";
        return preservesAllLanes && isNonSaturating ? conversion.getSource() : Value{};
    };
    // Integer vcvt survives unified-to-legacy lowering for direct VPTO conversion.
    if (auto vcvt = indices.getDefiningOp<VMICvtOp>()) {
        return getInput(vcvt);
    }
    if (auto trunc = indices.getDefiningOp<VMITruncIOp>()) {
        return getInput(trunc);
    }
    return {};
}

std::optional<BroadcastIndices> matchBroadcastIndices(VMIGatherOp gather)
{
    Value mask = gather.getMask();
    bool hasSupportedTypesAndMask = hasBroadcastGatherTypes(gather) && isAllActive(mask);
    if (!hasSupportedTypesAndMask) {
        return std::nullopt;
    }

    // Match ((iota(base) >> shift) * stride + offset) narrowed to gather offsets.
    Value input = getUnsaturatedIndexInput(gather.getIndices(), mask);
    if (!input) {
        return std::nullopt;
    }
    auto add = input.getDefiningOp<VMIVaddOp>();
    if (!add || !coversAllLanes(add.getMask(), mask)) {
        return std::nullopt;
    }
    auto wideType = cast<VMIVRegType>(add.getResult().getType());
    bool isPlainSignedI32 = !wideType.getLayoutAttr() && wideType.getElementType().isSignedInteger(kWideBits);
    if (!isPlainSignedI32) {
        return std::nullopt;
    }
    Value ramp = add.getLhs();
    Value offset = getBroadcastScalar(add.getRhs());
    if (!offset) {
        ramp = add.getRhs();
        offset = getBroadcastScalar(add.getLhs());
    }
    if (!offset || !offset.getType().isSignlessInteger(kWideBits)) {
        return std::nullopt;
    }
    auto scaled = matchScaledRamp(ramp, mask);
    if (!scaled) {
        return std::nullopt;
    }
    auto iota = matchShiftedIota(scaled->ramp, mask);
    if (!iota) {
        return std::nullopt;
    }

    BroadcastIndices indices{iota->base, offset, iota->shift, scaled->stride};
    if (!fitsBroadcastGatherOffsets(gather, indices)) {
        return std::nullopt;
    }
    return indices;
}

void rebaseBroadcastGather(VMIGatherOp gather, const BroadcastIndices& match)
{
    OpBuilder builder(gather);
    Location loc = gather.getLoc();
    auto i32 = builder.getI32Type();
    auto i16 = builder.getI16Type();
    auto indicesType = cast<VMIVRegType>(gather.getIndices().getType());
    auto rampType = VMIVRegType::get(builder.getContext(), kLanes, i16, {});
    Value shift32 = builder.create<arith::ConstantIntOp>(loc, match.shift, i32);
    Value base = builder.create<arith::ShRSIOp>(loc, match.base, shift32);
    if (match.stride != 1) {
        Value stride = builder.create<arith::ConstantIntOp>(loc, match.stride, i32);
        base = builder.create<arith::MulIOp>(loc, base, stride);
    }
    base = builder.create<arith::AddIOp>(loc, base, match.offset);
    Value source = builder.create<AddPtrOp>(loc, gather.getSource().getType(), gather.getSource(), base);

    // VPTO LICM can hoist this 16-bit index vector because it depends only
    // on constants and the all-active mask.
    Value zero = builder.create<arith::ConstantIntOp>(loc, 0, i16);
    Value ramp = builder.create<VMIIotaOp>(loc, rampType, zero, StringAttr());
    ramp = builder.create<VMIBitcastOp>(loc, indicesType, ramp);
    Value shift16 = builder.create<arith::ConstantIntOp>(loc, match.shift, i16);
    Value offsets = builder.create<VMIShrSOp>(loc, indicesType, ramp, shift16, gather.getMask(), StringAttr());
    if (match.stride != 1) {
        Value stride = builder.create<arith::ConstantIntOp>(loc, match.stride, i16);
        Value unsignedStride =
            builder.create<UnrealizedConversionCastOp>(loc, TypeRange{indicesType.getElementType()}, ValueRange{stride})
                .getResult(0);
        Value strides = builder.create<VMIBroadcastOp>(loc, indicesType, unsignedStride);
        offsets =
            builder.create<VMIVmulOp>(loc, indicesType, offsets, strides, ValueRange{gather.getMask()}, StringAttr());
    }
    gather.getSourceMutable().assign(source);
    gather.getIndicesMutable().assign(offsets);
}

} // namespace

void mlir::pto::combineBroadcastGatherIndices(ModuleOp module)
{
    module.walk([&](VMIGatherOp gather) {
        if (auto match = matchBroadcastIndices(gather)) {
            rebaseBroadcastGather(gather, *match);
        }
    });
}
