// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "VMIStride2Access.h"

#include "PTO/Analysis/PTOAddressAnalysis.h"
#include "PTO/Analysis/PTOIntegerRange.h"
#include "PTO/Analysis/PTOScalarOps.h"
#include "PTO/IR/PTO.h"
#include "PTO/IR/PTOTypeUtils.h"
#include "PTO/IR/VMIUtils.h"
#include "VMIIndexUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <limits>
#include <utility>

using namespace mlir;
using namespace mlir::pto;

std::optional<int64_t> mlir::pto::getStride2ScalarConstant(Value value)
{
    if (auto bridge = value.getDefiningOp<UnrealizedConversionCastOp>()) {
        if (bridge->getNumOperands() == 1 && bridge->getNumResults() == 1) {
            auto src = dyn_cast<IntegerType>(bridge.getOperand(0).getType());
            auto dst = dyn_cast<IntegerType>(value.getType());
            if (src && dst && src.getWidth() == dst.getWidth()) {
                value = bridge.getOperand(0);
            }
        }
    }
    return getConstantIndexValue(value);
}

namespace {

Value stripIntegerBitcasts(Value value)
{
    while (auto bitcast = value.getDefiningOp<VMIBitcastOp>()) {
        auto src = cast<VMIVRegType>(bitcast.getSource().getType());
        auto dst = cast<VMIVRegType>(value.getType());
        auto srcElem = dyn_cast<IntegerType>(src.getElementType());
        auto dstElem = dyn_cast<IntegerType>(dst.getElementType());
        if (!srcElem || !dstElem || srcElem.getWidth() != dstElem.getWidth() ||
            src.getElementCount() != dst.getElementCount() || src.getLayoutAttr() || dst.getLayoutAttr()) {
            break;
        }
        value = bitcast.getSource();
    }
    return value;
}

std::optional<int64_t> getBroadcastConstant(Value value)
{
    if (auto broadcast = stripIntegerBitcasts(value).getDefiningOp<VMIBroadcastOp>()) {
        return getStride2ScalarConstant(broadcast.getValue());
    }
    return std::nullopt;
}

} // namespace

std::optional<unsigned> mlir::pto::getStride2ActiveLanes(Value mask)
{
    auto type = dyn_cast<VMIMaskType>(mask.getType());
    if (!type || type.getLayoutAttr() || !type.isPred()) {
        return std::nullopt;
    }
    if (auto pset = mask.getDefiningOp<VMIPsetOp>()) {
        if (pset.getPattern() == "PAT_ALL" && pset.getGroup().value_or(1) == 1) {
            return type.getElementCount();
        }
    }
    if (auto prefix = mask.getDefiningOp<VMICreateMaskOp>()) {
        Value active = prefix.getActiveLanes();
        if (isScalarIndexCastOp(active.getDefiningOp()) &&
            active.getDefiningOp()->getOperand(0).getType().isInteger(32)) {
            active = active.getDefiningOp()->getOperand(0);
        }
        auto count = getConstantIndexValue(active);
        if (count && *count > 0 &&
            (active.getDefiningOp<arith::ConstantOp>() || *count <= std::numeric_limits<int32_t>::max())) {
            return std::min<int64_t>(*count, type.getElementCount());
        }
    }
    return std::nullopt;
}

std::optional<integer_range::AddressRange> mlir::pto::getLoopOffsetRange(Value offset, Operation* context)
{
    SmallVector<Value> ivs;
    SmallVector<integer_range::PTOLoopDomain> bounds;
    for (auto loop = context->getParentOfType<scf::ForOp>(); loop; loop = loop->getParentOfType<scf::ForOp>()) {
        ivs.push_back(loop.getInductionVar());
        bounds.push_back(integer_range::getLoopEnvelope(loop));
    }
    return integer_range::getAddressRange(offset, ivs, bounds);
}

bool mlir::pto::isPackingLaneWise(Operation* op)
{
    return isa<VMIVmulOp, VMIVmulaOp, VMIVaddOp, VMIVsubOp, VMIVnegOp, VMIVminOp, VMIVmaxOp>(op);
}

bool mlir::pto::onlyLowLanesUsed(Value value, Value mask, unsigned lanes)
{
    SmallVector<Value> pending{value};
    llvm::DenseSet<Value> seen;
    while (!pending.empty()) {
        Value next = pending.pop_back_val();
        if (!seen.insert(next).second) {
            continue;
        }
        for (Operation* user : next.getUsers()) {
            Value sinkMask;
            if (auto store = dyn_cast<VMIMaskedStoreOp>(user)) {
                sinkMask = store.getMask();
            } else if (auto scatter = dyn_cast<VMIScatterOp>(user)) {
                sinkMask = scatter.getMask();
            } else if (isPackingLaneWise(user) || isa<VMIExtFOp, VMITruncFOp>(user)) {
                pending.push_back(user->getResult(0));
                continue;
            } else {
                return false;
            }
            if (mask ? sinkMask != mask : getStride2ActiveLanes(sinkMask) != lanes) {
                return false;
            }
        }
    }
    return true;
}

namespace {

// A masked add/mul computes the expected index on every active memory lane.
bool coversAccessMask(ValueRange masks, Value accessMask, StringRef mode)
{
    return mode == "zero" && (masks.empty() || (masks.size() == 1 && masks.front() == accessMask));
}

template <typename Op>
Value matchConstantOperand(Op op, int64_t constant)
{
    if (getBroadcastConstant(op.getRhs()) == constant) {
        return op.getLhs();
    }
    if (getBroadcastConstant(op.getLhs()) == constant) {
        return op.getRhs();
    }
    return {};
}

using integer_range::AddressRange;

std::optional<AddressRange> getScalarRange(Value value, Operation* context)
{
    if (auto cst = getStride2ScalarConstant(value)) {
        return AddressRange{*cst, *cst};
    }
    if (auto range = integer_range::getSignedRangeAt(value, context)) {
        return range;
    }
    return getLoopOffsetRange(value, context);
}

using ByteRange = UBByteRange;

std::optional<ByteRange> getUBPointerRange(Value ptr, Operation* context, unsigned depth = 0)
{
    auto type = dyn_cast<PtrType>(ptr.getType());
    if (!type || type.getMemorySpace().getAddressSpace() != AddressSpace::VEC || depth == 16) {
        return std::nullopt;
    }
    if (auto cast = ptr.getDefiningOp<CastPtrOp>()) {
        Value source = cast.getInput();
        if (isa<PtrType>(source.getType())) {
            return getUBPointerRange(source, context, depth + 1);
        }
        if (auto address = getStride2ScalarConstant(source); address && *address >= 0) {
            return ByteRange{*address, *address};
        }
    }
    if (auto add = ptr.getDefiningOp<AddPtrOp>()) {
        auto base = getUBPointerRange(add.getPtr(), context, depth + 1);
        auto offset = getScalarRange(add.getOffset(), context);
        unsigned bytes = getPTOStorageElemByteSize(type.getElementType());
        if (base && offset && bytes) {
            // addptr scales by the element byte size. Check the address in
            // wider arithmetic before constructing an absolute UB interval.
            __int128 lo = base->begin + static_cast<__int128>(offset->lo) * bytes;
            __int128 hi = base->end + static_cast<__int128>(offset->hi) * bytes;
            if (lo >= 0 && hi <= std::numeric_limits<int64_t>::max()) {
                return ByteRange{static_cast<int64_t>(lo), static_cast<int64_t>(hi)};
            }
        }
    }
    return std::nullopt;
}

} // namespace

std::optional<UBByteRange> mlir::pto::getUBByteRange(Value ptr, int64_t begin, int64_t end, Operation* context)
{
    auto base = getUBPointerRange(ptr, context);
    if (!base || begin < 0 || end < begin || end > std::numeric_limits<int64_t>::max() - base->end) {
        return std::nullopt;
    }
    return ByteRange{base->begin + begin, base->end + end};
}

namespace {

// For dependence checks only, bound every lane of an indexed access. A LUT
// index masked by a nonnegative constant cannot exceed that constant.
int64_t getIndexUpperBound(Value indices)
{
    auto type = cast<VMIVRegType>(indices.getType());
    auto integer = cast<IntegerType>(type.getElementType());
    if (auto bitAnd = stripIntegerBitcasts(indices).getDefiningOp<VMIAndIOp>()) {
        for (Value input : {bitAnd.getLhs(), bitAnd.getRhs()}) {
            if (auto bound = getBroadcastConstant(input); bound && *bound >= 0 && !bitAnd.getPmode()) {
                return *bound;
            }
        }
    }
    return (int64_t{1} << integer.getWidth()) - 1;
}

std::optional<ByteRange> getIndexedVMIByteRange(
    Operation* op, Value ptr, unsigned bytes, Value indices, Value mask, Value data)
{
    if (auto access = matchStride2Access(indices, mask, data)) {
        return getUBByteRange(
            ptr, access->minStart * bytes, (access->maxStart + 2 * access->activeLanes - 1) * bytes, op);
    }
    return getUBByteRange(ptr, 0, (getIndexUpperBound(indices) + 1) * bytes, op);
}

std::optional<ByteRange> getContiguousVMIByteRange(Operation* op, Value ptr, unsigned bytes)
{
    auto getAccessRange = [op, ptr, bytes](Value data, Value offset, unsigned parts = 1) -> std::optional<ByteRange> {
        auto range = getScalarRange(offset, op);
        auto dataType = cast<VMIVRegType>(data.getType());
        if (!range || range->lo < 0 || range->hi > std::numeric_limits<int32_t>::max()) {
            return std::nullopt;
        }
        return getUBByteRange(ptr, range->lo * bytes, (range->hi + parts * dataType.getElementCount()) * bytes, op);
    };
    if (auto load = dyn_cast<VMILoadOp>(op)) {
        return getAccessRange(load.getResult(), load.getOffset());
    }
    if (auto load = dyn_cast<VMIvLoadOp>(op)) {
        bool hasStride = load.getStride() || load.getBlockStride();
        if (hasStride) {
            return std::nullopt;
        }
        return getAccessRange(load.getResult(), load.getOffset());
    }
    if (auto store = dyn_cast<VMIStoreOp>(op)) {
        return getAccessRange(store.getValue(), store.getOffset());
    }
    if (auto store = dyn_cast<VMIMaskedStoreOp>(op)) {
        return getAccessRange(store.getValue(), store.getOffset());
    }
    if (auto store = dyn_cast<VMIvStoreOp>(op)) {
        bool isContiguous = !store.getStride() && !store.getBlockStride();
        if (isContiguous) {
            return getAccessRange(store.getValue(), store.getOffset());
        }
    }
    constexpr unsigned interleavedParts = 2;
    if (auto load = dyn_cast<VMIDeinterleaveLoadOp>(op)) {
        return getAccessRange(load.getLow(), load.getOffset(), interleavedParts);
    }
    if (auto store = dyn_cast<VMIInterleaveStoreOp>(op)) {
        return getAccessRange(store.getLow(), store.getOffset(), interleavedParts);
    }
    return std::nullopt;
}

std::optional<ByteRange> getVMIByteRange(Operation* op, Value ptr)
{
    auto type = dyn_cast<PtrType>(ptr.getType());
    if (!type) {
        return std::nullopt;
    }
    unsigned bytes = getPTOStorageElemByteSize(type.getElementType());
    if (!bytes) {
        return std::nullopt;
    }
    if (auto gather = dyn_cast<VMIGatherOp>(op)) {
        return getIndexedVMIByteRange(op, ptr, bytes, gather.getIndices(), gather.getMask(), gather.getResult());
    }
    if (auto scatter = dyn_cast<VMIScatterOp>(op)) {
        return getIndexedVMIByteRange(op, ptr, bytes, scatter.getIndices(), scatter.getMask(), scatter.getValue());
    }
    return getContiguousVMIByteRange(op, ptr, bytes);
}

std::optional<int64_t> getStride2DataRowLanes(VMIVRegType type)
{
    Type elem = type.getElementType();
    unsigned bits = getPTOStorageElemBitWidth(elem);
    bool supportedElement = bits == kValue8 ||
                            ((bits == kValue16 || bits == kValue32) &&
                             (isa<IntegerType>(elem) || elem.isF16() || elem.isBF16() || elem.isF32()));
    if (!supportedElement || type.hasLayout()) {
        return std::nullopt;
    }
    auto rowLanes = getDataLanesPerPart(elem);
    int64_t lanes = type.getElementCount();
    if (failed(rowLanes)) {
        return std::nullopt;
    }
    if (lanes <= 0 || lanes > *rowLanes) {
        return std::nullopt;
    }
    return *rowLanes;
}

std::optional<Stride2CombinePlan> planSameWidthCombine(VMIVRegType type)
{
    auto rowLanes = getStride2DataRowLanes(type);
    if (!rowLanes) {
        return std::nullopt;
    }
    int64_t lanes = type.getElementCount();
    if (lanes == *rowLanes) {
        return Stride2CombinePlan{Stride2CombineShape::FullWidth, *rowLanes};
    }
    if (2 * lanes > *rowLanes) {
        return std::nullopt;
    }
    unsigned bits = getPTOStorageElemBitWidth(type.getElementType());
    bool halfWidthB16 = bits == 16 && 2 * lanes == *rowLanes;
    auto shape = halfWidthB16 ? Stride2CombineShape::HalfWidth : Stride2CombineShape::ShortGather;
    return Stride2CombinePlan{shape, *rowLanes};
}

struct AccessPrefix {
    unsigned maxActiveLanes;
    Value activeCount;
};

std::optional<AccessPrefix> matchAccessPrefix(Value mask, unsigned lanes)
{
    auto active = getStride2ActiveLanes(mask);
    auto maskType = cast<VMIMaskType>(mask.getType());
    if (maskType.getElementCount() != lanes || maskType.getLayoutAttr() || !maskType.isPred()) {
        return std::nullopt;
    }
    if (active) {
        return AccessPrefix{*active, {}};
    }
    auto prefix = mask.getDefiningOp<VMICreateMaskOp>();
    if (!prefix || getConstantIndexValue(prefix.getActiveLanes())) {
        return std::nullopt;
    }
    Value activeCount = prefix.getActiveLanes();
    // The dynamic mask narrows its count to signed i32 before clamping.
    auto range = getScalarRange(activeCount, prefix);
    constexpr int64_t minCount = std::numeric_limits<int32_t>::min();
    if (range && range->lo >= minCount && range->hi < lanes) {
        return AccessPrefix{static_cast<unsigned>(std::max<int64_t>(1, range->hi)), activeCount};
    }
    return AccessPrefix{lanes, activeCount};
}

struct Stride2Ramp {
    Value base;
    Value outerOffset;
    int64_t start;
};

// A successful match proves that each active lane is 2 * (base + lane)
// in the index carrier, with bit zero clear. The caller checks the range.
VMIIotaOp matchProvenEvenRamp(Value value, Value mask)
{
    Value producer = stripIntegerBitcasts(value);
    Value ramp;
    if (auto mul = producer.getDefiningOp<VMIVmulOp>()) {
        if (coversAccessMask(mul.getMask(), mask, mul.getPmode().value_or("zero"))) {
            ramp = matchConstantOperand(mul, 2);
        }
    } else if (auto shift = producer.getDefiningOp<VMIVshlOp>()) {
        bool coversMask = coversAccessMask(shift.getMask(), mask, shift.getPmode().value_or("zero"));
        auto shiftAmount = getBroadcastConstant(shift.getRhs());
        if (coversMask && shiftAmount == 1) {
            ramp = shift.getLhs();
        }
    } else if (auto shift = producer.getDefiningOp<VMIShlSOp>()) {
        // vshls has a required mask operand in VMI.
        bool coversMask = shift.getMask() == mask && shift.getPmode().value_or("zero") == "zero";
        auto shiftAmount = getStride2ScalarConstant(shift.getScalar());
        if (coversMask && shiftAmount == 1) {
            ramp = shift.getSrc();
        }
    }
    auto iota = ramp ? stripIntegerBitcasts(ramp).getDefiningOp<VMIIotaOp>() : VMIIotaOp();
    return iota && iota.getOrder().value_or("ASC") == "ASC" ? iota : VMIIotaOp();
}

// Match the doubled ramp and its optional low-bit offset together.
std::optional<std::pair<VMIIotaOp, int64_t>> matchRampWithLowBit(Value value, Value mask)
{
    auto bitOr = value.getDefiningOp<VMIOrIOp>();
    Value evenRamp = value;
    if (bitOr) {
        evenRamp = matchConstantOperand(bitOr, 1);
        bool coversMask = coversAccessMask(bitOr.getMask(), mask, bitOr.getPmode().value_or("zero"));
        if (!evenRamp || !coversMask) {
            return std::nullopt;
        }
    }
    auto iota = matchProvenEvenRamp(evenRamp, mask);
    if (!iota) {
        return std::nullopt;
    }
    return std::pair<VMIIotaOp, int64_t>{iota, bitOr ? 1 : 0};
}

std::optional<Stride2Ramp> matchStride2Ramp(Value indices, Value mask, int64_t maxIndex)
{
    Value rampValue = stripIntegerBitcasts(indices);
    int64_t start = 0;
    Value outerOffset;
    // A flattened row index can contribute both a scalar broadcast and a
    // constant displacement (for example, row * 128 + 64 + 2 * lane + 1).
    while (auto add = rampValue.getDefiningOp<VMIVaddOp>()) {
        if (!coversAccessMask(add.getMask(), mask, add.getPmode().value_or("zero"))) {
            return std::nullopt;
        }
        for (auto operands : {std::pair{add.getLhs(), add.getRhs()}, std::pair{add.getRhs(), add.getLhs()}}) {
            auto broadcast = stripIntegerBitcasts(operands.first).getDefiningOp<VMIBroadcastOp>();
            if (!broadcast) {
                continue;
            }
            if (auto displacement = getStride2ScalarConstant(broadcast.getValue())) {
                if (*displacement < 0 || *displacement > maxIndex - start) {
                    return std::nullopt;
                }
                start += *displacement;
            } else if (!outerOffset && broadcast.getValue().getType().isSignlessInteger()) {
                outerOffset = broadcast.getValue();
            } else {
                continue;
            }
            rampValue = stripIntegerBitcasts(operands.second);
            break;
        }
        if (rampValue == add.getResult()) {
            return std::nullopt;
        }
    }
    auto ramp = matchRampWithLowBit(rampValue, mask);
    if (!ramp || ramp->second > maxIndex - start) {
        return std::nullopt;
    }
    return Stride2Ramp{ramp->first.getBase(), outerOffset, start + ramp->second};
}

} // namespace

std::optional<Stride2CombinePlan> mlir::pto::planStride2Gather(VMIVRegType resultType, Type memoryElement)
{
    Type resultElement = resultType.getElementType();
    bool sameWidthGather = memoryElement == resultElement && getPTOStorageElemBitWidth(resultElement) != kValue8;
    if (sameWidthGather) {
        return planSameWidthCombine(resultType);
    }
    bool byteGather = memoryElement.isUnsignedInteger(8) && resultElement.isUnsignedInteger(16);
    if (!byteGather) {
        return std::nullopt;
    }
    // Byte gather currently reads a full B8 row, then bitcasts it to the
    // result type. Two bytes per result lane must cover that row exactly.
    bool validResultShape = getStride2DataRowLanes(resultType).has_value();
    auto rowLanes = getDataLanesPerPart(memoryElement);
    bool invalidShape = failed(rowLanes) || !validResultShape ||
                        2 * resultType.getElementCount() != *rowLanes;
    if (invalidShape) {
        return std::nullopt;
    }
    return Stride2CombinePlan{Stride2CombineShape::ByteGather, *rowLanes};
}

std::optional<Stride2CombinePlan> mlir::pto::planStride2Scatter(VMIVRegType valueType)
{
    auto plan = planSameWidthCombine(valueType);
    if (plan && plan->shape != Stride2CombineShape::ShortGather) {
        return plan;
    }
    // Pack each even/odd byte pair into one B16 lane. The contiguous store
    // uses a B8 vector with twice the original logical lane count.
    int64_t storeLanes = 2 * valueType.getElementCount();
    bool canPackBytes = plan && getPTOStorageElemBitWidth(valueType.getElementType()) == kValue8 &&
                        isLegalVMILogicalLaneCount(storeLanes);
    if (canPackBytes) {
        return Stride2CombinePlan{Stride2CombineShape::HalfWidth, storeLanes};
    }
    return std::nullopt;
}

std::optional<Stride2Access> mlir::pto::matchStride2Access(Value indices, Value mask, Value data)
{
    auto dataType = cast<VMIVRegType>(data.getType());
    auto indexType = cast<VMIVRegType>(indices.getType());
    auto integer = dyn_cast<IntegerType>(indexType.getElementType());
    unsigned dataBits = getPTOStorageElemBitWidth(dataType.getElementType());
    unsigned indexBits = std::max(dataBits, static_cast<unsigned>(kValue16));
    bool matchingIndexType = integer && !integer.isSigned() && !indexType.hasLayout() &&
                             indexType.getElementCount() == dataType.getElementCount() &&
                             integer.getWidth() == indexBits;
    if (!matchingIndexType || !getStride2DataRowLanes(dataType)) {
        return std::nullopt;
    }
    auto prefix = matchAccessPrefix(mask, dataType.getElementCount());
    if (!prefix) {
        return std::nullopt;
    }
    // VCI uses a signed carrier even for unsigned indices.
    unsigned bits = integer.getWidth();
    int64_t maxIndex = (int64_t{1} << (bits - 1)) - 1;
    auto ramp = matchStride2Ramp(indices, mask, maxIndex);
    if (!ramp) {
        return std::nullopt;
    }

    int64_t start = ramp->start;
    Operation* context = indices.getDefiningOp();
    auto range = getScalarRange(ramp->base, context);
    auto outerRange = ramp->outerOffset ? getScalarRange(ramp->outerOffset, context) : AddressRange{0, 0};
    // Bound the entire active ramp in that carrier before removing the casts.
    if (!range || !outerRange || range->lo < 0 || outerRange->lo < 0 || outerRange->hi > maxIndex - start ||
        range->hi > (maxIndex - start - outerRange->hi) / 2 - (prefix->maxActiveLanes - 1)) {
        return std::nullopt;
    }
    int64_t lo = 2 * range->lo + start;
    int64_t hi = 2 * range->hi + start;
    Value base;
    if (lo == hi) {
        start = lo;
    } else {
        base = ramp->base;
        if (!base.getType().isSignlessInteger()) {
            return std::nullopt;
        }
    }
    return Stride2Access{base,
                         ramp->outerOffset,
                         start,
                         lo + outerRange->lo,
                         hi + outerRange->hi,
                         prefix->maxActiveLanes,
                         prefix->activeCount};
}

Value mlir::pto::materializeStride2Start(OpBuilder& builder, Location loc, const Stride2Access& access)
{
    auto constant = [&](int64_t value) { return builder.create<arith::ConstantIndexOp>(loc, value).getResult(); };
    Value start;
    if (access.base) {
        Value base = builder.create<arith::IndexCastOp>(loc, builder.getIndexType(), access.base);
        start = builder.create<arith::MulIOp>(loc, base, constant(2));
    }
    if (access.outerOffset) {
        Value outer = builder.create<arith::IndexCastOp>(loc, builder.getIndexType(), access.outerOffset);
        start = start ? builder.create<arith::AddIOp>(loc, start, outer).getResult() : outer;
    }
    if (!start) {
        return constant(access.start);
    }
    return access.start == 0 ? start : builder.create<arith::AddIOp>(loc, start, constant(access.start)).getResult();
}

bool mlir::pto::mayAccessUBRange(Operation* op, Value base, int64_t begin, int64_t end, bool includeReads)
{
    if (isMemoryEffectFree(op)) {
        return false;
    }
    auto effects = dyn_cast<MemoryEffectOpInterface>(op);
    if (!effects || op->getNumRegions() != 0) {
        return true;
    }
    SmallVector<MemoryEffects::EffectInstance> instances;
    effects.getEffects(instances);
    auto protectedRange = getUBByteRange(base, begin, end, op);
    for (const auto& effect : instances) {
        if (effect.getResource() != SideEffects::DefaultResource::get() || effect.getEffectOnFullRegion()) {
            return true;
        }
        bool read = isa<MemoryEffects::Read>(effect.getEffect());
        if (read && !includeReads) {
            continue;
        }
        Value ptr = effect.getValue();
        if ((!read && !isa<MemoryEffects::Write>(effect.getEffect())) || !ptr || !protectedRange) {
            return true;
        }
        auto range = getVMIByteRange(op, ptr);
        if (!range || (range->begin < protectedRange->end && protectedRange->begin < range->end)) {
            return true;
        }
    }
    return false;
}

bool mlir::pto::isStride2AddressAligned(Value pointer, Value offset)
{
    auto type = cast<PtrType>(pointer.getType());
    if (type.getMemorySpace().getAddressSpace() != AddressSpace::VEC) {
        return false;
    }
    constexpr bool assumeAlignedBlockArguments = false;
    return isKnownAddressAligned(
        pointer, offset, type.getElementType(), kVMIVCGBlockBytes, assumeAlignedBlockArguments);
}

bool mlir::pto::isUBRangeInBounds(Value pointer, int64_t begin, int64_t end, Operation* context)
{
    constexpr int64_t a5UBBytes = 253952;
    constexpr int64_t a3UBBytes = 196608;
    int64_t capacity = getTargetArch(context) == PTOArch::A5 ? a5UBBytes : a3UBBytes;
    auto range = getUBByteRange(pointer, begin, end, context);
    return range && range->end <= capacity;
}
