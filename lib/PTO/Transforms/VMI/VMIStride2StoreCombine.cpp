// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Pair complementary stride-2 scatters without widening the written span.

#include "VMIStride2Combine.h"

#include "PTO/IR/PTO.h"
#include "PTO/IR/PTOTypeUtils.h"
#include "VMIStride2Access.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinOps.h"

using namespace mlir;
using namespace mlir::pto;

namespace {

static Value createPrefixMask(OpBuilder &builder, Location loc, VMIMaskType type, int64_t activeLanes)
{
    Value active = builder.create<arith::ConstantIndexOp>(loc, activeLanes);
    return builder.create<VMICreateMaskOp>(loc, type, active).getResult();
}

static Value doubleClampedCount(OpBuilder& builder, Location loc, Value activeCount, int64_t lanes)
{
    // Match create_mask's signed i32 count semantics, then clamp before
    // doubling so even extreme runtime counts cannot wrap.
    Value limit = builder.create<arith::ConstantIntOp>(loc, lanes, 32);
    Value zero = builder.create<arith::ConstantIntOp>(loc, 0, 32);
    Value two = builder.create<arith::ConstantIntOp>(loc, 2, 32);
    Value count = builder.create<arith::IndexCastOp>(loc, builder.getI32Type(), activeCount);
    Value nonnegative = builder.create<arith::MaxSIOp>(loc, count, zero);
    Value clamped = builder.create<arith::MinSIOp>(loc, nonnegative, limit);
    return builder.create<arith::MulIOp>(loc, clamped, two);
}

static Value createDynamicPrefixMask(OpBuilder& builder, Location loc, VMIMaskType type, Value count)
{
    Value asIndex = builder.create<arith::IndexCastOp>(loc, builder.getIndexType(), count);
    return builder.create<VMICreateMaskOp>(loc, type, asIndex).getResult();
}

static void emitDynamicTailStores(OpBuilder &builder, Location loc, VMIVintlvOp interleaved, Value destination,
                                  Value offset, Value activeCount, VMIMaskType maskType)
{
    int64_t laneCount = maskType.getElementCount();
    Value doubled = doubleClampedCount(builder, loc, activeCount, laneCount);
    Value lanes = builder.create<arith::ConstantIntOp>(loc, laneCount, 32);
    Value zero = builder.create<arith::ConstantIntOp>(loc, 0, 32);
    Value lowCount = builder.create<arith::MinSIOp>(loc, doubled, lanes);
    Value excess = builder.create<arith::SubIOp>(loc, doubled, lanes);
    Value highCount = builder.create<arith::MaxSIOp>(loc, zero, excess);
    Value laneOffset = builder.create<arith::ConstantIndexOp>(loc, laneCount);
    Value highOffset = builder.create<arith::AddIOp>(loc, offset, laneOffset);
    Value lowMask = createDynamicPrefixMask(builder, loc, maskType, lowCount);
    builder.create<VMIMaskedStoreOp>(loc, interleaved.getLow(), destination, offset, lowMask);
    Value highMask = createDynamicPrefixMask(builder, loc, maskType, highCount);
    builder.create<VMIMaskedStoreOp>(loc, interleaved.getHigh(), destination, highOffset, highMask);
}

static void emitStaticTailStores(
    OpBuilder& builder, Location loc, VMIVintlvOp interleaved, Value destination, Value offset, int64_t activeLanes,
    VMIMaskType maskType)
{
    int64_t lanes = maskType.getElementCount();
    int64_t active = 2 * activeLanes;
    if (active >= lanes) {
        builder.create<VMIStoreOp>(loc, interleaved.getLow(), destination, offset);
    } else {
        Value lowMask = createPrefixMask(builder, loc, maskType, active);
        builder.create<VMIMaskedStoreOp>(loc, interleaved.getLow(), destination, offset, lowMask);
    }
    if (active > lanes) {
        Value laneCount = builder.create<arith::ConstantIndexOp>(loc, lanes);
        Value highOffset = builder.create<arith::AddIOp>(loc, offset, laneCount);
        Value highMask = createPrefixMask(builder, loc, maskType, active - lanes);
        builder.create<VMIMaskedStoreOp>(loc, interleaved.getHigh(), destination, highOffset, highMask);
    }
}

static void emitHalfWidthStore(
    OpBuilder& builder, Location loc, Value low, Value high, Value destination, Value offset,
    const Stride2Access& access, int64_t rowLanes)
{
    auto valueType = cast<VMIVRegType>(low.getType());
    int64_t lanes = valueType.getElementCount();
    MLIRContext* ctx = builder.getContext();
    // Each widened lane holds two adjacent elements in memory order.
    unsigned pairBits = 2 * getPTOStorageElemBitWidth(valueType.getElementType());
    auto pairType = VMIVRegType::get(ctx, lanes, builder.getIntegerType(pairBits), {});
    auto rowType = VMIVRegType::get(ctx, rowLanes, valueType.getElementType(), {});
    Value pairs = builder.create<VMIVZipOp>(loc, pairType, low, high);
    Value row = builder.create<VMIBitcastOp>(loc, rowType, pairs);
    if (!access.activeCount && access.activeLanes == lanes) {
        builder.create<VMIStoreOp>(loc, row, destination, offset);
        return;
    }
    auto maskType = VMIMaskType::get(ctx, rowLanes, "pred", {});
    Value mask;
    if (access.activeCount) {
        Value count = doubleClampedCount(builder, loc, access.activeCount, lanes);
        mask = createDynamicPrefixMask(builder, loc, maskType, count);
    } else {
        mask = createPrefixMask(builder, loc, maskType, 2 * access.activeLanes);
    }
    builder.create<VMIMaskedStoreOp>(loc, row, destination, offset, mask);
}

static void replaceScatterPair(
    VMIScatterOp earlier, VMIScatterOp later, const Stride2Access& lowAccess, bool earlierIsLow,
    const Stride2CombinePlan& plan)
{
    OpBuilder builder(later);
    Location loc = later.getLoc();
    Value destination = later.getDestination();
    auto valueType = cast<VMIVRegType>(later.getValue().getType());
    Operation* prior = later->getPrevNode();
    Value offset = materializeStride2Start(builder, loc, lowAccess);
    if (!isStride2AddressAligned(destination, offset)) {
        while (later->getPrevNode() != prior) {
            later->getPrevNode()->erase();
        }
        return;
    }

    auto maskType = cast<VMIMaskType>(later.getMask().getType());
    Value low = earlierIsLow ? earlier.getValue() : later.getValue();
    Value high = earlierIsLow ? later.getValue() : earlier.getValue();
    Type element = valueType.getElementType();
    bool needsByteView = getPTOStorageElemBitWidth(element) == kValue8 && !isa<IntegerType>(element);
    if (needsByteView) {
        // Use the integer byte instructions for opaque B8 payloads. Pointer
        // and vector views preserve the byte offsets and the stored bits.
        auto byte = builder.getI8Type();
        valueType = VMIVRegType::get(builder.getContext(), valueType.getElementCount(), byte, {});
        auto ptrType = cast<PtrType>(destination.getType());
        auto bytePtr = PtrType::get(builder.getContext(), byte, ptrType.getMemorySpace());
        destination = builder.create<CastPtrOp>(loc, bytePtr, destination);
        low = builder.create<VMIBitcastOp>(loc, valueType, low);
        high = builder.create<VMIBitcastOp>(loc, valueType, high);
    }
    int64_t lanes = plan.rowLanes;
    if (plan.shape == Stride2CombineShape::HalfWidth) {
        emitHalfWidthStore(builder, loc, low, high, destination, offset, lowAccess, lanes);
    } else if (lowAccess.activeLanes == lanes && !lowAccess.activeCount) {
        builder.create<VMIInterleaveStoreOp>(loc, low, high, destination, offset);
    } else {
        Value fullMask = createPrefixMask(builder, loc, maskType, lanes);
        auto interleaved = builder.create<VMIVintlvOp>(loc, valueType, valueType, low, high, fullMask, StringAttr());
        if (lowAccess.activeCount) {
            emitDynamicTailStores(builder, loc, interleaved, destination, offset, lowAccess.activeCount, maskType);
        } else {
            emitStaticTailStores(builder, loc, interleaved, destination, offset, lowAccess.activeLanes, maskType);
        }
    }
    earlier.erase();
    later.erase();
}

static bool canDelayStore(VMIScatterOp earlier, VMIScatterOp later, const Stride2Access& low, int64_t elementBytes)
{
    constexpr bool includeReads = true;
    int64_t begin = low.minStart * elementBytes;
    int64_t end = (low.maxStart + 2 * low.activeLanes) * elementBytes;
    for (Operation* op = earlier->getNextNode(); op != later; op = op->getNextNode()) {
        if (mayAccessUBRange(op, later.getDestination(), begin, end, includeReads)) {
            return false;
        }
    }
    return true;
}

static void combineMatchingScatters(VMIScatterOp later)
{
    auto valueType = cast<VMIVRegType>(later.getValue().getType());
    Type elementType = valueType.getElementType();
    Value destination = later.getDestination();
    auto plan = planStride2Scatter(valueType);
    bool hasPointerDestination = isa<PtrType>(destination.getType());
    if (!hasPointerDestination || !plan) {
        return;
    }
    auto access = matchStride2Access(later.getIndices(), later.getMask(), later.getValue());
    if (!access || access->activeLanes == 0) {
        return;
    }

    // Choose the preceding scatter to the same destination. Delaying it is
    // safe only when intervening ops cannot observe or modify the full span.
    int64_t elementBytes = getPTOStorageElemByteSize(elementType);
    for (Operation* op = later->getPrevNode(); op; op = op->getPrevNode()) {
        auto earlier = dyn_cast<VMIScatterOp>(op);
        if (!earlier || earlier.getDestination() != destination) {
            continue;
        }
        if (earlier.getMask() != later.getMask() || earlier.getValue().getType() != valueType) {
            return;
        }
        auto other = matchStride2Access(earlier.getIndices(), earlier.getMask(), earlier.getValue());
        if (!other || other->base != access->base || other->outerOffset != access->outerOffset ||
            other->activeLanes != access->activeLanes ||
            (other->start != access->start + 1 && access->start != other->start + 1)) {
            return;
        }
        bool earlierIsLow = other->start < access->start;
        const Stride2Access& low = earlierIsLow ? *other : *access;
        if (canDelayStore(earlier, later, low, elementBytes)) {
            replaceScatterPair(earlier, later, low, earlierIsLow, *plan);
        }
        return;
    }
}

} // namespace

void mlir::pto::combineStride2Scatters(ModuleOp module)
{
    module.walk([&](VMIScatterOp op) { combineMatchingScatters(op); });
}
