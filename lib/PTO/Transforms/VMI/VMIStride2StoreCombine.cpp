// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "VMIStride2Combine.h"

#include "PTO/IR/PTO.h"
#include "PTO/IR/VMIUtils.h"
#include "VMIStride2Access.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinOps.h"

using namespace mlir;
using namespace mlir::pto;

namespace {

constexpr int64_t kBitsPerByte = 8;

static Value createPrefixMask(OpBuilder &builder, Location loc, VMIMaskType type, int64_t activeLanes)
{
    Value active = builder.create<arith::ConstantIndexOp>(loc, activeLanes);
    return builder.create<VMICreateMaskOp>(loc, type, active).getResult();
}

static void emitDynamicTailStores(OpBuilder &builder, Location loc, VMIVintlvOp interleaved, Value destination,
                                  Value offset, Value activeCount, VMIMaskType maskType)
{
    // Match create_mask's signed i32 count semantics, then clamp before
    // doubling so even extreme runtime counts cannot wrap.
    auto i32 = builder.getI32Type();
    Value lanes = builder.create<arith::ConstantIntOp>(loc, maskType.getElementCount(), 32);
    Value zero = builder.create<arith::ConstantIntOp>(loc, 0, 32);
    Value two = builder.create<arith::ConstantIntOp>(loc, 2, 32);
    Value count = builder.create<arith::IndexCastOp>(loc, i32, activeCount);
    Value nonnegative = builder.create<arith::MaxSIOp>(loc, count, zero);
    Value clamped = builder.create<arith::MinSIOp>(loc, nonnegative, lanes);
    Value doubled = builder.create<arith::MulIOp>(loc, clamped, two);
    Value lowCount = builder.create<arith::MinSIOp>(loc, doubled, lanes);
    Value excess = builder.create<arith::SubIOp>(loc, doubled, lanes);
    Value highCount = builder.create<arith::MaxSIOp>(loc, zero, excess);
    auto createMask = [&](Value count) {
        Value asIndex = builder.create<arith::IndexCastOp>(loc, builder.getIndexType(), count);
        return builder.create<VMICreateMaskOp>(loc, maskType, asIndex).getResult();
    };
    Value laneOffset = builder.create<arith::ConstantIndexOp>(loc, maskType.getElementCount());
    Value highOffset = builder.create<arith::AddIOp>(loc, offset, laneOffset);
    builder.create<VMIMaskedStoreOp>(loc, interleaved.getLow(), destination, offset, createMask(lowCount));
    builder.create<VMIMaskedStoreOp>(loc, interleaved.getHigh(), destination, highOffset, createMask(highCount));
}

static void replaceScatterPair(VMIScatterOp earlier, VMIScatterOp later, const Stride2Access &evenAccess,
                               bool earlierIsEven)
{
    OpBuilder builder(later);
    Location loc = later.getLoc();
    Value destination = later.getDestination();
    auto valueType = cast<VMIVRegType>(later.getValue().getType());
    Operation *prior = later->getPrevNode();
    Value offset = materializeStride2Start(builder, loc, evenAccess);
    if (!isStride2AddressAligned(destination, offset)) {
        while (later->getPrevNode() != prior) {
            later->getPrevNode()->erase();
        }
        return;
    }

    auto maskType = cast<VMIMaskType>(later.getMask().getType());
    int64_t lanes = valueType.getElementCount();
    Value even = earlierIsEven ? earlier.getValue() : later.getValue();
    Value odd = earlierIsEven ? later.getValue() : earlier.getValue();
    if (evenAccess.activeLanes == lanes && !evenAccess.activeCount) {
        builder.create<VMIInterleaveStoreOp>(loc, even, odd, destination, offset);
    } else {
        Value fullMask = createPrefixMask(builder, loc, maskType, lanes);
        auto interleaved = builder.create<VMIVintlvOp>(loc, valueType, valueType, even, odd, fullMask, StringAttr());
        if (evenAccess.activeCount) {
            emitDynamicTailStores(builder, loc, interleaved, destination, offset, evenAccess.activeCount, maskType);
        } else {
            int64_t active = 2 * evenAccess.activeLanes;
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
    }
    earlier.erase();
    later.erase();
}

static bool canDelayStore(VMIScatterOp earlier, VMIScatterOp later, const Stride2Access& even, int64_t elementBytes)
{
    constexpr bool includeReads = true;
    int64_t begin = even.minStart * elementBytes;
    int64_t end = (even.maxStart + 2 * even.activeLanes) * elementBytes;
    for (Operation* op = earlier->getNextNode(); op != later; op = op->getNextNode()) {
        if (mayAccessUBRange(op, later.getDestination(), begin, end, includeReads)) {
            return false;
        }
    }
    return true;
}

static bool hasInterleavableScatterTypes(VMIScatterOp scatter)
{
    auto valueType = cast<VMIVRegType>(scatter.getValue().getType());
    Type elementType = valueType.getElementType();
    if (valueType.hasLayout() || (!elementType.isF16() && !elementType.isF32())) {
        return false;
    }
    auto lanesPerPart = getDataLanesPerPart(elementType);
    if (failed(lanesPerPart) || valueType.getElementCount() != *lanesPerPart) {
        return false;
    }
    auto maskType = cast<VMIMaskType>(scatter.getMask().getType());
    return !maskType.hasLayout() && maskType.isPred() && isa<PtrType>(scatter.getDestination().getType());
}

static void combineMatchingScatters(VMIScatterOp later)
{
    if (!hasInterleavableScatterTypes(later)) {
        return;
    }
    auto valueType = cast<VMIVRegType>(later.getValue().getType());
    Type elementType = valueType.getElementType();
    Value destination = later.getDestination();
    auto access = matchStride2Access(later.getIndices(), later.getMask(), later.getValue());
    if (!access || access->activeLanes == 0) {
        return;
    }

    // Choose the preceding scatter to the same destination. Delaying it is
    // safe only when intervening ops cannot observe or modify the full span.
    int64_t elementBytes = elementType.getIntOrFloatBitWidth() / kBitsPerByte;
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
            other->activeLanes != access->activeLanes || other->start != (access->start ^ 1)) {
            return;
        }
        bool earlierIsEven = other->start < access->start;
        const Stride2Access& even = earlierIsEven ? *other : *access;
        if (canDelayStore(earlier, later, even, elementBytes)) {
            replaceScatterPair(earlier, later, even, earlierIsEven);
        }
        return;
    }
}

} // namespace

void mlir::pto::combineStride2Scatters(ModuleOp module)
{
    module.walk([&](VMIScatterOp op) { combineMatchingScatters(op); });
}
