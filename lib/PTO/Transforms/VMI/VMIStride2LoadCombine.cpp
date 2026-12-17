// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Pair stride-2 gathers without expanding reads beyond a proven UB span.

#include "VMIStride2Combine.h"

#include "PTO/IR/PTO.h"
#include "PTO/IR/PTOTypeUtils.h"
#include "PTO/IR/VMIUtils.h"
#include "VMIStride2Access.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

using namespace mlir;
using namespace mlir::pto;

namespace {

constexpr bool kIncludeReadsInDependenceCheck = false;

// Reuse a full vector already read from this address, provided no intervening
// write can change its active lanes. This introduces no additional memory access.
Value findExistingRowLoad(
    VMIGatherOp gather, VMIVRegType rowType, const Stride2Access& access, int64_t evenStart, int64_t begin, int64_t end)
{
    if (access.base) {
        return {};
    }
    Value source = gather.getSource();
    for (Operation* op = gather->getPrevNode(); op; op = op->getPrevNode()) {
        auto load = dyn_cast<VMILoadOp>(op);
        bool sameType = load && load.getResult().getType() == rowType;
        if (sameType) {
            Value base = load.getSource();
            Value offset = load.getOffset();
            if (base != source && getStride2ScalarConstant(offset) == 0) {
                if (auto add = base.getDefiningOp<AddPtrOp>()) {
                    base = add.getPtr();
                    offset = add.getOffset();
                }
            }
            bool sameOffset = access.outerOffset ? evenStart == 0 && offset == access.outerOffset :
                                                   getStride2ScalarConstant(offset) == evenStart;
            if (base == source && sameOffset) {
                return load.getResult();
            }
        }
        if (mayAccessUBRange(op, source, begin, end, kIncludeReadsInDependenceCheck)) {
            break;
        }
    }
    return {};
}

struct GatherLoadPlan {
    int64_t evenStart;
    int64_t begin;
    int64_t activeEnd;
    Stride2CombineShape shape;
    bool allLanesActive;
    VMIVRegType rowType;
    Value existingRow;
};

std::optional<GatherLoadPlan> planGatherLoad(
    VMIGatherOp first, const Stride2Access& access, Type memoryElem, const Stride2CombinePlan& combine)
{
    int64_t evenStart = access.start & ~int64_t{1};
    int64_t lanes = cast<VMIVRegType>(first.getResult().getType()).getElementCount();
    int64_t elementBytes = getPTOStorageElemByteSize(memoryElem);
    // For a dynamic prefix, activeLanes bounds all possible active lanes.
    int64_t denseLanes = 2 * access.activeLanes;
    VMIVRegType rowType;
    if (denseLanes <= combine.rowLanes) {
        rowType = VMIVRegType::get(first.getContext(), combine.rowLanes, memoryElem, {});
    }
    int64_t begin = (access.minStart - (access.start - evenStart)) * elementBytes;
    int64_t readLanes = rowType ? combine.rowLanes : 2 * lanes;
    int64_t maxEvenStart = access.maxStart - (access.start - evenStart);
    int64_t activeEnd = (maxEvenStart + denseLanes) * elementBytes;
    int64_t readEnd = (maxEvenStart + readLanes) * elementBytes;
    bool allLanesActive = !access.activeCount && access.activeLanes == lanes;
    bool widensRead = access.activeCount || denseLanes < readLanes;
    Value existingRow;
    if (widensRead && rowType && combine.shape != Stride2CombineShape::ByteGather) {
        existingRow = findExistingRowLoad(first, rowType, access, evenStart, begin, activeEnd);
    }
    if (widensRead && !existingRow && !isUBRangeInBounds(first.getSource(), begin, readEnd, first)) {
        return std::nullopt;
    }
    return GatherLoadPlan{evenStart, begin, activeEnd, combine.shape, allLanesActive, rowType, existingRow};
}

struct GatherResults {
    Value low;
    Value high;
};

GatherResults splitByteGatherRow(OpBuilder& builder, VMIGatherOp gather, Value row)
{
    // On A5 the adjacent bytes occupy the low and high halves of one
    // little-endian word. Recover both zero-extended gather results.
    constexpr unsigned byteBits = 8;
    constexpr unsigned pairBits = 2 * byteBits;
    constexpr unsigned byteMaskBits = (1U << byteBits) - 1;
    Location loc = gather.getLoc();
    auto type = cast<VMIVRegType>(gather.getResult().getType());
    Value pairs = builder.create<VMIBitcastOp>(loc, type, row);
    auto byteMaskType = RankedTensorType::get({type.getElementCount()}, type.getElementType());
    auto byteMask = DenseElementsAttr::get(byteMaskType, APInt(pairBits, byteMaskBits));
    Value lowBits = builder.create<VMIConstantOp>(loc, type, byteMask);
    Value shift = builder.create<arith::ConstantIntOp>(loc, byteBits, pairBits);
    Value mask = gather.getMask();
    Value low = builder.create<VMIAndIOp>(loc, type, pairs, lowBits, ValueRange{mask}, StringAttr());
    Value high = builder.create<VMIShrSOp>(loc, type, pairs, shift, mask, StringAttr());
    return GatherResults{low, high};
}

GatherResults emitGatherLoads(OpBuilder& builder, VMIGatherOp gather, Value offset, const GatherLoadPlan& plan)
{
    Location loc = gather.getLoc();
    auto type = cast<VMIVRegType>(gather.getResult().getType());
    if (!plan.rowType) {
        auto load = builder.create<VMIDeinterleaveLoadOp>(loc, type, type, gather.getSource(), offset);
        return GatherResults{load.getLow(), load.getHigh()};
    }
    Value row = plan.existingRow;
    if (!row) {
        row = builder.create<VMILoadOp>(loc, plan.rowType, gather.getSource(), offset);
    }
    if (plan.shape == Stride2CombineShape::ByteGather) {
        return splitByteGatherRow(builder, gather, row);
    }
    if (plan.existingRow) {
        builder.setInsertionPointAfter(row.getDefiningOp());
    }
    int64_t lanes = type.getElementCount();
    int64_t rowLanes = plan.rowType.getElementCount();
    if (plan.shape == Stride2CombineShape::HalfWidth) {
        // For half-width B16 results, the row contains one 32-bit pair per
        // result lane. Unzip the pairs without changing their element bits.
        auto pairType = VMIVRegType::get(builder.getContext(), lanes, builder.getI32Type(), {});
        Value pairs = builder.create<VMIBitcastOp>(loc, pairType, row);
        auto split = builder.create<VMIVUnzipOp>(loc, type, type, pairs);
        return GatherResults{split.getLow(), split.getHigh()};
    }
    auto maskType = VMIMaskType::get(builder.getContext(), rowLanes, "pred", {});
    Value size = builder.create<arith::ConstantIndexOp>(loc, rowLanes);
    Value fullMask = builder.create<VMICreateMaskOp>(loc, maskType, size);
    auto split = builder.create<VMIVdintlvOp>(loc, plan.rowType, plan.rowType, row, row, fullMask, StringAttr());
    if (plan.shape == Stride2CombineShape::FullWidth) {
        return GatherResults{split.getLow(), split.getHigh()};
    }
    // Select the logical prefix through the supported lane-selection operation.
    // Its index/result lane count is independent of the full-row source count.
    auto indexElement = builder.getIntegerType(getPTOStorageElemBitWidth(type.getElementType()));
    auto indexType = VMIVRegType::get(builder.getContext(), lanes, indexElement, {});
    Value zero = builder.create<arith::ConstantIntOp>(loc, 0, indexElement);
    Value indices = builder.create<VMIIotaOp>(loc, indexType, zero, StringAttr());
    Value low = builder.create<VMIVselrOp>(loc, type, split.getLow(), indices);
    Value high = builder.create<VMIVselrOp>(loc, type, split.getHigh(), indices);
    return GatherResults{low, high};
}

bool selectReadsOnlyActiveLanes(OpOperand& use, Value gatherMask)
{
    auto select = dyn_cast<VMISelectOp>(use.getOwner());
    if (!select || &use != &select.getTrueValueMutable()) {
        return false;
    }
    Value selectMask = select.getMask();
    auto maskAnd = selectMask.getDefiningOp<VMIMaskAndOp>();
    return selectMask == gatherMask || (maskAnd && (maskAnd.getLhs() == gatherMask || maskAnd.getRhs() == gatherMask));
}

bool canReplaceGather(VMIGatherOp gather, const GatherLoadPlan& plan)
{
    bool zeroedInactive = plan.shape == Stride2CombineShape::ByteGather && isZeroPassthru(gather.getPassthru());
    if (plan.allLanesActive || zeroedInactive) {
        return true;
    }
    // Every consumer must ignore the inactive lanes unless the replacement
    // already produces the original passthrough.
    Value mask = gather.getMask();
    if (onlyLowLanesUsed(gather.getResult(), mask, 0)) {
        return true;
    }
    return llvm::all_of(gather.getResult().getUsers(), [mask](Operation* user) {
        if (auto store = dyn_cast<VMIMaskedStoreOp>(user)) {
            return store.getMask() == mask;
        }
        if (auto shift = dyn_cast<VMIShlSOp>(user)) {
            return shift.getMask() == mask && shift.getPmode().value_or("zero") == "zero";
        }
        if (auto bitOr = dyn_cast<VMIOrIOp>(user)) {
            ValueRange masks = bitOr.getMask();
            return masks.size() == 1 && masks.front() == mask && bitOr.getPmode().value_or("zero") == "zero";
        }
        if (auto bitcast = dyn_cast<VMIBitcastOp>(user)) {
            auto sourceType = cast<VMIVRegType>(bitcast.getSource().getType());
            auto resultType = cast<VMIVRegType>(bitcast.getResult().getType());
            // The verified bitcast preserves total bits and layout. Equal lane
            // counts ensure that the gather mask still describes the same lanes.
            return sourceType.getElementCount() == resultType.getElementCount() &&
                   llvm::all_of(bitcast.getResult().getUses(),
                                [mask](OpOperand& use) { return selectReadsOnlyActiveLanes(use, mask); });
        }
        return false;
    });
}

void replaceGather(VMIGatherOp gather, Value value, llvm::SmallPtrSetImpl<Operation*>& removed)
{
    gather.getResult().replaceAllUsesWith(value);
    removed.insert(gather);
    gather.erase();
}

void replaceGatherPair(
    VMIGatherOp first, VMIGatherOp second, const Stride2Access& even, bool evenFirst, const GatherLoadPlan& plan,
    llvm::SmallPtrSetImpl<Operation*>& removed)
{
    OpBuilder builder(first);
    Value offset;
    if (!plan.existingRow) {
        Operation* beforeOffset = first->getPrevNode();
        offset = materializeStride2Start(builder, first.getLoc(), even);
        if (!isStride2AddressAligned(first.getSource(), offset)) {
            for (Operation* op = first->getPrevNode(); op != beforeOffset; op = first->getPrevNode()) {
                op->erase();
            }
            return;
        }
    }
    auto result = emitGatherLoads(builder, first, offset, plan);
    replaceGather(first, evenFirst ? result.low : result.high, removed);
    replaceGather(second, evenFirst ? result.high : result.low, removed);
}

void combineMatchingGathers(VMIGatherOp first, llvm::SmallPtrSetImpl<Operation*>& removed)
{
    auto type = cast<VMIVRegType>(first.getResult().getType());
    auto ptrType = dyn_cast<PtrType>(first.getSource().getType());
    if (!ptrType) {
        return;
    }
    Type memoryElem = ptrType.getElementType();
    auto combine = planStride2Gather(type, memoryElem);
    if (!combine) {
        return;
    }
    auto access = matchStride2Access(first.getIndices(), first.getMask(), first.getResult());
    if (!access) {
        return;
    }
    auto plan = planGatherLoad(first, *access, memoryElem, *combine);
    if (!plan || !canReplaceGather(first, *plan)) {
        return;
    }

    // Only writes to active lanes can change the values moved by this
    // combine. VPTO memory ordering still sees the full physical read.
    for (Operation* op = first->getNextNode(); op; op = op->getNextNode()) {
        if (mayAccessUBRange(op, first.getSource(), plan->begin, plan->activeEnd, kIncludeReadsInDependenceCheck)) {
            break;
        }
        auto second = dyn_cast<VMIGatherOp>(op);
        bool sameSourceResultTypeAndMask = second && second.getSource() == first.getSource() &&
                                           second.getResult().getType() == type && second.getMask() == first.getMask();
        if (!sameSourceResultTypeAndMask) {
            continue;
        }
        auto other = matchStride2Access(second.getIndices(), second.getMask(), second.getResult());
        if (!other || other->base != access->base || other->outerOffset != access->outerOffset ||
            other->start != (access->start ^ 1)) {
            continue;
        }
        if (!canReplaceGather(second, *plan)) {
            continue;
        }
        bool evenFirst = access->start == plan->evenStart;
        replaceGatherPair(first, second, evenFirst ? *access : *other, evenFirst, *plan, removed);
        break;
    }
}

} // namespace

void mlir::pto::combineStride2Gathers(ModuleOp module)
{
    SmallVector<VMIGatherOp> gathers;
    module.walk([&](VMIGatherOp gather) { gathers.push_back(gather); });
    llvm::SmallPtrSet<Operation*, 8> removed;
    for (VMIGatherOp gather : gathers) {
        if (!removed.contains(gather)) {
            combineMatchingGathers(gather, removed);
        }
    }
}
