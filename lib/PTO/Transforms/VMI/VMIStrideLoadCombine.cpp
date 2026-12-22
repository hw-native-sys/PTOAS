// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Combine interleaved gathers without expanding reads beyond a proven UB span.

#include "VMIStrideCombine.h"

#include "PTO/IR/PTO.h"
#include "PTO/IR/PTOTypeUtils.h"
#include "PTO/IR/VMIUtils.h"
#include "VMIStrideAccess.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <array>

using namespace mlir;
using namespace mlir::pto;

namespace {

constexpr bool kIncludeReadsInDependenceCheck = false;

// Reuse a full vector already read from this address, provided no intervening
// write can change its active lanes. This introduces no additional memory access.
Value findExistingRowLoad(
    VMIGatherOp gather, VMIVRegType rowType, const StrideAccess& access, int64_t evenStart, int64_t begin, int64_t end)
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
            bool hasZeroOffset = getStrideScalarConstant(offset) == 0;
            if (base != source && hasZeroOffset) {
                if (auto add = base.getDefiningOp<AddPtrOp>()) {
                    base = add.getPtr();
                    offset = add.getOffset();
                }
            }
            bool sameOffset = access.outerOffset ? evenStart == 0 && offset == access.outerOffset :
                                                   getStrideScalarConstant(offset) == evenStart;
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
    VMIGatherOp first, const StrideAccess& access, Type memoryElem, const Stride2CombinePlan& combine)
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
    VMIGatherOp first, VMIGatherOp second, const StrideAccess& even, bool evenFirst, const GatherLoadPlan& plan,
    llvm::SmallPtrSetImpl<Operation*>& removed)
{
    OpBuilder builder(first);
    Value offset;
    if (!plan.existingRow) {
        Operation* beforeOffset = first->getPrevNode();
        offset = materializeStrideStart(builder, first.getLoc(), even);
        if (!isInterleavedAddressAligned(first.getSource(), offset)) {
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
    auto access = matchStrideAccess(first.getIndices(), first.getMask(), first.getResult());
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
        auto other = matchStrideAccess(second.getIndices(), second.getMask(), second.getResult());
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

using Stride4Gathers = std::array<VMIGatherOp, kStride4Phases>;

struct Stride4GatherPhase {
    SmallVector<size_t, 1> positions;
    size_t next = 0;
};

using Stride4GatherGroup = std::array<Stride4GatherPhase, kStride4Phases>;

struct GatherCandidate {
    VMIGatherOp gather;
    std::optional<Stride4CombinePlan> stride4;
    size_t group = 0;
};

bool combineStride4Gathers(
    ArrayRef<GatherCandidate> candidates, size_t firstPosition, Stride4GatherGroup& group,
    llvm::SmallPtrSetImpl<Operation*>& removed)
{
    VMIGatherOp first = candidates[firstPosition].gather;
    Value source = first.getSource();
    const Stride4CombinePlan& plan = *candidates[firstPosition].stride4;
    Stride4Gathers gathers{};
    gathers[plan.phase] = first;
    size_t lastPosition = firstPosition;
    for (auto [phase, entries] : llvm::enumerate(group)) {
        if (phase == plan.phase) {
            continue;
        }
        // Anchors move forward through the block. Discard earlier gathers and
        // gathers already consumed by a successful combine.
        while (entries.next < entries.positions.size()) {
            size_t position = entries.positions[entries.next];
            if (position > firstPosition && !removed.contains(candidates[position].gather)) {
                break;
            }
            ++entries.next;
        }
        if (entries.next == entries.positions.size()) {
            return false;
        }
        size_t position = entries.positions[entries.next];
        gathers[phase] = candidates[position].gather;
        lastPosition = std::max(lastPosition, position);
    }

    Operation* last = candidates[lastPosition].gather;
    auto offsets = prepareStride4Offsets(first, last, source, plan);
    if (!offsets) {
        return false;
    }

    OpBuilder builder(first);
    Location loc = first.getLoc();
    auto type = cast<VMIVRegType>(first.getResult().getType());
    auto front = builder.create<VMIDeinterleaveLoadOp>(loc, type, type, source, offsets->front);
    auto back = builder.create<VMIDeinterleaveLoadOp>(loc, type, type, source, offsets->back);
    Value mask = first.getMask();
    auto even =
        builder.create<VMIVdintlvOp>(loc, type, type, front.getLow(), back.getLow(), mask, StringAttr());
    auto odd =
        builder.create<VMIVdintlvOp>(loc, type, type, front.getHigh(), back.getHigh(), mask, StringAttr());
    replaceGather(gathers[0], even.getLow(), removed);
    replaceGather(gathers[1], odd.getLow(), removed);
    replaceGather(gathers[2], even.getHigh(), removed);
    replaceGather(gathers[3], odd.getHigh(), removed);
    return true;
}

} // namespace

void mlir::pto::combineStrideGathers(ModuleOp module)
{
    SmallVector<GatherCandidate> candidates;
    SmallVector<Stride4GatherGroup> groups;
    llvm::DenseMap<Stride4CombineKey, size_t> groupIndices;
    module.walk([&](VMIGatherOp gather) {
        Value source = gather.getSource();
        Value result = gather.getResult();
        auto plan = matchStride4Combine(gather, source, gather.getIndices(), gather.getMask(), result);
        size_t group = 0;
        if (plan) {
            auto key = getStride4CombineKey(gather, source, result.getType(), *plan);
            auto [it, inserted] = groupIndices.try_emplace(key, groups.size());
            if (inserted) {
                groups.emplace_back();
            }
            group = it->second;
            groups[group][plan->phase].positions.push_back(candidates.size());
        }
        candidates.push_back({gather, plan, group});
    });

    llvm::SmallPtrSet<Operation*, 8> removed;
    for (auto [position, candidate] : llvm::enumerate(candidates)) {
        if (removed.contains(candidate.gather)) {
            continue;
        }
        if (candidate.stride4 && combineStride4Gathers(candidates, position, groups[candidate.group], removed)) {
            continue;
        }
        combineMatchingGathers(candidate.gather, removed);
    }
}
