// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "PTOMemoryIndexRange.h"
#include "PTO/IR/PTO.h"
#include "PTO/Analysis/PTOIntegerRange.h"
#include "llvm/ADT/APInt.h"

#include <algorithm>
#include <numeric>

using namespace mlir;
using namespace mlir::pto::integer_range;

namespace {

struct IndexLaneRange {
    int64_t lo;
    int64_t hi;
};

static IntegerType indexElementType(Value value)
{
    auto vector = dyn_cast<pto::VRegType>(value.getType());
    return vector ? dyn_cast<IntegerType>(vector.getElementType()) : IntegerType();
}

static bool indexMaskMatches(Value mask, IntegerType elem)
{
    auto type = dyn_cast<pto::MaskType>(mask.getType());
    bool supported =
        elem && (elem.getWidth() == mlir::pto::kValue16 || elem.getWidth() == mlir::pto::kValue32);
    return type && supported &&
           type.getGranularity() == (elem.getWidth() == mlir::pto::kValue16 ? "b16" : "b32");
}

static Value stripIndexBitcast(Value value)
{
    if (auto cast = value.getDefiningOp<pto::VbitcastOp>()) {
        auto input = dyn_cast<pto::VRegType>(cast.getInput().getType());
        auto output = dyn_cast<pto::VRegType>(value.getType());
        bool sameGeometry = input && output && indexElementType(cast.getInput()) && indexElementType(value) &&
                            input.getElementCount() == output.getElementCount() &&
                            indexElementType(cast.getInput()).getWidth() == indexElementType(value).getWidth();
        if (sameGeometry) {
            return cast.getInput();
        }
    }
    return value;
}

// Only conjunctions with fully defined predicate producers imply a comparison.
// Do not infer facts through OR, NOT, lane permutations or partial comparisons.
static void constrainIndexLane(Value value, Value mask, unsigned lane, IndexLaneRange& range, unsigned& budget)
{
    if (budget == 0 || !indexMaskMatches(mask, indexElementType(value))) {
        return;
    }
    --budget;
    if (auto conjunction = mask.getDefiningOp<pto::PandOp>()) {
        auto type = cast<pto::VRegType>(value.getType());
        bool defined =
            allIntegerLanes(conjunction.getMask(), type.getElementCount(), indexElementType(value).getWidth());
        if (defined) {
            constrainIndexLane(value, conjunction.getSrc0(), lane, range, budget);
            constrainIndexLane(value, conjunction.getSrc1(), lane, range, budget);
        }
        return;
    }
    auto comparison = mask.getDefiningOp<pto::VcmpOp>();
    auto type = cast<pto::VRegType>(value.getType());
    bool usable = comparison && comparison.getSrc0() == value &&
                  allIntegerLanes(comparison.getMask(), type.getElementCount(), indexElementType(value).getWidth());
    if (!usable) {
        return;
    }
    unsigned constantBudget = 32;
    auto constants = constantIndexLanes(comparison.getSrc1(), constantBudget);
    if (!constants || lane >= constants->size()) {
        return;
    }
    auto elem = indexElementType(value);
    APInt bits(elem.getWidth(), (*constants)[lane]);
    int64_t bound = elem.isUnsigned() ? bits.getZExtValue() : bits.getSExtValue();
    StringRef mode = comparison.getCmpMode();
    if (mode == "ge" || mode == "gt" || mode == "eq") {
        range.lo = std::max(range.lo, bound + static_cast<int64_t>(mode == "gt"));
    }
    if (mode == "le" || mode == "lt" || mode == "eq") {
        range.hi = std::min(range.hi, bound - static_cast<int64_t>(mode == "lt"));
    }
}

static std::optional<IndexLaneRange> indexLaneRange(Value value, Value mask, unsigned lane, unsigned& budget);

// Storage casts may only reinterpret signedness, never truncate the index.
static Value indexScalar(Value value, unsigned width)
{
    auto storage = value.getDefiningOp<UnrealizedConversionCastOp>();
    if (!storage) {
        return value;
    }
    auto inputs = storage.getInputs();
    bool sameWidth = inputs.size() == 1 && isa<IntegerType>(inputs.front().getType()) &&
                     ConstantIntRanges::getStorageBitwidth(inputs.front().getType()) == width;
    return sameWidth ? inputs.front() : Value();
}

// Include enclosing loop domains and require a nonnegative, representable result.
static std::optional<IndexLaneRange> scalarIndexRange(Value value, Operation* context, IntegerType elem)
{
    Value input = indexScalar(value, elem.getWidth());
    if (!input) {
        return std::nullopt;
    }
    SmallVector<Value> ivs;
    SmallVector<PTOLoopDomain> bounds;
    for (Operation* op = context; op; op = op->getParentOp()) {
        if (auto loop = dyn_cast<scf::ForOp>(op)) {
            ivs.push_back(loop.getInductionVar());
            bounds.push_back(getLoopEnvelope(loop));
        }
    }
    auto range = getAddressRange(input, ivs, bounds);
    uint64_t limit = elem.isUnsigned() ? APInt::getMaxValue(elem.getWidth()).getZExtValue() :
                                         APInt::getSignedMaxValue(elem.getWidth()).getZExtValue();
    bool representable = range && range->lo >= 0 && static_cast<uint64_t>(range->hi) <= limit;
    if (!representable) {
        return std::nullopt;
    }
    return IndexLaneRange{range->lo, range->hi};
}

// A uniform, legal shift has one positive multiplier for every lane.
static std::optional<uint64_t> uniformIndexFactor(Value input, unsigned width, bool shift)
{
    Value operand = input;
    if (auto dup = operand.getDefiningOp<pto::VdupOp>()) {
        auto type = cast<pto::VRegType>(operand.getType());
        bool broadcast = !dup.getPosition() && allIntegerLanes(dup.getMask(), type.getElementCount(), width);
        if (!broadcast) {
            return std::nullopt;
        }
        operand = dup.getInput();
    }
    auto scalar = dyn_cast<IntegerType>(operand.getType());
    bool matches = scalar && scalar.getWidth() == width;
    if (!matches) {
        return std::nullopt;
    }
    auto constant = indexScalar(operand, width);
    if (!constant) {
        return std::nullopt;
    }
    auto amount = getConstantInt(constant);
    if (!amount || *amount < 0 || (shift && *amount >= width)) {
        return std::nullopt;
    }
    return shift ? (uint64_t{1} << static_cast<unsigned>(*amount)) : static_cast<uint64_t>(*amount);
}

static std::optional<IndexLaneRange> indexArithmeticRange(
    Operation* op, Value mask, unsigned lane, unsigned& budget, IntegerType elem)
{
    bool supported = isa<pto::VaddOp, pto::VmulOp, pto::VaddsOp, pto::VmulsOp, pto::VshlOp>(op);
    bool defined = supported && allIntegerLanes(
                                    op->getOperand(2),
                                    cast<pto::VRegType>(op->getResult(0).getType()).getElementCount(), elem.getWidth());
    if (!defined) {
        return std::nullopt;
    }
    auto lhs = indexLaneRange(op->getOperand(0), mask, lane, budget);
    bool scalar = isa<pto::VaddsOp, pto::VmulsOp>(op);
    Value operand = op->getOperand(1);
    std::optional<IndexLaneRange> rhs;
    if (isa<pto::VshlOp>(op)) {
        auto factor = uniformIndexFactor(operand, elem.getWidth(), true);
        if (!factor) {
            return std::nullopt;
        }
        auto scale = static_cast<int64_t>(*factor);
        rhs = IndexLaneRange{scale, scale};
    } else {
        rhs = scalar ? scalarIndexRange(operand, op, elem) : indexLaneRange(operand, mask, lane, budget);
    }
    if (!lhs || !rhs || lhs->lo < 0 || rhs->lo < 0) {
        return std::nullopt;
    }
    bool multiply = isa<pto::VmulOp, pto::VmulsOp, pto::VshlOp>(op);
    __int128 lo = multiply ? static_cast<__int128>(lhs->lo) * rhs->lo : static_cast<__int128>(lhs->lo) + rhs->lo;
    __int128 hi = multiply ? static_cast<__int128>(lhs->hi) * rhs->hi : static_cast<__int128>(lhs->hi) + rhs->hi;
    uint64_t limit = elem.isUnsigned() ? APInt::getMaxValue(elem.getWidth()).getZExtValue() :
                                         APInt::getSignedMaxValue(elem.getWidth()).getZExtValue();
    if (hi > limit) {
        return std::nullopt;
    }
    return IndexLaneRange{static_cast<int64_t>(lo), static_cast<int64_t>(hi)};
}

static std::optional<IndexLaneRange> indexLaneRange(Value value, Value mask, unsigned lane, unsigned& budget)
{
    auto elem = indexElementType(value);
    bool supported = budget != 0 && elem && (elem.getWidth() == 16 || elem.getWidth() == 32) &&
                     indexMaskMatches(mask, elem);
    if (!supported) {
        return std::nullopt;
    }
    --budget;
    unsigned constantBudget = 64;
    if (auto constants = constantIndexLanes(value, constantBudget, true)) {
        if (lane >= constants->size()) {
            return std::nullopt;
        }
        APInt bits(elem.getWidth(), (*constants)[lane]);
        int64_t number = elem.isUnsigned() ? bits.getZExtValue() : bits.getSExtValue();
        return IndexLaneRange{number, number};
    }
    IndexLaneRange range{
        elem.isUnsigned() ? 0 : APInt::getSignedMinValue(elem.getWidth()).getSExtValue(),
        elem.isUnsigned() ? int64_t(APInt::getMaxValue(elem.getWidth()).getZExtValue()) :
                            APInt::getSignedMaxValue(elem.getWidth()).getSExtValue()};
    Value input = stripIndexBitcast(value);
    if (input != value) {
        auto source = indexLaneRange(input, mask, lane, budget);
        if (source && source->lo >= 0 && source->hi <= range.hi) {
            range = *source;
        }
    } else if (auto dup = value.getDefiningOp<pto::VdupOp>()) {
        auto lanes = cast<pto::VRegType>(value.getType()).getElementCount();
        bool broadcast =
            isa<IntegerType>(dup.getInput().getType()) && allIntegerLanes(dup.getMask(), lanes, elem.getWidth());
        if (broadcast) {
            range = scalarIndexRange(dup.getInput(), dup, elem).value_or(range);
        }
    } else if (auto op = value.getDefiningOp()) {
        if (auto arithmetic = indexArithmeticRange(op, mask, lane, budget, elem)) {
            range = *arithmetic;
        }
    }
    unsigned predicateBudget = 64;
    constrainIndexLane(value, mask, lane, range, predicateBudget);
    return range.lo <= range.hi ? std::optional<IndexLaneRange>(range) : std::nullopt;
}

// Distribute only positive, uniform scales. With nonnegative terms the
// final sum bounds every partial sum and product, even across bitcasts.
struct ShiftedLanes {
    SmallVector<ScaledIndexTerm, pto::kValue2> scalars;
    SmallVector<uint64_t, pto::kValue128> offsets;
    uint64_t limit = UINT32_MAX;
};

static bool collectIndexLeaf(Value value, ShiftedLanes& terms, unsigned& budget, int64_t scale)
{
    auto count = terms.offsets.size();
    if (auto dup = value.getDefiningOp<pto::VdupOp>()) {
        bool broadcast = isa<IntegerType>(dup.getInput().getType()) && !dup.getPosition() &&
                         allIntegerLanes(dup.getMask(), count, indexElementType(value).getWidth());
        if (!broadcast) {
            return false;
        }
        terms.scalars.push_back({dup.getInput(), scale});
        return true;
    }
    auto constants = constantIndexLanes(value, budget, true);
    bool matching = constants && constants->size() == count;
    if (!matching) {
        return false;
    }
    for (auto [offset, increment] : llvm::zip(terms.offsets, *constants)) {
        __int128 sum = offset + static_cast<__int128>(increment) * scale;
        if (sum > terms.limit) {
            return false;
        }
        offset = static_cast<uint64_t>(sum);
    }
    return true;
}

static bool collectIndexTerms(Value input, ShiftedLanes& terms, unsigned& budget, int64_t scale = 1)
{
    Value value = stripIndexBitcast(input);
    auto elem = indexElementType(value);
    if (budget == 0 || !elem) {
        return false;
    }
    --budget;
    if (!elem.isUnsigned()) {
        terms.limit = std::min(terms.limit, APInt::getSignedMaxValue(elem.getWidth()).getZExtValue());
    }
    Operation* op = value.getDefiningOp();
    auto count = terms.offsets.size();
    bool scaled = isa_and_nonnull<pto::VshlOp, pto::VmulOp, pto::VmulsOp>(op);
    bool addend = isa_and_nonnull<pto::VaddOp, pto::VaddsOp>(op);
    if (!scaled && !addend) {
        return collectIndexLeaf(value, terms, budget, scale);
    }
    if (!allIntegerLanes(op->getOperand(2), count, elem.getWidth())) {
        return false;
    }
    if (scaled) {
        Value operand = op->getOperand(0);
        auto factor = uniformIndexFactor(op->getOperand(1), elem.getWidth(), isa<pto::VshlOp>(op));
        if (!factor && isa<pto::VmulOp>(op)) {
            factor = uniformIndexFactor(operand, elem.getWidth(), false);
            operand = op->getOperand(1);
        }
        if (!factor || *factor == 0) {
            return collectIndexLeaf(value, terms, budget, scale);
        }
        __int128 product = static_cast<__int128>(scale) * *factor;
        if (product > UINT32_MAX) {
            return false;
        }
        return collectIndexTerms(operand, terms, budget, static_cast<int64_t>(product));
    }
    if (auto add = dyn_cast<pto::VaddsOp>(op)) {
        terms.scalars.push_back({add.getScalar(), scale});
    } else if (!collectIndexTerms(op->getOperand(1), terms, budget, scale)) {
        return false;
    }
    return collectIndexTerms(op->getOperand(0), terms, budget, scale);
}

static bool boundIndexSum(ShiftedLanes& terms, Operation* context, IntegerType elem, uint64_t maximum)
{
    __int128 total = maximum;
    for (auto& [scalar, scale] : terms.scalars) {
        auto range = scalarIndexRange(scalar, context, elem);
        if (!range) {
            return false;
        }
        total += static_cast<__int128>(range->hi) * scale;
        scalar = indexScalar(scalar, elem.getWidth());
    }
    return total <= terms.limit && total <= APInt::getMaxValue(elem.getWidth()).getZExtValue();
}

// Consecutive offsets form one block. The gcd of the distances between
// starts and the widest block cover all lanes, including duplicates and
// irregular gaps. A stride no larger than the width has no useful holes.
static std::pair<uint64_t, uint64_t> indexBlocks(ArrayRef<uint64_t> sorted)
{
    uint64_t start = sorted.front();
    uint64_t previous = start;
    uint64_t width = 1;
    uint64_t stride = 0;
    for (uint64_t offset : sorted.drop_front()) {
        if (offset > previous + 1) {
            stride = std::gcd(stride, offset - start);
            start = offset;
        }
        width = std::max(width, offset - start + 1);
        previous = offset;
    }
    return {stride > width ? stride : 0, width};
}

} // namespace

std::optional<ScalarIndexEnvelope> mlir::pto::integer_range::scalarIndexEnvelope(Value offsets, Value mask)
{
    auto elem = indexElementType(offsets);
    auto type = dyn_cast<pto::VRegType>(offsets.getType());
    bool supported = elem && elem.isUnsigned() && indexMaskMatches(mask, elem) &&
                     type.getElementCount() != 0 && type.getElementCount() <= pto::kValue256;
    if (!supported) {
        return std::nullopt;
    }
    unsigned budget = pto::kValue64;
    ShiftedLanes terms;
    terms.offsets.resize(type.getElementCount(), 0);
    if (!collectIndexTerms(offsets, terms, budget)) {
        return std::nullopt;
    }
    llvm::sort(terms.offsets);
    uint64_t last = terms.offsets.back();
    if (!boundIndexSum(terms, offsets.getDefiningOp(), elem, last)) {
        return std::nullopt;
    }
    auto [stride, width] = indexBlocks(terms.offsets);
    uint64_t first = terms.offsets.front();
    return ScalarIndexEnvelope{std::move(terms.scalars), static_cast<int64_t>(first), last - first + 1, stride, width};
}

std::optional<std::pair<int64_t, uint64_t>> mlir::pto::integer_range::boundedIndexByteRange(
    Value offsets, Value mask, uint64_t bytes)
{
    auto elem = indexElementType(offsets);
    auto type = dyn_cast<pto::VRegType>(offsets.getType());
    bool supported = elem && elem.isUnsigned() && (elem.getWidth() == 16 || elem.getWidth() == 32) &&
                     (bytes == 1 || bytes == 2 || bytes == 4) && type.getElementCount() != 0 &&
                     type.getElementCount() <= pto::kValue256;
    if (!supported) {
        return std::nullopt;
    }
    int64_t lo = INT64_MAX;
    int64_t hi = 0;
    for (unsigned lane = 0; lane < type.getElementCount(); ++lane) {
        unsigned budget = 32;
        auto range = indexLaneRange(offsets, mask, lane, budget);
        if (!range || range->lo < 0) {
            return std::nullopt;
        }
        lo = std::min(lo, range->lo);
        hi = std::max(hi, range->hi);
    }
    // This is a closed conservative envelope, not a claim of contiguous access.
    bool bounded = hi < int64_t(APInt::getMaxValue(elem.getWidth()).getZExtValue()) &&
                   static_cast<__int128>(hi + 1) * bytes <= INT64_MAX;
    if (!bounded) {
        return std::nullopt;
    }
    return std::make_pair(static_cast<int64_t>(static_cast<__int128>(lo) * bytes),
                          static_cast<uint64_t>(static_cast<__int128>(hi - lo + 1) * bytes));
}
