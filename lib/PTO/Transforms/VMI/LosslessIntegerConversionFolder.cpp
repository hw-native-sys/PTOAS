// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "LosslessIntegerConversionFolder.h"

#include "PTO/Analysis/PTOIntegerRange.h"
#include "PTO/IR/IntegerVcvtContract.h"
#include "PTO/IR/PTO.h"
#include "PTO/IR/VMIUtils.h"
#include "PTO/Support/CodeConstants.h"
#include "PTO/Transforms/VMIPATPatterns.h"
#include "VMIInternal.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/Utils/InferIntRangeCommon.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/raw_ostream.h"

#include <utility>

namespace mlir::pto {

class LosslessIntegerConversionFolder::BitcastChains {
public:
    Value strip(Value value)
    {
        SmallVector<Value, 8> path;
        while (Value source = getIntegerBitcastSource(value)) {
            path.push_back(value);
            auto cached = lastBitcasts.find(value);
            value = cached == lastBitcasts.end() ? source : cached->second;
        }
        if (!path.empty()) {
            Value last = path.pop_back_val();
            for (Value bitcast : path) {
                lastBitcasts[bitcast] = last;
            }
        }
        return value;
    }

private:
    // Folding preserves existing bitcast-to-bitcast edges. Cache the furthest
    // known bitcast and follow its current source, which a fold may replace.
    llvm::DenseMap<Value, Value> lastBitcasts;
};

void LosslessIntegerConversionFolder::run(ModuleOp module)
{
    BitcastChains bitcasts;
    module.walk([&](VMICvtOp outer) { foldConversion(outer, bitcasts); });
}

// The range covers all logical lanes. Outside each recorded mask, the
// value is zero.
struct LosslessIntegerConversionFolder::IntegerLaneFacts {
    ConstantIntRanges range;
    SmallVector<Value, 1> zeroingMasks = {};

    void addZeroingMask(Value mask)
    {
        if (mask && !llvm::is_contained(zeroingMasks, mask)) {
            zeroingMasks.push_back(mask);
        }
    }
};

class LosslessIntegerConversionFolder::Analysis {
public:
    explicit Analysis(BitcastChains& bitcasts) : bitcasts(bitcasts) {}
    IntegerLaneFacts inferIntegerLanes(Value value, unsigned depth);
    unsigned getNumVisits() const { return numVisits; }

private:
    // Bound the work per conversion pair, including scalar broadcast sources.
    static constexpr unsigned maxRangeVisits = 256;
    unsigned numVisits = 0;
    bool exhausted = false;
    BitcastChains& bitcasts;
    llvm::DenseMap<std::pair<Value, unsigned>, IntegerLaneFacts> laneFacts;
    llvm::DenseMap<std::pair<Value, unsigned>, ConstantIntRanges> scalarRanges;

    bool tryVisit();
    ConstantIntRanges inferIntegerBroadcastRange(VMIBroadcastOp broadcast, unsigned operandDepth);
    ConstantIntRanges inferScalarRange(Value value, unsigned depth);
    ConstantIntRanges inferUncachedScalarRange(Value value, unsigned width, unsigned depth);
    ConstantIntRanges inferScalarRangeFromInterface(Value value, unsigned width, unsigned operandDepth);
    IntegerLaneFacts inferPredicatedIntegerLanes(
        IntegerLaneFacts active, Value mask, unsigned operandDepth, Value passthru = {});
    IntegerLaneFacts inferIntegerConversionLanes(VMICvtOp cvt, IntegerType elementType, unsigned operandDepth);
    IntegerLaneFacts inferUncachedLanes(Value producer, IntegerType elementType, unsigned depth);
};

bool LosslessIntegerConversionFolder::Analysis::tryVisit()
{
    if (numVisits == maxRangeVisits) {
        exhausted = true;
        return false;
    }
    ++numVisits;
    return true;
}

ConstantIntRanges LosslessIntegerConversionFolder::inferConstantLaneRange(DenseIntElementsAttr elements)
{
    if (elements.isSplat()) {
        return ConstantIntRanges::constant(elements.getSplatValue<APInt>());
    }
    auto lanes = elements.getValues<APInt>();
    auto range = ConstantIntRanges::constant(*lanes.begin());
    for (const APInt& lane : llvm::drop_begin(lanes)) {
        range = range.rangeUnion(ConstantIntRanges::constant(lane));
    }
    return range;
}

ConstantIntRanges LosslessIntegerConversionFolder::Analysis::inferIntegerBroadcastRange(
    VMIBroadcastOp broadcast, unsigned operandDepth)
{
    Value source = broadcast.getValue();
    if (isa<VMIVRegType>(source.getType())) {
        return inferIntegerLanes(source, operandDepth).range;
    }
    return inferScalarRange(source, 0);
}

static ConstantIntRanges inferScalarArgumentRange(BlockArgument argument, unsigned width)
{
    auto loop = dyn_cast_or_null<scf::ForOp>(argument.getOwner()->getParentOp());
    auto full = ConstantIntRanges::maxRange(width);
    if (!loop || argument != loop.getInductionVar() || width > kValue64) {
        return full;
    }
    // Dynamic bounds may require recursive guard and recurrence analysis.
    auto bounds = integer_range::getConstBounds(loop);
    auto trip = bounds.exactTripCount();
    if (!trip || *trip == 0) {
        return full;
    }
    __int128 end = static_cast<__int128>(bounds.lb) + static_cast<__int128>(*trip) * bounds.step;
    __int128 limit = static_cast<__int128>(1) << (width - 1);
    if (bounds.lb < -limit || end >= limit) {
        return full;
    }
    return ConstantIntRanges::fromSigned(APInt(width, bounds.lb, true), APInt(width, int64_t(end - bounds.step), true));
}

ConstantIntRanges LosslessIntegerConversionFolder::Analysis::inferScalarRange(Value value, unsigned depth)
{
    unsigned width = ConstantIntRanges::getStorageBitwidth(value.getType());
    if (!tryVisit() || depth >= kValue16) {
        return ConstantIntRanges::maxRange(width);
    }
    auto key = std::make_pair(value, depth);
    auto it = scalarRanges.find(key);
    if (it != scalarRanges.end()) {
        return it->second;
    }
    auto range = inferUncachedScalarRange(value, width, depth);
    if (exhausted) {
        return ConstantIntRanges::maxRange(width);
    }
    scalarRanges.try_emplace(key, range);
    return range;
}

ConstantIntRanges LosslessIntegerConversionFolder::Analysis::inferUncachedScalarRange(
    Value value, unsigned width, unsigned depth)
{
    // PTO literals do not implement MLIR's ConstantLike trait.
    APInt constant;
    if (matchPattern(value, m_ConstantInt(&constant))) {
        return ConstantIntRanges::constant(constant);
    }
    if (auto literal = value.getDefiningOp<pto::ConstantOp>()) {
        if (auto integer = dyn_cast<IntegerAttr>(literal.getValue())) {
            return ConstantIntRanges::constant(integer.getValue());
        }
    }
    if (auto argument = dyn_cast<BlockArgument>(value)) {
        return inferScalarArgumentRange(argument, width);
    }
    unsigned operandDepth = depth + 1;
    if (auto cast = value.getDefiningOp<UnrealizedConversionCastOp>()) {
        if (cast.getInputs().size() == 1 && isa<IntegerType>(value.getType())) {
            Value input = cast.getInputs().front();
            auto inputType = dyn_cast<IntegerType>(input.getType());
            if (inputType && inputType.getWidth() == width) {
                return inferScalarRange(input, operandDepth);
            }
        }
    }
    if (auto branch = value.getDefiningOp<scf::IfOp>(); branch && !branch.getElseRegion().empty()) {
        unsigned index = cast<OpResult>(value).getResultNumber();
        auto yes = inferScalarRange(branch.thenYield().getOperand(index), operandDepth);
        auto no = inferScalarRange(branch.elseYield().getOperand(index), operandDepth);
        return yes.rangeUnion(no);
    }
    return inferScalarRangeFromInterface(value, width, operandDepth);
}

ConstantIntRanges LosslessIntegerConversionFolder::Analysis::inferScalarRangeFromInterface(
    Value value, unsigned width, unsigned operandDepth)
{
    auto full = ConstantIntRanges::maxRange(width);
    Operation* producer = value.getDefiningOp();
    auto interface = dyn_cast_or_null<InferIntRangeInterface>(producer);
    if (!interface || producer->getNumRegions() != 0) {
        return full;
    }
    SmallVector<ConstantIntRanges> operands;
    for (Value operand : producer->getOperands()) {
        if (ConstantIntRanges::getStorageBitwidth(operand.getType()) == 0) {
            return full;
        }
        operands.push_back(inferScalarRange(operand, operandDepth));
        if (exhausted) {
            return full;
        }
    }
    auto range = full;
    interface.inferResultRanges(operands, [value, &range](Value result, const ConstantIntRanges& inferred) {
        if (result == value) {
            range = inferred;
        }
    });
    return range;
}

LosslessIntegerConversionFolder::IntegerLaneFacts
LosslessIntegerConversionFolder::Analysis::inferPredicatedIntegerLanes(
    IntegerLaneFacts active, Value mask, unsigned operandDepth, Value passthru)
{
    if (!mask || isVMIPATAllActiveMask(mask)) {
        return active;
    }
    auto inactive = passthru ? inferIntegerLanes(passthru, operandDepth).range :
                               ConstantIntRanges::constant(APInt(active.range.umax().getBitWidth(), 0));
    active.range = active.range.rangeUnion(inactive);
    if (inactive.umax().isZero()) {
        active.addZeroingMask(mask);
    } else {
        // Passthrough values can fill lanes outside the active-value masks.
        active.zeroingMasks.clear();
    }
    return active;
}

LosslessIntegerConversionFolder::IntegerLaneFacts
LosslessIntegerConversionFolder::Analysis::inferIntegerConversionLanes(
    VMICvtOp cvt, IntegerType elementType, unsigned operandDepth)
{
    Value source = cvt.getSource();
    auto sourceType = dyn_cast<IntegerType>(cast<VMIVRegType>(source.getType()).getElementType());
    unsigned width = elementType.getWidth();
    auto full = ConstantIntRanges::maxRange(width);
    bool widensInteger = sourceType && sourceType.getWidth() < width;
    if (!widensInteger) {
        return inferPredicatedIntegerLanes({full}, cvt.getMask(), operandDepth);
    }
    auto contract = lookupIntegerVcvtContract(
        sourceType.getWidth(), sourceType.isSigned(), width, elementType.isSigned());
    if (!contract) {
        return inferPredicatedIntegerLanes({full}, cvt.getMask(), operandDepth);
    }
    auto input = inferIntegerLanes(source, operandDepth).range;
    auto active = sourceType.isSigned() ? intrange::extSIRange(input, width) : intrange::extUIRange(input, width);
    if (contract->saturatesNegativeToZero) {
        auto zero = ConstantIntRanges::constant(APInt(width, 0));
        active = intrange::inferMaxS({active, zero});
    }
    return inferPredicatedIntegerLanes({active}, cvt.getMask(), operandDepth);
}

LosslessIntegerConversionFolder::IntegerLaneFacts
LosslessIntegerConversionFolder::Analysis::inferIntegerLanes(Value value, unsigned depth)
{
    if (!tryVisit()) {
        auto elementType = cast<IntegerType>(cast<VMIVRegType>(value.getType()).getElementType());
        unsigned width = elementType.getWidth();
        return {ConstantIntRanges::maxRange(width)};
    }
    // Lane-preserving bitcasts share facts since the ranges track both
    // signed and unsigned interpretations. Depth controls the recursion limit.
    Value producer = bitcasts.strip(value);
    auto key = std::make_pair(producer, depth);
    auto it = laneFacts.find(key);
    if (it != laneFacts.end()) {
        return it->second;
    }
    auto elementType = cast<IntegerType>(cast<VMIVRegType>(producer.getType()).getElementType());
    auto facts = inferUncachedLanes(producer, elementType, depth);
    if (exhausted) {
        // Discard partial facts from this attempt, including any mask proofs.
        return {ConstantIntRanges::maxRange(elementType.getWidth())};
    }
    laneFacts.try_emplace(key, facts);
    return facts;
}

LosslessIntegerConversionFolder::IntegerLaneFacts
LosslessIntegerConversionFolder::Analysis::inferUncachedLanes(Value producer, IntegerType elementType, unsigned depth)
{
    if (auto constant = producer.getDefiningOp<VMIConstantOp>()) {
        return {inferConstantLaneRange(cast<DenseIntElementsAttr>(constant.getValue()))};
    }
    unsigned width = elementType.getWidth();
    auto full = ConstantIntRanges::maxRange(width);
    if (depth >= kValue8) {
        return {full};
    }
    unsigned operandDepth = depth + 1;
    if (auto broadcast = producer.getDefiningOp<VMIBroadcastOp>()) {
        return {inferIntegerBroadcastRange(broadcast, operandDepth)};
    }
    if (auto gather = producer.getDefiningOp<VMIGatherOp>()) {
        Type memoryElement = getMemoryElementType(gather.getSource().getType());
        auto active = full;
        if (memoryElement && isVMI8To16GatherPair(memoryElement, elementType)) {
            active = intrange::extUIRange(ConstantIntRanges::maxRange(kValue8), width);
        }
        return inferPredicatedIntegerLanes({active}, gather.getMask(), operandDepth, gather.getPassthru());
    }
    if (auto select = producer.getDefiningOp<VMISelectOp>()) {
        auto active = inferIntegerLanes(select.getTrueValue(), operandDepth).range;
        return inferPredicatedIntegerLanes({active}, select.getMask(), operandDepth, select.getFalseValue());
    }
    if (auto bitAnd = producer.getDefiningOp<VMIAndIOp>()) {
        auto lhs = inferIntegerLanes(bitAnd.getLhs(), operandDepth);
        auto rhs = inferIntegerLanes(bitAnd.getRhs(), operandDepth);
        lhs.range = intrange::inferAnd({lhs.range, rhs.range});
        for (Value mask : rhs.zeroingMasks) {
            lhs.addZeroingMask(mask);
        }
        Value mask = bitAnd.getMask().empty() ? Value{} : bitAnd.getMask().front();
        return inferPredicatedIntegerLanes(std::move(lhs), mask, operandDepth);
    }
    if (auto ext = producer.getDefiningOp<VMIExtSIOp>()) {
        auto active = inferIntegerLanes(ext.getSource(), operandDepth);
        active.range = intrange::extSIRange(active.range, width);
        return inferPredicatedIntegerLanes(std::move(active), ext.getMask(), operandDepth);
    }
    if (auto ext = producer.getDefiningOp<VMIExtUIOp>()) {
        auto active = inferIntegerLanes(ext.getSource(), operandDepth);
        active.range = intrange::extUIRange(active.range, width);
        return inferPredicatedIntegerLanes(std::move(active), ext.getMask(), operandDepth);
    }
    if (auto cvt = producer.getDefiningOp<VMICvtOp>()) {
        return inferIntegerConversionLanes(cvt, elementType, operandDepth);
    }
    return {full};
}

bool LosslessIntegerConversionFolder::fitsIntegerType(
    const ConstantIntRanges& range, IntegerType source, IntegerType target)
{
    unsigned bits = target.getWidth();
    if (source.isSigned()) {
        if (target.isSigned()) {
            return range.smin().isSignedIntN(bits) && range.smax().isSignedIntN(bits);
        }
        return !range.smin().isNegative() && range.smax().isIntN(bits);
    }
    return range.umax().isIntN(target.isSigned() ? bits - 1 : bits);
}

void LosslessIntegerConversionFolder::foldConversion(VMICvtOp outer, BitcastChains& bitcasts)
{
    // Normalization can also wrap the intermediate in inverse views.
    // Only bypass them if the outer conversion sees the original type.
    Value intermediate = bitcasts.strip(outer.getSource());
    auto inner = intermediate.getDefiningOp<VMICvtOp>();
    bool matchesIntermediateType = inner && intermediate.getType() == outer.getSource().getType();
    if (!matchesIntermediateType) {
        return;
    }
    Value source = inner.getSource();
    auto sourceVector = cast<VMIVRegType>(source.getType());
    auto intermediateVector = cast<VMIVRegType>(intermediate.getType());
    auto resultVector = cast<VMIVRegType>(outer.getResult().getType());
    // Fold logical conversions before layout assignment, including when the
    // two conversions are adjacent and no bitcasts need to be stripped.
    bool hasAssignedLayout =
        sourceVector.getLayoutAttr() || intermediateVector.getLayoutAttr() || resultVector.getLayoutAttr();
    if (hasAssignedLayout || sourceVector != resultVector) {
        return;
    }
    auto sourceType = dyn_cast<IntegerType>(sourceVector.getElementType());
    auto intermediateType = dyn_cast<IntegerType>(intermediateVector.getElementType());
    if (!sourceType || !intermediateType) {
        return;
    }

    Analysis analysis(bitcasts);
    auto lanes = analysis.inferIntegerLanes(source, 0);
    DEBUG_WITH_TYPE(
        "vmi-lossless-integer-conversion", llvm::dbgs() << "integer-range-visits: " << analysis.getNumVisits() << '\n');
    if (!fitsIntegerType(lanes.range, sourceType, intermediateType)) {
        return;
    }
    // Both conversions preserve the inferred source range. Their
    // predicates must also leave every potentially nonzero lane intact.
    auto preservesSource = [&](Value mask) {
        return !mask || lanes.range.umax().isZero() || llvm::is_contained(lanes.zeroingMasks, mask) ||
               isVMIPATAllActiveMask(mask);
    };
    bool preservesBothMasks = preservesSource(inner.getMask()) && preservesSource(outer.getMask());
    if (!preservesBothMasks) {
        return;
    }

    // The following canonicalizer removes the inner conversion if dead.
    outer.getResult().replaceAllUsesWith(source);
    outer.erase();
}

} // namespace mlir::pto
