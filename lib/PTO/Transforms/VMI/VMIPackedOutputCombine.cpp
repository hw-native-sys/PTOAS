// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Recognize contiguous output halves as one logical narrowing and store.
// Existing channel-merge and cast relations expose physical packing alternatives
// to the solver; no layout choice or instruction cost is prescribed here.
//
// Two epilogues share that premise:
//
// 1. contiguous stores: `vintlv(f32) -> truncf(bf16) -> store x2`, where the two
//    stores write consecutive elements.
// 2. block-strided stores: `vintlv(bf16) -> extf(f32) -> truncf(fp8) ->
//    [bitcast(ui16)] -> stride_store x2`.  This is the A5 Q-Tail epilogue
//    (issue #1818): the two halves of one interleave are narrowed and stored
//    half a row apart with the same block stride.
//
// In both cases the two halves are the low and high half of one interleaved
// value, and every operation between the interleave and the stores is pointwise,
// so the whole chain commutes with the merge: one `channel_merge` of the two
// inputs feeding one pointwise chain reproduces both halves in a single logical
// value that the solver can lower as one instruction chain.
#include "VMIPackedOutputCombine.h"
#include "VMIIndexUtils.h"
#include "VMIInternal.h"
#include "PTO/Analysis/PTOAddressAnalysis.h"
#include "PTO/Analysis/PTOScalarOps.h"
#include "PTO/IR/PTO.h"
#include "PTO/Support/CodeConstants.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/InferIntRangeInterface.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/MathExtras.h"

#include <optional>

using namespace mlir;
using namespace mlir::pto;

namespace {
// A physical VMI register is 256B and a block-strided access is lowered one
// carrier at a time, so a fused strided store must fill exactly one carrier.
constexpr int64_t kCarrierBytes = 256;
constexpr int64_t kBlockBytes = 32;

struct PackedOutputMatch {
    VMITruncFOp lowCast;
    VMITruncFOp highCast;
    VMIStoreOp lowStore;
    VMIStoreOp highStore;
};

// Both epilogues merge the halves of an interleave, so each value carries no
// layout yet and the solver still owns the physical choice.
static bool areUnassignedValues(ArrayRef<Value> values)
{
    return llvm::all_of(values, [](Value value) { return !cast<VMIVRegType>(value.getType()).getLayoutAttr(); });
}

static bool isFullMask(Value value)
{
    if (auto pset = value.getDefiningOp<VMIPsetOp>()) {
        // `pset` is all-active only for the all-lanes pattern without a
        // per-group restriction. The verifier rejects other patterns today, but
        // the combine's correctness rests on this predicate, not on the parser.
        return pset.getPattern() == "PAT_ALL" && !pset.getGroupAttr();
    }
    auto mask = value.getDefiningOp<VMICreateMaskOp>();
    if (!mask) {
        return false;
    }
    auto active = getConstantIndexValue(mask.getActiveLanes());
    return active && *active >= cast<VMIMaskType>(value.getType()).getElementCount();
}

// A predicated narrowing cannot be widened to the merged lane count, because
// the two halves may disagree on which lanes are active.
static VMITruncFOp getUniqueNarrowing(Value value)
{
    if (!value.hasOneUse()) {
        return {};
    }
    auto trunc = dyn_cast<VMITruncFOp>(*value.getUsers().begin());
    if (!trunc || trunc.getMask() || !trunc.getResult().hasOneUse()) {
        return {};
    }
    return trunc;
}

static bool hasUnassignedTypes(VMIVintlvOp interleave, PackedOutputMatch match)
{
    SmallVector<Value> values{interleave.getLhs(),  interleave.getRhs(),       interleave.getLow(),
                              interleave.getHigh(), match.lowCast.getResult(), match.highCast.getResult()};
    return areUnassignedValues(values);
}

// Use op range interfaces locally: never reassociate finite-width address
// arithmetic without proving that the separating addition cannot wrap.
static ConstantIntRanges inferLocalRange(Value value, DenseMap<Value, ConstantIntRanges>& ranges, unsigned depth = 0)
{
    auto found = ranges.find(value);
    if (found != ranges.end()) {
        return found->second;
    }
    unsigned width = ConstantIntRanges::getStorageBitwidth(value.getType());
    auto full = ConstantIntRanges::maxRange(width);
    if (depth >= mlir::pto::kValue32) {
        return full;
    }
    if (auto argument = dyn_cast<BlockArgument>(value)) {
        auto loop = dyn_cast_or_null<scf::ForOp>(argument.getOwner()->getParentOp());
        bool isInductionVariable = loop && loop.getInductionVar() == value;
        if (!isInductionVariable) {
            return full;
        }
        auto lower = getConstantIndexValue(loop.getLowerBound());
        auto upper = getConstantIndexValue(loop.getUpperBound());
        auto step = getConstantIndexValue(loop.getStep());
        if (!lower || !upper || !step || *step <= 0 || *upper <= *lower) {
            return full;
        }
        return ConstantIntRanges::fromSigned(APInt(width, *lower, true), APInt(width, *upper - 1, true));
    }
    auto interface = dyn_cast_or_null<InferIntRangeInterface>(value.getDefiningOp());
    bool hasRangeInterface = interface && value.getDefiningOp()->getNumRegions() == 0;
    if (!hasRangeInterface) {
        return full;
    }
    SmallVector<ConstantIntRanges> operands;
    for (Value operand : value.getDefiningOp()->getOperands()) {
        if (!operand.getType().isIntOrIndex()) {
            return full;
        }
        operands.push_back(inferLocalRange(operand, ranges, depth + 1));
    }
    interface.inferResultRanges(operands, [&](Value result, const ConstantIntRanges& range) {
        if (result == value) {
            full = range;
        }
    });
    ranges.try_emplace(value, full);
    return full;
}

// Storage size of one destination element. The two epilogues write different
// element types (bf16, f8, ui16), so the byte distance below must never assume
// one of them.
static std::optional<int64_t> getStoreElementBytes(Value destination)
{
    auto pointerType = dyn_cast<PtrType>(destination.getType());
    if (!pointerType || !isUBBackedMemoryType(pointerType)) {
        return std::nullopt;
    }
    unsigned bits = getPTOStorageElemBitWidth(getMemoryElementType(pointerType));
    if (bits == 0 || bits % mlir::pto::kVMIBitsPerByte != 0) {
        return std::nullopt;
    }
    return static_cast<int64_t>(bits / mlir::pto::kVMIBitsPerByte);
}

// Address offsets are signed, including index. Only peel a separating
// addition when its signed result is representable in the original width.
static bool preservesSignedOffset(Value low, Operation* add, int64_t increment)
{
    auto flags = dyn_cast<arith::ArithIntegerOverflowFlagsInterface>(add);
    if (flags && flags.hasNoSignedWrap()) {
        return true;
    }
    if (auto base = getConstantIndexValue(low)) {
        int64_t sum = 0;
        return !llvm::AddOverflow(*base, increment, sum) &&
               llvm::isIntN(ConstantIntRanges::getStorageBitwidth(low.getType()), sum);
    }
    DenseMap<Value, ConstantIntRanges> ranges;
    auto range = inferLocalRange(low, ranges);
    unsigned width = range.smin().getBitWidth();
    APInt delta(width + 1, increment, true);
    return (range.smin().sext(width + 1) + delta).isSignedIntN(width) &&
           (range.smax().sext(width + 1) + delta).isSignedIntN(width);
}

static std::optional<int64_t> getOffsetIncrementElements(Value low, Value high)
{
    auto lowConstant = getConstantIndexValue(low);
    auto highConstant = getConstantIndexValue(high);
    if (lowConstant && highConstant) {
        int64_t increment = 0;
        if (llvm::SubOverflow(*highConstant, *lowConstant, increment)) {
            return std::nullopt;
        }
        return increment;
    }
    Operation* add = high.getDefiningOp();
    bool sameTypeAdd = isScalarAddOp(add) && low.getType() == high.getType();
    if (!sameTypeAdd) {
        return std::nullopt;
    }
    Value lhs = getScalarLhs(add);
    Value rhs = getScalarRhs(add);
    if (lhs != low && rhs != low) {
        return std::nullopt;
    }
    auto increment = getConstantIndexValue(lhs == low ? rhs : lhs);
    if (!increment || !preservesSignedOffset(low, add, *increment)) {
        return std::nullopt;
    }
    return increment;
}

static Value stripPointerAssumptions(Value pointer)
{
    while (auto assume = pointer.getDefiningOp<AssumeDivisibleOp>()) {
        pointer = assume.getValue();
    }
    return pointer;
}

static Value getSignedI32Offset(Value offset)
{
    Operation* op = offset.getDefiningOp();
    bool signedCast = isScalarIndexCastOp(op) && !isUnsignedScalarIndexCastOp(op);
    if (!signedCast) {
        return {};
    }
    Value input = op->getOperand(0);
    return input.getType().isInteger(32) ? input : Value();
}

static std::optional<int64_t> getIncrementedPointerDeltaBytes(Value low, Value high, int64_t elementBytes)
{
    auto first = stripPointerAssumptions(low).getDefiningOp<AddPtrOp>();
    auto second = stripPointerAssumptions(high).getDefiningOp<AddPtrOp>();
    bool sameBase =
        first && second && stripPointerAssumptions(first.getPtr()) == stripPointerAssumptions(second.getPtr());
    if (!sameBase) {
        return std::nullopt;
    }
    auto increment = getOffsetIncrementElements(first.getOffset(), second.getOffset());
    if (!increment) {
        Value lhs = getSignedI32Offset(first.getOffset());
        Value rhs = getSignedI32Offset(second.getOffset());
        if (!lhs || !rhs) {
            return std::nullopt;
        }
        increment = getOffsetIncrementElements(lhs, rhs);
    }
    int64_t deltaBytes = 0;
    if (!increment || llvm::MulOverflow(*increment, elementBytes, deltaBytes)) {
        return std::nullopt;
    }
    return deltaBytes;
}

// Byte distance from the first store's address to the second store's address.
// Addresses are `destination[offset]`, so both the pointer and the element
// offset contribute, and both are proven in the destination element unit.
static std::optional<int64_t> getStoreDeltaBytes(
    Value lowDestination, Value lowOffset, Value highDestination, Value highOffset)
{
    auto elementBytes = getStoreElementBytes(lowDestination);
    if (!elementBytes || highDestination.getType() != lowDestination.getType()) {
        return std::nullopt;
    }
    int64_t deltaBytes = 0;
    if (lowDestination != highDestination) {
        auto pointerDelta = getKnownAddressDifferenceBytes(lowDestination, highDestination);
        if (!pointerDelta) {
            pointerDelta = getIncrementedPointerDeltaBytes(lowDestination, highDestination, *elementBytes);
        }
        if (!pointerDelta) {
            return std::nullopt;
        }
        deltaBytes = *pointerDelta;
    }
    if (lowOffset == highOffset) {
        return deltaBytes;
    }
    auto offsetIncrement = getOffsetIncrementElements(lowOffset, highOffset);
    if (!offsetIncrement) {
        return std::nullopt;
    }
    int64_t offsetBytes = 0;
    if (llvm::MulOverflow(*offsetIncrement, *elementBytes, offsetBytes) ||
        llvm::AddOverflow(deltaBytes, offsetBytes, deltaBytes)) {
        return std::nullopt;
    }
    return deltaBytes;
}

static bool areContiguousStores(PackedOutputMatch match, int64_t lanes)
{
    auto elementBytes = getStoreElementBytes(match.lowStore.getDestination());
    if (!elementBytes) {
        return false;
    }
    auto delta = getStoreDeltaBytes(
        match.lowStore.getDestination(), match.lowStore.getOffset(), match.highStore.getDestination(),
        match.highStore.getOffset());
    if (!delta) {
        return false;
    }
    // Overflow-checked: an extreme offset must not make the expected distance
    // wrap into an accidentally matching value.
    int64_t expectedBytes = 0;
    return !llvm::MulOverflow(lanes, *elementBytes, expectedBytes) && *delta == expectedBytes;
}

static bool canDelayFirstStore(Operation* first, Operation* last)
{
    bool orderedStores = first->getBlock() == last->getBlock() && first->isBeforeInBlock(last);
    if (!orderedStores) {
        return false;
    }
    for (Operation* op = first->getNextNode(); op != last; op = op->getNextNode()) {
        if (!isPure(op)) {
            return false;
        }
    }
    return true;
}

static std::optional<PackedOutputMatch> matchPackedOutput(VMIVintlvOp interleave)
{
    auto low = getUniqueNarrowing(interleave.getLow());
    auto high = getUniqueNarrowing(interleave.getHigh());
    bool matchingCasts = low && high && low->getAttrDictionary() == high->getAttrDictionary();
    if (!matchingCasts) {
        return std::nullopt;
    }
    auto lowStore = dyn_cast<VMIStoreOp>(*low.getResult().getUsers().begin());
    auto highStore = dyn_cast<VMIStoreOp>(*high.getResult().getUsers().begin());
    bool matchingStores = lowStore && highStore && lowStore->getAttrs() == highStore->getAttrs();
    if (!matchingStores) {
        return std::nullopt;
    }
    PackedOutputMatch match{low, high, lowStore, highStore};
    auto source = cast<VMIVRegType>(interleave.getLhs().getType());
    auto result = cast<VMIVRegType>(low.getResult().getType());
    bool supportedShape = source.getElementType().isF32() && result.getElementType().isBF16() &&
                          (source.getElementCount() == 64 || source.getElementCount() == 128) &&
                          result.getElementCount() == source.getElementCount() && result == high.getResult().getType();
    bool compatibleInterleave =
        supportedShape && isFullMask(interleave.getMask()) && hasUnassignedTypes(interleave, match);
    if (!compatibleInterleave) {
        return std::nullopt;
    }
    bool canCombine = canDelayFirstStore(lowStore, highStore) && areContiguousStores(match, source.getElementCount());
    if (!canCombine) {
        return std::nullopt;
    }
    return match;
}

static void replacePackedOutput(VMIVintlvOp interleave, PackedOutputMatch match)
{
    OpBuilder builder(match.highStore);
    auto source = cast<VMIVRegType>(interleave.getLhs().getType());
    auto result = cast<VMIVRegType>(match.lowCast.getResult().getType());
    auto wideSource = VMIVRegType::get(builder.getContext(), source.getElementCount() * 2, source.getElementType(), {});
    auto wideResult = VMIVRegType::get(builder.getContext(), result.getElementCount() * 2, result.getElementType(), {});
    auto merged = builder.create<VMIChannelMergeOp>(
        interleave.getLoc(), wideSource, ValueRange{interleave.getLhs(), interleave.getRhs()});
    auto narrowed = builder.create<VMITruncFOp>(
        match.lowCast.getLoc(), wideResult, merged.getResult(), Value(), match.lowCast.getRoundingAttr(),
        match.lowCast.getSaturateAttr());
    narrowed->setAttrs(match.lowCast->getAttrDictionary());
    auto stored = builder.create<VMIStoreOp>(
        match.highStore.getLoc(), narrowed.getResult(), match.lowStore.getDestination(), match.lowStore.getOffset());
    stored->setAttrs(match.lowStore->getAttrDictionary());
    match.lowStore.erase();
    match.highStore.erase();
    match.lowCast.erase();
    match.highCast.erase();
    interleave.erase();
}

//===----------------------------------------------------------------------===//
// Packed widening/narrowing epilogue feeding block-strided stores.
//===----------------------------------------------------------------------===//

struct PackedFp8OutputMatch {
    VMIVintlvOp interleave;
    VMIExtFOp lowExtend;
    VMIExtFOp highExtend;
    VMITruncFOp lowCast;
    VMITruncFOp highCast;
    Operation* lowView = nullptr;
    Operation* highView = nullptr;
    VMIStrideStoreOp lowStore;
    VMIStrideStoreOp highStore;
};

static VMIExtFOp getUniqueExtension(Value value)
{
    if (!value.hasOneUse()) {
        return {};
    }
    auto extend = dyn_cast<VMIExtFOp>(*value.getUsers().begin());
    if (!extend || extend.getMask() || !extend.getResult().hasOneUse()) {
        return {};
    }
    return extend;
}

// Frontends spell the byte reinterpretation as `bitcast` or, before the unified
// ops are expanded, as `vinterpret_cast`. The merged view uses `bitcast`.
static Value getStoredValue(Value narrowed, Operation** view)
{
    *view = nullptr;
    if (!narrowed.hasOneUse()) {
        return {};
    }
    Operation* user = *narrowed.getUsers().begin();
    if (!isa<VMIBitcastOp, VMIVinterpretCastOp>(user) || user->getNumResults() != 1) {
        return narrowed;
    }
    *view = user;
    return user->getResult(0);
}

static bool isUnassignedFullMask(Value value)
{
    auto type = cast<VMIMaskType>(value.getType());
    return !type.getLayoutAttr() && type.getGranularity() == "pred" && isFullMask(value);
}

static bool hasSupportedPackedFp8Source(VMIVintlvOp interleave)
{
    auto source = dyn_cast<VMIVRegType>(interleave.getLhs().getType());
    auto half = dyn_cast<VMIVRegType>(interleave.getLow().getType());
    return source && half && source == interleave.getRhs().getType() && half == interleave.getHigh().getType() &&
           source.getElementType().isBF16() && half.getElementType().isBF16() &&
           source.getElementCount() == half.getElementCount() && isUnassignedFullMask(interleave.getMask());
}

static bool hasSupportedPackedFp8Extension(VMIExtFOp lowExtend, VMIExtFOp highExtend, VMIVRegType source)
{
    auto extendedType = cast<VMIVRegType>(lowExtend.getResult().getType());
    return extendedType.getElementType().isF32() && extendedType.getElementCount() == source.getElementCount() &&
           extendedType == highExtend.getResult().getType();
}

static bool hasSupportedPackedFp8Narrowing(VMITruncFOp lowCast, VMITruncFOp highCast, VMIVRegType source)
{
    auto narrowedType = cast<VMIVRegType>(lowCast.getResult().getType());
    return getPTOStorageElemBitWidth(narrowedType.getElementType()) == mlir::pto::kVMIBitsPerByte &&
           narrowedType.getElementCount() == source.getElementCount() && narrowedType == highCast.getResult().getType();
}

static bool haveMatchingStoredValues(Value low, Value high, Operation* lowView, Operation* highView)
{
    bool matchingViews = (lowView == nullptr) == (highView == nullptr) &&
                         (!lowView || lowView->getAttrDictionary() == highView->getAttrDictionary());
    return matchingViews && low && high && low.getType() == high.getType() && low.hasOneUse() && high.hasOneUse();
}

static std::optional<PackedFp8OutputMatch> matchPackedFp8Chain(VMIVintlvOp interleave)
{
    if (!hasSupportedPackedFp8Source(interleave)) {
        return std::nullopt;
    }
    auto source = cast<VMIVRegType>(interleave.getLhs().getType());

    auto lowExtend = getUniqueExtension(interleave.getLow());
    auto highExtend = getUniqueExtension(interleave.getHigh());
    if (!lowExtend || !highExtend || lowExtend->getAttrDictionary() != highExtend->getAttrDictionary()) {
        return std::nullopt;
    }
    if (!hasSupportedPackedFp8Extension(lowExtend, highExtend, source)) {
        return std::nullopt;
    }

    auto lowCast = getUniqueNarrowing(lowExtend.getResult());
    auto highCast = getUniqueNarrowing(highExtend.getResult());
    if (!lowCast || !highCast || lowCast->getAttrDictionary() != highCast->getAttrDictionary()) {
        return std::nullopt;
    }
    if (!hasSupportedPackedFp8Narrowing(lowCast, highCast, source)) {
        return std::nullopt;
    }

    Operation* lowView = nullptr;
    Value lowValue = getStoredValue(lowCast.getResult(), &lowView);
    Operation* highView = nullptr;
    Value highValue = getStoredValue(highCast.getResult(), &highView);
    if (!haveMatchingStoredValues(lowValue, highValue, lowView, highView)) {
        return std::nullopt;
    }
    auto lowStore = dyn_cast<VMIStrideStoreOp>(*lowValue.getUsers().begin());
    auto highStore = dyn_cast<VMIStrideStoreOp>(*highValue.getUsers().begin());
    bool matchingStores = lowStore && highStore && lowStore != highStore &&
                          lowStore->getAttrDictionary() == highStore->getAttrDictionary();
    if (!matchingStores) {
        return std::nullopt;
    }

    return PackedFp8OutputMatch{interleave, lowExtend, highExtend, lowCast,  highCast,
                                lowView,    highView,  lowStore,   highStore};
}

static std::optional<int64_t> getPackedFp8HalfPayloadBytes(PackedFp8OutputMatch match)
{
    auto storeType = cast<VMIVRegType>(match.lowStore.getValue().getType());
    auto elementBytes = getStoreElementBytes(match.lowStore.getDestination());
    if (!elementBytes) {
        return std::nullopt;
    }
    auto narrowed = cast<VMIVRegType>(match.lowCast.getResult().getType());
    int64_t lanes = storeType.getElementCount();
    int64_t halfPayloadBytes = lanes * *elementBytes;
    int64_t mergedLanes = lanes * 2;
    // A block-strided access is lowered one 256B carrier at a time. Replacing two
    // half-row stores by one full-row store is only exact when each half covers
    // whole 32B blocks and the merged value fills exactly one carrier, so the
    // merged store is a single `pto.vsstb`.
    bool supportedPayload = halfPayloadBytes == narrowed.getElementCount() && halfPayloadBytes % kBlockBytes == 0 &&
                            halfPayloadBytes * 2 == kCarrierBytes && (mergedLanes == 128 || mergedLanes == 256);
    bool validPayload = supportedPayload && isUnassignedFullMask(match.lowStore.getMask()) &&
                        isUnassignedFullMask(match.highStore.getMask());
    if (!validPayload) {
        return std::nullopt;
    }
    return halfPayloadBytes;
}

// vsstb zero-extends the i16 block count, including values with bit 15 set.
static std::optional<uint64_t> getUnsignedBlockStride(Value value)
{
    Operation* op = value.getDefiningOp();
    bool supported = value.getType().isInteger(16) && isa_and_nonnull<arith::ConstantOp, mlir::pto::ConstantOp>(op);
    if (!supported) {
        return std::nullopt;
    }
    auto attr = op->getAttrOfType<IntegerAttr>("value");
    if (!attr || attr.getValue().isZero()) {
        return std::nullopt;
    }
    return attr.getValue().getZExtValue();
}

static std::optional<uint64_t> getPackedFp8BlockStride(PackedFp8OutputMatch match)
{
    auto low = getUnsignedBlockStride(match.lowStore.getBlockStride());
    auto high = getUnsignedBlockStride(match.highStore.getBlockStride());
    return low == high ? low : std::nullopt;
}

static bool hasExpectedPackedFp8StoreAddress(PackedFp8OutputMatch match, int64_t halfPayloadBytes, uint64_t blockStride)
{
    if (!canDelayFirstStore(match.lowStore, match.highStore)) {
        return false;
    }
    auto delta = getStoreDeltaBytes(
        match.lowStore.getDestination(), match.lowStore.getOffset(), match.highStore.getDestination(),
        match.highStore.getOffset());
    int64_t blocksPerHalf = halfPayloadBytes / kBlockBytes;
    int64_t expectedBytes = 0;
    return delta && !llvm::MulOverflow(blocksPerHalf, static_cast<int64_t>(blockStride), expectedBytes) &&
           !llvm::MulOverflow(expectedBytes, kBlockBytes, expectedBytes) && *delta == expectedBytes;
}

static bool hasUnassignedPackedFp8Values(PackedFp8OutputMatch match)
{
    SmallVector<Value> values{match.interleave.getLhs(),  match.interleave.getRhs(),   match.interleave.getLow(),
                              match.interleave.getHigh(), match.lowExtend.getResult(), match.highExtend.getResult(),
                              match.lowCast.getResult(),  match.highCast.getResult(),  match.lowStore.getValue(),
                              match.highStore.getValue()};
    return areUnassignedValues(values);
}

static std::optional<PackedFp8OutputMatch> matchPackedFp8Output(VMIVintlvOp interleave)
{
    auto match = matchPackedFp8Chain(interleave);
    if (!match) {
        return std::nullopt;
    }
    auto halfPayloadBytes = getPackedFp8HalfPayloadBytes(*match);
    if (!halfPayloadBytes) {
        return std::nullopt;
    }
    auto blockStride = getPackedFp8BlockStride(*match);
    if (!blockStride) {
        return std::nullopt;
    }
    bool validStore = hasExpectedPackedFp8StoreAddress(*match, *halfPayloadBytes, *blockStride) &&
                      hasUnassignedPackedFp8Values(*match);
    if (!validStore) {
        return std::nullopt;
    }
    return match;
}

static Value buildPackedFp8Value(PackedFp8OutputMatch match)
{
    OpBuilder builder(match.interleave);
    MLIRContext* context = builder.getContext();
    auto source = cast<VMIVRegType>(match.interleave.getLhs().getType());
    auto extended = cast<VMIVRegType>(match.lowExtend.getResult().getType());
    auto narrowed = cast<VMIVRegType>(match.lowCast.getResult().getType());
    auto stored = cast<VMIVRegType>(match.lowStore.getValue().getType());

    auto wideSource = VMIVRegType::get(context, source.getElementCount() * 2, source.getElementType(), {});
    auto merged = builder.create<VMIChannelMergeOp>(
        match.interleave.getLoc(), wideSource, ValueRange{match.interleave.getLhs(), match.interleave.getRhs()});
    auto wideExtended = builder.create<VMIExtFOp>(
        match.lowExtend.getLoc(),
        VMIVRegType::get(context, extended.getElementCount() * 2, extended.getElementType(), {}), merged.getResult(),
        Value());
    wideExtended->setAttrs(match.lowExtend->getAttrDictionary());
    auto wideNarrowed = builder.create<VMITruncFOp>(
        match.lowCast.getLoc(),
        VMIVRegType::get(context, narrowed.getElementCount() * 2, narrowed.getElementType(), {}),
        wideExtended.getResult(), Value(), match.lowCast.getRoundingAttr(), match.lowCast.getSaturateAttr());
    wideNarrowed->setAttrs(match.lowCast->getAttrDictionary());
    Value storedValue = wideNarrowed.getResult();
    if (match.lowView) {
        storedValue =
            builder
                .create<VMIBitcastOp>(
                    match.lowView->getLoc(),
                    VMIVRegType::get(context, stored.getElementCount() * 2, stored.getElementType(), {}), storedValue)
                .getResult();
        storedValue.getDefiningOp()->setAttrs(match.lowView->getAttrDictionary());
    }
    return storedValue;
}

static void replacePackedFp8Output(PackedFp8OutputMatch match)
{
    Value storedValue = buildPackedFp8Value(match);
    OpBuilder builder(match.highStore);
    auto lanes = cast<VMIVRegType>(storedValue.getType()).getElementCount();
    // The two source stores each covered their half with an all-active mask, so
    // the merged full-row store is all-active over 2N lanes.
    auto maskType = VMIMaskType::get(builder.getContext(), lanes, builder.getStringAttr("pred"), {});
    auto activeLanes = builder.create<arith::ConstantOp>(match.highStore.getLoc(), builder.getIndexAttr(lanes));
    auto mask = builder.create<VMICreateMaskOp>(match.highStore.getLoc(), maskType, activeLanes).getResult();
    auto mergedStore = builder.create<VMIStrideStoreOp>(
        match.highStore.getLoc(), storedValue, match.lowStore.getDestination(), match.lowStore.getOffset(),
        match.lowStore.getBlockStride(), mask);
    mergedStore->setAttrs(match.lowStore->getAttrDictionary());

    match.lowStore.erase();
    match.highStore.erase();
    if (match.lowView) {
        match.lowView->erase();
    }
    if (match.highView) {
        match.highView->erase();
    }
    match.lowCast.erase();
    match.highCast.erase();
    match.lowExtend.erase();
    match.highExtend.erase();
    match.interleave.erase();
}
} // namespace

void mlir::pto::fusePackedOutputStores(ModuleOp module)
{
    SmallVector<VMIVintlvOp> interleaves;
    module.walk([&](VMIVintlvOp op) { interleaves.push_back(op); });
    for (VMIVintlvOp interleave : interleaves) {
        if (auto match = matchPackedOutput(interleave)) {
            replacePackedOutput(interleave, *match);
            continue;
        }
        if (auto match = matchPackedFp8Output(interleave)) {
            replacePackedFp8Output(*match);
        }
    }
}
