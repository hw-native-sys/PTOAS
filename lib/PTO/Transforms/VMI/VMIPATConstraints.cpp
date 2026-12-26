// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Constraint analysis and generated predicate definitions.
// Matching consumers use the declarations in VMIPATPatterns.h.

#include "PTO/Transforms/VMIPATPatterns.h"
#include "PTO/Analysis/PTOAddressAnalysis.h"
#include "PTO/IR/PTO.h"
#include "PTO/IR/PTOTypeUtils.h"
#include "PTO/IR/VMIUtils.h"
#include "PTO/Transforms/VMIFastmathState.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Matchers.h"
#include <cstdint>
#include <optional>
#include <type_traits>

namespace mlir::pto {

static PTOReadEnvelopeProof finishReadSafety(
    const PTOReadEnvelopeProof& result, bool exactMaskedRead, bool rootMaskedRead, bool sawEnvelope)
{
    using Status = PTOReadEnvelopeStatus;
    if (rootMaskedRead && !sawEnvelope) {
        return {Status::Proven, "indexed read uses the supplied physical root mask"};
    }
    if (exactMaskedRead || rootMaskedRead) {
        if (sawEnvelope) {
            return {Status::Disproven, "exact masked indexed read cannot be mixed with a byte envelope"};
        }
        return {
            Status::Proven, "exact mask-bounded indexed read has no padding-lane or hidden "
                            "memory access"};
    }
    return result;
}

static IntegerAttr getVMIPATCreateMaskCount(VMICreateMaskOp prefix)
{
    Value active = prefix.getActiveLanes();
    if (!active.getType().isIndex()) {
        return {};
    }
    if (auto constant = active.getDefiningOp<arith::ConstantOp>()) {
        return dyn_cast<IntegerAttr>(constant.getValue());
    }
    if (auto constant = active.getDefiningOp<pto::ConstantOp>()) {
        return dyn_cast<IntegerAttr>(constant.getValue());
    }
    return {};
}

static bool isVMIPATAllActiveMaskProducer(Value mask, VMIMaskType type)
{
    if (auto pset = mask.getDefiningOp<VMIPsetOp>()) {
        return pset.getPattern() == "PAT_ALL";
    }
    const int64_t count = type.getElementCount();
    if (auto constant = mask.getDefiningOp<VMIConstantMaskOp>()) {
        auto bits = dyn_cast<DenseIntElementsAttr>(constant.getValue());
        if (!bits || !bits.getElementType().isInteger(1) || bits.getNumElements() != count) {
            return false;
        }
        for (bool active : bits.getValues<bool>()) {
            if (!active) {
                return false;
            }
        }
        return true;
    }
    auto prefix = mask.getDefiningOp<VMICreateMaskOp>();
    if (!prefix) {
        return false;
    }
    IntegerAttr value = getVMIPATCreateMaskCount(prefix);
    return value && !value.getValue().isNegative() &&
           value.getValue().getLimitedValue() >= static_cast<uint64_t>(count);
}

static Value getVMIPATAllActiveMaskSource(Value mask, VMIMaskType type)
{
    Value source;
    if (auto ensure = mask.getDefiningOp<VMIEnsureMaskLayoutOp>()) {
        source = ensure.getSource();
        auto sourceType = dyn_cast<VMIMaskType>(source.getType());
        if (!sourceType || !sourceType.getLayoutAttr() || !type.getLayoutAttr() ||
            sourceType.getGranularity() != type.getGranularity()) {
            return {};
        }
    } else if (auto ensure = mask.getDefiningOp<VMIEnsureMaskGranularityOp>()) {
        source = ensure.getSource();
        auto sourceType = dyn_cast<VMIMaskType>(source.getType());
        if (!sourceType || sourceType.isPred() || type.isPred() ||
            static_cast<bool>(sourceType.getLayoutAttr()) != static_cast<bool>(type.getLayoutAttr())) {
            return {};
        }
    } else {
        return {};
    }
    if (cast<VMIMaskType>(source.getType()).getElementCount() != type.getElementCount()) {
        return {};
    }
    return source;
}

bool isVMIPATAllActiveMask(Value mask)
{
    constexpr unsigned maxConversions = 32;
    for (unsigned depth = 0; mask && depth <= maxConversions; ++depth) {
        auto type = dyn_cast<VMIMaskType>(mask.getType());
        if (!type || type.getElementCount() <= 0) {
            return false;
        }
        if (isVMIPATAllActiveMaskProducer(mask, type)) {
            return true;
        }
        mask = getVMIPATAllActiveMaskSource(mask, type);
    }
    return false;
}

pto::VMICreateMaskOp getVMIPATStaticPrefixProducer(Value mask)
{
    // Only lane-set-preserving conversions are transparent here. mask_not,
    // mask_and, ... change the active lanes and must never be walked through:
    // mask_not(create_mask(k)) activates [k, N), which the prefix lowering would
    // write as [0, k). The transparent set is the two ensure-mask ops (they only
    // restate layout/granularity) and the unrealized conversion boundary; all of
    // them must keep the logical mask element count.
    constexpr unsigned maxConversions = 32;
    for (unsigned depth = 0; mask && depth <= maxConversions; ++depth) {
        if (auto prefix = mask.getDefiningOp<VMICreateMaskOp>()) {
            return prefix;
        }
        Operation* def = mask.getDefiningOp();
        if (!def || def->getNumResults() != 1 || def->getNumOperands() != 1) {
            return {};
        }
        if (!isa<UnrealizedConversionCastOp>(def) && !isa<VMIEnsureMaskLayoutOp>(def) &&
            !isa<VMIEnsureMaskGranularityOp>(def)) {
            return {};
        }
        Value source = def->getOperand(0);
        auto sourceType = dyn_cast<VMIMaskType>(source.getType());
        if (!sourceType) {
            return {};
        }
        auto type = dyn_cast<VMIMaskType>(mask.getType());
        if (type && sourceType.getElementCount() != type.getElementCount()) {
            return {};
        }
        mask = source;
    }
    return {};
}

bool isVMIPATStaticPrefixMask(Value mask)
{
    auto prefix = getVMIPATStaticPrefixProducer(mask);
    auto type = dyn_cast<VMIMaskType>(mask.getType());
    if (!prefix || !type || type.getElementCount() <= 0) {
        return false;
    }
    IntegerAttr value = getVMIPATCreateMaskCount(prefix);
    // k = 0 is allowed: the prefix covers no lane, so the store writes nothing.
    return value && !value.getValue().isNegative() &&
           value.getValue().getLimitedValue() <= static_cast<uint64_t>(type.getElementCount());
}

// Unlike policy-dependent ReadEnvelope, this is a mandatory admission check.
// Keep it independent of root op names so query and emission share the contract.

static Type getAddressElementType(Type type)
{
    if (auto pointer = dyn_cast<PtrType>(type)) {
        return pointer.getElementType();
    }
    auto memref = dyn_cast<MemRefType>(type);
    if (!memref) {
        return {};
    }
    if (!memref.getLayout().isIdentity()) {
        SmallVector<int64_t> strides;
        int64_t descriptorOffset = 0;
        if (memref.getRank() != 1 || failed(getPTOMemRefStridesAndOffset(memref, strides, descriptorOffset)) ||
            strides.size() != 1 || strides.front() != 1 || ShapedType::isDynamic(descriptorOffset)) {
            return {};
        }
    }
    return memref.getElementType();
}

static std::optional<int64_t> getScalarConstant(Value operand)
{
    std::optional<int64_t> constant;
    if (auto value = operand.getDefiningOp<arith::ConstantIndexOp>()) {
        constant = value.value();
    } else if (auto value = operand.getDefiningOp<arith::ConstantOp>()) {
        if (auto integer = dyn_cast<IntegerAttr>(value.getValue())) {
            constant = integer.getInt();
        }
    } else if (auto value = operand.getDefiningOp<pto::ConstantOp>()) {
        if (auto integer = dyn_cast<IntegerAttr>(value.getValue())) {
            constant = integer.getInt();
        }
    }
    return constant;
}


static bool nativeStaticReadExtent(Operation* op, unsigned sourceIndex, unsigned offsetIndex, int64_t extent)
{
    if (sourceIndex >= op->getNumOperands() || offsetIndex >= op->getNumOperands()) {
        return false;
    }
    auto memref = dyn_cast<MemRefType>(op->getOperand(sourceIndex).getType());
    IntegerAttr offset;
    if (!memref || !memref.hasStaticShape() || !matchPattern(op->getOperand(offsetIndex), m_Constant(&offset)) ||
        !offset.getValue().isSignedIntN(64)) {
        return false;
    }
    int64_t elements = 1;
    for (int64_t dimension : memref.getShape()) {
        if (llvm::MulOverflow(elements, dimension, elements)) {
            return false;
        }
    }
    int64_t start = offset.getValue().getSExtValue();
    return start >= 0 && extent <= elements && start <= elements - extent;
}

static bool nativeAddressAlignment(
    Operation* op, unsigned pointerIndex, unsigned offsetIndex, unsigned alignment, bool negateAlignment)
{
    if (pointerIndex >= op->getNumOperands() || offsetIndex >= op->getNumOperands()) {
        return false;
    }
    Value pointer = op->getOperand(pointerIndex);
    Value offset = op->getOperand(offsetIndex);
    Type elementType = getAddressElementType(pointer.getType());
    return elementType && isKnownAddressAligned(pointer, offset, elementType, alignment) != negateAlignment;
}

static bool nativeAllActive(Value operand, llvm::function_ref<bool(Value)> knownAllActive)
{
    return isVMIPATAllActiveMask(operand) || (knownAllActive && knownAllActive(operand));
}

static bool nativeDenseSplat(Attribute actual, bool expected)
{
    auto dense = dyn_cast_or_null<DenseElementsAttr>(actual);
    return dense && dense.isSplat() == expected;
}

static bool nativeDenseBoolSplat(Attribute actual, bool expected)
{
    auto dense = dyn_cast_or_null<DenseIntElementsAttr>(actual);
    return dense && dense.getElementType().isInteger(1) && dense.isSplat() &&
           dense.getSplatValue<APInt>().isOne() == expected;
}

#include "VMIPATConditions.gen.inc"

bool matchesVMIPATState(Operation* op, NativeConditionSet conditions)
{
    return matchesVMIPATStateConditions(op, conditions);
}

bool matchesVMIPATAttributes(Operation* op, const VMIPATPattern& pattern)
{
    return matchesNativeAttributes(op, pattern.attributeConditions) &&
           matchesExactAttributes(op, pattern.attributeConstraints);
}

} // namespace mlir::pto
