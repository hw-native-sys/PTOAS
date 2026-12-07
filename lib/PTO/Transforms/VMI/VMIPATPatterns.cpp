// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Matching, read safety and fragment decoding for the public VMIPAT contract.
// Pattern records remain declared in VMIPATPatterns.h for source navigation.

#include "PTO/Transforms/VMIPATPatterns.h"
#include "PTO/Analysis/PTOAddressAnalysis.h"
#include "PTO/IR/PTO.h"
#include "PTO/IR/PTOTypeUtils.h"
#include "PTO/IR/VMIUtils.h"
#include "PTO/Transforms/VMIFastmathState.h"

#include "llvm/Support/ErrorHandling.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Matchers.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"
#include <cstdint>
#include <string>
#include <vector>
#include <map>
#include <tuple>

namespace mlir::pto {

bool hasVMIPATReadOrWriteMemoryEffect(Operation* op)
{
    if (!op) {
        return false;
    }
    auto interface = dyn_cast<MemoryEffectOpInterface>(op);
    if (!interface) {
        return false;
    }
    SmallVector<MemoryEffects::EffectInstance> effects;
    interface.getEffects(effects);
    return llvm::any_of(effects, [](const MemoryEffects::EffectInstance& effect) {
        return isa<MemoryEffects::Read>(effect.getEffect()) || isa<MemoryEffects::Write>(effect.getEffect());
    });
}

bool isVMIPATMemoryBoundaryComposition(Operation* op, const VMIPATPattern& pattern)
{
    const bool memoryRow = pattern.memoryReads > 0 || pattern.memoryWrites > 0;
    return memoryRow && hasVMIPATReadOrWriteMemoryEffect(op);
}

bool hasVMIPATMaskedReadContract(const VMIPATPattern& pattern)
{
    return pattern.memoryReads > 0 && hasNativeMaskedRead(pattern.operandConditions);
}

bool matchesVMIPATType(VMIVRegType actual, VMIVRegType expected, bool matchLayouts)
{
    return actual && expected && actual.getElementCount() == expected.getElementCount() &&
           actual.getElementType() == expected.getElementType() &&
           (!matchLayouts || !actual.getLayoutAttr() || actual.getLayoutAttr() == expected.getLayoutAttr());
}

bool matchesVMIPATType(VMIMaskType actual, VMIMaskType expected, bool matchLayouts)
{
    return actual && expected && actual.getElementCount() == expected.getElementCount() &&
           actual.getGranularity() == expected.getGranularity() &&
           (!matchLayouts || !actual.getLayoutAttr() || actual.getLayoutAttr() == expected.getLayoutAttr());
}

bool matchesVMIPATType(Type actual, Type expected, bool matchLayouts)
{
    if (auto data = dyn_cast<VMIVRegType>(actual)) {
        return matchesVMIPATType(data, dyn_cast<VMIVRegType>(expected), matchLayouts);
    }
    if (auto mask = dyn_cast<VMIMaskType>(actual)) {
        return matchesVMIPATType(mask, dyn_cast<VMIMaskType>(expected), matchLayouts);
    }
    return actual == expected;
}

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

static bool isVMIPATAllActiveMaskProducer(Value mask, VMIMaskType type)
{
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
    if (!prefix || !prefix.getActiveLanes().getType().isIndex()) {
        return false;
    }
    Value active = prefix.getActiveLanes();
    IntegerAttr value;
    if (auto constant = active.getDefiningOp<arith::ConstantOp>()) {
        value = dyn_cast<IntegerAttr>(constant.getValue());
    } else if (auto constant = active.getDefiningOp<pto::ConstantOp>()) {
        value = dyn_cast<IntegerAttr>(constant.getValue());
    }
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

bool isVMIPATStaticPrefixMask(Value mask)
{
    constexpr unsigned maxConversions = 32;
    for (unsigned depth = 0; mask && depth <= maxConversions; ++depth) {
        auto type = dyn_cast<VMIMaskType>(mask.getType());
        if (!type || type.getElementCount() <= 0) {
            return false;
        }
        auto prefix = mask.getDefiningOp<VMICreateMaskOp>();
        if (prefix && prefix.getActiveLanes().getType().isIndex()) {
            IntegerAttr value;
            if (auto constant = prefix.getActiveLanes().getDefiningOp<arith::ConstantOp>()) {
                value = dyn_cast<IntegerAttr>(constant.getValue());
            } else if (auto constant = prefix.getActiveLanes().getDefiningOp<pto::ConstantOp>()) {
                value = dyn_cast<IntegerAttr>(constant.getValue());
            }
            bool knownPrefix = value && !value.getValue().isNegative();
            uint64_t activeLanes = knownPrefix ? value.getValue().getLimitedValue() : 0;
            uint64_t laneLimit = static_cast<uint64_t>(type.getElementCount());
            if (knownPrefix && activeLanes <= laneLimit) {
                return true;
            }
        }
        mask = getVMIPATAllActiveMaskSource(mask, type);
    }
    return false;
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

VMILayoutAttr getVMIPatternPortLayout(Type type)
{
    if (auto data = dyn_cast<VMIVRegType>(type)) {
        return data.getLayoutAttr();
    }
    if (auto mask = dyn_cast<VMIMaskType>(type)) {
        return mask.getLayoutAttr();
    }
    return {};
}

namespace {
// Generated matching metadata is context-independent. No MLIR Type/Attribute
// is retained across contexts, and no candidate type text is parsed here.
enum class PortKind { Vector, Mask, Scalar, Pointer, IdentityMemRef, ContiguousMemRef };

struct PortDescriptor {
    PortKind kind;
    int64_t count;
    bool (*matchesElement)(Type);
    Type (*makeElement)(MLIRContext*);
    unsigned elementID;
    StringRef granularity;
    StringRef layout;
    int64_t factor;
    int64_t stride;
    int64_t slots;
    StringRef addressSpace;
};

#include "VMIPATPorts.gen.inc"

const PortDescriptor& lookupPort(uint32_t index)
{
    if (index >= std::size(portDescriptors)) {
        llvm::report_fatal_error("invalid VMIPAT port descriptor");
    }
    return portDescriptors[index];
}

bool matchesPortLayout(VMILayoutAttr actual, const PortDescriptor& port, bool matchLayouts)
{
    return !matchLayouts || !actual ||
           (actual.getKind() == port.layout && actual.getFactor() == port.factor && actual.getBlockElems() == 1 &&
            actual.getLaneStride() == port.stride && actual.getSlots() == port.slots);
}

bool matchesMemRefPort(MemRefType actual, const PortDescriptor& port)
{
    if (!actual || !port.matchesElement(actual.getElementType())) {
        return false;
    }
    if (!actual.getLayout().isIdentity()) {
        SmallVector<int64_t> strides;
        int64_t offset = 0;
        if (port.kind != PortKind::ContiguousMemRef || actual.getRank() != 1 ||
            failed(getPTOMemRefStridesAndOffset(actual, strides, offset)) || strides.size() != 1 ||
            strides.front() != 1 || ShapedType::isDynamic(offset)) {
            return false;
        }
    }
    Attribute space = actual.getMemorySpace();
    if (auto named = dyn_cast_or_null<AddressSpaceAttr>(space)) {
        return stringifyAddressSpace(named.getAddressSpace()) == port.addressSpace;
    }
    // Preserve the historical integer spelling of the PTO address space.
    if (auto integer = dyn_cast_or_null<IntegerAttr>(space)) {
        auto expected = symbolizeAddressSpace(port.addressSpace);
        const APInt& value = integer.getValue();
        return expected && value.isIntN(64) && value.getZExtValue() == static_cast<uint64_t>(*expected);
    }
    return false;
}

bool matchesPort(Type actual, const PortDescriptor& port, bool matchLayouts)
{
    switch (port.kind) {
        case PortKind::Vector: {
            auto vector = dyn_cast<VMIVRegType>(actual);
            return vector && vector.getElementCount() == port.count && port.matchesElement(vector.getElementType()) &&
                   matchesPortLayout(vector.getLayoutAttr(), port, matchLayouts);
        }
        case PortKind::Mask: {
            auto mask = dyn_cast<VMIMaskType>(actual);
            return mask && mask.getElementCount() == port.count && mask.getGranularity() == port.granularity &&
                   matchesPortLayout(mask.getLayoutAttr(), port, matchLayouts);
        }
        case PortKind::Scalar:
            return port.matchesElement(actual);
        case PortKind::Pointer: {
            auto pointer = dyn_cast<PtrType>(actual);
            return pointer && port.matchesElement(pointer.getElementType()) &&
                   stringifyAddressSpace(pointer.getMemorySpace().getAddressSpace()) == port.addressSpace;
        }
        case PortKind::IdentityMemRef:
        case PortKind::ContiguousMemRef:
            return matchesMemRefPort(dyn_cast<MemRefType>(actual), port);
    }
    return false;
}
} // namespace

VMILayoutAttr getVMIPATPortLayout(uint32_t index, MLIRContext* context)
{
    const auto& port = lookupPort(index);
    if (port.kind != PortKind::Vector && port.kind != PortKind::Mask) {
        return {};
    }
    return VMILayoutAttr::get(context, port.layout, port.factor, 1, port.slots, port.stride);
}

Type getVMIPATPortType(uint32_t index, MLIRContext* context)
{
    const auto& port = lookupPort(index);
    if (port.kind == PortKind::Mask) {
        return VMIMaskType::get(context, port.count, port.granularity, getVMIPATPortLayout(index, context));
    }
    Type element = port.makeElement(context);
    if (port.kind == PortKind::Vector) {
        return VMIVRegType::get(context, port.count, element, getVMIPATPortLayout(index, context));
    }
    if (port.kind == PortKind::Scalar) {
        return element;
    }
    return PtrType::get(context, element, AddressSpaceAttr::get(context, *symbolizeAddressSpace(port.addressSpace)));
}

std::optional<uint32_t> identifyVMIPATPort(Type type)
{
    using Key = std::tuple<PortKind, int64_t, unsigned, StringRef, StringRef, int64_t, int64_t, int64_t>;
    static const auto index = [] {
        std::map<Key, uint32_t> entries;
        for (auto [id, port] : llvm::enumerate(portDescriptors)) {
            if (port.kind == PortKind::Vector || port.kind == PortKind::Mask) {
                entries.insert_or_assign(
                    Key{port.kind, port.count, port.elementID, port.granularity, port.layout, port.factor, port.stride,
                        port.slots},
                    id);
                // Sorted legacy spellings place the canonical omitted-default spelling last.
            }
        }
        return entries;
    }();
    auto layout = getVMIPatternPortLayout(type);
    if (!layout || layout.getBlockElems() != 1) {
        return std::nullopt;
    }
    auto find = [&](PortKind kind, int64_t count, unsigned element, StringRef granularity) -> std::optional<uint32_t> {
        auto it = index.find(
            {kind, count, element, granularity, layout.getKind(), layout.getFactor(), layout.getLaneStride(),
             layout.getSlots()});
        if (it == index.end()) {
            return std::nullopt;
        }
        return it->second;
    };
    if (auto vector = dyn_cast<VMIVRegType>(type)) {
        return find(PortKind::Vector, vector.getElementCount(), elementID(vector.getElementType()), {});
    }
    auto mask = cast<VMIMaskType>(type);
    return find(PortKind::Mask, mask.getElementCount(), 0, mask.getGranularity());
}

bool isVMIPATMemRefPort(uint32_t index)
{
    auto kind = lookupPort(index).kind;
    return kind == PortKind::IdentityMemRef || kind == PortKind::ContiguousMemRef;
}

bool isVMIPATContiguousMemRefPort(uint32_t index) { return lookupPort(index).kind == PortKind::ContiguousMemRef; }

bool matchesVMIPATSourceType(Type actual, uint32_t specification, bool matchLayouts)
{
    return matchesPort(actual, lookupPort(specification), matchLayouts);
}

static StringRef getBitwiseSemanticRoot(Operation* op)
{
    bool mask = op->getNumOperands() > 0 && isa<VMIMaskType>(op->getOperand(0).getType());
    if (isa<VMIVandOp>(op)) {
        return mask ? "pto.vmi.mask_and" : "pto.vmi.andi";
    }
    if (isa<VMIVorOp>(op)) {
        return mask ? "pto.vmi.mask_or" : "pto.vmi.ori";
    }
    if (isa<VMIVxorOp>(op)) {
        return mask ? "pto.vmi.mask_xor" : "pto.vmi.xori";
    }
    return mask ? "pto.vmi.mask_not" : "pto.vmi.not";
}

StringRef getVMIPATSemanticRoot(Operation* op)
{
    if (!op) {
        return {};
    }
    StringRef name = op->getName().getStringRef();
    if (isa<VMIVinterpretCastOp>(op)) {
        return "pto.vmi.bitcast";
    }
    if (isa<VMIVandOp, VMIVorOp, VMIVxorOp, VMIVnotOp>(op)) {
        return getBitwiseSemanticRoot(op);
    }
    if (isa<VMIvcaddOp, VMIvcmaxOp, VMIvcminOp>(op) && op->getNumOperands() > 0) {
        auto source = dyn_cast<VMIVRegType>(op->getOperand(0).getType());
        if (!source) {
            return name;
        }
        bool floating = isa<FloatType>(source.getElementType());
        bool grouped = op->hasAttr("group");
        if (isa<VMIvcaddOp>(op)) {
            return grouped ? (floating ? "pto.vmi.group_reduce_addf" : "pto.vmi.group_reduce_addi") :
                             (floating ? "pto.vmi.reduce_addf" : "pto.vmi.reduce_addi");
        }
        if (isa<VMIvcmaxOp>(op)) {
            return grouped ? (floating ? "pto.vmi.group_reduce_maxf" : "pto.vmi.group_reduce_maxi") :
                             (floating ? "pto.vmi.reduce_maxf" : "pto.vmi.reduce_maxi");
        }
        return grouped ? (floating ? "pto.vmi.group_reduce_minf" : "pto.vmi.group_reduce_mini") :
                         (floating ? "pto.vmi.reduce_minf" : "pto.vmi.reduce_mini");
    }
    return name;
}

#include "VMIPATQueryPorts.gen.inc"
SmallVector<const VMIPATPattern*> getVMIPATCandidates(Operation* op, StringRef root)
{
    SmallVector<uint32_t> signature;
    signature.push_back(op->getNumOperands());
    for (Type type : op->getOperandTypes()) {
        signature.push_back(logicalQueryPort(type));
    }
    signature.push_back(op->getNumResults());
    for (Type type : op->getResultTypes()) {
        signature.push_back(logicalQueryPort(type));
    }
    OperationName rootName =
        root == op->getName().getStringRef() ? op->getName() : OperationName(root, op->getContext());
    return getVMIPATPatternsForSignature(rootName, signature);
}

SmallVector<const VMIPATPattern*> getVMIPATCandidates(Operation* op)
{
    return getVMIPATCandidates(op, getVMIPATSemanticRoot(op));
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

template <int64_t Step>
static bool nativeConstantRange(Value operand, int64_t minimum, int64_t maximum, bool optional)
{
    static_assert(Step > 0, "range step must be positive");
    auto constant = getScalarConstant(operand);
    return constant ? (*constant >= minimum && *constant <= maximum && *constant % Step == 0) : optional;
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

template <typename Attr, typename Enum>
static bool nativeEnumEquals(Attribute actual, Enum expected, bool isDefault)
{
    if (!actual) {
        return isDefault;
    }
    auto typed = dyn_cast<Attr>(actual);
    return typed && typed.getValue() == expected;
}

#include "VMIPATConditions.gen.inc"
static bool matchesPatternAttributes(Operation* op, const VMIPATPattern& pattern)
{
    bool numGroupsMatch = true;
    if (pattern.numGroups >= 0) {
        auto groups =
            op->getAttrOfType<IntegerAttr>(isa<VMIvcaddOp, VMIvcmaxOp, VMIvcminOp>(op) ? "group" : "num_groups");
        numGroupsMatch = groups && groups.getInt() == pattern.numGroups;
    }
    bool groupMatch = true;
    if (pattern.group >= 0) {
        auto group = op->getAttrOfType<IntegerAttr>("group");
        groupMatch = group && group.getInt() == pattern.group;
    }
    return groupMatch && numGroupsMatch && matchesRounding(op, pattern.rounding) &&
           matchesSaturate(op, pattern.saturate) && matchesPmode(op, pattern.pmode) &&
           matchesPredicate(op, pattern.predicate) && matchesOrder(op, pattern.order) &&
           matchesNativeAttributes(op, pattern.attributeConditions) &&
           matchesPrintedAttributes(op, pattern.attributeConstraints);
}

bool getVMIPATPortTypes(
    Operation* op, const VMIPATPattern& pattern, SmallVectorImpl<uint32_t>& sourceTypes,
    SmallVectorImpl<uint32_t>& resultTypes)
{
    sourceTypes.clear();
    resultTypes.clear();
    llvm::append_range(sourceTypes, pattern.sourceTypes);
    llvm::append_range(resultTypes, pattern.resultTypes);
    return sourceTypes.size() == op->getNumOperands() && resultTypes.size() == op->getNumResults();
}

bool matchesVMIPATPattern(
    Operation* op, const VMIPATPattern& pattern, llvm::function_ref<bool(Value)> knownAllActive, bool matchLayouts)
{
    if (!op) {
        return false;
    }
    bool invalidShape = pattern.opName != getVMIPATSemanticRoot(op) || op->getNumResults() != pattern.resultCount;
    if (invalidShape) {
        return false;
    }
    // Reject scalar/attribute mismatches before parsing candidate MLIR types.
    if (!matchesVMIPATOperandConditions(op, pattern.operandConditions, knownAllActive)) {
        return false;
    }
    if (!matchesVMIPATStateConditions(op, pattern.stateConditions)) {
        return false;
    }
    if (!matchesPatternAttributes(op, pattern)) {
        return false;
    }

    SmallVector<uint32_t> sourceTypeNames;
    SmallVector<uint32_t> resultTypeNames;
    if (!getVMIPATPortTypes(op, pattern, sourceTypeNames, resultTypeNames)) {
        return false;
    }
    // Every operand consumed by a generated fragment must be declared.  A
    // pattern that needs a mask or scalar must declare such a port explicitly;
    // silently dropping it would change the VMI operation's semantics.
    for (auto [index, operand] : llvm::enumerate(op->getOperands())) {
        if (!matchesVMIPATSourceType(operand.getType(), sourceTypeNames[index], matchLayouts)) {
            return false;
        }
    }
    for (auto [index, result] : llvm::enumerate(op->getResults())) {
        if (!matchesVMIPATSourceType(result.getType(), resultTypeNames[index], matchLayouts)) {
            return false;
        }
    }
    return true;
}

bool useVMIPATPatterns(Operation* op)
{
    if (!op) {
        return false;
    }
    llvm::StringRef opName = op->getName().getStringRef();
    return isVMIPATOwnedRoot(opName);
}

} // namespace mlir::pto
