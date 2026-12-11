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

#include "llvm/Support/ErrorHandling.h"
#include "mlir/IR/BuiltinAttributes.h"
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
    return getVMIPATCandidates(op, op->getName().getStringRef());
}


bool getVMIPATPortTypes(
    Operation* op, const VMIPATPattern& pattern, SmallVectorImpl<uint32_t>& sourceTypes,
    SmallVectorImpl<uint32_t>& resultTypes)
{
    sourceTypes.clear();
    resultTypes.clear();
    llvm::append_range(sourceTypes, pattern.sourceTypes);
    llvm::append_range(resultTypes, pattern.resultTypes);
    // Results that carry no VMI layout (for example the pointer write position
    // of pto.vmi.compress_store) have no physical port in the generated
    // fragment. Accept either a full result list or a layout-only one.
    unsigned layoutResultCount =
        llvm::count_if(op->getResultTypes(), [](Type type) { return isa<VMIVRegType, VMIMaskType>(type); });
    bool resultCountMatches =
        resultTypes.size() == op->getNumResults() || resultTypes.size() == layoutResultCount;
    return sourceTypes.size() == op->getNumOperands() && resultCountMatches;
}

bool matchesVMIPATPattern(
    Operation* op, const VMIPATPattern& pattern, llvm::function_ref<bool(Value)> knownAllActive, bool matchLayouts)
{
    if (!op) {
        return false;
    }
    bool invalidShape = pattern.opName != op->getName().getStringRef() || op->getNumResults() != pattern.resultCount;
    if (invalidShape) {
        return false;
    }
    // Reject scalar/attribute mismatches before parsing candidate MLIR types.
    if (!matchesVMIPATOperandConditions(op, pattern.operandConditions, knownAllActive)) {
        return false;
    }
    if (!matchesVMIPATState(op, pattern.stateConditions)) {
        return false;
    }
    if (!matchesVMIPATAttributes(op, pattern)) {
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
