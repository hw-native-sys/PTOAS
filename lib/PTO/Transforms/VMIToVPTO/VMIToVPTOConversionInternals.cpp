// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once
//===- VMIToVPTOConversionInternals.inc - VMIToVPTO internals -*- C++ -*-===//
//===----------------------------------------------------------------------===//

constexpr unsigned kElemBitWidthB8 = 8;
constexpr unsigned kElemBitWidthB16 = 16;
constexpr unsigned kElemBitWidthB32 = 32;

void replaceOpWithFlatConvertedValues(
    OneToNPatternRewriter& rewriter, Operation* op, ValueRange flatValues, TypeConverter& typeConverter);

template <typename ResultT>
static FailureOr<ResultT> emitFailure(std::string* reason, const Twine& message)
{
    if (reason) {
        *reason = message.str();
    }
    return failure();
}

bool isVMIType(Type type) { return isa<VMIVRegType, VMIMaskType>(type); }

bool hasVMIType(TypeRange types)
{
    return llvm::any_of(types, containsNestedVMIType);
}

bool hasVMIType(FunctionType type) { return hasVMIType(type.getInputs()) || hasVMIType(type.getResults()); }

bool hasVMIType(Attribute attr)
{
    return attributeContainsTypeMatching(attr, containsNestedVMIType);
}

bool hasVMIType(Operation* op)
{
    if (auto func = dyn_cast<func::FuncOp>(op)) {
        if (hasVMIType(func.getFunctionType())) {
            return true;
        }
    }
    bool operationHasVMIType = hasVMIType(op->getOperandTypes()) || hasVMIType(op->getResultTypes());
    if (operationHasVMIType) {
        return true;
    }
    for (Region& region : op->getRegions()) {
        for (Block& block : region) {
            if (hasVMIType(block.getArgumentTypes())) {
                return true;
            }
        }
    }
    for (NamedAttribute attr : op->getAttrs()) {
        if (hasVMIType(attr.getValue())) {
            return true;
        }
    }
    return false;
}

bool isVMIOp(Operation* op) { return op->getName().getStringRef().starts_with("pto.vmi."); }

bool isLayoutAssignedVMIType(Type type)
{
    if (auto vregType = dyn_cast<VMIVRegType>(type)) {
        return static_cast<bool>(vregType.getLayoutAttr());
    }
    if (auto maskType = dyn_cast<VMIMaskType>(type)) {
        return maskType.getLayoutAttr() && VMIMaskType::isConcreteGranularity(maskType.getGranularity());
    }
    return true;
}

LogicalResult verifyLayoutAssignedVMITypeTree(Operation* op, Type type)
{
    if (!isLayoutAssignedVMIType(type)) {
        return op->emitError() << kVMIDiagPassInvariantPrefix << "vmi-to-vpto requires layout-assigned VMI types";
    }

    if (auto functionType = dyn_cast<FunctionType>(type)) {
        for (Type input : functionType.getInputs()) {
            if (failed(verifyLayoutAssignedVMITypeTree(op, input))) {
                return failure();
            }
        }
        for (Type result : functionType.getResults()) {
            if (failed(verifyLayoutAssignedVMITypeTree(op, result))) {
                return failure();
            }
        }
    }

    if (auto shapedType = dyn_cast<ShapedType>(type)) {
        return verifyLayoutAssignedVMITypeTree(op, shapedType.getElementType());
    }

    return success();
}

LogicalResult verifyVMIToVPTOInputAttribute(Operation* op, Attribute attr)
{
    if (!attr) {
        return success();
    }

    if (auto typeAttr = dyn_cast<TypeAttr>(attr)) {
        if (failed(verifyLayoutAssignedVMITypeTree(op, typeAttr.getValue()))) {
            return failure();
        }
    }

    if (auto typedAttr = dyn_cast<TypedAttr>(attr)) {
        if (failed(verifyLayoutAssignedVMITypeTree(op, typedAttr.getType()))) {
            return failure();
        }
    }

    if (auto arrayAttr = dyn_cast<ArrayAttr>(attr)) {
        for (Attribute element : arrayAttr) {
            if (failed(verifyVMIToVPTOInputAttribute(op, element))) {
                return failure();
            }
        }
    }

    if (auto dictAttr = dyn_cast<DictionaryAttr>(attr)) {
        for (NamedAttribute namedAttr : dictAttr) {
            if (failed(verifyVMIToVPTOInputAttribute(op, namedAttr.getValue()))) {
                return failure();
            }
        }
    }

    return success();
}

LogicalResult verifyVMIToVPTOInputTypes(Operation* op)
{
    for (Type type : op->getOperandTypes()) {
        if (failed(verifyLayoutAssignedVMITypeTree(op, type))) {
            return failure();
        }
    }
    for (Type type : op->getResultTypes()) {
        if (failed(verifyLayoutAssignedVMITypeTree(op, type))) {
            return failure();
        }
    }
    if (auto func = dyn_cast<func::FuncOp>(op)) {
        FunctionType functionType = func.getFunctionType();
        for (Type type : functionType.getInputs()) {
            if (failed(verifyLayoutAssignedVMITypeTree(op, type))) {
                return failure();
            }
        }
        for (Type type : functionType.getResults()) {
            if (failed(verifyLayoutAssignedVMITypeTree(op, type))) {
                return failure();
            }
        }
    }
    for (Region& region : op->getRegions()) {
        for (Block& block : region) {
            for (Type type : block.getArgumentTypes()) {
                if (failed(verifyLayoutAssignedVMITypeTree(op, type))) {
                    return failure();
                }
            }
        }
    }
    for (NamedAttribute attr : op->getAttrs()) {
        if (failed(verifyVMIToVPTOInputAttribute(op, attr.getValue()))) {
            return failure();
        }
    }
    return success();
}

/// Dual-form bitwise ops accept vreg and mask operands and are split onto the
/// vreg interface (`pto.vmi.andi/ori/xori/not`) and the mask interface
/// (`pto.vmi.mask_and/or/xor/not`) by `-vmi-lower-unified-to-legacy`.  The
/// VMI-to-VPTO conversion only consumes the two interfaces.
static bool isDualFormBitwiseOp(Operation* op) { return isa<VMIVandOp, VMIVorOp, VMIVxorOp, VMIVnotOp>(op); }

LogicalResult verifyVMIToVPTOInputIR(ModuleOp module)
{
    WalkResult result = module.walk([](Operation* op) {
        if (auto cast = dyn_cast<UnrealizedConversionCastOp>(op)) {
            bool carriesVMIType =
                llvm::any_of(cast->getOperandTypes(), isVMIType) || llvm::any_of(cast->getResultTypes(), isVMIType);
            if (carriesVMIType) {
                cast.emitError() << kVMIDiagResidualOpPrefix
                                 << "unrealized_conversion_cast cannot carry VMI types into "
                                    "VMI-to-VPTO conversion";
                return WalkResult::interrupt();
            }
        }
        if (isDualFormBitwiseOp(op)) {
            op->emitError() << kVMIDiagResidualOpPrefix
                            << "dual-form bitwise op must be split by "
                               "-vmi-lower-unified-to-legacy before VMI-to-VPTO conversion";
            return WalkResult::interrupt();
        }
        if (failed(verifyVMIToVPTOInputTypes(op))) {
            return WalkResult::interrupt();
        }
        return WalkResult::advance();
    });
    return failure(result.wasInterrupted());
}

static std::optional<Value> materializeVPTOToVMI(OpBuilder& builder, Type resultType, ValueRange inputs, Location loc)
{
    if (!isVMIType(resultType)) {
        return std::nullopt;
    }
    return builder.create<VMIPackOp>(loc, resultType, inputs).getResult();
}

static std::optional<SmallVector<Value>> materializeVMIToVPTO(
    OpBuilder& builder, TypeRange resultTypes, Value input, Location loc)
{
    if (!isVMIType(input.getType())) {
        return std::nullopt;
    }
    auto unpackOp = builder.create<VMIUnpackOp>(loc, resultTypes, input);
    return SmallVector<Value>(unpackOp->getResults());
}

static StringRef getMaskGranularityForBits(int64_t bits)
{
    switch (bits) {
        case kElemBitWidthB8:
            return "b8";
        case kElemBitWidthB16:
            return "b16";
        case kElemBitWidthB32:
            return "b32";
        default:
            return "";
    }
}

static FailureOr<StringRef> getVMIMaskPhysicalGranularity(VMIMaskType type)
{
    FailureOr<int64_t> bits = mlir::pto::getVMIMaskPhysicalBitWidth(type);
    if (failed(bits)) {
        return failure();
    }
    return getMaskGranularityForBits(*bits);
}

/// A function-local array whose element is a logical vreg becomes one physical
/// array per physical vreg part, holding `!pto.vreg` elements. The scalar case
/// keeps the identity conversion.
static LogicalResult convertLogicalVRegArrayType(LocalArrayType type, SmallVectorImpl<Type>& results)
{
    auto elementType = cast<VMIVRegType>(type.getElementType());
    FailureOr<int64_t> arity = getVMIPhysicalArity(elementType);
    Type physicalElementType = getVMIPhysicalDataElementType(elementType);
    FailureOr<int64_t> lanesPerPart = getDataLanesPerPart(physicalElementType);
    if (failed(arity) || failed(lanesPerPart)) {
        return failure();
    }
    Type physicalPartType = VRegType::get(type.getContext(), *lanesPerPart, physicalElementType);
    for (int64_t i = 0; i < *arity; ++i) {
        results.push_back(LocalArrayType::get(type.getContext(), type.getShape(), physicalPartType));
    }
    return success();
}

class VMIToVPTOTypeConverter final : public OneToNTypeConverter {
public:
    VMIToVPTOTypeConverter()
    {
        addConversion([](Type type) { return type; });
        addConversion([](VMIVRegType type, SmallVectorImpl<Type>& results) -> LogicalResult {
            FailureOr<int64_t> arity = getVMIPhysicalArity(type);
            Type physicalElementType = getVMIPhysicalDataElementType(type);
            if (failed(arity)) {
                return failure();
            }
            FailureOr<int64_t> lanesPerPart = getDataLanesPerPart(physicalElementType);
            if (failed(lanesPerPart)) {
                return failure();
            }
            for (int64_t i = 0; i < *arity; ++i) {
                results.push_back(VRegType::get(type.getContext(), *lanesPerPart, physicalElementType));
            }
            return success();
        });
        addConversion([](VMIMaskType type, SmallVectorImpl<Type>& results) -> LogicalResult {
            FailureOr<int64_t> arity = getVMIPhysicalArity(type);
            FailureOr<StringRef> physicalGranularity = getVMIMaskPhysicalGranularity(type);
            bool invalidPhysicalType = failed(arity) || failed(physicalGranularity);
            if (invalidPhysicalType) {
                return failure();
            }
            for (int64_t i = 0; i < *arity; ++i) {
                results.push_back(MaskType::get(type.getContext(), *physicalGranularity));
            }
            return success();
        });
        addConversion([](LocalArrayType type, SmallVectorImpl<Type>& results) -> LogicalResult {
            if (!type.hasLogicalVRegElement()) {
                results.push_back(type);
                return success();
            }
            return convertLogicalVRegArrayType(type, results);
        });
        TypeConverter::addSourceMaterialization(materializeVPTOToVMI);
        TypeConverter::addArgumentMaterialization(materializeVPTOToVMI);
        OneToNTypeConverter::addTargetMaterialization(materializeVMIToVPTO);
    }
};

void replaceOpWithFlatConvertedValues(
    OneToNPatternRewriter& rewriter, Operation* op, ValueRange flatValues, TypeConverter& typeConverter)
{
    OneToNTypeMapping resultMapping(op->getResultTypes());
    auto& oneToNTypeConverter = static_cast<OneToNTypeConverter&>(typeConverter);
    LogicalResult converted = oneToNTypeConverter.computeTypeMapping(op->getResultTypes(), resultMapping);
    if (failed(converted)) {
        op->emitError() << "expected converted result types";
        return;
    }
    rewriter.replaceOp(op, flatValues, resultMapping);
}

SmallVector<Value> flattenOneToNOperands(ArrayRef<ValueRange> operands)
{
    SmallVector<Value> flat;
    for (ValueRange operand : operands) {
        llvm::append_range(flat, operand);
    }
    return flat;
}
