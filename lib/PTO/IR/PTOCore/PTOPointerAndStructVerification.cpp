// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Included by PTO.cpp as part of the PTO IR implementation translation unit.

LogicalResult mlir::pto::AddPtrOp::verify()
{
    Value ptr = getOperation()->getOperand(0);
    Value result = getOperation()->getResult(0);

    auto ptrTy = dyn_cast<mlir::pto::PtrType>(ptr.getType());
    if (!ptrTy) {
        return emitOpError("ptr operand must be !pto.ptr<...>");
    }

    auto resTy = dyn_cast<mlir::pto::PtrType>(result.getType());
    if (!resTy) {
        return emitOpError("result must be !pto.ptr<...>");
    }

    if (ptrTy != resTy) {
        return emitOpError("result type must match ptr operand type");
    }

    return success();
}

LogicalResult mlir::pto::LocalArrayGetOp::verify()
{
    auto arrayTy = getArray().getType();
    int64_t rank = arrayTy.getRank();
    int64_t numIdx = static_cast<int64_t>(getIndices().size());
    if (numIdx != rank) {
        return emitOpError() << "expects " << rank << " indices for !pto.local_array of rank " << rank << ", got "
                             << numIdx;
    }
    if (getResult().getType() != arrayTy.getElementType()) {
        return emitOpError() << "result type " << getResult().getType() << " does not match array element type "
                             << arrayTy.getElementType();
    }
    return success();
}

LogicalResult mlir::pto::LocalArraySetOp::verify()
{
    auto arrayTy = getArray().getType();
    int64_t rank = arrayTy.getRank();
    int64_t numIdx = static_cast<int64_t>(getIndices().size());
    if (numIdx != rank) {
        return emitOpError() << "expects " << rank << " indices for !pto.local_array of rank " << rank << ", got "
                             << numIdx;
    }
    if (getValue().getType() != arrayTy.getElementType()) {
        return emitOpError() << "value type " << getValue().getType() << " does not match array element type "
                             << arrayTy.getElementType();
    }
    return success();
}

// Resolve the field type reached by following a constant `path` of field
// indices from `root`, descending through nested structs. Emits an actionable
// op error and returns failure on an empty path, an out-of-range index, or a
// descent into a non-struct field. On success writes the terminal field type to
// `fieldTyOut`.
static LogicalResult walkStructPath(
    Operation* op, mlir::pto::StructType root, llvm::ArrayRef<int64_t> path, Type& fieldTyOut)
{
    if (path.empty()) {
        return op->emitOpError() << "struct path must have at least one index";
    }
    Type cur = root;
    for (auto [depth, idx] : llvm::enumerate(path)) {
        auto st = dyn_cast<mlir::pto::StructType>(cur);
        if (!st) {
            return op->emitOpError() << "struct path index " << depth << " descends into non-struct field of type "
                                     << cur;
        }
        if (idx < 0 || idx >= static_cast<int64_t>(st.getNumFields())) {
            return op->emitOpError() << "struct path index " << depth << " (" << idx << ") is out of range for " << st
                                     << " with " << st.getNumFields() << " field(s)";
        }
        cur = st.getFieldType(static_cast<unsigned>(idx));
    }
    fieldTyOut = cur;
    return success();
}

// The declared struct is stack storage owned by the enclosing scope, and the
// value lowers to a pointer to that storage. Letting it reach a terminator
// would publish that address outside the owning scope: `return %s` hands the
// caller a pointer into a dead frame, and `scf.yield %s` carries it out of the
// region that owns it. Both are rejected here rather than emitted as C++ that
// looks fine and is undefined at run time.
LogicalResult mlir::pto::DeclareStructOp::verify()
{
    for (Operation* user : getResult().getUsers()) {
        if (!user->hasTrait<mlir::OpTrait::IsTerminator>()) {
            continue;
        }
        return emitOpError() << "stack-local struct must not escape the scope that declares it, "
                                "but its value is passed to '"
                             << user->getName()
                             << "', which would expose the address of storage that is about to "
                                "die; declare the struct in the outer scope and mutate it from "
                                "the nested region instead (pto.struct_set mutates in place, "
                                "so a struct never needs to be returned or yielded)";
    }
    return success();
}

// Both accessors bottom out at a scalar. A path ending on a nested !pto.struct
// is rejected: the member chain lowers to `emitc.member`, which yields an
// lvalue, and handing a whole aggregate back as an SSA value would mean copying
// it out of the struct — so reaching into a nested struct is spelled as a longer
// path instead.
static LogicalResult verifyStructLeafIsScalar(Operation* op, Type fieldTy)
{
    if (!fieldTy.isIntOrFloat()) {
        return op->emitOpError() << "struct path must end at a scalar field, but ends at " << fieldTy
                                 << "; extend the path to reach a scalar inside it";
    }
    return success();
}

template <typename PathRange>
static LogicalResult verifyStructAccess(Operation* op, PathRange path, Type valueType, StringRef valueLabel)
{
    Type fieldTy;
    const auto structType = cast<mlir::pto::StructType>(op->getOperand(0).getType());
    const bool pathUnresolved =
        failed(walkStructPath(op, structType, path, fieldTy)) || failed(verifyStructLeafIsScalar(op, fieldTy));
    if (pathUnresolved) {
        return failure();
    }
    if (valueType != fieldTy) {
        return op->emitOpError() << valueLabel << " type " << valueType << " does not match field type " << fieldTy
                                 << " at the given path";
    }
    return success();
}

LogicalResult mlir::pto::StructGetOp::verify()
{
    return verifyStructAccess(getOperation(), getPath(), getValue().getType(), "result");
}

LogicalResult mlir::pto::StructSetOp::verify()
{
    return verifyStructAccess(getOperation(), getPath(), getValue().getType(), "value");
}

static bool isSignlessI64AddressType(Type type)
{
    auto integer = dyn_cast<IntegerType>(type);
    return integer && integer.getWidth() == mlir::pto::kValue64 && integer.isSignless();
}

static LogicalResult verifyCastPtrKindSurface(Operation* op, Type inputType, Type resultType)
{
    bool inputIsInteger = isa<IntegerType>(inputType);
    bool resultIsInteger = isa<IntegerType>(resultType);

    const bool inputKindSupported = isa<mlir::pto::PtrType, mlir::BaseMemRefType>(inputType) || inputIsInteger;
    const bool resultKindSupported = isa<mlir::pto::PtrType>(resultType) || resultIsInteger;

    if (!inputKindSupported) {
        return op->emitOpError("input must be an integer, memref, or !pto.ptr<...>");
    }
    if (!resultKindSupported) {
        return op->emitOpError("result must be an integer or !pto.ptr<...>");
    }
    if (inputIsInteger && resultIsInteger) {
        return op->emitOpError("integer-to-integer cast is not a ptr cast");
    }
    if (inputIsInteger && !isSignlessI64AddressType(inputType)) {
        return op->emitOpError("integer address input must be signless i64");
    }
    if (resultIsInteger && !isSignlessI64AddressType(resultType)) {
        return op->emitOpError("integer address result must be signless i64");
    }
    return success();
}

static LogicalResult verifyCastPtrElementTypes(Operation* op, Type inputType, Type resultType)
{
    auto inputPtrType = dyn_cast<mlir::pto::PtrType>(inputType);
    auto resultPtrType = dyn_cast<mlir::pto::PtrType>(resultType);

    if (inputPtrType && !isSupportedPTOPointerElementType(inputPtrType.getElementType())) {
        return op->emitOpError("input pointer element type is not supported by PTO: ") << inputPtrType.getElementType();
    }
    if (resultPtrType && !isSupportedPTOPointerElementType(resultPtrType.getElementType())) {
        return op->emitOpError("result pointer element type is not supported by PTO: ")
               << resultPtrType.getElementType();
    }
    return success();
}

static LogicalResult verifyCastPtrMemorySpaces(Operation* op, Type inputType, Type resultType)
{
    auto inputPtrType = dyn_cast<mlir::pto::PtrType>(inputType);
    auto resultPtrType = dyn_cast<mlir::pto::PtrType>(resultType);
    auto inputMemRefType = dyn_cast<mlir::BaseMemRefType>(inputType);

    if (inputMemRefType && isa<IntegerType>(resultType)) {
        return op->emitOpError("memref-to-integer cast is unsupported");
    }

    if (inputMemRefType && resultPtrType) {
        auto memrefSpace = dyn_cast_or_null<mlir::pto::AddressSpaceAttr>(inputMemRefType.getMemorySpace());
        auto resultSpace = resultPtrType.getMemorySpace();
        if (memrefSpace && memrefSpace != resultSpace) {
            return op->emitOpError("memref-to-ptr cast must stay within the same PTO memory space");
        }
    }

    if (inputPtrType && resultPtrType && inputPtrType.getMemorySpace() != resultPtrType.getMemorySpace()) {
        return op->emitOpError("ptr-to-ptr cast must stay within the same PTO memory space");
    }
    return success();
}

LogicalResult mlir::pto::CastPtrOp::verify()
{
    // The alignment fact used to be spelled as a `pto.alignment` attribute on
    // the cast. That spelling is retired: a conversion does not change the
    // address, so the fact belongs to the value and is stated by
    // `pto.assume_divisible`. Reject the stale spelling loudly instead of
    // ignoring it, otherwise a producer would believe it stated a fact that
    // nothing reads.
    if (getOperation()->hasAttr("pto.alignment")) {
        return emitOpError() << "pto.alignment was retired; state the fact with "
                                "pto.assume_divisible %p, N : <type> instead";
    }
    Type inputType = getInput().getType();
    Type resultType = getResult().getType();
    if (failed(verifyCastPtrKindSurface(getOperation(), inputType, resultType))) {
        return failure();
    }
    if (failed(verifyCastPtrElementTypes(getOperation(), inputType, resultType))) {
        return failure();
    }
    if (failed(verifyCastPtrMemorySpaces(getOperation(), inputType, resultType))) {
        return failure();
    }
    return success();
}

// `pto.assume_divisible` is printed as `%value, N : type(%value)`: the divisor
// is a bare integer (the attr-dict form would print the redundant `: i64`
// suffix), the op name supplies the rest. The result type is the value type,
// which `SameOperandsAndResultType` also enforces.
ParseResult mlir::pto::AssumeDivisibleOp::parse(OpAsmParser& parser, OperationState& result)
{
    OpAsmParser::UnresolvedOperand value;
    int64_t divisor = 0;
    Type valueType;
    if (failed(parser.parseOperand(value))) {
        return failure();
    }
    if (failed(parser.parseComma())) {
        return failure();
    }
    if (failed(parser.parseInteger(divisor))) {
        return failure();
    }
    if (failed(parser.parseOptionalAttrDict(result.attributes))) {
        return failure();
    }
    if (failed(parser.parseColonType(valueType))) {
        return failure();
    }
    if (parser.resolveOperand(value, valueType, result.operands)) {
        return failure();
    }
    // The bare integer is authoritative: overwrite a same-named key so the
    // op never carries two divisors.
    result.attributes.set("divisor", parser.getBuilder().getI64IntegerAttr(divisor));
    result.addTypes(valueType);
    return success();
}

void mlir::pto::AssumeDivisibleOp::print(OpAsmPrinter& printer)
{
    printer << " " << getValue() << ", " << getDivisorAttr().getInt();
    // The divisor is printed explicitly above, so drop it from the attr dict.
    printer.printOptionalAttrDict((*this)->getAttrs(), {"divisor"});
    printer << " : " << getValue().getType();
}

// `pto.assume_divisible` is the single divisibility/alignment fact channel. It is
// value-attached, so the verifier owns two things: the divisor is a strictly
// positive i64 (as the ODS I64Attr requires) and the value is a pointer or an
// integer address value. `SameOperandsAndResultType` ties the result to the
// value type for the assembly form; the explicit check below keeps the
// diagnostic actionable on the generic form too. A false assertion is undefined
// behaviour, exactly like an alignment attribute on llvm.assume.
LogicalResult mlir::pto::AssumeDivisibleOp::verify()
{
    // The generated I64Attr accessor is unsigned; use the attribute's signed
    // value so a negative divisor is reported instead of wrapping.
    int64_t divisor = getDivisorAttr().getInt();
    if (divisor <= 0) {
        return emitOpError() << "divisor must be a strictly positive i64, got " << divisor;
    }
    Type valueType = getValue().getType();
    bool isPtrOrMemRef = isa<mlir::pto::PtrType, mlir::BaseMemRefType>(valueType);
    bool isIntegerAddress = valueType.isSignlessInteger() || valueType.isIndex();
    if (!isPtrOrMemRef && !isIntegerAddress) {
        return emitOpError() << "value must be a !pto.ptr<...>, a memref, or an "
                                "integer address value, got "
                             << valueType;
    }
    // The result type is the value type by construction (the assembly form infers
    // it and SameOperandsAndResultType enforces it on the generic form).
    return success();
}

void PTODialect::initialize()
{
    addTypes<
#define GET_TYPEDEF_LIST
#include "PTO/IR/PTOTypeDefs.cpp.inc"
        >();

    addOperations<
#define GET_OP_LIST
#include "PTO/IR/PTOOps.cpp.inc"
        >();

    addAttributes<
#define GET_ATTRDEF_LIST
#include "PTO/IR/PTOAttrs.cpp.inc"
        >();

    addInterfaces<PTOInlinerInterface>();
}
