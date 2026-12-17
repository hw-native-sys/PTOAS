// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Included by PTO.cpp as part of the PTO IR implementation translation unit.

  Type e0 = getElemTy(t0);
  Type e1 = getElemTy(t1);
  Type ed = getElemTy(td);
  if (!e0 || !e1 || !ed) {
    return op->emitOpError("failed to get element type for src0/src1/dst");
  }

  if (failed(verifyTColExpandElementTypes(op, e0, e1, ed, targetArch,
                                         opName, allowIntegerTypes)))
    return failure();

  auto valid0 = getEffectiveColExpandValidShape(src0, op);
  auto valid1 = getEffectiveColExpandValidShape(src1, op);
  auto validD = getEffectiveColExpandValidShape(dst, op);
  // Either operand may be full-sized; the one matching dst is (src0 takes precedence),
  // and the other operand carries the single row broadcast down the columns.
  bool src0MatchesDst =
      getShapeVec(t0) == getShapeVec(td) && colExpandValidShapesMatch(valid0, validD);
  bool src1MatchesDst =
      getShapeVec(t1) == getShapeVec(td) && colExpandValidShapesMatch(valid1, validD);
  bool src0IsFullSized = src0MatchesDst || !src1MatchesDst;
  Type fullTy = src0IsFullSized ? t0 : t1;
  ArrayRef<int64_t> fullValid = src0IsFullSized ? valid0 : valid1;
  ArrayRef<int64_t> expandedValid = src0IsFullSized ? valid1 : valid0;
  if (getShapeVec(fullTy) != getShapeVec(td)) {
    return op->emitOpError("expects the operand matching dst to have dst's shape");
  }
  if (!colExpandValidShapesMatch(fullValid, validD)) {
    return op->emitOpError() << "expects " << (src0IsFullSized ? "src0" : "src1")
                             << " and dst to have the same valid_shape";
  }

  if (failed(verifyTColExpandRowMajor(op, t0, "src0")) ||
      failed(verifyTColExpandRowMajor(op, t1, "src1")) ||
      failed(verifyTColExpandRowMajor(op, td, "dst"))) {
    return failure();
  }

  return verifyTColExpandValidColumn(op, expandedValid, validD);
}

// Defined later in the same PTO.cpp translation unit.  Column expand is
// included before that definition, so declare the shared A5 division boundary
// here instead of duplicating the selector table.
static LogicalResult verifyA5TileDivPrecision(Operation* op, Type elem, mlir::pto::DivPrecision precision);

LogicalResult pto::TColExpandMulOp::verify() {
  PTOArch arch = getTargetArch(getOperation());
  return verifyTColExpandBinaryLikeOp(getOperation(), getSrc0(),
                                      getSrc1(), getDst(),
                                      arch, "tcolexpandmul",
                                      true); // allowIntegerTypes = true
}
LogicalResult pto::TColExpandAddOp::verify() {
  PTOArch arch = getTargetArch(getOperation());
  return verifyTColExpandBinaryLikeOp(getOperation(), getSrc0(),
                                      getSrc1(), getDst(),
                                      arch, "tcolexpandadd",
                                      true); // allowIntegerTypes = true
}
LogicalResult pto::TColExpandDivOp::verify() {
    auto verifyByArch = [this](PTOArch targetArch) -> LogicalResult {
        bool allowIntegerTypes = (targetArch == PTOArch::A5);
        if (failed(verifyTColExpandBinaryLikeOp(
            getOperation(), getSrc0(), getSrc1(), getDst(), targetArch,
            "tcolexpanddiv", allowIntegerTypes))) {
            return failure();
        }
        if (targetArch != PTOArch::A5) {
            return success();
        }
        return verifyA5TileDivPrecision(getOperation(), getElemTy(getDst().getType()), getPrecisionType());
    };
    auto verifyA2A3 = [&verifyByArch]() -> LogicalResult { return verifyByArch(PTOArch::A3); };
    auto verifyA5 = [&verifyByArch]() -> LogicalResult { return verifyByArch(PTOArch::A5); };
    return dispatchVerifierByArch(getOperation(), verifyA2A3, verifyA5);
}
LogicalResult pto::TColExpandSubOp::verify() {
  PTOArch arch = getTargetArch(getOperation());
  return verifyTColExpandBinaryLikeOp(getOperation(), getSrc0(),
                                      getSrc1(), getDst(),
                                      arch, "tcolexpandsub",
                                      true); // allowIntegerTypes = true
}
LogicalResult pto::TColExpandExpdifOp::verify() {
  PTOArch arch = getTargetArch(getOperation());
  return verifyTColExpandBinaryLikeOp(getOperation(), getSrc0(),
                                      getSrc1(), getDst(),
                                      arch, "tcolexpandexpdif",
                                      false); // allowIntegerTypes = false
}
LogicalResult pto::TColExpandMaxOp::verify() {
  PTOArch arch = getTargetArch(getOperation());
  return verifyTColExpandBinaryLikeOp(getOperation(), getSrc0(),
                                      getSrc1(), getDst(),
                                      arch, "tcolexpandmax",
                                      true); // allowIntegerTypes = true
}
LogicalResult pto::TColExpandMinOp::verify() {
  PTOArch arch = getTargetArch(getOperation());
  return verifyTColExpandBinaryLikeOp(getOperation(), getSrc0(),
                                      getSrc1(), getDst(),
                                      arch, "tcolexpandmin",
                                      true); // allowIntegerTypes = true
}
LogicalResult pto::TColMaxOp::verify() {
  return verifyTColReductionOpWithArchDispatch(
      getOperation(), getSrc().getType(), getDst().getType(),
      /*requireNonZeroSrcOnA2A3=*/false, /*requireNonZeroSrcOnA5=*/true,
      /*allowInt8OnA5=*/true, /*allowBf16OnA5=*/true,
      "expects A2/A3 tcolmax element type to be f16/f32/i16/i32",
      "expects A5 tcolmax element type to be i8/i16/i32/f16/bf16/f32");
}

static LogicalResult verifyTColArgReductionOp(Operation *op, Type srcTy,
                                              Value tmp, Type dstIdxTy,
                                              Type dstValTy,
                                              bool indexOnly) {
  if (!tmp)
    return verifyTColArgReductionNoTmp(op, srcTy, dstIdxTy, dstValTy,
                                       indexOnly);
  auto verifyA2A3 = [op, srcTy, tmp, dstIdxTy, dstValTy, indexOnly]() {
    return verifyTColArgReductionOpA2A3(op, srcTy, tmp.getType(), dstIdxTy,
                                        dstValTy, indexOnly);
  };
  auto verifyA5 = [op, srcTy, tmp, dstIdxTy, dstValTy, indexOnly]() {
    return verifyTColArgReductionOpA5(op, srcTy, tmp.getType(), dstIdxTy,
                                      dstValTy, indexOnly);
  };
  return dispatchVerifierByArch(op, verifyA2A3, verifyA5);
}

LogicalResult pto::TColArgMaxOp::verify() {
  Value dstVal = getDstVal();
  return verifyTColArgReductionOp(getOperation(), getSrc().getType(), getTmp(),
                                  getDstIdx().getType(),
                                  dstVal ? dstVal.getType() : Type(), !dstVal);
}

LogicalResult pto::TColMinOp::verify() {
  return verifyTColReductionOpWithArchDispatch(
      getOperation(), getSrc().getType(), getDst().getType(),
      /*requireNonZeroSrcOnA2A3=*/false, /*requireNonZeroSrcOnA5=*/true,
      /*allowInt8OnA5=*/true, /*allowBf16OnA5=*/true,
      "expects A2/A3 tcolmin element type to be f16/f32/i16/i32",
      "expects A5 tcolmin element type to be i8/i16/i32/f16/bf16/f32");
}

LogicalResult pto::TColArgMinOp::verify() {
  Value dstVal = getDstVal();
  return verifyTColArgReductionOp(getOperation(), getSrc().getType(), getTmp(),
                                  getDstIdx().getType(),
                                  dstVal ? dstVal.getType() : Type(), !dstVal);
}

static ParseResult resolveRequiredOperand(
    OpAsmParser &parser, OperationState &result,
    OpAsmParser::UnresolvedOperand operand, Type type) {
  return parser.resolveOperand(operand, type, result.operands);
}

static ParseResult resolveOptionalOperand(
    OpAsmParser &parser, OperationState &result,
    OpAsmParser::UnresolvedOperand operand, Type type, bool present) {
  return present ? resolveRequiredOperand(parser, result, operand, type)
                 : success();
}

static ParseResult resolveOptionalTmpOperands(
    OpAsmParser &parser, OperationState &result,
    OpAsmParser::UnresolvedOperand src, Type srcTy,
    OpAsmParser::UnresolvedOperand tmp, Type tmpTy,
    OpAsmParser::UnresolvedOperand dst, Type dstTy, bool hasTmp) {
  if (failed(resolveRequiredOperand(parser, result, src, srcTy)) ||
      failed(resolveOptionalOperand(parser, result, tmp, tmpTy, hasTmp)))
    return failure();
  return resolveRequiredOperand(parser, result, dst, dstTy);
}

static ParseResult parseTColSumInputs(
    OpAsmParser &parser, OperationState &result,
    OpAsmParser::UnresolvedOperand &src, Type &srcTy,
    OpAsmParser::UnresolvedOperand &tmp, Type &tmpTy, bool &hasTmp) {
  if (parser.parseKeyword("ins") || parser.parseLParen() ||
      parser.parseOperand(src))
    return failure();
  hasTmp = succeeded(parser.parseOptionalComma());
  if (!hasTmp)
    return parser.parseColonType(srcTy) || parser.parseRParen() ? failure()
                                                                : success();
  if (parser.parseOperand(tmp) ||
      parser.parseOptionalAttrDict(result.attributes) ||
      parser.parseColonType(srcTy) || parser.parseComma() ||
      parser.parseType(tmpTy) || parser.parseRParen())
    return failure();
  return success();
}

static ParseResult parseTColSumOutput(
    OpAsmParser &parser, OpAsmParser::UnresolvedOperand &dst, Type &dstTy) {
  if (parser.parseKeyword("outs") || parser.parseLParen() ||
      parser.parseOperand(dst) || parser.parseColonType(dstTy) ||
      parser.parseRParen())
    return failure();
  return success();
}

ParseResult mlir::pto::TColSumOp::parse(OpAsmParser &parser, OperationState &result) {
  OpAsmParser::UnresolvedOperand src;
  OpAsmParser::UnresolvedOperand tmp;
  OpAsmParser::UnresolvedOperand dst;
  Type srcTy, tmpTy, dstTy;
  bool hasTmp = false;

  if (failed(parseTColSumInputs(parser, result, src, srcTy, tmp, tmpTy,
                                hasTmp)) ||
      failed(parseTColSumOutput(parser, dst, dstTy))) {
    return failure();
  }

  // Parse any remaining attributes (for format 1)
  if (!hasTmp && parser.parseOptionalAttrDict(result.attributes))
    return failure();

  return resolveOptionalTmpOperands(parser, result, src, srcTy, tmp, tmpTy,
                                    dst, dstTy, hasTmp);
}

void mlir::pto::TColSumOp::print(OpAsmPrinter &p) {
  // isBinary defaults to false, so !getIsBinary() means "absent or false" --
  // the only states whose attribute can be elided without changing semantics.
  SmallVector<StringRef, mlir::pto::kValue2> elidedAttrs = {"operandSegmentSizes"};
  if (!getIsBinary()) {
    elidedAttrs.push_back("isBinary");
  }
  if (getTmp()) {
    // Format 2: ins(%src, %tmp {isBinary = ...}: type, type) outs(%dst : type)
    p << " ins(" << getSrc() << ", " << getTmp();
    p.printOptionalAttrDict((*this)->getAttrs(), elidedAttrs);
    p << " : " << getSrc().getType() << ", " << getTmp().getType() << ")";
  } else {
    // Format 1: ins(%src : type) outs(%dst : type) {isBinary = ...}
    p << " ins(" << getSrc() << " : " << getSrc().getType() << ")";
  }

  p << " outs(" << getDst() << " : " << getDst().getType() << ")";

  if (!getTmp()) {
    p.printOptionalAttrDict((*this)->getAttrs(), elidedAttrs);
  }
}

static LogicalResult verifyTColSumTmp(TColSumOp op, Type srcTy, Type dstTy) {
  if (!op.getTmp()) {
    return success();
  }
  Type tmpTy = op.getTmp().getType();
  if (failed(verifyNDStyleVecTile(op, tmpTy, "tmp"))) {
    return failure();
  }
  if (getElemTy(srcTy) != getElemTy(dstTy) ||
      getElemTy(srcTy) != getElemTy(tmpTy)) {
    return op.emitOpError("expects src/tmp/dst element types to match");
  }
  if (failed(verifyTColSumTmpStride(op, srcTy, tmpTy, op.getIsBinary()))) {
    return failure();
  }
  if (!op.getIsBinary()) {
    return success();
  }
  auto srcValid = getValidShapeVec(srcTy);
  auto elemBytes = getElemByteSize(getElemTy(srcTy));
  if (srcValid.size() != mlir::pto::kValue2 || srcValid[0] == ShapedType::kDynamic ||
      srcValid[1] == ShapedType::kDynamic || elemBytes == 0) {
      return op.emitOpError("expects static src valid_shape and element size to verify tcolsum tmp");
  }
  uint64_t requiredBytes =
      static_cast<uint64_t>(ceilDivInt64(srcValid[0], 2)) *
      static_cast<uint64_t>(srcValid[1]) * elemBytes;
  return verifyTmpCapacityAtLeast(op, tmpTy, requiredBytes);
}
