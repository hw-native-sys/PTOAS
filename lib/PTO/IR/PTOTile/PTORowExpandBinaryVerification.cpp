// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Included by PTO.cpp as part of the PTO IR implementation translation unit.

static bool rowExpandValidShapesMatch(ArrayRef<int64_t> lhs,
                                      ArrayRef<int64_t> rhs) {
  if (lhs.size() != rhs.size())
    return false;
  return llvm::all_of(llvm::zip(lhs, rhs), [](auto pair) {
    auto [left, right] = pair;
    return left == ShapedType::kDynamic || right == ShapedType::kDynamic ||
           left == right;
  });
}

// The full-sized operand is the one whose valid shape matches dst, with src0 taking
// precedence when both do (pto-isa's `src0eqdst`); the other operand is row-expanded.
static bool rowExpandSrc0IsFullSized(Type src0Ty, Type dstTy) {
  return rowExpandValidShapesMatch(getValidShapeVec(src0Ty), getValidShapeVec(dstTy));
}

static LogicalResult verifyTRowExpandImplicitTmpContract(
    Operation *op, Type src0Ty, Type src1Ty, Type dstTy, Type tmpTy,
    bool hasTmp, PTOArch targetArch) {
  if (!hasTmp || targetArch == PTOArch::A5) {
    return success();
  }

  if (classifyTRowExpandBinaryMode(src0Ty, src1Ty, dstTy) !=
      TRowExpandBinaryMode::Mode1ColMajorScalar) {
    return op->emitOpError(
        "expects A2/A3 tmp-form trowexpand to use mode 1 "
        "(ColMajor per-row scalar expanded operand)");
  }

  if (failed(verifyVecTileStorage(op, tmpTy, "tmp"))) {
    return failure();
  }
  if (getElemTy(tmpTy) != getElemTy(dstTy)) {
    return op->emitOpError("expects tmp and dst to have the same element type");
  }

  auto dstValid = getValidShapeVec(dstTy);
  if (dstValid.size() != mlir::pto::kValue2) {
      return op->emitOpError("expects dst to have rank-2 valid_shape");
  }
  int64_t minBytes = getTRowExpandTmpMinBytes(dstValid[0]);
  std::optional<int64_t> tmpBytes = getStaticTileCapacityBytes(tmpTy);
  if (!tmpBytes) {
    return op->emitOpError(
        "expects A2/A3 trowexpand tmp capacity to be statically known");
  }
  if (*tmpBytes < minBytes) {
    return op->emitOpError()
           << "expects A2/A3 trowexpand tmp capacity to be at least "
           << minBytes << " bytes, but got " << *tmpBytes << " bytes";
  }
  return success();
}

static LogicalResult verifyTRowExpandBinaryValidShapes(
    Operation *op, Type src0Ty, Type src1Ty, Type dstTy, Type elem,
    bool strictRowMajorExpandedCol) {
  // Either operand may be full-sized; the one whose valid shape matches dst must be
  // row-major, and the other operand is row-expanded.
  bool src0Full = rowExpandSrc0IsFullSized(src0Ty, dstTy);
  Type fullTy = src0Full ? src0Ty : src1Ty;
  Type expandedTy = src0Full ? src1Ty : src0Ty;
  if (failed(verifyTileBufSameValidShape(op, fullTy, dstTy,
                                         src0Full ? "src0" : "src1", "dst"))) {
    return failure();
  }
  if (!isRowMajorTileBuf(fullTy)) {
    return op->emitOpError(
        "expects the operand matching dst to use row-major layout");
  }
  auto expandedValid = getValidShapeVec(expandedTy);
  auto dstValid = getValidShapeVec(dstTy);
  if (expandedValid.size() != mlir::pto::kValue2 ||
      dstValid.size() != mlir::pto::kValue2) {
    return op->emitOpError(
        "expects the expanded operand and dst to have rank-2 valid_shape");
  }
  if (expandedValid[0] != ShapedType::kDynamic &&
      dstValid[0] != ShapedType::kDynamic &&
      expandedValid[0] != dstValid[0]) {
    return op->emitOpError(
        "expects the expanded operand's valid_shape[0] to equal dst valid_shape[0]");
  }
  bool expandedIsRowMajor = isRowMajorTileBuf(expandedTy);
  int64_t expectedCol =
      elem.isInteger(mlir::pto::kValue8)
          ? 32
          : ((elem.isF16() || elem.isBF16() || elem.isInteger(mlir::pto::kValue16))
                 ? 16
                 : 8);
  int64_t expandedCol = expandedValid[1];
  if (expandedIsRowMajor) {
    // Level-2 IR (e.g., tile_fusion tests) may spell a 1-column expanded operand
    // with the default row_major layout (!pto.tile_buf<vec, Mx1xT>). Preserve
    // trowexpandadd's strict 32/sizeof(dtype) rule while allowing valid_shape[1]==1
    // for mul/sub/div.
    if (expandedCol != ShapedType::kDynamic && expandedCol != expectedCol &&
        (strictRowMajorExpandedCol || expandedCol != 1)) {
      return op->emitOpError(
          strictRowMajorExpandedCol
              ? "expects a row-major expanded operand valid_shape[1] to be 32/sizeof(dtype)"
              : "expects a row-major expanded operand valid_shape[1] to be 1 or 32/sizeof(dtype)");
    }
  } else {
    if (expandedCol != ShapedType::kDynamic && expandedCol != 1) {
      return op->emitOpError(
          "expects a non-row-major expanded operand valid_shape[1] to be 1");
    }
  }
  return success();
}

mlir::LogicalResult mlir::pto::TRowExpandDivOp::verify() {
  auto verifyByArch = [this](PTOArch targetArch) -> LogicalResult {
    Type src0Ty = getSrc0().getType();
    Type src1Ty = getSrc1().getType();
    Type dstTy = getDst().getType();
    FailureOr<Type> elemOr = verifyTRowExpandBinaryCore(
        *this, src0Ty, src1Ty, dstTy, getTmp() ? getTmp().getType() : Type{},
        static_cast<bool>(getTmp()));
    if (failed(elemOr)) {
      return failure();
    }
    Type elem = *elemOr;
    auto intElem = dyn_cast<IntegerType>(elem);
    bool supported =
        elem.isF16() || elem.isF32() || (targetArch == PTOArch::A5 && elem.isBF16()) ||
        (targetArch == PTOArch::A5 && intElem && intElem.isUnsigned() &&
         (elem.isInteger(mlir::pto::kValue8) || elem.isInteger(mlir::pto::kValue16) ||
          elem.isInteger(mlir::pto::kValue32)));
    if (!supported) {
      if (targetArch == PTOArch::A5) {
        return emitOpError(
            "expects A5 trowexpanddiv element type to be ui8/ui16/ui32/f16/bf16/f32");
      }
      return emitOpError("expects element type to be f16 or f32");
    }
    if (failed(verifyTRowExpandBinaryValidShapes(
            getOperation(), src0Ty, src1Ty, dstTy, elem,
            /*strictRowMajorExpandedCol=*/false))) {
      return failure();
    }
    if (failed(verifyTRowExpandImplicitTmpContract(
            getOperation(), src0Ty, src1Ty, dstTy,
            getTmp() ? getTmp().getType() : Type{}, static_cast<bool>(getTmp()),
            targetArch))) {
      return failure();
    }
    return mlir::success();
  };
  auto verifyA2A3 = [&verifyByArch]() -> LogicalResult { return verifyByArch(PTOArch::A3); };
  auto verifyA5 = [&verifyByArch]() -> LogicalResult { return verifyByArch(PTOArch::A5); };
  return dispatchVerifierByArch(getOperation(), verifyA2A3, verifyA5);
}


static LogicalResult verifyTRowExpandMulSub(
    Operation *op, Type src0Ty, Type src1Ty, Type dstTy, Value tmp,
    PTOArch targetArch, StringRef opName) {
  Type tmpTy = tmp ? tmp.getType() : Type{};
  auto elem = verifyTRowExpandBinaryCore(op, src0Ty, src1Ty, dstTy, tmpTy,
                                        static_cast<bool>(tmp));
  if (failed(elem))
    return failure();
  bool supported = elem->isF16() || elem->isF32() ||
                   (targetArch == PTOArch::A5 && elem->isBF16()) ||
                   elem->isInteger(mlir::pto::kValue16) ||
                   elem->isInteger(mlir::pto::kValue32) ||
                   (targetArch == PTOArch::A5 && elem->isInteger(mlir::pto::kValue8));
  if (!supported)
    return op->emitOpError()
           << "expects " << (targetArch == PTOArch::A5 ? "A5 " : "A2/A3 ")
           << opName
           << (targetArch == PTOArch::A5
                   ? " element type to be i8/i16/i32/f16/f32"
                   : " element type to be i16/i32/f16/f32");
  if (failed(verifyTRowExpandBinaryValidShapes(
          op, src0Ty, src1Ty, dstTy, *elem,
          /*strictRowMajorExpandedCol=*/false)))
    return failure();
  return verifyTRowExpandImplicitTmpContract(
      op, src0Ty, src1Ty, dstTy, tmpTy, static_cast<bool>(tmp), targetArch);
}

mlir::LogicalResult mlir::pto::TRowExpandMulOp::verify() {
  auto verifyByArch = [this](PTOArch arch) {
    return verifyTRowExpandMulSub(
        getOperation(), getSrc0().getType(), getSrc1().getType(),
        getDst().getType(), getTmp(), arch, "trowexpandmul");
  };
  auto verifyA2A3 = [&verifyByArch]() -> LogicalResult { return verifyByArch(PTOArch::A3); };
  auto verifyA5 = [&verifyByArch]() -> LogicalResult { return verifyByArch(PTOArch::A5); };
  return dispatchVerifierByArch(getOperation(), verifyA2A3, verifyA5);
}


mlir::LogicalResult mlir::pto::TRowExpandSubOp::verify() {
  auto verifyByArch = [this](PTOArch arch) {
    return verifyTRowExpandMulSub(
        getOperation(), getSrc0().getType(), getSrc1().getType(),
        getDst().getType(), getTmp(), arch, "trowexpandsub");
  };
  auto verifyA2A3 = [&verifyByArch]() -> LogicalResult { return verifyByArch(PTOArch::A3); };
  auto verifyA5 = [&verifyByArch]() -> LogicalResult { return verifyByArch(PTOArch::A5); };
  return dispatchVerifierByArch(getOperation(), verifyA2A3, verifyA5);
}

static FailureOr<Type> verifyTRowExpandAddCore(TRowExpandAddOp op,
                                               PTOArch targetArch) {
  Type src0Ty = op.getSrc0().getType();
  Type src1Ty = op.getSrc1().getType();
  Type dstTy = op.getDst().getType();
  FailureOr<Type> elemOr = verifyTRowExpandBinaryCore(
      op, src0Ty, src1Ty, dstTy, op.getTmp() ? op.getTmp().getType() : Type{},
      static_cast<bool>(op.getTmp()));
  if (failed(elemOr)) {
    return failure();
  }
  Type elem = *elemOr;
  bool supported = elem.isF16() || elem.isF32() ||
                   (targetArch == PTOArch::A5 && elem.isBF16()) ||
                   elem.isInteger(mlir::pto::kValue16) ||
                   elem.isInteger(mlir::pto::kValue32) ||
                   (targetArch == PTOArch::A5 && elem.isInteger(mlir::pto::kValue8));
  if (!supported) {
    if (targetArch == PTOArch::A5) {
      return op.emitOpError(
          "expects A5 trowexpandadd element type to be i8/i16/i32/f16/f32");
    }
    return op.emitOpError(
        "expects A2/A3 trowexpandadd element type to be i16/i32/f16/f32");
  }
  if (failed(verifyTRowExpandBinaryValidShapes(
          op.getOperation(), src0Ty, src1Ty, dstTy, elem,
          /*strictRowMajorExpandedCol=*/true))) {
    return failure();
  }
  return elem;
}

static LogicalResult verifyTRowExpandAddByArch(TRowExpandAddOp op,
                                               PTOArch targetArch) {
  FailureOr<Type> elemOr = verifyTRowExpandAddCore(op, targetArch);
  if (failed(elemOr)) {
    return failure();
  }
  return verifyTRowExpandImplicitTmpContract(
      op.getOperation(), op.getSrc0().getType(), op.getSrc1().getType(),
      op.getDst().getType(), op.getTmp() ? op.getTmp().getType() : Type{},
      static_cast<bool>(op.getTmp()), targetArch);
}

mlir::LogicalResult mlir::pto::TRowExpandAddOp::verify() {
  auto verifyA2A3 = [this]() -> LogicalResult {
    return verifyTRowExpandAddByArch(*this, PTOArch::A3);
  };
  auto verifyA5 = [this]() -> LogicalResult {
    return verifyTRowExpandAddByArch(*this, PTOArch::A5);
  };
  return dispatchVerifierByArch(getOperation(), verifyA2A3, verifyA5);
}

static FailureOr<Type> verifyTRowExpandReduceTypes(
    Operation *op, Type src0Ty, Type src1Ty, Type dstTy, Type tmpTy,
    bool hasTmp, PTOArch targetArch, StringRef opName, bool allowIntegerTypes) {
  if (failed(verifyTileBufCommon(op, src0Ty, "src0")) ||
      failed(verifyTileBufCommon(op, src1Ty, "src1")) ||
      failed(verifyTileBufCommon(op, dstTy, "dst")) ||
      (hasTmp && failed(verifyTileBufCommon(op, tmpTy, "tmp"))))
    return failure();
  if (hasTmp && getElemTy(tmpTy) != getElemTy(dstTy)) {
    op->emitOpError("expects tmp and dst to have the same element type");
    return failure();
  }
  Type elem = getElemTy(dstTy);
  if (!elem || getElemTy(src0Ty) != elem || getElemTy(src1Ty) != elem) {
    op->emitOpError(
        "expects src0, src1, and dst to have the same element type");
    return failure();
  }
  bool supported = elem.isF16() || elem.isF32() ||
                   (targetArch == PTOArch::A5 && allowIntegerTypes && elem.isBF16()) ||
                   (allowIntegerTypes &&
                    (elem.isInteger(mlir::pto::kValue16) || elem.isInteger(mlir::pto::kValue32) ||
                     (targetArch == PTOArch::A5 && elem.isInteger(mlir::pto::kValue8))));
  if (supported)
    return elem;
  if (!allowIntegerTypes)
    op->emitOpError() << "expects " << opName
                      << " element type to be f16 or f32";
  else if (targetArch == PTOArch::A5)
    op->emitOpError() << "expects A5 " << opName
                      << " element type to be i8/i16/i32/f16/f32";
  else
    op->emitOpError() << "expects A2/A3 " << opName
                      << " element type to be i16/i32/f16/f32";
  return failure();
}
