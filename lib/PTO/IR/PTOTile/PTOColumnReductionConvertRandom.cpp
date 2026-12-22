// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Included by PTO.cpp as part of the PTO IR implementation translation unit.

static LogicalResult verifyTColSumArch(TColSumOp op, bool isA5) {
  Type srcTy = op.getSrc().getType();
  Type dstTy = op.getDst().getType();
  if (failed(verifyNDStyleVecTile(op, srcTy, "src")) ||
      failed(verifyNDStyleVecTile(op, dstTy, "dst"))) {
    return failure();
  }
  // tmp is legal with any isBinary value: per the pto-isa TCOLSUM contract a
  // false isBinary accepts tmp without actively using it, and an absent
  // attribute defaults to false (DefaultValuedOptionalAttr). Only the
  // binary-tree capacity checks in verifyTColSumTmp are isBinary-gated, so
  // both textual spellings -- explicit false and elided/absent -- verify and
  // round-trip identically.
  if (failed(verifyTColSumTmp(op, srcTy, dstTy))) {
    return failure();
  }
  if (getElemTy(srcTy) != getElemTy(dstTy)) {
    return op.emitOpError("expects src/dst element types to match");
  }
  if (failed(verifyColReductionValidRegion(op, srcTy, dstTy,
                                           /*requireNonZeroSrc=*/isA5))) {
    return failure();
  }
  Type elem = getElemTy(srcTy);
  bool supported = elem.isF16() || elem.isF32() || elem.isInteger(16) ||
                   elem.isInteger(32) ||
                   (isA5 && (elem.isBF16() || elem.isInteger(8)));
  if (!supported) {
    return op.emitOpError(isA5
        ? "expects A5 tcolsum element type to be i8/i16/i32/f16/bf16/f32"
        : "expects A2/A3 tcolsum element type to be f16/f32/i16/i32");
  }
  return success();
}

LogicalResult pto::TColSumOp::verify() {
  auto verifyA2A3 = [this]() -> LogicalResult { return verifyTColSumArch(*this, false); };
  auto verifyA5 = [this]() -> LogicalResult { return verifyTColSumArch(*this, true); };
  return dispatchVerifierByArch(getOperation(), verifyA2A3, verifyA5);
}

LogicalResult pto::TColProdOp::verify() {
  return verifyTColReductionOpWithArchDispatch(
      getOperation(), getSrc().getType(), getDst().getType(),
      /*requireNonZeroSrcOnA2A3=*/false, /*requireNonZeroSrcOnA5=*/false,
      /*allowInt8OnA5=*/false, /*allowBf16OnA5=*/true,
      "expects A2/A3 tcolprod element type to be f16/f32/i16/i32",
      "expects A5 tcolprod element type to be i16/ui16/i32/ui32/f16/bf16/f32");
}

static bool tcvtIsResolvedSubview(Value value) {
  auto alloc = value.getDefiningOp<pto::AllocTileOp>();
  auto semantics =
      alloc ? alloc->getAttrOfType<StringAttr>("pto.view_semantics")
            : StringAttr();
  return semantics && semantics.getValue() == "subview";
}

static bool hasCompactMode(TileBufType tile, pto::CompactMode mode)
{
    return tile.getCompactModeI32() == static_cast<int32_t>(mode);
}

static bool tcvtNeedsTmp(TCvtOp op, Type srcElem, Type dstElem) {
  if (op.getSatMode() != pto::SaturationMode::OFF) {
    return false;
  }
  return (srcElem.isF32() && dstElem.isInteger(mlir::pto::kValue16)) ||
         (srcElem.isF16() && (dstElem.isInteger(mlir::pto::kValue16) || dstElem.isInteger(mlir::pto::kValue8)));
}

static int64_t computeTCvtTmpRequiredBytes(Type srcElem, Type dstElem,
                                           ArrayRef<int64_t> srcShape,
                                           ArrayRef<int64_t> dstValid) {
  int64_t rows = dstValid[0], cols = dstValid[1];
  int64_t requiredBytes = 0;
  if (rows > 0 && cols > 0 && srcElem.isF32()) {
    int64_t head = 4 * 64 * std::min<int64_t>(cols / 64, 255);
    int64_t remainder = cols % 64;
    int64_t tail = remainder == 0
                       ? 0
                       : 32 * ((std::min<int64_t>(rows, 255) - 1) *
                                   (srcShape[1] / 8) +
                               llvm::divideCeil(remainder, int64_t{8}));
    requiredBytes = std::max(head, tail);
  } else if (cols > 0 && srcElem.isF16()) {
    int64_t width = std::min<int64_t>(cols, 64);
    int64_t halfToI16 = 32 * llvm::divideCeil(width, int64_t{8});
    int64_t halfToI8 = std::max<int64_t>(
        halfToI16,
        128 + 32 * static_cast<int64_t>(
                       llvm::divideCeil(width, int64_t{16})));
    requiredBytes = dstElem.isInteger(mlir::pto::kValue8) ? halfToI8 : halfToI16;
  }
  return requiredBytes;
}

static LogicalResult verifyTCvtTmp(TCvtOp op, Type srcTy, Type dstTy,
                                   Type srcElem, Type dstElem) {
  if (!op.getTmp()) {
    return success();
  }
  Type tmpTy = op.getTmp().getType();
  if (failed(verifyVecTileCommon(op, tmpTy, "tmp"))) {
    return failure();
  }
  if (!tcvtNeedsTmp(op, srcElem, dstElem)) {
    return success();
  }
  auto srcShape = getShapeVec(srcTy);
  auto dstValid = getValidShapeVec(dstTy);
  if (srcShape.size() != mlir::pto::kValue2 || dstValid.size() != mlir::pto::kValue2 ||
      llvm::is_contained(srcShape, ShapedType::kDynamic) || llvm::is_contained(dstValid, ShapedType::kDynamic)) {
      return op.emitOpError("expects static src shape and dst valid_shape to verify tcvt tmp");
  }
  int64_t requiredBytes =
      computeTCvtTmpRequiredBytes(srcElem, dstElem, srcShape, dstValid);
  auto tmpBytes = getStaticByteSize(tmpTy);
  if (!tmpBytes || *tmpBytes < static_cast<uint64_t>(requiredBytes)) {
    return op.emitOpError()
           << "expects tcvt tmp capacity to be at least " << requiredBytes
           << " bytes";
  }
  return success();
}

// Match the direct A5 ISA path, whose source columns count logical nibbles
// in C++ but packed bytes in tile_buf. Padding may differ between the tiles;
// their logical valid regions, rather than physical shapes, must agree.
// Returns dstIsNZ on success: the shape checks below need it.
static LogicalResult verifyDirectFp4ToFp8TCvtLayout(TCvtOp op, Type srcTy,
                                                    Type dstTy, bool &dstNZ) {
    auto src = cast<pto::TileBufType>(srcTy);
    auto dst = cast<pto::TileBufType>(dstTy);
    bool srcRowMajor = isRowMajorTileBuf(srcTy);
    bool srcNoneBox = src.getSLayoutValueI32() ==
            static_cast<int32_t>(pto::SLayout::NoneBox);
    if (!srcRowMajor || !srcNoneBox ||
            !hasCompactMode(src, pto::CompactMode::Null)) {
        return op.emitOpError(
            "expects direct FP4/FP8 src to use ND layout with compact=null");
    }
    bool dstND =
            isRowMajorTileBuf(dstTy) &&
            dst.getSLayoutValueI32() ==
                    static_cast<int32_t>(pto::SLayout::NoneBox);
    dstNZ = isColMajorTileBuf(dstTy) &&
            dst.getSLayoutValueI32() ==
                    static_cast<int32_t>(pto::SLayout::RowMajor) &&
            dst.getSFractalSizeI32() == mlir::pto::kValue512;
    if (!dstND && !dstNZ) {
        return op.emitOpError("expects direct FP4/FP8 dst to use ND or "
            "standard 512-byte NZ layout");
    }
    if (hasCompactMode(dst, pto::CompactMode::Null)) {
        return success();
    }
    bool nzNormal = hasCompactMode(dst, pto::CompactMode::Normal);
    bool nzRowPlusOne = hasCompactMode(dst, pto::CompactMode::RowPlusOne);
    if (!dstNZ || !(nzNormal || nzRowPlusOne)) {
        return op.emitOpError("expects direct FP4/FP8 dst compact=null, or "
            "compact=normal/row_plus_one for NZ");
    }
    return success();
}

// ISA limits for this path: byte offsets are signed 32-bit, the VF loop
// counters are 16-bit, one vector register holds kVecRegBytes packed bytes,
// and a source row covers whole registers' worth of packed FP4 bytes.
static LogicalResult verifyDirectFp4ToFp8TCvtShape(TCvtOp op, TileBufType src,
                                                   TileBufType dst, bool dstNZ) {
    auto srcShape = src.getShape();
    auto dstShape = dst.getShape();
    constexpr int64_t maxOffset = 0x7FFFFFFF;
    constexpr int64_t maxVFCount = 0xFFFF;
    constexpr int64_t vecRegBytes = mlir::pto::kValue256;
    constexpr int64_t srcPackedColAlign = mlir::pto::kValue32;
    for (auto shape : {srcShape, dstShape}) {
        if (llvm::any_of(shape, [](int64_t dim) {
                return dim <= 0 || dim > maxOffset;
            })) {
            return op.emitOpError(
                "expects direct FP4/FP8 physical dimensions to be static "
                "positive signed 32-bit integers");
        }
    }
    // Check before doubling packed columns or multiplying dimensions.
    if (srcShape[1] > maxOffset / mlir::pto::kValue2 ||
            srcShape[0] > maxOffset / srcShape[1] ||
            dstShape[0] > maxOffset / dstShape[1]) {
        return op.emitOpError("expects direct FP4/FP8 logical columns and "
            "byte offsets to fit signed 32 bits");
    }
    if (srcShape[1] % srcPackedColAlign != 0) {
        return op.emitOpError("expects direct FP4/FP8 src rows to have a "
            "multiple of 64 logical columns (32 packed bytes)");
    }
    if (dstNZ && (dstShape[0] % mlir::pto::kValue16 != 0 ||
            dstShape[0] > maxVFCount)) {
        return op.emitOpError("expects direct FP4/FP8 NZ physical rows to be "
            "a multiple of 16 and fit a 16-bit block stride");
    }
    // RowPlusOne changes physical capacity, not logical Rows/Cols. The
    // ordinary dense bounds above do not prove that the padded panel pitch
    // and scatter byte offsets fit; PlanMemory already reserves the padded
    // envelope ((Cols - 1) * (Rows + 1) + Rows bytes) rounded to the local
    // 256-byte boundary.
    bool pitchOverflow = dstShape[0] + 1 > maxVFCount;
    bool bytesOverflow = dstShape[0] + 1 > maxOffset / dstShape[1];
    bool rowPlusOne = hasCompactMode(dst, pto::CompactMode::RowPlusOne);
    if (rowPlusOne && (pitchOverflow || bytesOverflow)) {
        return op.emitOpError("expects direct FP4/FP8 row_plus_one padded "
            "stride and byte offsets to fit supported bounds");
    }
    int64_t vfRowCount = std::min(srcShape[0], dstShape[0]);
    if (vfRowCount > maxVFCount ||
            srcShape[1] / vecRegBytes > maxVFCount) {
        return op.emitOpError("expects direct FP4/FP8 VF row and source "
            "register counts to fit 16 bits");
    }
    return success();
}

static LogicalResult verifyDirectFp4ToFp8TCvt(TCvtOp op, Type srcTy, Type dstTy) {
  auto src = cast<pto::TileBufType>(srcTy);
  auto dst = cast<pto::TileBufType>(dstTy);
  if (failed(verifyTileBufInVec(op, srcTy, "src", /*allowLowPrecision=*/true)) ||
      failed(verifyTileBufInVec(op, dstTy, "dst", /*allowLowPrecision=*/true))) {
    return failure();
  }
  bool dstNZ = false;
  if (failed(verifyDirectFp4ToFp8TCvtLayout(op, srcTy, dstTy, dstNZ))) {
    return failure();
  }
  if (failed(verifyDirectFp4ToFp8TCvtShape(op, src, dst, dstNZ))) {
    return failure();
  }
  if (failed(verifyTileBufLayoutConstraints(op, srcTy, "src")) ||
      failed(verifyTileBufLayoutConstraints(op, dstTy, "dst"))) {
    return failure();
  }
  auto srcValid = src.getValidShape();
  auto dstValid = dst.getValidShape();
  if (srcValid[1] == ShapedType::kDynamic || dstValid[1] == ShapedType::kDynamic) {
    return op.emitOpError("expects direct FP4/FP8 packed-axis valid columns to be static");
  }
  if (failed(verifyTileBufSameLogicalExtent(op, srcTy, dstTy, "src", "dst",
                                            /*compareValidShape=*/true))) {
    return failure();
  }
  if (op.getTmp()) {
    return verifyVecTileCommon(op, op.getTmp().getType(), "tmp");
  }
  return success();
}

llvm::LogicalResult mlir::pto::TCvtOp::verify() {
  Type srcTy = getSrc().getType();
  Type dstTy = getDst().getType();
  if (failed(verifyTileBufCommon(*this, srcTy, "src", /*allowLowPrecision=*/true)) ||
      failed(verifyTileBufCommon(*this, dstTy, "dst", /*allowLowPrecision=*/true))) {
    return failure();
  }
  Type srcElem = getElemTy(srcTy);
  Type dstElem = getElemTy(dstTy);
  if (isA5DirectFp4ToFp8TCvtPair(srcElem, dstElem)) {
    auto verifyA2A3 = [this]() -> LogicalResult {
      return emitOpError("expects A2/A3 tcvt low-precision element types to be unsupported");
    };
    auto verifyA5 = [this, srcTy, dstTy]() -> LogicalResult {
      return verifyDirectFp4ToFp8TCvt(*this, srcTy, dstTy);
    };
    return dispatchVerifierByArch(getOperation(), verifyA2A3, verifyA5);
  }
  // A resolved subview keeps its parent's physical shape so the generated
  // Tile retains the parent stride. Its valid shape is the logical tcvt
  // extent, so comparing physical shapes would reject a valid sliced tile.
  if (!tcvtIsResolvedSubview(getSrc()) && !tcvtIsResolvedSubview(getDst()) &&
      failed(verifyTileBufSameLogicalExtent(*this, srcTy, dstTy, "src", "dst",
                                            /*compareValidShape=*/false))) {
    return failure();
  }
  if (failed(verifyTileBufSameLogicalExtent(*this, srcTy, dstTy, "src", "dst",
                                            /*compareValidShape=*/true))) {
    return failure();
  }
  auto verifyA2A3 = [this, &srcTy, &dstTy, &srcElem, &dstElem]() -> LogicalResult {
    if (isPTOLowPrecisionType(srcElem) || isPTOLowPrecisionType(dstElem)) {
      return emitOpError("expects A2/A3 tcvt low-precision element types to be unsupported");
    }
    return verifyTCvtTmp(*this, srcTy, dstTy, srcElem, dstElem);
  };
  auto verifyA5 = [this, &srcElem, &dstElem]() -> LogicalResult {
    if (!isA5SupportedTCvtPair(srcElem, dstElem)) {
      return emitOpError()
             << "expects A5 tcvt to support " << srcElem << " -> " << dstElem
             << "; supported pairs are listed in docs/isa/tile-op/09-type-conversion.md";
    }
    if (getTmp() && failed(verifyVecTileCommon(*this, getTmp().getType(), "tmp"))) {
      return failure();
    }
    return success();
  };
  return dispatchVerifierByArch(getOperation(), verifyA2A3, verifyA5);
}
llvm::LogicalResult mlir::pto::TRandomOp::verify() {
  auto verifyA2A3 = [this]() -> LogicalResult {
    return emitOpError("trandom is only supported for A5 targets");
  };
  auto verifyA5 = [this]() -> LogicalResult {
    Type dstTy = getDst().getType();
    if (failed(verifyTileBufCommon(*this, dstTy, "dst"))) {
      return failure();
    }
    if (!isRowMajorTileBuf(dstTy)) {
      return emitOpError("expects dst to use row-major layout");
    }

    Type elemTy = getElemTy(dstTy);
    if (!elemTy.isInteger(32)) {
      return emitOpError("expects dst element type to be i32 or ui32");
    }

    auto checkWord = [this](Value v, StringRef name) -> LogicalResult {
      auto ty = dyn_cast<IntegerType>(v.getType());
      if (!ty || ty.getWidth() != 32) {
        return emitOpError() << "expects " << name << " to be i32/ui32";
      }
      return success();
    };
    if (failed(checkWord(getKey0(), "key0")) ||
        failed(checkWord(getKey1(), "key1")) ||
        failed(checkWord(getCounter0(), "counter0")) ||
        failed(checkWord(getCounter1(), "counter1")) ||
        failed(checkWord(getCounter2(), "counter2")) ||
        failed(checkWord(getCounter3(), "counter3"))) {
      return failure();
    }

    int32_t rounds = getRounds();
    if (rounds != 7 && rounds != 10) {
      return emitOpError("expects rounds to be 7 or 10");
    }

    return success();
  };
  return dispatchVerifierByArch(getOperation(), verifyA2A3, verifyA5);
}

// All f32 selectors are implemented by the shared SoftOps dispatch. Only
// f16 zero-ULP selectors lack an implementation; reject those before template
// expansion. This boundary is shared by tdiv, tdivs, and tcolexpanddiv.
static LogicalResult verifyA5TileDivPrecision(Operation* op, Type elem, mlir::pto::DivPrecision precision)
{
    if (elem.isF16()) {
        if (precision == mlir::pto::DivPrecision::Precision0UlpFtzTrue ||
            precision == mlir::pto::DivPrecision::Precision0UlpFtzFalse) {
            return op->emitOpError() << mlir::pto::getDivAlgoToken(precision)
                                     << " is f32-only for A5 tile division; f16 supports "
                                        "precision_1ulp_ftz_false, diff_compensation, high_precision, "
                                        "or a native selector";
        }
    }
    return success();
}

LogicalResult mlir::pto::TDivOp::verify() {
  auto verifyA2A3 = [this]() -> LogicalResult {
    FailureOr<Type> elemOr = verifyMatchingRowMajorBinaryTileOpCommon(
        getOperation(), getSrc0().getType(), getSrc1().getType(),
        getDst().getType());
    if (failed(elemOr)) {
      return failure();
    }
    auto elem0 = *elemOr;
    if (!(elem0.isF16() || elem0.isF32())) {
      return emitOpError("expects A2/A3 tdiv element type to be f16 or f32");
    }
    return success();
  };
  auto verifyA5 = [this]() -> LogicalResult {
    FailureOr<Type> elemOr = verifyMatchingRowMajorBinaryTileOpCommon(
        getOperation(), getSrc0().getType(), getSrc1().getType(),
        getDst().getType());
    if (failed(elemOr)) {
      return failure();
    }
    auto elem0 = *elemOr;
    if (!(elem0.isF16() || elem0.isF32() || elem0.isInteger(16) || elem0.isInteger(32))) {
      return emitOpError("expects A5 tdiv element type to be i32/i16/f16/f32");
    }
    return verifyA5TileDivPrecision(getOperation(), elem0, getPrecisionType());
  };
  return dispatchVerifierByArch(getOperation(), verifyA2A3, verifyA5);
}

mlir::LogicalResult mlir::pto::TDivSOp::verify() {
  auto isTileLike = [](Type ty) -> bool {
    return isa<mlir::pto::TileBufType, RankedTensorType,
               mlir::pto::PartitionTensorViewType>(ty);
  };
  auto isScalarLike = [](Type ty) -> bool {
    return mlir::isa<IntegerType, FloatType>(ty);
  };

  auto verifyByArch = [this, &isTileLike, &isScalarLike](PTOArch targetArch) -> LogicalResult {
    Type srcTy = getSrc().getType();
    Type rhsTy = getScalar().getType();
    Type dstTy = getDst().getType();

    bool srcTile = isTileLike(srcTy);
    bool rhsTile = isTileLike(rhsTy);
    bool srcScalar = isScalarLike(srcTy);
    bool rhsScalar = isScalarLike(rhsTy);
    if (!(srcTile && rhsScalar) && !(srcScalar && rhsTile)) {
      return emitOpError("expects one tile-like operand and one scalar operand in ins(...)");
    }
