// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Included by PTO.cpp as part of the PTO IR implementation translation unit.

constexpr int64_t kMxQuantGroupSize = 32;
constexpr int64_t kMxInterleaveRowMultiple = 64;
constexpr int64_t kMxFp4PackFactor = 2;
constexpr int64_t kMxVectorBytes = 256;
constexpr int64_t kMxB16CanonicalMinFp8DirectMaxGroups = 8;
constexpr int64_t kMxB16CanonicalSmallFp8ExpMinCols = 32;
constexpr int64_t kMxB16CanonicalSmallFp8ExpAlignBytes = 16;
constexpr int64_t kMxB16DintlvElems = 256;
constexpr int64_t kMxB16CanonicalMaxAlignGroups = 16;

static LogicalResult mxRequireGroupedShape(TQuantMxOp op, const TQuantMxA5 &s,
                                           StringRef name, Type type,
                                           bool allowLegacy) {
  auto valid = getValidShapeVec(type);
  SmallVector<int64_t, kExpectedTileRank> canonical = {
      s.isDn ? s.srcRows / kMxQuantGroupSize : s.srcRows,
      s.isDn ? s.srcCols : s.srcCols / kMxQuantGroupSize};
  if (llvm::equal(valid, canonical)) {
    return success();
  }
  if (!s.isDn && allowLegacy && valid[0] == 1 && valid[1] == s.groups) {
    return success();
  }
  return op.emitOpError()
         << "expects " << name << " valid_shape to match "
         << (s.isDn ? "canonical [M/32, N] for grpAxis=axis0"
                    : "canonical [M, N/32] or legacy flat [1, M*N/32] for grpAxis=axis1");
}

static FailureOr<TQuantMxA5> buildTQuantMxA5State(TQuantMxOp op) {
  TQuantMxA5 s;
  s.srcTy = op.getSrc().getType();
  s.dstTy = op.getDst().getType();
  s.expTy = op.getExp().getType();
  s.srcElem = getElemTy(s.srcTy);
  auto srcValid = getValidShapeVec(s.srcTy);
  s.dstValid = getValidShapeVec(s.dstTy);
  s.expValid = getValidShapeVec(s.expTy);
  auto srcPhysical = getShapeVec(s.srcTy);
  s.dstPhysical = getShapeVec(s.dstTy);
  s.expPhysical = getShapeVec(s.expTy);
  s.isDn = op.getGrpAxis() == pto::MxGroupAxis::Axis0;
  s.srcRows = srcValid[0];
  s.srcCols = srcValid[1];
  s.srcPhysicalRows = srcPhysical[0];
  s.srcPhysicalCols = srcPhysical[1];
  if (s.srcRows <= 0 || s.srcCols <= 0 || s.srcPhysicalRows < s.srcRows ||
      s.srcPhysicalCols < s.srcCols) {
    return op.emitOpError("expects positive source valid shape within physical shape");
  }
  if ((s.isDn ? s.srcRows : s.srcCols) % kMxQuantGroupSize != 0) {
    return op.emitOpError() << "expects src valid_shape[" << (s.isDn ? 0 : 1)
                            << "] to be a multiple of 32 when grpAxis is "
                            << (s.isDn ? "axis0" : "axis1");
  }
  auto groupsOr = mxCheckedMul(s.srcRows, s.srcCols / kMxQuantGroupSize);
  if (!groupsOr) {
    return op.emitOpError("cannot compute MX quantization group count without overflow");
  }
  s.groups = *groupsOr;
  s.isMxFp4 = op.getQuantType() == mlir::pto::QuantType::MXFP4_E2M1;
  s.pack = s.isMxFp4 ? kMxFp4PackFactor : 1;
  s.dstValidCols = s.isMxFp4 ? s.srcCols / kMxFp4PackFactor : s.srcCols;
  return s;
}

static LogicalResult verifyTQuantMxGrouping(TQuantMxOp op, const TQuantMxA5 &s) {
  if (op.getExpZz()) {
    auto expZzElements =
        mxCheckedMul(getValidShapeVec(op.getExpZz().getType())[0],
                     getValidShapeVec(op.getExpZz().getType())[1]);
    if (!expZzElements || *expZzElements != s.groups) {
      return op.emitOpError("expects exp_zz valid element count to equal MX group count");
    }
  }
  if (!op.getInterleave()) {
    return mxRequireGroupedShape(op, s, "exp", s.expTy, /*allowLegacy=*/true);
  }
  if (s.srcRows % kMxInterleaveRowMultiple != 0) {
    return op.emitOpError("expects src valid rows to be a multiple of 64 when interleave is true");
  }
  if (s.srcPhysicalRows % kMxInterleaveRowMultiple != 0) {
    return op.emitOpError("expects src physical rows to be a multiple of 64 when interleave is true");
  }
  auto doubledValidCols = mxCheckedMul(s.srcCols, 2);
  if (!doubledValidCols) {
    return op.emitOpError("cannot compute interleaved exp valid shape without overflow");
  }
  if (s.expValid[0] != s.srcRows / kMxInterleaveRowMultiple || s.expValid[1] != *doubledValidCols) {
    return op.emitOpError("expects exp valid_shape to match [M/64, 2N] for grpAxis=axis0 with interleave=true");
  }
  return success();
}

static LogicalResult verifyTQuantMxDstShape(TQuantMxOp op, const TQuantMxA5 &s) {
  if (s.isMxFp4 && s.srcPhysicalCols % kMxFp4PackFactor != 0) {
    return op.emitOpError("expects MXFP4 src physical cols to be even for packed destination addressing");
  }
  if (s.dstValid[0] != s.srcRows || s.dstValid[1] != s.dstValidCols) {
    return op.emitOpError() << "expects dst valid_shape to be [" << s.srcRows
                            << ", " << s.dstValidCols << "] for MX quantization";
  }
  if (s.dstPhysical[0] < s.srcRows) {
    return op.emitOpError("expects dst physical rows to cover src valid rows");
  }
  return success();
}

static LogicalResult verifyTQuantMxAxis0Dst(TQuantMxOp op,
                                            const TQuantMxA5 &s) {
  if (s.isMxFp4) {
    if (s.dstPhysical[1] != s.srcPhysicalCols / s.pack) {
      return op.emitOpError("expects MXFP4 axis0 dst physical cols to equal src physical cols / 2");
    }
    auto dstPrefix = mxCheckedMul(s.srcRows - 1, s.srcPhysicalCols / s.pack);
    auto required =
        dstPrefix ? mxCheckedAdd(*dstPrefix, s.dstValidCols) : std::nullopt;
    if (!required || failed(mxRequireCapacity(op, "dst", s.dstTy, *required))) {
      return failure();
    }
    if ((s.srcPhysicalCols / s.pack) % kMxQuantGroupSize != 0 && s.srcElem.isF16()) {
      return op.emitOpError("does not support FP16 MXFP4 axis0 when packed source stride is not a multiple of 32 bytes");
    }
  } else {
    auto dstPrefix = mxCheckedMul(s.srcRows - 1, s.dstPhysical[1]);
    auto required =
        dstPrefix ? mxCheckedAdd(*dstPrefix, s.dstValidCols) : std::nullopt;
    if (!required || failed(mxRequireCapacity(op, "dst", s.dstTy, *required))) {
      return failure();
    }
  }
  return success();
}

static LogicalResult verifyTQuantMxAxis0Aux(TQuantMxOp op, const TQuantMxA5& s)
{
    const int64_t groupRows = s.srcRows / kMxQuantGroupSize;
    auto pitchedElements = mxCheckedMul(groupRows, s.srcPhysicalCols);
    if (!pitchedElements) {
        return op.emitOpError("cannot compute axis0 pitched capacity without overflow");
    }
    if (!op.getInterleave()) {
        if (s.expPhysical[1] != s.srcPhysicalCols) {
            return op.emitOpError("expects exp physical cols to equal src physical cols for grpAxis=axis0");
        }
        if (failed(mxRequireCapacity(op, "exp", s.expTy, *pitchedElements))) {
            return failure();
        }
    } else {
        auto doubledPhysicalCols = mxCheckedMul(s.srcPhysicalCols, 2);
        auto alignedPhysicalCols = doubledPhysicalCols ? mxAlignTo(*doubledPhysicalCols, 32) : std::nullopt;
        if (!alignedPhysicalCols) {
            return op.emitOpError("cannot compute interleaved exp physical cols without overflow");
        }
        if (s.expPhysical[0] != s.srcPhysicalRows / kMxInterleaveRowMultiple) {
            return op.emitOpError("expects interleaved exp physical rows to be src physical rows / 64");
        }
        if (s.expPhysical[1] != *alignedPhysicalCols) {
            return op.emitOpError("expects interleaved exp physical cols to be align32(2 * src physical cols)");
        }
    }
    // The last group starts at the source pitch and may read past its last valid column.
    const int64_t scalesPerLoad = kMxVectorBytes / getElemByteSize(s.srcElem);
    const bool b16Nv = !s.srcElem.isF32() && op.getQuantScaleAlg() == pto::QuantScaleAlg::NV;
    const int64_t maximaPerLoad = b16Nv ? scalesPerLoad / 2 : scalesPerLoad;
    const int64_t lastGroup = *pitchedElements - s.srcPhysicalCols;
    auto maxTail = mxAlignTo(s.srcCols, maximaPerLoad);
    auto scaleTail = mxAlignTo(s.srcCols, scalesPerLoad);
    auto maxEnd = maxTail ? mxCheckedAdd(lastGroup, *maxTail) : std::nullopt;
    auto scaleEnd = scaleTail ? mxCheckedAdd(lastGroup, *scaleTail) : std::nullopt;
    if (!maxEnd || !scaleEnd) {
        return op.emitOpError("cannot compute axis0 workspace capacity without overflow");
    }
    const bool validMax = succeeded(mxRequireWorkspace(op, "max", op.getMax(), std::max(*pitchedElements, *maxEnd)));
    const bool validScale = validMax &&
        succeeded(mxRequireWorkspace(op, "scaling", op.getScaling(), std::max(*pitchedElements, *scaleEnd)));
    return success(validScale);
}

static LogicalResult verifyTQuantMxAxis0(TQuantMxOp op,
                                         const TQuantMxA5 &s) {
  if (failed(verifyTQuantMxAxis0Dst(op, s)))
    return failure();
  return verifyTQuantMxAxis0Aux(op, s);
}

static LogicalResult verifyTQuantMxAxis1FlatWorkspace(TQuantMxOp op, const TQuantMxA5& s)
{
    const bool isF32 = s.srcElem.isF32();
    const bool b16Nv = !isF32 && op.getQuantScaleAlg() == pto::QuantScaleAlg::NV;
    const int64_t groupsPerVector = kMxVectorBytes / getElemByteSize(s.srcElem);
    // The B16 NV path loads half a vector of maxima, including the tail.
    const int64_t maximaPerLoad = b16Nv ? groupsPerVector / 2 : groupsPerVector;
    auto maxElements = mxAlignTo(s.groups, maximaPerLoad);
    const StringRef b16MaxName = b16Nv ? "axis1 flat B16 NV max" : "axis1 flat B16 OCP max";
    const StringRef maxName = isF32 ? "axis1 flat f32 max" : b16MaxName;
    if (!maxElements) {
        return op.emitOpError("cannot compute axis1 flat max capacity without overflow");
    }
    if (failed(mxRequireWorkspace(op, maxName, op.getMax(), *maxElements))) {
        return failure();
    }
    if (!isF32) {
        // OCP reads scales in 16-byte groups. Keep a full-vector capacity floor for NV.
        constexpr int64_t kMxB16OcpScalesPerLoad = 8;
        const int64_t scalingAlignment = b16Nv ? groupsPerVector : kMxB16OcpScalesPerLoad;
        const StringRef scalingName = b16Nv ? "axis1 flat B16 NV scaling" : "axis1 flat B16 OCP scaling";
        auto scaleElements = mxAlignTo(s.groups, scalingAlignment);
        if (!scaleElements) {
            return op.emitOpError() << "cannot compute " << scalingName << " capacity without overflow";
        }
        return mxRequireWorkspace(op, scalingName, op.getScaling(), *scaleElements);
    }
    auto srcElems = mxCheckedMul(s.srcPhysicalRows, s.srcPhysicalCols);
    auto validElems = mxCheckedMul(s.srcRows, s.srcPhysicalCols);
    if (!srcElems || !validElems) {
        return op.emitOpError("cannot compute axis1 flat source element count without overflow");
    }
    const bool unroll = *srcElems > 1024 && *srcElems % 256 == 0 && *validElems % 256 == 0;
    auto scaleGroups = unroll ? mxCheckedMul(s.groups, 2) : std::optional<int64_t>(s.groups);
    auto scaleElements = scaleGroups ? mxAlignTo(*scaleGroups, maximaPerLoad) : std::nullopt;
    const StringRef scalingName = unroll ? "axis1 flat unrolled f32 scaling" : "axis1 flat f32 scaling";
    if (!scaleElements) {
        return op.emitOpError() << "cannot compute " << scalingName << " capacity without overflow";
    }
    return mxRequireWorkspace(op, scalingName, op.getScaling(), *scaleElements);
}

static LogicalResult verifyTQuantMxAxis1Flat(TQuantMxOp op, const TQuantMxA5& s)
{
    if (s.srcPhysicalCols != s.srcCols) {
        return op.emitOpError("expects axis1 flat exp to use a tight source with physical cols equal to valid cols");
    }
    if (s.expValid[0] != 1 || s.expValid[1] != s.groups) {
        return op.emitOpError("expects axis1 flat exp valid_shape to match legacy flat [1, M*N/32]");
    }
    if (failed(mxRequireCapacity(op, "exp", s.expTy, s.groups))) {
        return failure();
    }
    return verifyTQuantMxAxis1FlatWorkspace(op, s);
}

static LogicalResult verifyTQuantMxAxis1CanonicalB16ExpStaging(
    TQuantMxOp op, const TQuantMxA5& s, int64_t lastExpRowOffset)
{
    // Each exp element is one byte. The staging window starts 16 bytes into each row.
    if (s.expPhysical[1] < kMxB16CanonicalSmallFp8ExpMinCols ||
        s.expPhysical[1] % kMxB16CanonicalSmallFp8ExpAlignBytes != 0) {
        return op.emitOpError(
            "expects axis1 canonical 2D B16 MXFP8 with fewer than 8 groups "
            "to use exp physical cols >= 32 and a multiple of 16 for pto-isa scale staging");
    }
    const auto storage = pto::getVecTileStorage(op.getExp());
    if (storage.baseAlignmentBytes < kMxB16CanonicalSmallFp8ExpAlignBytes) {
        return op.emitOpError("expects exp base to be 16-byte aligned for axis1 canonical 2D B16 MXFP8 scale staging");
    }
    auto expRequired = mxCheckedAdd(lastExpRowOffset, kMxB16CanonicalSmallFp8ExpMinCols);
    if (!expRequired) {
        return op.emitOpError("cannot compute axis1 canonical exp staging capacity without overflow");
    }
    return mxRequireCapacity(op, "exp", s.expTy, *expRequired);
}

static LogicalResult verifyTQuantMxAxis1CanonicalB16Scratch(
    TQuantMxOp op, const TQuantMxA5& s, int64_t lastExpRowOffset)
{
    if (!s.isMxFp4 && s.groups < kMxB16CanonicalMinFp8DirectMaxGroups &&
        failed(verifyTQuantMxAxis1CanonicalB16ExpStaging(op, s, lastExpRowOffset))) {
        return failure();
    }
    // The single-pass B16 reduction pads max writes to one 32-byte block boundary.
    auto maxElements = s.srcCols <= kMxB16DintlvElems
        ? mxAlignTo(s.groups, kMxB16CanonicalMaxAlignGroups) : std::optional<int64_t>(s.groups);
    if (!maxElements) {
        return op.emitOpError("cannot compute axis1 canonical B16 max capacity without overflow");
    }
    const bool validWorkspace = succeeded(mxRequireWorkspace(op, "max", op.getMax(), *maxElements)) &&
                                succeeded(mxRequireWorkspace(op, "scaling", op.getScaling(), s.groups));
    return success(validWorkspace);
}

static LogicalResult verifyTQuantMxAxis1Canonical(TQuantMxOp op, const TQuantMxA5& s)
{
    if (s.expValid[0] == 1) {
        return op.emitOpError("expects legacy flat exp to use physical rows == 1");
    }
    const int64_t groupsPerRow = s.srcCols / kMxQuantGroupSize;
    const SmallVector<int64_t, kExpectedTileRank> canonicalShape = {s.srcRows, groupsPerRow};
    if (!llvm::equal(s.expValid, canonicalShape)) {
        return op.emitOpError("expects exp valid_shape to match canonical [M, N/32] for grpAxis=axis1");
    }
    if (s.expPhysical[0] < s.srcRows || s.expPhysical[1] < groupsPerRow) {
        return op.emitOpError("expects axis1 canonical exp physical shape to cover [M, N/32]");
    }
    auto expPrefix = mxCheckedMul(s.srcRows - 1, s.expPhysical[1]);
    auto expRequired = expPrefix ? mxCheckedAdd(*expPrefix, groupsPerRow) : std::nullopt;
    if (!expRequired) {
        return op.emitOpError("cannot compute axis1 canonical exp capacity without overflow");
    }
    if (failed(mxRequireCapacity(op, "exp", s.expTy, *expRequired))) {
        return failure();
    }
    if (!s.srcElem.isF32()) {
        return verifyTQuantMxAxis1CanonicalB16Scratch(op, s, *expPrefix);
    }
    // F32 MXFP8 handles groups in pairs with no padding between workspace rows.
    auto workElements = mxCheckedAdd(s.groups, groupsPerRow % 2);
    if (!workElements) {
        return op.emitOpError("cannot compute axis1 canonical workspace capacity without overflow");
    }
    const bool validWorkspace = succeeded(mxRequireWorkspace(op, "max", op.getMax(), *workElements)) &&
                                succeeded(mxRequireWorkspace(op, "scaling", op.getScaling(), *workElements));
    return success(validWorkspace);
}

static LogicalResult verifyTQuantMxAxis1(TQuantMxOp op, const TQuantMxA5& s)
{
    if (s.dstPhysical[1] != s.srcPhysicalCols / s.pack) {
        if (s.isMxFp4) {
            return op.emitOpError("expects MXFP4 axis1 dst physical cols to equal src physical cols / 2");
        }
        return op.emitOpError("expects MXFP8 axis1 dst physical cols to equal src physical cols");
    }
    auto dstPrefix = mxCheckedMul(s.srcRows - 1, s.srcPhysicalCols / s.pack);
    auto dstRequired = dstPrefix ? mxCheckedAdd(*dstPrefix, s.dstValidCols) : std::nullopt;
    if (!dstRequired || failed(mxRequireCapacity(op, "dst", s.dstTy, *dstRequired))) {
        return failure();
    }
    const bool flat = s.expPhysical[0] == 1;
    if (flat) {
        return verifyTQuantMxAxis1Flat(op, s);
    }
    return verifyTQuantMxAxis1Canonical(op, s);
}
