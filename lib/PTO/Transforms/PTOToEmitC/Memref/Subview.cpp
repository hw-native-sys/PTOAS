// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
//===- Subview.cpp - Memref Subview op lowering --------------------------------===//
//===----------------------------------------------------------------------===//

#include "../PTOToEmitCEmitters.h"
#include "MemrefInternal.h"

using namespace mlir;
using namespace mlir::pto;

#define DEBUG_TYPE "pto-emitc"

namespace mlir {
namespace pto {

namespace {
constexpr int64_t kZeroIndexValue = 0;
constexpr int64_t kUnitIndexValue = 1;
// PTO C++ Shape/Stride templates use -1 for dynamic dimensions. This is
// intentionally different from MLIR's ShapedType::kDynamic sentinel.
constexpr int64_t kPtoDynamicValue = -1;
constexpr int64_t kLastPrependedDimension = 3;
constexpr unsigned kFirstOperandIndex = 0;
constexpr unsigned kFirstResultIndex = 0;
} // namespace

struct SubviewToEmitCPattern : public OpConversionPattern<memref::SubViewOp> {
  using OpConversionPattern<memref::SubViewOp>::OpConversionPattern;

  // 辅助函数：尝试从 OpFoldResult 中提取静态整数值
  std::optional<int64_t> extractStaticInt(OpFoldResult ofr) const {
    if (isa<Attribute>(ofr)) {
      Attribute attr = cast<Attribute>(ofr);
      if (auto intAttr = dyn_cast<IntegerAttr>(attr)) {
        return getIntegerAttrSignedValue(intAttr);
      }
    } else {
      Value v = cast<Value>(ofr);
      if (auto cOp = v.getDefiningOp<arith::ConstantOp>()) {
        if (auto iAttr = dyn_cast<IntegerAttr>(cOp.getValue()))
          return getIntegerAttrSignedValue(iAttr);
      } else if (auto idxOp = v.getDefiningOp<arith::ConstantIndexOp>()) {
        return idxOp.value();
      }
    }
    return std::nullopt;
  }

  LogicalResult appendComposedStride(
      OpFoldResult parentStride, OpFoldResult step,
      PatternRewriter &rewriter,
      SmallVectorImpl<OpFoldResult> &strides) const {
    auto parentStatic = extractStaticInt(parentStride);
    auto stepStatic = extractStaticInt(step);
    if (parentStatic && stepStatic) {
      int64_t product = kZeroIndexValue;
      const bool productOverflows =
          llvm::MulOverflow(*parentStatic, *stepStatic, product);
      if (productOverflows) {
        return failure();
      }
      strides.push_back(rewriter.getIndexAttr(product));
      return success();
    }
    if (stepStatic && *stepStatic == kUnitIndexValue) {
      strides.push_back(parentStride);
      return success();
    }
    if (parentStatic && *parentStatic == kUnitIndexValue) {
      strides.push_back(step);
      return success();
    }
    return failure();
  }

  LogicalResult resolveSubviewStrides(
      memref::SubViewOp subview, int64_t rank, PatternRewriter &rewriter,
      SmallVectorImpl<OpFoldResult> &strides) const {
    SmallVector<OpFoldResult> parentStrides;
    if (failed(resolveSourceStrides(subview.getSource(), rewriter,
                                    parentStrides))) {
      return failure();
    }
    auto steps = subview.getMixedStrides();
    if (parentStrides.size() != static_cast<size_t>(rank) ||
        steps.size() != static_cast<size_t>(rank)) {
      return failure();
    }

    strides.reserve(rank);
    for (auto [parentStride, step] :
         llvm::zip_equal(parentStrides, steps)) {
      if (failed(
              appendComposedStride(parentStride, step, rewriter, strides))) {
        return failure();
      }
    }
    return success();
  }

  LogicalResult resolveStaticTypeStrides(
      MemRefType sourceType, PatternRewriter &rewriter,
      SmallVectorImpl<OpFoldResult> &strides) const {
    SmallVector<int64_t> typeStrides;
    int64_t offset = ShapedType::kDynamic;
    if (failed(mlir::pto::getPTOMemRefStridesAndOffset(
            sourceType, typeStrides, offset)) ||
        typeStrides.size() != static_cast<size_t>(sourceType.getRank()) ||
        llvm::any_of(typeStrides, [](int64_t stride) {
          return stride == ShapedType::kDynamic;
        })) {
      return failure();
    }
    for (int64_t stride : typeStrides) {
      strides.push_back(rewriter.getIndexAttr(stride));
    }
    return success();
  }

  LogicalResult
  resolveSourceStrides(Value source, PatternRewriter &rewriter,
                       SmallVectorImpl<OpFoldResult> &strides) const {
    auto sourceType = dyn_cast<MemRefType>(source.getType());
    if (!sourceType) {
      return failure();
    }
    int64_t rank = sourceType.getRank();
    if (auto reinterpretCast =
            source.getDefiningOp<memref::ReinterpretCastOp>()) {
      auto mixedStrides = reinterpretCast.getMixedStrides();
      if (mixedStrides.size() != static_cast<size_t>(rank)) {
        return failure();
      }
      strides.assign(mixedStrides.begin(), mixedStrides.end());
      return success();
    }
    if (auto subview = source.getDefiningOp<memref::SubViewOp>()) {
      return resolveSubviewStrides(subview, rank, rewriter, strides);
    }
    if (auto cast = source.getDefiningOp<memref::CastOp>()) {
      return resolveSourceStrides(cast.getSource(), rewriter, strides);
    }
    return resolveStaticTypeStrides(sourceType, rewriter, strides);
  }

    LogicalResult matchAndRewrite(
        memref::SubViewOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter) const override
    {
        auto srcType = cast<MemRefType>(op.getSource().getType());
        SmallVector<OpFoldResult> sourceStrides;
        if (failed(resolveSourceStrides(op.getSource(), rewriter, sourceStrides))) {
            return rewriter.notifyMatchFailure(op, "cannot resolve exact source strides");
        }
        bool isGlobal = isGlobalMemref(srcType);
        auto layout = isGlobal ? resolveLayoutForGlobalTensor(op, op.getSource()) : std::nullopt;
        auto mapping = layout ? getNonPackedMxStrideMapping(layoutToEmitCString(*layout)) : std::nullopt;
        if (mapping && failed(verifyNonPackedMxSubview(op, rewriter, sourceStrides, *mapping))) {
            return failure();
        }
        Value totalOffset = computeTotalOffset(op, adaptor, rewriter, sourceStrides, mapping);
        Value newPtr = computeOffsetPointer(op, adaptor, rewriter, srcType, totalOffset);
        if (!isGlobal) {
            Type dstTy = getTypeConverter()->convertType(op.getType());
            if (!dstTy) {
                return failure();
            }
            bool requiresCast = newPtr.getType() != dstTy;
            if (requiresCast) {
                newPtr = rewriter.create<emitc::CastOp>(op.getLoc(), dstTy, newPtr);
            }
            rewriter.replaceOp(op, newPtr);
            return success();
        }
        return emitGlobalTensor(op, adaptor, rewriter, srcType, sourceStrides, newPtr, layout);
    }

    LogicalResult verifyNonPackedMxSubview(
        memref::SubViewOp op, ConversionPatternRewriter& rewriter, ArrayRef<OpFoldResult> sourceStrides,
        NonPackedMxStrideMapping mapping) const
    {
        auto steps = op.getMixedStrides();
        auto offsets = op.getMixedOffsets();
        bool hasRankTwoOperands = sourceStrides.size() == kTileRank && steps.size() == kTileRank &&
                                  offsets.size() == kTileRank;
        bool hasScaleResult = op.getType().getRank() == kTileRank && isF8E8M0ElemType(op.getType().getElementType());
        if (!hasRankTwoOperands || !hasScaleResult) {
            return rewriter.notifyMatchFailure(op, "non-packed MX subview requires rank-2 scale views");
        }
        unsigned minorDim = mapping.getMinorDim();
        unsigned pairDim = mapping.getPairDim();
        bool hasUnitMinorStride = extractStaticInt(sourceStrides[minorDim]) == 1;
        bool hasUnitSteps = extractStaticInt(steps[minorDim]) == 1 && extractStaticInt(steps[pairDim]) == 1;
        if (!hasUnitMinorStride || !hasUnitSteps) {
            return rewriter.notifyMatchFailure(op, "MX subview requires unit minor stride and unit scale-pair step");
        }
        auto pairOffset = extractStaticInt(offsets[pairDim]);
        if (pairOffset && *pairOffset % kValue2 != 0) {
            return rewriter.notifyMatchFailure(op, "MX subview must start at a scale-pair boundary");
        }
        if (!hasValidMxSubviewAddress(offsets, steps, sourceStrides, mapping)) {
            return rewriter.notifyMatchFailure(op, "invalid MX subview source stride, step, or offset");
        }
        return success();
    }

    bool hasValidMxSubviewAddress(
        ArrayRef<OpFoldResult> offsets, ArrayRef<OpFoldResult> steps, ArrayRef<OpFoldResult> sourceStrides,
        NonPackedMxStrideMapping mapping) const
    {
        auto majorStride = extractStaticInt(sourceStrides[mapping.majorDim]);
        auto majorStep = extractStaticInt(steps[mapping.majorDim]);
        bool hasInvalidMajorStride = (majorStride && *majorStride <= 0) || (majorStep && *majorStep <= 0);
        if (hasInvalidMajorStride) {
            return false;
        }
        auto minorOffset = extractStaticInt(offsets[mapping.getMinorDim()]);
        auto majorOffset = extractStaticInt(offsets[mapping.majorDim]);
        int64_t minorTerm = 0;
        int64_t majorTerm = 0;
        int64_t total = 0;
        if (minorOffset && llvm::MulOverflow(*minorOffset, mapping.minorAddressStride, minorTerm)) {
            return false;
        }
        if (majorOffset && majorStride && llvm::MulOverflow(*majorOffset, *majorStride, majorTerm)) {
            return false;
        }
        return !llvm::AddOverflow(minorTerm, majorTerm, total);
    }

    // Apply the source's physical address coefficients to the logical offsets.
    Value computeTotalOffset(
        memref::SubViewOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter,
        ArrayRef<OpFoldResult> sourceStrides, const std::optional<NonPackedMxStrideMapping>& mapping) const
    {
        Location loc = op.getLoc();
        auto dynamicOffsets = adaptor.getOffsets();
        size_t dynamicIndex = 0;
        Value totalOffset = makeViewIndexConstant(rewriter, loc, 0);
        Type indexTy = totalOffset.getType();
        for (auto [dim, offset] : llvm::enumerate(op.getStaticOffsets())) {
            Value offsetValue;
            if (ShapedType::isDynamic(offset)) {
                offsetValue = castViewIndexToEmitC(rewriter, loc, dynamicOffsets[dynamicIndex]);
                ++dynamicIndex;
            } else {
                offsetValue = makeViewIndexConstant(rewriter, loc, offset);
            }
            bool isMxMinor = mapping && dim == mapping->getMinorDim();
            Value strideValue = isMxMinor ? makeViewIndexConstant(rewriter, loc, mapping->minorAddressStride) :
                                            ofrToEmitCIndexValue(rewriter, loc, indexTy, sourceStrides[dim]);
            Value term = rewriter.create<emitc::MulOp>(loc, indexTy, offsetValue, strideValue);
            totalOffset = rewriter.create<emitc::AddOp>(loc, indexTy, totalOffset, term);
        }
        return totalOffset;
    }

  // Resolve the source base pointer and apply the subview offset to it.
  Value computeOffsetPointer(memref::SubViewOp op, OpAdaptor adaptor,
                             ConversionPatternRewriter &rewriter,
                             MemRefType srcType, Value totalOffset) const {
    auto loc = op.getLoc();
    auto *ctx = rewriter.getContext();

    Value convertedSource = adaptor.getSource();
    if (auto cast =
            convertedSource.getDefiningOp<UnrealizedConversionCastOp>())
      convertedSource = cast.getOperand(kFirstOperandIndex);
    Value sourcePtr = materializeGlobalTensorDataPointer(
        rewriter, loc, convertedSource, op.getSource().getType());
    Value tileCandidate = sourcePtr;
    if (auto castOp = sourcePtr.getDefiningOp<emitc::CastOp>()) {
      tileCandidate = castOp.getOperand();
    } else if (auto uc =
                   sourcePtr.getDefiningOp<UnrealizedConversionCastOp>()) {
      tileCandidate = uc.getOperand(kFirstOperandIndex);
    }
    if (auto ot = dyn_cast<emitc::OpaqueType>(tileCandidate.getType())) {
      auto tyStr = ot.getValue();
      if (tyStr.find("Tile<") != std::string::npos ||
          tyStr.find("ConvTile<") != std::string::npos) {
        std::string elemTok = memrefElemTypeToString(srcType.getElementType());
        pto::AddressSpace as = pto::AddressSpace::GM;
        if (auto asAttr =
                dyn_cast_or_null<pto::AddressSpaceAttr>(srcType.getMemorySpace()))
          as = asAttr.getAddressSpace();
        sourcePtr =
            materializeTileDataValue(rewriter, loc, tileCandidate, as, elemTok);
        if (tileDataReturnsIntegralAddress(as))
          sourcePtr =
              materializeAddressAsPointer(rewriter, loc, sourcePtr, as, elemTok);
      }
    }

    auto resTy = mlir::cast<MemRefType>(op.getResult().getType());
    Type elemTy = resTy.getElementType();
    std::string castElemTypeStr = getEmitCScalarTypeToken(elemTy);

    std::string qualifier = "__gm__";
    if (Attribute ms = srcType.getMemorySpace()) {
      if (auto ptoAttr = dyn_cast<pto::AddressSpaceAttr>(ms))
        qualifier = addrSpaceQualifier(ptoAttr.getAddressSpace());
    }

    auto typedPtrTy = getEmitCPointerType(ctx, qualifier, castElemTypeStr);
    Value typedSourcePtr = sourcePtr;
    if (typedSourcePtr.getType() != typedPtrTy)
      typedSourcePtr =
          rewriter.create<emitc::CastOp>(loc, typedPtrTy, typedSourcePtr);
    return rewriter.create<emitc::AddOp>(loc, typedPtrTy, typedSourcePtr,
                                         totalOffset);
  }

  static bool isGlobalMemref(MemRefType srcType) {
    if (auto asAttr =
            dyn_cast_or_null<pto::AddressSpaceAttr>(srcType.getMemorySpace())) {
      auto as = asAttr.getAddressSpace();
      return as == pto::AddressSpace::GM || as == pto::AddressSpace::Zero;
    }
    return true;
  }

  Value materializeStrideValue(
      OpFoldResult ofr, ConversionPatternRewriter &rewriter, Type indexTy,
      const std::function<Value(int64_t)> &mkIndex, Location loc) const {
    if (isa<Value>(ofr)) {
      Value value = cast<Value>(ofr);
      Value remapped = rewriter.getRemappedValue(value);
      if (remapped.getType() == indexTy)
        return remapped;
      return rewriter.create<emitc::CastOp>(loc, indexTy, remapped).getResult();
    }
    Attribute attr = cast<Attribute>(ofr);
    if (auto intAttr = dyn_cast<IntegerAttr>(attr))
      return mkIndex(getIntegerAttrSignedValue(intAttr));
    return mkIndex(kZeroIndexValue);
  }

    // Compose each subview stride from the corresponding source stride and step.
    LogicalResult composeSubviewStrides(
        memref::SubViewOp op, ArrayRef<OpFoldResult> sourceStrides, ConversionPatternRewriter& rewriter, Type indexTy,
        const std::function<Value(int64_t)>& mkIndex, SmallVectorImpl<int64_t>& strideTemplateVec,
        SmallVectorImpl<Value>& strideValues) const
    {
        auto subViewSteps = op.getMixedStrides();
        Location loc = op.getLoc();
        for (auto [dim, srcStrideOfr] : llvm::enumerate(sourceStrides)) {
            OpFoldResult stepOfr =
                dim < subViewSteps.size() ? subViewSteps[dim] : rewriter.getIndexAttr(kUnitIndexValue);
            auto srcStatic = extractStaticInt(srcStrideOfr);
            auto stepStatic = extractStaticInt(stepOfr);
            if (srcStatic && stepStatic) {
                int64_t finalStride = 0;
                if (llvm::MulOverflow(*srcStatic, *stepStatic, finalStride)) {
                    return rewriter.notifyMatchFailure(op, "source stride and subview step product overflows");
                }
                strideTemplateVec.push_back(finalStride);
                strideValues.push_back(mkIndex(finalStride));
                continue;
            }

            strideTemplateVec.push_back(ShapedType::kDynamic);
            Value srcV = materializeStrideValue(srcStrideOfr, rewriter, indexTy, mkIndex, loc);
            Value stepV = materializeStrideValue(stepOfr, rewriter, indexTy, mkIndex, loc);
            if (stepStatic == kUnitIndexValue) {
                strideValues.push_back(srcV);
            } else if (srcStatic == kUnitIndexValue) {
                strideValues.push_back(stepV);
            } else {
                strideValues.push_back(rewriter.create<emitc::MulOp>(loc, indexTy, srcV, stepV));
            }
        }
        return success();
    }

  // Right-aligned 5D shape/stride bundle: template dims plus runtime values.
  struct Aligned5DDims {
    SmallVector<int64_t, kGlobalTensorRank> shape;
    SmallVector<int64_t, kGlobalTensorRank> stride;
    SmallVector<Value, kGlobalTensorRank> shapeValues;
    SmallVector<Value, kGlobalTensorRank> strideValues;
  };

  // Right-align the subview's shape/strides to 5 dims: existing dims inherit
  // their values, prepended dims derive strides by tight packing.
  Aligned5DDims buildRightAligned5DDims(
      ConversionPatternRewriter &rewriter, Location loc,
      const std::function<Value(int64_t)> &mkIndex, int64_t rank,
      const SmallVectorImpl<int64_t> &shapeParamsVec,
      const SmallVectorImpl<int64_t> &strideTemplateVec,
      const SmallVectorImpl<Value> &sizeValues,
      const SmallVectorImpl<Value> &strideValues) const {
    Aligned5DDims dims;
    buildGlobalTensorShapeAndStride(shapeParamsVec, strideTemplateVec,
                                    dims.shape, dims.stride);
    Value oneIndex = mkIndex(kUnitIndexValue);
    dims.shapeValues.assign(kGlobalTensorRank, oneIndex);
    dims.strideValues.assign(kGlobalTensorRank, oneIndex);
    int shift = kGlobalTensorRank - rank;

    for (int i = kZeroIndexValue; i < rank && i < kGlobalTensorRank; ++i) {
      dims.shapeValues[shift + i] = sizeValues[i];
      dims.strideValues[shift + i] = strideValues[i];
    }

    for (int i = kLastPrependedDimension; i >= kZeroIndexValue; --i) {
      if (i >= shift)
        continue;
      if (dims.stride[i] != kPtoDynamicValue) {
        dims.strideValues[i] = mkIndex(dims.stride[i]);
        continue;
      }
      if (dims.shape[i + kUnitIndexValue] == kUnitIndexValue) {
        dims.strideValues[i] = dims.strideValues[i + kUnitIndexValue];
      } else {
        dims.strideValues[i] = rewriter.create<emitc::MulOp>(
            loc, dims.shapeValues[i + kUnitIndexValue].getType(),
            dims.shapeValues[i + kUnitIndexValue],
            dims.strideValues[i + kUnitIndexValue]);
      }
    }
    return dims;
  }

    std::pair<SmallVector<int64_t>, SmallVector<Value>> collectSubviewSizes(
        memref::SubViewOp op, ConversionPatternRewriter& rewriter, ArrayRef<int64_t> shape,
        Type indexTy, const std::function<Value(int64_t)>& mkIndex) const
    {
        std::pair<SmallVector<int64_t>, SmallVector<Value>> result;
        auto& [shapeParams, sizes] = result;
        auto mixedSizes = op.getMixedSizes();
        for (auto [dim, extent] : llvm::enumerate(shape)) {
            const bool isDynamic = ShapedType::isDynamic(extent);
            shapeParams.push_back(isDynamic ? kPtoDynamicValue : extent);
            if (dim < mixedSizes.size()) {
                sizes.push_back(ofrToEmitCIndexValue(rewriter, op.getLoc(), indexTy, mixedSizes[dim]));
            } else {
                sizes.push_back(mkIndex(isDynamic ? kUnitIndexValue : extent));
            }
        }
        return result;
    }

    LogicalResult emitGlobalTensor(
        memref::SubViewOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter, MemRefType srcType,
        ArrayRef<OpFoldResult> sourceStrides, Value newPtr, std::optional<Layout> layout) const
    {
        Location loc = op.getLoc();
        Type indexTy = emitc::OpaqueType::get(rewriter.getContext(), "int64_t");
        auto mkIndex = [&rewriter, loc](int64_t value) {
            return makeViewIndexConstant(rewriter, loc, value);
        };
        auto resTy = cast<MemRefType>(op.getResult().getType());
        auto resShape = resTy.getShape();
        auto [shapeParamsVec, sizeValues] = collectSubviewSizes(op, rewriter, resShape, indexTy, mkIndex);
        SmallVector<int64_t> strideTemplateVec;
        SmallVector<Value> strideValues;
        LogicalResult composed =
            composeSubviewStrides(op, sourceStrides, rewriter, indexTy, mkIndex, strideTemplateVec, strideValues);
        if (failed(composed)) {
            return failure();
        }

        Type elemTy = resTy.getElementType();
        std::string layoutEnum = layout ? layoutToEmitCString(*layout) : "pto::Layout::ND";
        bool hasDynamicShape = llvm::is_contained(resShape, ShapedType::kDynamic);
        if (auto mapping = getNonPackedMxStrideMapping(layoutEnum)) {
            return emitNonPackedMxSubview(
                op, rewriter, newPtr, resTy, *layout, *mapping, strideTemplateVec, sizeValues, strideValues);
        }

        std::replace(strideTemplateVec.begin(), strideTemplateVec.end(), ShapedType::kDynamic, kPtoDynamicValue);
        auto dims = buildRightAligned5DDims(
            rewriter, loc, mkIndex, srcType.getRank(), shapeParamsVec, strideTemplateVec, sizeValues, strideValues);
        auto spec = getSpecialGlobalTensorTypeSpecForLayout(layout, resShape, elemTy);
        if (!layout) {
            unsigned elemBytes = getPTOStorageElemByteSize(elemTy);
            if (auto inferred = inferLayout5D(shapeParamsVec, strideTemplateVec, elemBytes)) {
                layoutEnum = layoutToEmitCString(*inferred);
            }
        }
        // Spell out the template types so hoisted declarations can use them.
        std::string shapeCppType =
            spec ? spec->shapeTypeExpr : "pto::Shape<" + joinIntTemplateParams(dims.shape) + ">";
        std::string strideCppType =
            spec ? spec->strideTypeExpr : "pto::Stride<" + joinIntTemplateParams(dims.stride) + ">";
        return emitGlobalTensorObjects(op, rewriter, getElemTypeStringForGT(elemTy), shapeCppType, strideCppType,
                                       layoutEnum, spec && hasDynamicShape, adaptor, newPtr, dims);
    }

    LogicalResult emitNonPackedMxSubview(
        memref::SubViewOp op, ConversionPatternRewriter &rewriter, Value ptr, MemRefType resTy,
        Layout layout, NonPackedMxStrideMapping mapping, ArrayRef<int64_t> staticStrides,
        ValueRange sizes, ValueRange strides) const
    {
        auto shape = resTy.getShape();
        Type elemTy = resTy.getElementType();
        FailureOr<Value> result = failure();
        bool hasDynamicShape = llvm::is_contained(shape, ShapedType::kDynamic);
        bool hasDynamicStrides = llvm::is_contained(staticStrides, ShapedType::kDynamic);
        if (hasDynamicShape || hasDynamicStrides) {
            SmallVector<int64_t, kTileRank> knownSizes;
            for (auto [size, extent] : llvm::zip_equal(op.getMixedSizes(), shape)) {
                knownSizes.push_back(extractStaticInt(size).value_or(extent));
            }
            if (!isValidNonPackedMxDescriptor(knownSizes, staticStrides, mapping)) {
                return rewriter.notifyMatchFailure(op, "invalid MX subview shape or stride");
            }
            result = buildRuntimeGlobalTensor(
                rewriter, op.getLoc(), ptr, elemTy, shape, sizes, strides, layoutToEmitCString(layout));
        } else {
            auto spec = getSpecialGlobalTensorTypeSpecForLayout(layout, shape, elemTy, staticStrides);
            if (!spec) {
                return rewriter.notifyMatchFailure(op, "invalid static MX shape or stride");
            }
            result = buildGlobalTensorViewFromPointer(rewriter, op.getLoc(), ptr, elemTy, shape, staticStrides, spec);
        }
        if (failed(result)) {
            return rewriter.notifyMatchFailure(op, "failed to build MX subview descriptor");
        }
        rewriter.replaceOp(op, *result);
        return success();
    }

  // Instantiate the Shape/Stride/GlobalTensor objects and replace the op.
  LogicalResult emitGlobalTensorObjects(
      memref::SubViewOp op, ConversionPatternRewriter &rewriter,
      const std::string &elemTypeStr, const std::string &shapeCppType,
      const std::string &strideCppType, const std::string &layoutEnum,
      bool useDynamicMx2DConstructor, OpAdaptor adaptor, Value newPtr,
      const Aligned5DDims &dims) const {
    auto loc = op.getLoc();
    auto *ctx = rewriter.getContext();

    // A. Instantiate Shape object.
    auto shapeTypeOpaque = emitc::OpaqueType::get(ctx, shapeCppType);
    SmallVector<Value> shapeArgs;
    // MX 2D constructors take both logical dimensions when either is dynamic.
    if (useDynamicMx2DConstructor) {
      for (int i = kGlobalTensorRank - kTileRank; i < kGlobalTensorRank; ++i) {
        shapeArgs.push_back(dims.shapeValues[i]);
      }
      alignRuntimeMxFractalShape(rewriter, loc, layoutEnum, shapeArgs);
    } else {
      for (Value dynSize : adaptor.getSizes()) {
        shapeArgs.push_back(dynSize);
      }
    }

    auto shapeInstOp = rewriter.create<emitc::CallOpaqueOp>(
        loc, shapeTypeOpaque, shapeCppType,
        /*args=*/ArrayAttr{},
        /*templateArgs=*/ArrayAttr{},
        /*operands=*/ValueRange(shapeArgs));

    // B. Instantiate Stride object: only the dynamic stride dims match the
    // pto::Stride N-parameter ctor (and its static_assert).
    auto strideTypeOpaque = emitc::OpaqueType::get(ctx, strideCppType);
    SmallVector<Value> strideCtorArgs;
    strideCtorArgs.reserve(kGlobalTensorRank);
    if (useDynamicMx2DConstructor) {
      strideCtorArgs.append(shapeArgs.begin(), shapeArgs.end());
    } else {
      for (int i = kZeroIndexValue; i < kGlobalTensorRank; ++i) {
        if (dims.stride[i] == kPtoDynamicValue) {
          strideCtorArgs.push_back(dims.strideValues[i]);
        }
      }
    }
    auto strideInstOp = rewriter.create<emitc::CallOpaqueOp>(
        loc, strideTypeOpaque, strideCppType,
        /*args=*/ArrayAttr{}, /*templateArgs=*/ArrayAttr{},
        /*operands=*/ValueRange(strideCtorArgs));

    // C. Instantiate GlobalTensor object (ptr + shape + stride).
    std::string gtCppType = "GlobalTensor<" + elemTypeStr + ", " + shapeCppType +
                            ", " + strideCppType + ", " + layoutEnum + ">";
    auto gtType = emitc::OpaqueType::get(ctx, gtCppType);

    SmallVector<Value> gtConstructorArgs;
    gtConstructorArgs.push_back(newPtr);
    gtConstructorArgs.push_back(shapeInstOp.getResult(kFirstResultIndex));
    gtConstructorArgs.push_back(strideInstOp.getResult(kFirstResultIndex));

    rewriter.replaceOpWithNewOp<emitc::CallOpaqueOp>(
        op, gtType, gtCppType,
        /*args=*/ArrayAttr{},
        /*templateArgs=*/ArrayAttr{},
        /*operands=*/ValueRange(gtConstructorArgs));

    return success();
  }
};

struct CastPtrConversion : public OpConversionPattern<pto::CastPtrOp> {
  using OpConversionPattern<pto::CastPtrOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(pto::CastPtrOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type convertedResultType =
        getTypeConverter()->convertType(op.getResult().getType());
    if (!convertedResultType)
      return failure();

    Value input = adaptor.getInput();
    Value peeledInput = peelUnrealized(input);
    if (peeledInput.getType() == convertedResultType) {
      rewriter.replaceOp(op, peeledInput);
      return success();
    }

    return rewriteCastPtr(op, rewriter, input, peeledInput,
                          convertedResultType);
  }

  // Dispatch on the result type family: !pto.ptr, integer, or plain EmitC.
  LogicalResult rewriteCastPtr(pto::CastPtrOp op,
                               ConversionPatternRewriter &rewriter,
                               Value input, Value peeledInput,
                               Type convertedResultType) const {
    if (isa<pto::PtrType>(op.getResult().getType()))
      return rewritePtrResult(op, rewriter, peeledInput, convertedResultType);

    if (isa<IntegerType>(op.getResult().getType()) &&
        emitc::isSupportedEmitCType(convertedResultType))
      return rewriteIntegerResult(op, rewriter, input, peeledInput,
                                  convertedResultType);

    if (emitc::isSupportedEmitCType(input.getType()) &&
        emitc::isSupportedEmitCType(convertedResultType)) {
      rewriter.replaceOpWithNewOp<emitc::CastOp>(op, convertedResultType, input);
      return success();
    }

    return rewriter.notifyMatchFailure(op, "unsupported castptr conversion");
  }

  // cast_ptr to another !pto.ptr: unwrap tiles via PTOAS__TILE_DATA or
  // re-materialize the address with the target address-space qualifier.
  LogicalResult rewritePtrResult(pto::CastPtrOp op,
                                 ConversionPatternRewriter &rewriter,
                                 Value peeledInput,
                                 Type convertedResultType) const {
    auto resultPtrTy = cast<pto::PtrType>(op.getResult().getType());
    std::string elemTok = getEmitCScalarTypeToken(resultPtrTy.getElementType());
    std::optional<pto::AddressSpace> as =
        getAddressSpaceOrGM(resultPtrTy.getMemorySpace());
    if (!as)
      return rewriter.notifyMatchFailure(op, "unsupported ptr address space");

    if (isEmitCTileLikeType(peeledInput.getType())) {
      Value ptr = rewriter
                      .create<emitc::CallOpaqueOp>(
                          op.getLoc(), convertedResultType, "PTOAS__TILE_DATA",
                          ArrayAttr{}, ArrayAttr{}, ValueRange{peeledInput})
                      .getResult(kFirstResultIndex);
      rewriter.replaceOp(op, ptr);
      return success();
    }

    Value ptr = materializeAddressAsPointer(rewriter, op.getLoc(), peeledInput,
                                            *as, elemTok);
    if (ptr.getType() != convertedResultType)
      ptr = rewriter.create<emitc::CastOp>(op.getLoc(), convertedResultType, ptr)
                .getResult();
    rewriter.replaceOp(op, ptr);
    return success();
  }

  // cast_ptr to an integer: reify the pointer value then reinterpret_cast.
  LogicalResult rewriteIntegerResult(pto::CastPtrOp op,
                                     ConversionPatternRewriter &rewriter,
                                     Value input, Value peeledInput,
                                     Type convertedResultType) const {
    Value source = input;
    if (!emitc::isSupportedEmitCType(source.getType())) {
      if (auto inputPtrTy = dyn_cast<pto::PtrType>(op.getInput().getType())) {
        std::string elemTok =
            getEmitCScalarTypeToken(inputPtrTy.getElementType());
        std::optional<pto::AddressSpace> as =
            getAddressSpaceOrGM(inputPtrTy.getMemorySpace());
        if (!as)
          return rewriter.notifyMatchFailure(op, "unsupported ptr address space");
        if (isEmitCTileLikeType(peeledInput.getType())) {
          Type convertedInputType =
              getTypeConverter()->convertType(op.getInput().getType());
          if (!convertedInputType)
            return rewriter.notifyMatchFailure(op,
                                               "failed to convert input ptr type");
          source = rewriter
                       .create<emitc::CallOpaqueOp>(
                           op.getLoc(), convertedInputType, "PTOAS__TILE_DATA",
                           ArrayAttr{}, ArrayAttr{}, ValueRange{peeledInput})
                       .getResult(kFirstResultIndex);
        } else {
          source = materializeAddressAsPointer(rewriter, op.getLoc(),
                                               peeledInput, *as, elemTok);
        }
      }
    }
    if (!emitc::isSupportedEmitCType(source.getType()))
      return rewriter.notifyMatchFailure(op, "unsupported castptr integer source");
    auto templateArgs = rewriter.getArrayAttr(
        {emitc::OpaqueAttr::get(rewriter.getContext(),
                                cast<emitc::OpaqueType>(convertedResultType)
                                    .getValue())});
    auto cast = rewriter.create<emitc::CallOpaqueOp>(
        op.getLoc(), convertedResultType, "reinterpret_cast", ArrayAttr{},
        templateArgs, ValueRange{source});
    rewriter.replaceOp(op, cast.getResult(kFirstResultIndex));
    return success();
  }
};

void populateMemrefSubviewPatterns(RewritePatternSet &patterns,
                        TypeConverter &typeConverter, MLIRContext *ctx) {
  patterns.add<SubviewToEmitCPattern>(typeConverter, ctx);
  patterns.add<CastPtrConversion>(typeConverter, ctx);
}

} // namespace pto
} // namespace mlir
