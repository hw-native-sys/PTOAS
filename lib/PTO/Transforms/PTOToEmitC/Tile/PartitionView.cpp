// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
//===- PartitionView.cpp - Tile PartitionView op lowering --------------------------------===//
//===----------------------------------------------------------------------===//

constexpr unsigned kPartitionStrideDimCount = 5;
constexpr unsigned kPartitionViewPatternBenefit = 2;

#include "../PTOToEmitCEmitters.h"
#include "TileInternal.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include <limits>

using namespace mlir;
using namespace mlir::pto;

#define DEBUG_TYPE "pto-emitc"

namespace mlir {
namespace pto {

static constexpr int64_t kMxFractalWidth = 16;
static constexpr int64_t kMxGroupsPerFractal = 2;
static constexpr int64_t kMxOuterStrideDim = 1;

static bool isPackedMxLayout(std::optional<Layout> layout)
{
    return layout == Layout::MX_A_ZZ || layout == Layout::MX_B_NN;
}

static SmallVector<int64_t, mlir::pto::kValue2> getStaticMxBackingShape(Value source)
{
    while (auto partition = source.getDefiningOp<PartitionViewOp>()) {
        source = partition.getSource();
    }
    auto root = source.getDefiningOp<MakeTensorViewOp>();
    if (!root) {
        return {};
    }
    SmallVector<int64_t, mlir::pto::kValue2> shape;
    for (Value dim : root.getShape()) {
        auto extent = getStaticIndexLikeValue(dim);
        if (!extent) {
            return {};
        }
        shape.push_back(*extent);
    }
    return shape;
}

static Value getMxPhysicalStride(ConversionPatternRewriter &rewriter, Location loc, Value source, int64_t dim)
{
    // MX shapes are already five-dimensional in the ISA descriptor.
    constexpr bool isStride = true;
    return getRuntimeGlobalTensorMetadata(rewriter, loc, source, makeViewIndexConstant(rewriter, loc, dim),
                                          kPartitionStrideDimCount, isStride);
}

static Value offsetPackedMxPointer(ConversionPatternRewriter &rewriter, PartitionViewOp op,
                                   ValueRange offsets, unsigned outerDim, Value outerStride, Value data)
{
    Location loc = op.getLoc();
    Value offset;
    if (outerStride) {
        Value width = makeViewIndexConstant(rewriter, loc, kMxFractalWidth);
        Value outer = castViewIndexToEmitC(rewriter, loc, offsets[outerDim]);
        Type indexType = width.getType();
        Value block = rewriter.create<emitc::DivOp>(loc, indexType, outer, width);
        offset = rewriter.create<emitc::MulOp>(loc, indexType, block, outerStride);
    }
    // At an aligned origin, each pair of groups advances one 32-byte SFractal.
    unsigned groupDim = 1 - outerDim;
    bool hasGroupOffset = getStaticIndexLikeValue(op.getOffsets()[groupDim]) != 0;
    if (hasGroupOffset) {
        Value width = makeViewIndexConstant(rewriter, loc, kMxFractalWidth);
        Value group = castViewIndexToEmitC(rewriter, loc, offsets[groupDim]);
        Value groupOffset = rewriter.create<emitc::MulOp>(loc, width.getType(), group, width);
        offset = offset ? rewriter.create<emitc::AddOp>(loc, width.getType(), offset, groupOffset).getResult()
                        : groupOffset;
    }
    if (!offset) {
        return data;
    }
    return rewriter.create<emitc::AddOp>(loc, data.getType(), data, offset);
}

static std::optional<SpecialGlobalTensorTypeSpec>
getStaticMxPartitionSpec(PartitionViewOp op, PartitionTensorViewType resultType, Layout layout)
{
    auto shape = resultType.getShape();
    bool hasStaticSizes = partitionViewHasStaticResultShape(op);
    bool hasStaticShape = !llvm::is_contained(shape, ShapedType::kDynamic);
    if (!hasStaticSizes || !hasStaticShape) {
        return std::nullopt;
    }
    Type elemType = resultType.getElementType();
    auto tileSpec = getSpecialGlobalTensorTypeSpecForLayout(layout, shape, elemType);
    auto baseSpec = getSpecialGlobalTensorTypeSpecForLayout(layout, getStaticMxBackingShape(op.getSource()), elemType);
    if (!tileSpec || !baseSpec) {
        return std::nullopt;
    }
    tileSpec->strideTypeExpr = baseSpec->strideTypeExpr;
    return tileSpec;
}

static FailureOr<Value> buildPackedMxPartition(ConversionPatternRewriter &rewriter, PartitionViewOp op,
                                               PartitionViewOpAdaptor adaptor, PartitionTensorViewType resultType,
                                               Value source, Layout layout)
{
    bool hasRankTwoResult = resultType.getRank() == 2;
    bool hasRankTwoOperands = adaptor.getOffsets().size() == 2 && adaptor.getSizes().size() == 2;
    if (!hasRankTwoResult || !hasRankTwoOperands) {
        return failure();
    }
    Location loc = op.getLoc();
    Type elemType = resultType.getElementType();
    unsigned outerDim = layout == Layout::MX_A_ZZ ? 0 : 1;
    auto staticSpec = getStaticMxPartitionSpec(op, resultType, layout);
    bool hasOuterOffset = getStaticIndexLikeValue(op.getOffsets()[outerDim]) != 0;
    Value outerStride;
    if (hasOuterOffset || !staticSpec) {
        outerStride = getMxPhysicalStride(rewriter, loc, source, kMxOuterStrideDim);
    }
    Value data = materializeGlobalTensorDataPointer(rewriter, loc, source, op.getSource().getType());
    Value ptr = offsetPackedMxPointer(rewriter, op, adaptor.getOffsets(), outerDim,
                                      hasOuterOffset ? outerStride : Value{}, data);
    auto shape = resultType.getShape();
    if (staticSpec) {
        return buildGlobalTensorViewFromPointer(rewriter, loc, ptr, elemType, shape, {}, *staticSpec);
    }
    SmallVector<Value, kPartitionStrideDimCount> strides{
        getMxPhysicalStride(rewriter, loc, source, 0), outerStride,
        makeViewIndexConstant(rewriter, loc, kMxFractalWidth * kMxGroupsPerFractal),
        makeViewIndexConstant(rewriter, loc, kMxGroupsPerFractal), makeViewIndexConstant(rewriter, loc, 1)};
    constexpr bool hasPackedMxBackingStrides = true;
    return buildRuntimeGlobalTensor(rewriter, loc, ptr, elemType, shape, adaptor.getSizes(), strides,
                                    layoutToEmitCString(layout), hasPackedMxBackingStrides);
}

static int64_t getPartitionAddressStride(
    unsigned dim, int64_t stride, const std::optional<NonPackedMxStrideMapping>& mapping)
{
    // The source strides describe logical axes. The minor address advances
    // by a complete scale pair in MX_A_DN and MX_B_ND.
    return mapping && dim == mapping->getMinorDim() ? mapping->minorAddressStride : stride;
}

static FailureOr<int64_t> getStaticPartitionOffset(
    ValueRange offsets, ArrayRef<int64_t> strides, const std::optional<NonPackedMxStrideMapping>& mapping)
{
    int64_t totalOffset = 0;
    for (auto [dim, values] : llvm::enumerate(llvm::zip_equal(offsets, strides))) {
        auto [value, stride] = values;
        auto offset = getStaticIndexLikeValue(value);
        int64_t addressStride = getPartitionAddressStride(dim, stride, mapping);
        if (!offset || ShapedType::isDynamic(addressStride)) {
            continue;
        }
        int64_t term = 0;
        bool overflows =
            llvm::MulOverflow(*offset, addressStride, term) || llvm::AddOverflow(totalOffset, term, totalOffset);
        if (overflows) {
            return failure();
        }
    }
    return totalOffset;
}

static LogicalResult validateRuntimeMxPartition(
    PartitionViewOp op, Value source, NonPackedMxStrideMapping mapping)
{
    auto shape = getLogicalViewShape(op.getResult());
    SmallVector<int64_t, kTileRank> strides;
    if (failed(getStaticTensorViewStrides(op.getSource(), source, kTileRank, strides))) {
        strides.assign(kTileRank, ShapedType::kDynamic);
    }
    // A static pattern failure can reach this path, so check the known arithmetic
    // before emitting runtime descriptor products or offset terms.
    if (!isValidNonPackedMxDescriptor(shape, strides, mapping)) {
        return failure();
    }
    return success(succeeded(getStaticPartitionOffset(op.getOffsets(), strides, mapping)));
}

struct PTOPartitionViewToEmitC
    : public OpConversionPattern<mlir::pto::PartitionViewOp> {
  using OpConversionPattern<mlir::pto::PartitionViewOp>::OpConversionPattern;

    LogicalResult matchAndRewrite(
        mlir::pto::PartitionViewOp op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override
    {
        auto resultType = dyn_cast<pto::PartitionTensorViewType>(op.getResult().getType());
        Type sourceElementType;
        int64_t sourceRank = 0;
        if (auto sourceType = dyn_cast<pto::TensorViewType>(op.getSource().getType())) {
            sourceElementType = sourceType.getElementType();
            sourceRank = sourceType.getRank();
        } else if (auto sourceType = dyn_cast<pto::PartitionTensorViewType>(op.getSource().getType())) {
            sourceElementType = sourceType.getElementType();
            sourceRank = sourceType.getRank();
        }
        if (!sourceElementType || !resultType) {
            return rewriter.notifyMatchFailure(
                op, "expected tensor_view or partition_tensor_view source and partition_tensor_view result");
        }

        Value source = peelGlobalTensorConversionBridge(adaptor.getSource());
        auto layout = resolveLayoutForGlobalTensor(op, op.getSource());
        if (layout && isPackedMxLayout(layout)) {
            auto result = buildPackedMxPartition(rewriter, op, adaptor, resultType, source, *layout);
            if (failed(result)) {
                return rewriter.notifyMatchFailure(op, "failed to lower packed MX partition");
            }
            rewriter.replaceOp(op, *result);
            return success();
        }

        std::string layoutEnum = layout ? layoutToEmitCString(*layout) : "pto::Layout::ND";
        auto mapping = getNonPackedMxStrideMapping(layoutEnum);
        if (mapping && failed(validateRuntimeMxPartition(op, source, *mapping))) {
            return rewriter.notifyMatchFailure(op, "invalid MX shape, stride, or partition offset");
        }
        auto sourceStrides = gatherRuntimeSourceStrides(op, rewriter, source, sourceRank, layoutEnum);
        if (failed(sourceStrides)) {
            return failure();
        }
        return emitRuntimePartitionGlobalTensor(
            op, adaptor, rewriter, resultType, source, sourceElementType, *sourceStrides, layoutEnum, mapping);
    }

    // Read logical strides from the source operation or its lowered descriptor.
    FailureOr<SmallVector<Value, kPartitionStrideDimCount>> gatherRuntimeSourceStrides(
        mlir::pto::PartitionViewOp op, ConversionPatternRewriter &rewriter, Value source,
        int64_t sourceRank, StringRef layoutEnum) const
    {
        SmallVector<Value, kPartitionStrideDimCount> sourceStrides;
        sourceStrides.reserve(sourceRank);
        if (auto makeView = op.getSource().getDefiningOp<pto::MakeTensorViewOp>()) {
            bool hasStrideRank = makeView.getStrides().size() == static_cast<size_t>(sourceRank);
            if (!hasStrideRank) {
                return rewriter.notifyMatchFailure(op, "source stride rank mismatch");
            }
            for (Value stride : makeView.getStrides()) {
                Value mapped = rewriter.getRemappedValue(stride);
                if (!mapped) {
                    return rewriter.notifyMatchFailure(op, "source stride is not remapped");
                }
                sourceStrides.push_back(castViewIndexToEmitC(rewriter, op.getLoc(), mapped));
            }
            return sourceStrides;
        }

        if (sourceRank == kTileRank) {
            auto logicalStrides = getRuntimeNonPackedMxViewStrides(rewriter, op.getLoc(), source, layoutEnum);
            if (!logicalStrides.empty()) {
                sourceStrides.append(logicalStrides.begin(), logicalStrides.end());
                return sourceStrides;
            }
        }
        constexpr bool isStride = true;
        for (int64_t dim = 0; dim < sourceRank; ++dim) {
            Value logicalDim = makeViewIndexConstant(rewriter, op.getLoc(), dim);
            sourceStrides.push_back(
                getRuntimeGlobalTensorMetadata(rewriter, op.getLoc(), source, logicalDim, sourceRank, isStride));
        }
        return sourceStrides;
    }

    LogicalResult emitRuntimePartitionGlobalTensor(
        PartitionViewOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter, PartitionTensorViewType resultType,
        Value source, Type sourceElementType, ValueRange sourceStrides, StringRef layoutEnum,
        const std::optional<NonPackedMxStrideMapping>& mapping) const
    {
        Location loc = op.getLoc();
        Value linearOffset = makeViewIndexConstant(rewriter, loc, 0);
        Type indexTy = linearOffset.getType();
        for (auto [dim, values] : llvm::enumerate(llvm::zip(adaptor.getOffsets(), sourceStrides))) {
            auto [offset, stride] = values;
            bool isMinor = mapping && dim == mapping->getMinorDim();
            if (isMinor && mapping->minorAddressStride != 1) {
                stride = makeViewIndexConstant(rewriter, loc, mapping->minorAddressStride);
            }
            Value term = rewriter.create<emitc::MulOp>(
                loc, indexTy, castViewIndexToEmitC(rewriter, loc, offset), stride);
            linearOffset = rewriter.create<emitc::AddOp>(loc, indexTy, linearOffset, term);
        }

        std::string elemTypeStr = getElemTypeStringForGT(sourceElementType);
        auto ptrType = emitc::PointerType::get(emitc::OpaqueType::get(rewriter.getContext(), "__gm__ " + elemTypeStr));
        Value data = rewriter
                         .create<emitc::CallOpaqueOp>(
                             loc, ptrType, "PTOAS__GLOBAL_TENSOR_DATA", ArrayAttr{}, ArrayAttr{}, ValueRange{source})
                         .getResult(0);
        Value ptr = rewriter.create<emitc::AddOp>(loc, ptrType, data, linearOffset);

        auto convLayout = getConvLayoutFromViewType(resultType);
        if (!convLayout) {
            convLayout = resolveConvLayoutForGlobalTensor(op.getSource());
        }
        std::string layoutString = convLayout ? convLayoutToEmitCString(*convLayout) : layoutEnum.str();
        auto result = buildRuntimeGlobalTensor(
            rewriter, loc, ptr, resultType.getElementType(), resultType.getShape(), adaptor.getSizes(),
            sourceStrides, layoutString);
        if (failed(result)) {
            return rewriter.notifyMatchFailure(op, "failed to build partition GlobalTensor descriptor");
        }
        rewriter.replaceOp(op, *result);
        return success();
    }
};

struct PTOPartitionViewStaticToEmitC
    : public OpConversionPattern<mlir::pto::PartitionViewOp> {
    using OpConversionPattern<mlir::pto::PartitionViewOp>::OpConversionPattern;

    struct StaticPartitionInputs {
        SmallVector<int64_t> srcStrides;
        int64_t staticLinearOffset = 0;
        SmallVector<std::pair<Value, int64_t>> dynamicOffsetTerms;
    };

    LogicalResult matchAndRewrite(
        PartitionViewOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter) const override
    {
        auto resTy = dyn_cast<pto::PartitionTensorViewType>(op.getResult().getType());
        Type srcElemTy;
        int64_t srcRank = 0;
        if (auto viewTy = dyn_cast<pto::TensorViewType>(op.getSource().getType())) {
            srcElemTy = viewTy.getElementType();
            srcRank = viewTy.getRank();
        } else if (auto partTy = dyn_cast<pto::PartitionTensorViewType>(op.getSource().getType())) {
            srcElemTy = partTy.getElementType();
            srcRank = partTy.getRank();
        }
        if (!srcElemTy || !resTy) {
            return rewriter.notifyMatchFailure(
                op, "expected tensor_view or partition_tensor_view source and partition_tensor_view result");
        }
        bool hasMatchingRank = op.getOffsets().size() == static_cast<size_t>(srcRank) &&
                               op.getSizes().size() == static_cast<size_t>(srcRank);
        if (!hasMatchingRank) {
            return rewriter.notifyMatchFailure(op, "rank mismatch");
        }

        // CCU operands and control-flow joins use the type converter's common
        // GlobalTensor type. SCF structural conversion may already have inserted
        // a materialization on a yield or loop initial value.
        auto requiresRuntimeStrides = [&](Operation* user) {
            if (auto castOp = dyn_cast<UnrealizedConversionCastOp>(user)) {
                return castOp->getNumResults() == 1 &&
                       castOp.getResult(0).getType() == getTypeConverter()->convertType(resTy);
            }
            return isa<MakeGroupOp, arith::SelectOp, BranchOpInterface, RegionBranchOpInterface,
                       RegionBranchTerminatorOpInterface>(user) || user->hasAttr("pto.ccu_call");
        };
        if (llvm::any_of(op.getResult().getUsers(), requiresRuntimeStrides)) {
            return rewriter.notifyMatchFailure(op, "CCU operands and joined views use runtime strides");
        }

        bool hasStaticShape = !llvm::is_contained(resTy.getShape(), ShapedType::kDynamic);
        bool hasStaticPartition = hasStaticShape && partitionViewHasStaticResultShape(op);
        if (!hasStaticPartition) {
            return rewriter.notifyMatchFailure(op, "globaltensor partition_view requires static result shape");
        }

        auto layout = resolveLayoutForGlobalTensor(op, op.getSource());
        if (isPackedMxLayout(layout)) {
            return rewriter.notifyMatchFailure(op, "packed MX partitions use physical source strides");
        }
        auto mapping = layout ? getNonPackedMxStrideMapping(layoutToEmitCString(*layout)) : std::nullopt;
        auto inputs = resolveStaticPartitionInputs(op, adaptor, rewriter, srcRank, mapping);
        if (failed(inputs)) {
            return failure();
        }
        return emitStaticPartitionGlobalTensor(op, adaptor, rewriter, resTy, srcElemTy, *inputs, layout);
    }

    // Split the offsets into a static contribution plus dynamic terms.
    FailureOr<StaticPartitionInputs> resolveStaticPartitionInputs(
        PartitionViewOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter, int64_t srcRank,
        const std::optional<NonPackedMxStrideMapping>& mapping) const
    {
        StaticPartitionInputs inputs;
        LogicalResult resolved =
            getStaticTensorViewStrides(op.getSource(), adaptor.getSource(), srcRank, inputs.srcStrides);
        bool hasStaticStrides = succeeded(resolved) && !llvm::is_contained(inputs.srcStrides, ShapedType::kDynamic);
        if (!hasStaticStrides) {
            return rewriter.notifyMatchFailure(op, "cannot resolve exact static partition source strides");
        }
        auto staticOffset = getStaticPartitionOffset(op.getOffsets(), inputs.srcStrides, mapping);
        if (failed(staticOffset)) {
            return rewriter.notifyMatchFailure(op, "static partition offset overflows");
        }
        inputs.staticLinearOffset = *staticOffset;
        for (auto [dim, values] : llvm::enumerate(llvm::zip_equal(op.getOffsets(), adaptor.getOffsets()))) {
            auto [originalOffset, convertedOffset] = values;
            if (!getStaticIndexLikeValue(originalOffset)) {
                int64_t stride = getPartitionAddressStride(dim, inputs.srcStrides[dim], mapping);
                inputs.dynamicOffsetTerms.push_back({convertedOffset, stride});
            }
        }
        return inputs;
    }

    Value applyPartitionOffsetTerms(
        ConversionPatternRewriter& rewriter, Location loc, Value data, const StaticPartitionInputs& inputs) const
    {
        int64_t staticOffset = inputs.staticLinearOffset;
        bool fitsUnsigned = staticOffset >= 0 && staticOffset <= std::numeric_limits<unsigned>::max();
        bool hasStaticOffset = inputs.dynamicOffsetTerms.empty();
        if (hasStaticOffset && fitsUnsigned) {
            return applyStaticMemrefOffset(rewriter, loc, data, staticOffset);
        }

        Value totalOffset = makeViewIndexConstant(rewriter, loc, staticOffset);
        Type indexTy = totalOffset.getType();
        for (auto [offsetValue, stride] : inputs.dynamicOffsetTerms) {
            Value term = castViewIndexToEmitC(rewriter, loc, offsetValue);
            if (stride != 1) {
                Value strideValue = makeViewIndexConstant(rewriter, loc, stride);
                term = rewriter.create<emitc::MulOp>(loc, indexTy, term, strideValue);
            }
            totalOffset = rewriter.create<emitc::AddOp>(loc, indexTy, totalOffset, term);
        }
        return rewriter.create<emitc::AddOp>(loc, data.getType(), data, totalOffset);
    }

    LogicalResult emitStaticPartitionGlobalTensor(
        PartitionViewOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter, PartitionTensorViewType resTy,
        Type srcElemTy, const StaticPartitionInputs& inputs, std::optional<Layout> layout) const
    {
        auto convLayout = getConvLayoutFromViewType(resTy);
        if (!convLayout) {
            convLayout = resolveConvLayoutForGlobalTensor(op.getSource());
        }
        std::string layoutEnum = layout ? layoutToEmitCString(*layout) : "pto::Layout::ND";
        auto specialSpec = getSpecialGlobalTensorTypeSpecForLayout(
            layout, resTy.getShape(), resTy.getElementType(), inputs.srcStrides);
        bool useNonPackedMx = isNonPackedMxLayout(layoutEnum);
        if (useNonPackedMx && !specialSpec) {
            return rewriter.notifyMatchFailure(op, "invalid static MX shape or stride");
        }

        Location loc = op.getLoc();
        std::string elemTypeStr = getElemTypeStringForGT(srcElemTy);
        auto ptrTy = emitc::PointerType::get(emitc::OpaqueType::get(rewriter.getContext(), "__gm__ " + elemTypeStr));
        Value src = peelUnrealized(adaptor.getSource());
        Value data = materializeGlobalTensorDataPointer(rewriter, loc, src, op.getSource().getType());
        bool requiresCast = data.getType() != ptrTy;
        if (requiresCast) {
            data = rewriter.create<emitc::CastOp>(loc, ptrTy, data);
        }
        Value ptr = applyPartitionOffsetTerms(rewriter, loc, data, inputs);
        auto resultOr = buildGlobalTensorViewFromPointer(
            rewriter, loc, ptr, resTy.getElementType(), resTy.getShape(), inputs.srcStrides, specialSpec,
            convLayout ? convLayoutToEmitCString(*convLayout) : layoutEnum);
        if (failed(resultOr)) {
            return rewriter.notifyMatchFailure(op, "failed to materialize partition GlobalTensor");
        }
        rewriter.replaceOp(op, *resultOr);
        return success();
    }
};

void populateTilePartitionViewPatterns(RewritePatternSet& patterns, TypeConverter& typeConverter, MLIRContext* ctx)
{
    patterns.add<PTOPartitionViewToEmitC>(typeConverter, ctx);
    patterns.add<PTOPartitionViewStaticToEmitC>(typeConverter, ctx, PatternBenefit(kPartitionViewPatternBenefit));
}

} // namespace pto
} // namespace mlir
