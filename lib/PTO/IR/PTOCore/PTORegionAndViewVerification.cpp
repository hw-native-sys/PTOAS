// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Included by PTO.cpp as part of the PTO IR implementation translation unit.

LogicalResult mlir::pto::FusionRegionOp::verify()
{
    Region& bodyRegion = getBody();
    if (bodyRegion.empty()) {
        return emitOpError("expects a non-empty body region");
    }

    Block& body = bodyRegion.front();
    if (body.getNumArguments() != 0) {
        return emitOpError() << "expects body block to have no arguments, got " << body.getNumArguments();
    }

    if (body.empty() || !body.back().hasTrait<OpTrait::IsTerminator>()) {
        return emitOpError("expects body to terminate with pto.yield");
    }

    auto yield = dyn_cast<YieldOp>(&body.back());
    if (!yield) {
        return emitOpError("expects body to terminate with pto.yield");
    }

    if (yield.getValues().size() != getOutputs().size()) {
        return emitOpError() << "expects pto.yield to return " << getOutputs().size() << " values, got "
                             << yield.getValues().size();
    }

    if (failed(verifyYieldedValueTypes(getOperation(), yield.getValues(),
                                       getOutputs())))
        return failure();

    return success();
}

LogicalResult mlir::pto::YieldOp::verify()
{
    auto parent = dyn_cast_or_null<FusionRegionOp>(getOperation()->getParentOp());
    if (!parent) {
        return emitOpError("expects parent op to be pto.fusion_region");
    }

    if (getValues().size() != parent.getOutputs().size()) {
        return emitOpError() << "expects " << parent.getOutputs().size()
                             << " yielded values to match parent results, got " << getValues().size();
    }

    return verifyYieldedValueTypes(getOperation(), getValues(),
                                   parent.getOutputs());
}

static SmallVector<int64_t> getConstantOrDynamicValues(ValueRange values)
{
    SmallVector<int64_t> result;
    result.reserve(values.size());
    for (Value value : values) {
        result.push_back(getConstIndexValue(value).value_or(ShapedType::kDynamic));
    }
    return result;
}

static bool matchesIndexValue(Value lhs, Value rhs)
{
    if (lhs == rhs) {
        return true;
    }
    auto lhsConstant = getConstIndexValue(lhs);
    auto rhsConstant = getConstIndexValue(rhs);
    return lhsConstant && rhsConstant && *lhsConstant == *rhsConstant;
}

static LogicalResult verifyMxContiguousStrides(mlir::pto::MakeTensorViewOp op, Layout layout)
{
    bool columnMajor = layout == Layout::MX_A_DN || layout == Layout::MX_B_DN;
    unsigned unitStrideDim = columnMajor ? 0 : 1;
    unsigned majorStrideDim = columnMajor ? 1 : 0;
    auto oneConstant = getConstIndexValue(op.getStrides()[unitStrideDim]);
    bool hasUnitStride = oneConstant && *oneConstant == 1;
    bool hasMajorStride = matchesIndexValue(op.getStrides()[majorStrideDim], op.getShape()[columnMajor ? 0 : 1]);
    if (!hasUnitStride || !hasMajorStride) {
        return op.emitOpError() << "MX layout=" << stringifyLayout(layout) << " requires a contiguous "
                                << (columnMajor ? "column-major" : "row-major") << " view";
    }
    return success();
}

static unsigned getMxScalePairDim(Layout layout)
{
    return layout == Layout::MX_A_ND || layout == Layout::MX_A_DN || layout == Layout::MX_A_ZZ ? 1 : 0;
}

static LogicalResult verifyMxLayout(mlir::pto::MakeTensorViewOp op,
                                    mlir::pto::TensorViewType resultType,
                                    Layout layout, ArrayRef<int64_t> shape)
{
    bool isA5Target = getTargetArch(op.getOperation()) == PTOArch::A5;
    if (!isA5Target) {
        return op.emitOpError("MX layouts require target architecture a5");
    }
    bool isRankTwo = resultType.getRank() == 2;
    if (!isRankTwo) {
        return op.emitOpError() << "MX layout=" << stringifyLayout(layout)
                                << " requires a rank-2 logical view";
    }
    bool hasScaleElementType = isPTOF8E8M0Type(resultType.getElementType());
    if (!hasScaleElementType) {
        return op.emitOpError() << "MX layout=" << stringifyLayout(layout)
                                << " requires f8E8M0 scale elements";
    }

    unsigned packedDim = getMxScalePairDim(layout);
    int64_t packedExtent = shape[packedDim];
    bool isPackedExtentStatic = !ShapedType::isDynamic(packedExtent);
    if (isPackedExtentStatic && packedExtent % mlir::pto::kValue2 != 0) {
        return op.emitOpError() << "MX layout=" << stringifyLayout(layout)
                                << " requires packed dimension " << packedDim
                                << " to be divisible by 2";
    }

    return verifyMxContiguousStrides(op, layout);
}

static LogicalResult verifyMakeTensorViewLayout(
    mlir::pto::MakeTensorViewOp op, mlir::pto::TensorViewType resultType)
{
    auto opLayoutAttr = op.getLayoutAttr();
    auto typeLayoutAttr = resultType.getLayoutAttr();
    if (opLayoutAttr && typeLayoutAttr && opLayoutAttr != typeLayoutAttr) {
        return op.emitOpError() << "layout attribute " << opLayoutAttr
                                << " does not match result type layout " << typeLayoutAttr;
    }

    auto layoutAttr = opLayoutAttr ? opLayoutAttr : typeLayoutAttr;
    if (!layoutAttr) {
        return success();
    }

    SmallVector<int64_t> shape = pto::getLogicalViewShape(op.getResult());
    SmallVector<int64_t> strides = getConstantOrDynamicValues(op.getStrides());
    Layout layout = layoutAttr.getLayout();
    bool isMx = pto::isMxLayout(layout);
    if (isMx) {
        LogicalResult mxLayoutResult = verifyMxLayout(op, resultType, layout, shape);
        if (failed(mxLayoutResult)) {
            return failure();
        }
    }
    Type elemType = resultType.getElementType();
    if (pto::isLayoutCompatible5D(layout, shape, strides, elemType)) {
        return success();
    }
    if (layout != Layout::NZ) {
        return op.emitOpError() << "user-specified layout=" << stringifyLayout(layout)
                                << " is incompatible with the view shape/stride";
    }
    if (resultType.getRank() != static_cast<int64_t>(pto::kPTOLayoutRank)) {
        return op.emitOpError() << "user-specified layout=nz requires a rank-5 view, got rank "
                                << resultType.getRank();
    }

    auto error = pto::getNZViewCompatibilityError(shape, strides, elemType);
    return op.emitOpError() << "user-specified layout=nz is incompatible with shape/stride: "
                            << error.value_or("unknown NZ layout mismatch");
}

LogicalResult mlir::pto::MakeTensorViewOp::verify()
{
    auto tvTy = dyn_cast<mlir::pto::TensorViewType>(getResult().getType());
    if (!tvTy) {
        return emitOpError("result must be pto.tensor_view<...>");
    }

    auto ptrTy = dyn_cast<mlir::pto::PtrType>(getPtr().getType());
    if (!ptrTy) {
        return emitOpError("ptr operand must be !pto.ptr<...>");
    }
    Type ptrElemTy = ptrTy.getElementType();
    if (ptrElemTy != tvTy.getElementType()) {
        return emitOpError() << "ptr element type must match tensor_view element "
                                "type, but got ptr="
                             << ptrElemTy << " view=" << tvTy.getElementType();
    }

    int64_t rank = tvTy.getRank();
    if (static_cast<int64_t>(getShape().size()) != rank ||
        static_cast<int64_t>(getStrides().size()) != rank) {
        return emitOpError() << "shape/strides operand counts must match tensor_view rank=" << rank;
    }
    return verifyMakeTensorViewLayout(*this, tvTy);
}

struct PartitionSourceInfo {
    Type elementType;
    int64_t rank;
    SmallVector<int64_t> shape;
    mlir::pto::LayoutAttr layout;
};

static mlir::pto::LayoutAttr getViewLayoutAttr(Value value)
{
    if (auto viewType = dyn_cast<TensorViewType>(value.getType())) {
        if (auto layout = viewType.getLayoutAttr()) {
            return layout;
        }
    } else if (auto viewType = dyn_cast<PartitionTensorViewType>(value.getType())) {
        if (auto layout = viewType.getLayoutAttr()) {
            return layout;
        }
    }

    Operation* def = value.getDefiningOp();
    if (auto makeView = dyn_cast_or_null<MakeTensorViewOp>(def)) {
        return makeView.getLayoutAttr();
    }
    if (auto partition = dyn_cast_or_null<PartitionViewOp>(def)) {
        return getViewLayoutAttr(partition.getSource());
    }
    return {};
}

static FailureOr<PartitionSourceInfo> getPartitionSourceInfo(mlir::pto::PartitionViewOp op)
{
    PartitionSourceInfo info;
    if (auto tensorView = dyn_cast<mlir::pto::TensorViewType>(op.getSource().getType())) {
        info.elementType = tensorView.getElementType();
        info.rank = tensorView.getRank();
    } else if (auto partitionView = dyn_cast<mlir::pto::PartitionTensorViewType>(op.getSource().getType())) {
        info.elementType = partitionView.getElementType();
        info.rank = partitionView.getRank();
    } else {
        op.emitOpError("expects tensor_view or partition_tensor_view source");
        return failure();
    }
    info.layout = getViewLayoutAttr(op.getSource());
    info.shape = pto::getLogicalViewShape(op.getSource());
    return info;
}

static LogicalResult verifyPartitionSignature(mlir::pto::PartitionViewOp op,
                                              mlir::pto::PartitionTensorViewType resultType,
                                              const PartitionSourceInfo& source)
{
    if (source.elementType != resultType.getElementType()) {
        return op.emitOpError() << "element type mismatch between source and result: src=" << source.elementType
                                << " result=" << resultType.getElementType();
    }
    mlir::pto::LayoutAttr resultLayout = resultType.getLayoutAttr();
    if (source.layout && resultLayout && source.layout != resultLayout) {
        return op.emitOpError() << "layout mismatch between source and result: src=" << source.layout
                                << " result=" << resultLayout;
    }
    if (static_cast<int64_t>(op.getOffsets().size()) != source.rank) {
        return op.emitOpError() << "offset count (" << op.getOffsets().size() << ") must match source rank ("
                                << source.rank << ")";
    }
    if (static_cast<int64_t>(op.getSizes().size()) != source.rank) {
        return op.emitOpError() << "size count (" << op.getSizes().size() << ") must match source rank ("
                                << source.rank << ")";
    }
    return success();
}

static LogicalResult verifyPartitionDimension(mlir::pto::PartitionViewOp op, int64_t index, int64_t sourceDim,
                                              std::optional<int64_t> resultDim)
{
    auto offset = getConstIndexValue(op.getOffsets()[index]);
    auto size = getConstIndexValue(op.getSizes()[index]);
    if (offset && *offset < 0) {
        return op.emitOpError() << "offset at dim " << index << " must be non-negative, got " << *offset;
    }
    if (size && *size <= 0) {
        return op.emitOpError() << "size at dim " << index << " must be positive, got " << *size;
    }
    if (resultDim && size && *resultDim != ShapedType::kDynamic && *size != *resultDim) {
        return op.emitOpError() << "size/result mismatch at dim " << index << ": size operand=" << *size
                                << " result type dim=" << *resultDim;
    }
    if (sourceDim == ShapedType::kDynamic) {
        return success();
    }
    if (size && *size > sourceDim) {
        return op.emitOpError() << "size at dim " << index << " (" << *size << ") exceeds static source dim ("
                                << sourceDim << ")";
    }
    if (!offset || !size) {
        return success();
    }
    int64_t end = 0;
    if (llvm::AddOverflow(*offset, *size, end) != 0) {
        return op.emitOpError() << "offset+size at dim " << index << " overflows";
    }
    if (end > sourceDim) {
        return op.emitOpError() << "offset+size at dim " << index << " (" << end
                                << ") exceeds static source dim (" << sourceDim << ")";
    }
    return success();
}

static LogicalResult verifyPartitionBounds(mlir::pto::PartitionViewOp op,
                                           mlir::pto::PartitionTensorViewType resultType,
                                           const PartitionSourceInfo& source)
{
    bool sameRank = resultType.getRank() == source.rank;
    for (int64_t index = 0; index < source.rank; ++index) {
        std::optional<int64_t> resultDim;
        if (sameRank) {
            resultDim = resultType.getShape()[index];
        }
        if (failed(verifyPartitionDimension(op, index, source.shape[index], resultDim))) {
            return failure();
        }
    }
    return success();
}

static LogicalResult verifyNZPartition(mlir::pto::PartitionViewOp op, const PartitionSourceInfo& source)
{
    if (getLogicalViewLayout(op.getSource()) != Layout::NZ) {
        return success();
    }
    SmallVector<int64_t> offsets = getConstantOrDynamicValues(op.getOffsets());
    SmallVector<int64_t> sizes = getConstantOrDynamicValues(op.getSizes());
    if (auto error = pto::getNZSubviewCompatibilityError(source.shape, offsets, sizes)) {
        return op.emitOpError(*error);
    }
    return success();
}

static LogicalResult verifyPackedMxPartition(PartitionViewOp op, PartitionTensorViewType resultType,
                                             const PartitionSourceInfo& source)
{
    if (!source.layout) {
        return success();
    }
    Layout layout = source.layout.getLayout();
    if (layout != Layout::MX_A_ZZ && layout != Layout::MX_B_NN) {
        return success();
    }
    bool hasRankTwoResult = resultType.getRank() == pto::kValue2;
    if (source.rank != pto::kValue2 || !hasRankTwoResult) {
        return op.emitOpError("packed MX partitions require rank-2 views");
    }
    unsigned outerDim = layout == Layout::MX_A_ZZ ? 0 : 1;
    unsigned groupDim = 1 - outerDim;
    auto outerOffset = getConstIndexValue(op.getOffsets()[outerDim]);
    auto groupOffset = getConstIndexValue(op.getOffsets()[groupDim]);
    auto groupSize = getConstIndexValue(op.getSizes()[groupDim]).value_or(resultType.getDimSize(groupDim));
    bool isOuterAligned = !outerOffset || *outerOffset % pto::kValue16 == 0;
    bool isGroupAligned = !groupOffset || *groupOffset % pto::kValue2 == 0;
    if (!isOuterAligned || !isGroupAligned) {
        return op.emitOpError("packed MX partition offsets must align to a 16-lane block and a scale-group pair");
    }
    bool isStaticGroupSize = !ShapedType::isDynamic(groupSize);
    if (isStaticGroupSize && groupSize % pto::kValue2 != 0) {
        return op.emitOpError("packed MX partition size must contain whole scale-group pairs");
    }
    return success();
}

static LogicalResult verifyNonPackedMxPartition(PartitionViewOp op, PartitionTensorViewType resultType,
                                                const PartitionSourceInfo& source)
{
    auto layoutAttr = source.layout ? source.layout : resultType.getLayoutAttr();
    if (!layoutAttr) {
        return success();
    }
    Layout layout = layoutAttr.getLayout();
    auto scalePairDim = pto::getNonPackedMxScalePairDim(layout);
    if (!scalePairDim) {
        return success();
    }
    bool isRankTwo = source.rank == pto::kValue2 && resultType.getRank() == pto::kValue2;
    if (!isRankTwo) {
        return op.emitOpError("non-packed MX partitions require rank-2 views");
    }
    unsigned pairDim = *scalePairDim;
    auto pairOffset = getConstIndexValue(op.getOffsets()[pairDim]);
    auto pairSize = getConstIndexValue(op.getSizes()[pairDim]).value_or(resultType.getDimSize(pairDim));
    if (pairOffset && *pairOffset % pto::kValue2 != 0) {
        return op.emitOpError() << "MX partition offset at dim " << pairDim << " must start at a scale-pair boundary";
    }
    bool hasStaticPairSize = !ShapedType::isDynamic(pairSize);
    if (hasStaticPairSize && pairSize % pto::kValue2 != 0) {
        return op.emitOpError() << "MX partition size at dim " << pairDim << " must contain whole scale pairs";
    }
    return success();
}

LogicalResult mlir::pto::PartitionViewOp::verify()
{
    auto resultType = dyn_cast<mlir::pto::PartitionTensorViewType>(getResult().getType());
    if (!resultType) {
        return emitOpError("expects partition_tensor_view result");
    }
    FailureOr<PartitionSourceInfo> source = getPartitionSourceInfo(*this);
    if (failed(source)) {
        return failure();
    }
    if (failed(verifyPartitionSignature(*this, resultType, *source)) ||
        failed(verifyPartitionBounds(*this, resultType, *source))) {
        return failure();
    }
    if (failed(verifyPackedMxPartition(*this, resultType, *source))) {
        return failure();
    }
    if (failed(verifyNonPackedMxPartition(*this, resultType, *source))) {
        return failure();
    }
    return verifyNZPartition(*this, *source);
}
