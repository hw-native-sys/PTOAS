// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
//===- TileSupport.cpp - Tile lowering helpers --------------------------------===//
//===----------------------------------------------------------------------===//

#include "../PTOToEmitCEmitters.h"
#include "TileInternal.h"
#include <limits>

using namespace mlir;
using namespace mlir::pto;

#define DEBUG_TYPE "pto-emitc"

namespace mlir {
namespace pto {

// CANN Open Software License Agreement Version 2.0 (the "License").
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.

//===- PTOToEmitCTile.cpp - tile/view/pipe lowering ---------===//
//===----------------------------------------------------------------------===//

// Resolve the third TPUSH/TPOP template token: the fixpipe config alias
// when the pipe carries an acc-push epilogue, otherwise the split mode.
// tpush/tpop lowering: resolve the TPipe/tile/split template tokens and emit
// T(PUSH|POP)<pipe, tile, split>(pipeHandle, tile[, aivSubblockId]).

//===----------------------------------------------------------------------===//
// populate patterns

// Tile role token for a non-GM reinterpret_cast target address space.
// Scaling tiles infer their role from the source value when possible.
const char* reinterpretCastTileRole(pto::AddressSpace as, Value source)
{
    if (as == pto::AddressSpace::SCALING) {
        if (const char* inferredRole = inferScalingRoleFromValue(source)) {
            return inferredRole;
        }
    }
    return tileRoleToken(pto::AddressSpaceAttr::get(source.getContext(), as));
}

// Conservative Tile<...> type string for a reinterpret_cast target: the
// result shape (fallback 32x32) with a default config.
std::string buildReinterpretCastTileTypeString(
    MemRefType resMrTy, Type elemTy, const char* roleTok, bool scalePackedFp4Dim)
{
    int64_t rows = 32;
    int64_t cols = 32;
    if (resMrTy.getRank() >= mlir::pto::kValue2 && resMrTy.hasStaticShape()) {
        rows = resMrTy.getDimSize(0);
        cols = resMrTy.getDimSize(1);
    }
    int64_t templateRows = renderTileTemplateDim(rows, elemTy, pto::BLayout::RowMajor, 0, scalePackedFp4Dim);
    int64_t templateCols = renderTileTemplateDim(cols, elemTy, pto::BLayout::RowMajor, 1, scalePackedFp4Dim);
    return std::string("Tile<") + roleTok + ", " + getEmitCScalarTypeToken(elemTy) + ", " +
           std::to_string(templateRows) + ", " + std::to_string(templateCols) + ", BLayout::RowMajor, " +
           std::to_string(templateRows) + ", " + std::to_string(templateCols) +
           ", SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>";
}

// Resolve the underlying u64 address of a non-GM reinterpret_cast source:
// tiles contribute their `.data()` pointer, plain pointers pass through.
Value reinterpretCastBaseAddress(
    ConversionPatternRewriter& rewriter, Location loc, Value source, pto::AddressSpace as, StringRef elemTok,
    Type u64Ty)
{
    Value rawPtr = source;
    if (auto ot = dyn_cast<emitc::OpaqueType>(source.getType())) {
        // Only Tiles have a `.data()` member. For plain address-space pointers
        // (e.g. `__ubuf__ float*`), use the pointer value directly.
        if (ot.getValue().starts_with("Tile<")) {
            rawPtr = materializeTileDataValue(rewriter, loc, source, as, elemTok);
        }
    }

    return coerceToU64Address(rewriter, loc, rawPtr, u64Ty);
}

//===----------------------------------------------------------------------===//
// pto.taddc lowering -> TADDC(dst, src0, src1, src2)
//===----------------------------------------------------------------------===//

// Reinterpret an alloc_tile address operand as u64 and TASSIGN it to the
// freshly created tile variable.
void assignTileAddress(ConversionPatternRewriter& rewriter, Location loc, MLIRContext* ctx, Value tile, Value addr)
{
    addr = peelUnrealized(addr);
    auto u64Ty = emitc::OpaqueType::get(ctx, "uint64_t");
    bool isPointerLike =
        isa<emitc::PointerType>(addr.getType()) ||
        (isa<emitc::OpaqueType>(addr.getType()) && cast<emitc::OpaqueType>(addr.getType()).getValue().ends_with("*"));
    if (isPointerLike) {
        auto rcU64 = rewriter.getArrayAttr({emitc::OpaqueAttr::get(ctx, "uint64_t")});
        addr =
            rewriter.create<emitc::CallOpaqueOp>(loc, u64Ty, "reinterpret_cast", ArrayAttr{}, rcU64, ValueRange{addr})
                .getResult(0);
    } else if (addr.getType() != u64Ty) {
        addr = rewriter.create<emitc::CastOp>(loc, u64Ty, addr).getResult();
    }

    rewriter.create<emitc::CallOpaqueOp>(loc, TypeRange{}, "TASSIGN", ArrayAttr{}, ArrayAttr{}, ValueRange{tile, addr});
}

FailureOr<Value> createEmitCTileVariable(
    ConversionPatternRewriter& rewriter, Location loc, const TypeConverter* typeConverter, pto::TileBufType tileTy,
    bool initializeDynamicValidToShape)
{
    auto tileTypeString = getEmitCTileTypeString(tileTy);
    if (!tileTypeString) {
        return failure();
    }

    Type convertedTy = typeConverter->convertType(tileTy);
    if (!convertedTy) {
        convertedTy = emitc::OpaqueType::get(rewriter.getContext(), *tileTypeString);
    }

    if (initializeDynamicValidToShape && tileTy.hasDynamicValid()) {
        auto shape = tileTy.getShape();
        if (shape.size() != mlir::pto::kValue2 || llvm::is_contained(shape, ShapedType::kDynamic)) {
            return failure();
        }
        Type i32Ty = emitc::OpaqueType::get(rewriter.getContext(), "int32_t");
        pto::BLayout blayout = getTileBufBLayoutValue(tileTy.getConfigAttr());
        const bool scalePackedFp4Dim = shouldScalePackedFp4TileDimensions(tileTy.getMemorySpace());
        SmallVector<Value, mlir::pto::kValue2> constructorArgs;
        constructorArgs.push_back(makeEmitCIntConstant(
            rewriter, loc, i32Ty,
            renderTileTemplateDim(shape[0], tileTy.getElementType(), blayout, 0, scalePackedFp4Dim)));
        constructorArgs.push_back(makeEmitCIntConstant(
            rewriter, loc, i32Ty,
            renderTileTemplateDim(shape[1], tileTy.getElementType(), blayout, 1, scalePackedFp4Dim)));
        return rewriter
            .create<emitc::CallOpaqueOp>(loc, convertedTy, *tileTypeString, ArrayAttr{}, ArrayAttr{}, constructorArgs)
            .getResult(0);
    }

    Value tile =
        rewriter
            .create<emitc::VariableOp>(
                loc, getEmitCVariableResultType(convertedTy), emitc::OpaqueAttr::get(rewriter.getContext(), ""))
            .getResult();
    return loadEmitCVariableIfNeeded(rewriter, loc, tile);
}

//===----------------------------------------------------------------------===//
// SCF Control-Flow Pre-Lowering
// SCF ops are pre-lowered into EmitC-supported forms before translation.
// EmitC translation supports `emitc.for`/`emitc.if` plus CFG-style
// `cf.br`/`cf.cond_br`. Upstream SCFToEmitC patterns only cover `scf.for` and
// `scf.if`, so we pre-lower some SCF ops into those supported forms.
//===----------------------------------------------------------------------===//

FailureOr<Value> buildGlobalTensorViewFromPointer(
    ConversionPatternRewriter& rewriter, Location loc, Value ptr, Type elemTy, ArrayRef<int64_t> shape,
    ArrayRef<int64_t> strides, std::optional<SpecialGlobalTensorTypeSpec> specialSpec, StringRef layoutEnum)
{
    if (llvm::any_of(shape, [](int64_t dim) { return dim == ShapedType::kDynamic; }))
        return failure();

    auto* ctx = rewriter.getContext();
    std::string shapeType;
    std::string strideType;
    if (specialSpec) {
        shapeType = specialSpec->shapeTypeExpr;
        strideType = specialSpec->strideTypeExpr;
        layoutEnum = specialSpec->layoutEnum;
    } else {
        SmallVector<int64_t> rowMajorStrides;
        ArrayRef<int64_t> effectiveStrides = strides;
        if (effectiveStrides.empty()) {
            rowMajorStrides = buildRowMajorStrides(shape);
            effectiveStrides = rowMajorStrides;
        }
        SmallVector<int64_t, kValue5> shape5D;
        SmallVector<int64_t, kValue5> stride5D;
        buildGlobalTensorShapeAndStride(shape, effectiveStrides, shape5D, stride5D);
        shapeType = "pto::Shape<" + joinIntTemplateParams(shape5D) + ">";
        strideType = "pto::Stride<" + joinIntTemplateParams(stride5D) + ">";
    }
    auto shapeVal =
        rewriter
            .create<emitc::CallOpaqueOp>(
                loc, emitc::OpaqueType::get(ctx, shapeType), shapeType, ArrayAttr{}, ArrayAttr{}, ValueRange{})
            .getResult(0);
    auto strideVal =
        rewriter
            .create<emitc::CallOpaqueOp>(
                loc, emitc::OpaqueType::get(ctx, strideType), strideType, ArrayAttr{}, ArrayAttr{}, ValueRange{})
            .getResult(0);

    // Keep the GlobalTensor template descriptors identical to the constructor
    // arguments, including the specialized MX shape and stride types.
    std::string gtTypeStr = "GlobalTensor<" + getElemTypeStringForGT(elemTy) + ", " + shapeType + ", " + strideType +
                            ", " + layoutEnum.str() + ">";
    auto gtType = emitc::OpaqueType::get(ctx, gtTypeStr);
    auto gt = rewriter.create<emitc::CallOpaqueOp>(
        loc, gtType, gtTypeStr, ArrayAttr{}, ArrayAttr{}, ValueRange{ptr, shapeVal, strideVal});
    return gt.getResult(0);
}

// Right-align runtime shape/stride values to 5 dims: leading shape dims are
// 1, leading strides derive by tight packing (or 1 in the fully-dynamic case).
std::pair<SmallVector<Value, mlir::pto::kValue5>, SmallVector<Value, mlir::pto::kValue5>> buildRuntime5DValues(
    ConversionPatternRewriter& rewriter, Location loc, ValueRange runtimeShape, ValueRange runtimeStrides,
    int64_t shift)
{
    SmallVector<Value, mlir::pto::kValue5> shapeValues;
    SmallVector<Value, mlir::pto::kValue5> strideValues;
    for (int64_t dim = 0; dim < shift; ++dim)
        shapeValues.push_back(makeViewIndexConstant(rewriter, loc, 1));
    for (Value value : runtimeShape) {
        shapeValues.push_back(castViewIndexToEmitC(rewriter, loc, value));
    }

    strideValues.resize(mlir::pto::kValue5);
    for (auto [index, value] : llvm::enumerate(runtimeStrides)) {
        strideValues[shift + static_cast<int64_t>(index)] = castViewIndexToEmitC(rewriter, loc, value);
    }
    if (shift == mlir::pto::kValue5) {
        for (int64_t dim = 0; dim < mlir::pto::kValue5; ++dim)
            strideValues[dim] = makeViewIndexConstant(rewriter, loc, 1);
    } else {
        for (int64_t dim = shift - 1; dim >= 0; --dim) {
            strideValues[dim] =
                rewriter
                    .create<emitc::MulOp>(
                        loc, strideValues[dim + 1].getType(), shapeValues[dim + 1], strideValues[dim + 1])
                    .getResult();
        }
    }
    return {shapeValues, strideValues};
}

// Non-packed MX descriptors encode the major logical stride in DIM_2.
constexpr int64_t kNonPackedMxPhysicalStrideDim = 2;

std::optional<NonPackedMxStrideMapping> getNonPackedMxStrideMapping(StringRef layoutEnum)
{
    if (layoutEnum == "pto::Layout::MX_A_ND") {
        return NonPackedMxStrideMapping{0, 1};
    }
    if (layoutEnum == "pto::Layout::MX_A_DN") {
        return NonPackedMxStrideMapping{1, kValue2};
    }
    if (layoutEnum == "pto::Layout::MX_B_ND") {
        return NonPackedMxStrideMapping{0, kValue2};
    }
    if (layoutEnum == "pto::Layout::MX_B_DN") {
        return NonPackedMxStrideMapping{1, 1};
    }
    return std::nullopt;
}

bool isNonPackedMxLayout(StringRef layoutEnum)
{
    return getNonPackedMxStrideMapping(layoutEnum).has_value();
}

static std::optional<std::pair<int64_t, int64_t>> getNonPackedMxDescriptorProducts(
    ArrayRef<int64_t> shape, ArrayRef<int64_t> strides, NonPackedMxStrideMapping mapping)
{
    bool hasRankTwo = shape.size() == kTileRank && strides.size() == kTileRank;
    if (!hasRankTwo) {
        return std::nullopt;
    }
    auto isNonPositive = [](int64_t value) { return !ShapedType::isDynamic(value) && value <= 0; };
    int64_t majorStride = strides[mapping.majorDim];
    int64_t minorStride = strides[mapping.getMinorDim()];
    int64_t pairExtent = shape[mapping.getPairDim()];
    bool hasNonPositiveMetadata = llvm::any_of(shape, isNonPositive) || isNonPositive(majorStride);
    bool hasInvalidMinorStride = !ShapedType::isDynamic(minorStride) && minorStride != 1;
    bool hasPartialPair = !ShapedType::isDynamic(pairExtent) && pairExtent % kValue2 != 0;
    if (hasNonPositiveMetadata || hasInvalidMinorStride || hasPartialPair) {
        return std::nullopt;
    }
    int64_t physicalStride = ShapedType::kDynamic;
    int64_t totalElements = ShapedType::kDynamic;
    bool strideOverflows = !ShapedType::isDynamic(majorStride) &&
                           llvm::MulOverflow(majorStride, mapping.minorAddressStride, physicalStride);
    if (strideOverflows) {
        return std::nullopt;
    }
    bool shapeOverflows =
        !llvm::is_contained(shape, ShapedType::kDynamic) && llvm::MulOverflow(shape[0], shape[1], totalElements);
    if (shapeOverflows) {
        return std::nullopt;
    }
    return std::pair{totalElements, physicalStride};
}

bool isValidNonPackedMxDescriptor(ArrayRef<int64_t> shape, ArrayRef<int64_t> strides, NonPackedMxStrideMapping mapping)
{
    return getNonPackedMxDescriptorProducts(shape, strides, mapping).has_value();
}

static std::optional<SpecialGlobalTensorTypeSpec> getStaticNonPackedMxSpec(
    ArrayRef<int64_t> shape, ArrayRef<int64_t> strides, StringRef element, StringRef layout,
    NonPackedMxStrideMapping mapping)
{
    bool hasStaticStrides = !llvm::is_contained(strides, ShapedType::kDynamic);
    bool hasStaticShape = !llvm::is_contained(shape, ShapedType::kDynamic);
    if (!hasStaticStrides || !hasStaticShape) {
        return std::nullopt;
    }
    auto products = getNonPackedMxDescriptorProducts(shape, strides, mapping);
    if (!products) {
        return std::nullopt;
    }
    auto [totalElements, physicalStride] = *products;
    SmallVector<int64_t, kValue5> physicalStrides{totalElements, totalElements, physicalStride, kValue2, 1};
    std::string dims = element.str() + ", " + std::to_string(shape[0]) + ", " + std::to_string(shape[1]) +
                       ", " + layout.str();
    return SpecialGlobalTensorTypeSpec{
        "TileShape2D<" + dims + ">", "pto::Stride<" + joinIntTemplateParams(physicalStrides) + ">", layout.str()};
}

std::optional<SpecialGlobalTensorTypeSpec> getSpecialGlobalTensorTypeSpecForLayout(
    std::optional<mlir::pto::Layout> layout, ArrayRef<int64_t> shape, Type elemTy, ArrayRef<int64_t> strides)
{
    bool hasScaleElementType = isF8E8M0ElemType(elemTy);
    size_t shapeRank = shape.size();
    if (!layout || !hasScaleElementType || shapeRank != kTileRank) {
        return std::nullopt;
    }

    std::string layoutEnum = layoutToEmitCString(*layout);
    std::string elemType = getEmitCScalarTypeToken(elemTy);
    if (auto mapping = getNonPackedMxStrideMapping(layoutEnum)) {
        return getStaticNonPackedMxSpec(shape, strides, elemType, layoutEnum, *mapping);
    }
    if (*layout != Layout::MX_A_ZZ && *layout != Layout::MX_B_NN) {
        return std::nullopt;
    }

    // PTO-ISA uses -1, not ShapedType::kDynamic, for runtime dimensions.
    constexpr int64_t ptoDynamic = -1;
    int64_t logicalRows = ShapedType::isDynamic(shape[0]) ? ptoDynamic : shape[0];
    int64_t logicalCols = ShapedType::isDynamic(shape[1]) ? ptoDynamic : shape[1];

    // PTO-ISA divides the fractal axis by 16 without rounding. Preserve the
    // logical view in IR, but describe the complete blocks already in GM.
    int64_t& extent = *layout == Layout::MX_A_ZZ ? logicalRows : logicalCols;
    constexpr int64_t block = 16;
    if (extent != ptoDynamic) {
        bool isOutOfRange = extent < 0 || extent > std::numeric_limits<int64_t>::max() - (block - 1);
        if (isOutOfRange) {
            return std::nullopt;
        }
        extent = ((extent + block - 1) / block) * block;
    }
    std::string dims = elemType + ", " + std::to_string(logicalRows) + ", " + std::to_string(logicalCols) +
                       ", " + layoutEnum;
    return SpecialGlobalTensorTypeSpec{"TileShape2D<" + dims + ">", "BaseShape2D<" + dims + ">", layoutEnum};
}

void alignRuntimeMxFractalShape(
    ConversionPatternRewriter& rewriter, Location loc, StringRef layoutEnum, SmallVectorImpl<Value>& shape)
{
    bool isA = layoutEnum == "pto::Layout::MX_A_ZZ";
    bool isB = layoutEnum == "pto::Layout::MX_B_NN";
    if (!isA && !isB) {
        return;
    }
    unsigned dim = isA ? 0 : 1;
    Value extent = castViewIndexToEmitC(rewriter, loc, shape[dim]);
    Value block = makeViewIndexConstant(rewriter, loc, 16);
    Value zero = makeViewIndexConstant(rewriter, loc, 0);
    Value quotient = rewriter.create<emitc::DivOp>(loc, extent.getType(), extent, block);
    Value remainder = rewriter.create<emitc::RemOp>(loc, extent.getType(), extent, block);
    Value hasTail = rewriter.create<emitc::CmpOp>(loc, rewriter.getI1Type(), emitc::CmpPredicate::ne, remainder, zero);
    Value tail = castViewIndexToEmitC(rewriter, loc, hasTail);
    Value blocks = rewriter.create<emitc::AddOp>(loc, extent.getType(), quotient, tail);
    // The padded extent must fit the index range and the backing allocation.
    // Divide before adding the tail to avoid an intermediate extent + 15.
    shape[dim] = rewriter.create<emitc::MulOp>(loc, extent.getType(), blocks, block);
}

static Value createRuntimeGlobalTensorWithShape(
    ConversionPatternRewriter& rewriter, Location loc, Value ptr, Type elemTy, ArrayRef<int64_t> staticShape,
    StringRef layoutEnum, Value shape, StringRef strideType, ValueRange strideValues)
{
    Value stride = rewriter
                       .create<emitc::CallOpaqueOp>(
                           loc, emitc::OpaqueType::get(rewriter.getContext(), strideType), strideType, ArrayAttr{},
                           ArrayAttr{}, strideValues)
                       .getResult(0);
    auto resultType = getRuntimeGlobalTensorOpaqueType(rewriter.getContext(), elemTy, staticShape, layoutEnum);
    return rewriter
        .create<emitc::CallOpaqueOp>(
            loc, resultType, resultType.getValue(), ArrayAttr{}, ArrayAttr{}, ValueRange{ptr, shape, stride})
        .getResult(0);
}

static Value createRuntimeGlobalTensor(
    ConversionPatternRewriter& rewriter, Location loc, Value ptr, Type elemTy, ArrayRef<int64_t> staticShape,
    StringRef layoutEnum, StringRef shapeType, StringRef strideType, ValueRange shapeValues, ValueRange strideValues)
{
    Value shape = rewriter
                      .create<emitc::CallOpaqueOp>(
                          loc, emitc::OpaqueType::get(rewriter.getContext(), shapeType), shapeType, ArrayAttr{},
                          ArrayAttr{}, shapeValues)
                      .getResult(0);
    return createRuntimeGlobalTensorWithShape(
        rewriter, loc, ptr, elemTy, staticShape, layoutEnum, shape, strideType, strideValues);
}

static FailureOr<Value> buildRuntimeMxGlobalTensor(
    ConversionPatternRewriter& rewriter, Location loc, Value ptr, Type elemTy, ArrayRef<int64_t> staticShape,
    ValueRange runtimeShape, ValueRange runtimeStrides, StringRef layoutEnum, bool hasPackedMxBackingStrides)
{
    if (staticShape.size() != mlir::pto::kValue2) {
        return failure();
    }
    std::string dims = getElemTypeStringForGT(elemTy) + ", -1, -1, " + layoutEnum.str();
    std::string shapeType = "TileShape2D<" + dims + ">";
    std::string strideType = getRuntimeMxStrideType(elemTy, layoutEnum);
    if (strideType.empty()) {
        return failure();
    }
    SmallVector<Value, kValue2> logicalShape(runtimeShape.begin(), runtimeShape.end());
    alignRuntimeMxFractalShape(rewriter, loc, layoutEnum, logicalShape);
    SmallVector<Value, kValue5> strideValues;
    auto mapping = getNonPackedMxStrideMapping(layoutEnum);
    if (!mapping) {
        // Packed partitions retain physical strides from the backing tensor.
        ValueRange strideArgs = hasPackedMxBackingStrides ? runtimeStrides : ValueRange(logicalShape);
        strideValues.assign(strideArgs.begin(), strideArgs.end());
        return createRuntimeGlobalTensor(
            rewriter, loc, ptr, elemTy, staticShape, layoutEnum, shapeType, strideType, logicalShape, strideValues);
    }
    Value shape = rewriter
                      .create<emitc::CallOpaqueOp>(
                          loc, emitc::OpaqueType::get(rewriter.getContext(), shapeType), shapeType, ArrayAttr{},
                          ArrayAttr{}, logicalShape)
                      .getResult(0);
    Value rows = castViewIndexToEmitC(rewriter, loc, runtimeShape[0]);
    Value cols = castViewIndexToEmitC(rewriter, loc, runtimeShape[1]);
    Value totalElements = rewriter.create<emitc::MulOp>(loc, rows.getType(), rows, cols).getResult();
    Value two = makeViewIndexConstant(rewriter, loc, mlir::pto::kValue2);
    Value one = makeViewIndexConstant(rewriter, loc, 1);
    Value physicalStride = castViewIndexToEmitC(rewriter, loc, runtimeStrides[mapping->majorDim]);
    if (mapping->minorAddressStride != 1) {
        physicalStride = rewriter.create<emitc::MulOp>(loc, physicalStride.getType(), physicalStride, two);
    }
    strideValues = {totalElements, totalElements, physicalStride, two, one};
    return createRuntimeGlobalTensorWithShape(
        rewriter, loc, ptr, elemTy, staticShape, layoutEnum, shape, strideType, strideValues);
}

FailureOr<Value> buildRuntimeGlobalTensor(
    ConversionPatternRewriter& rewriter, Location loc, Value ptr, Type elemTy, ArrayRef<int64_t> staticShape,
    ValueRange runtimeShape, ValueRange runtimeStrides, StringRef layoutEnum, bool hasPackedMxBackingStrides)
{
    size_t strideRank = hasPackedMxBackingStrides ? kValue5 : staticShape.size();
    bool hasPackedMxLayout = layoutEnum == "pto::Layout::MX_A_ZZ" || layoutEnum == "pto::Layout::MX_B_NN";
    bool hasInvalidBackingStrides = hasPackedMxBackingStrides && !hasPackedMxLayout;
    const bool hasInvalidRank = staticShape.size() > mlir::pto::kValue5 || runtimeShape.size() != staticShape.size() ||
                                runtimeStrides.size() != strideRank;
    if (hasInvalidRank || hasInvalidBackingStrides) {
        return failure();
    }

    if (layoutEnum.starts_with("pto::Layout::MX_")) {
        return buildRuntimeMxGlobalTensor(
            rewriter, loc, ptr, elemTy, staticShape, runtimeShape, runtimeStrides,
            layoutEnum, hasPackedMxBackingStrides);
    }

    SmallVector<int64_t, mlir::pto::kValue5> shape5D(mlir::pto::kValue5, 1);
    SmallVector<int64_t, mlir::pto::kValue5> stride5D(mlir::pto::kValue5, -1);
    int64_t shift = 5 - static_cast<int64_t>(staticShape.size());
    for (auto [index, dim] : llvm::enumerate(staticShape)) {
        shape5D[shift + static_cast<int64_t>(index)] = ShapedType::isDynamic(dim) ? -1 : dim;
    }

    std::string shapeType = "pto::Shape<" + joinIntTemplateParams(shape5D) + ">";
    std::string strideType = "pto::Stride<" + joinIntTemplateParams(stride5D) + ">";
    auto [shapeValues, strideValues] = buildRuntime5DValues(rewriter, loc, runtimeShape, runtimeStrides, shift);

    return createRuntimeGlobalTensor(
        rewriter, loc, ptr, elemTy, staticShape, layoutEnum, shapeType, strideType, shapeValues, strideValues);
}

FailureOr<Value> buildSyncAllGlobalTensorFromPointer(
    ConversionPatternRewriter& rewriter, Location loc, Value ptr, Type elemTy)
{
    constexpr int64_t kWorkspaceElements = 16;
    SmallVector<int64_t, 1> shape{kWorkspaceElements};
    SmallVector<int64_t, 1> strides{1};
    return buildGlobalTensorViewFromPointer(rewriter, loc, ptr, elemTy, shape, strides);
}

Value castViewIndexToEmitC(ConversionPatternRewriter& rewriter, Location loc, Value value)
{
    Type indexTy = emitc::OpaqueType::get(rewriter.getContext(), "int64_t");
    value = peelUnrealized(value);
    if (value.getType() == indexTy) {
        return value;
    }
    return rewriter.create<emitc::CastOp>(loc, indexTy, value).getResult();
}

Value getRuntimeGlobalTensorMetadata(
    ConversionPatternRewriter& rewriter, Location loc, Value tensor, Value logicalDim, int64_t rank, bool isStride)
{
    Value dim = castViewIndexToEmitC(rewriter, loc, logicalDim);
    int64_t shift = 5 - rank;
    if (shift != 0) {
        dim = rewriter.create<emitc::AddOp>(loc, dim.getType(), dim, makeViewIndexConstant(rewriter, loc, shift))
                  .getResult();
    }
    StringRef marker =
        isStride ? StringRef("PTOAS__GLOBAL_TENSOR_GET_STRIDE") : StringRef("PTOAS__GLOBAL_TENSOR_GET_SHAPE");
    return rewriter
        .create<emitc::CallOpaqueOp>(loc, dim.getType(), marker, ArrayAttr{}, ArrayAttr{}, ValueRange{tensor, dim})
        .getResult(0);
}

SmallVector<Value, kTileRank> getRuntimeNonPackedMxViewStrides(
    ConversionPatternRewriter& rewriter, Location loc, Value tensor, StringRef layoutEnum)
{
    auto mapping = getNonPackedMxStrideMapping(layoutEnum);
    if (!mapping) {
        return {};
    }
    Value dim = makeViewIndexConstant(rewriter, loc, kNonPackedMxPhysicalStrideDim);
    constexpr bool isStride = true;
    Value majorStride = getRuntimeGlobalTensorMetadata(rewriter, loc, tensor, dim, kValue5, isStride);
    if (mapping->minorAddressStride != 1) {
        Value factor = makeViewIndexConstant(rewriter, loc, kValue2);
        majorStride = rewriter.create<emitc::DivOp>(loc, majorStride.getType(), majorStride, factor);
    }
    SmallVector<Value, kTileRank> strides(kTileRank, makeViewIndexConstant(rewriter, loc, 1));
    strides[mapping->majorDim] = majorStride;
    return strides;
}

std::optional<int64_t> getStaticIndexLikeValue(Value value)
{
    if (!value) {
        return std::nullopt;
    }
    if (auto cst = value.getDefiningOp<arith::ConstantIndexOp>()) {
        return cst.value();
    }
    if (auto cst = value.getDefiningOp<arith::ConstantIntOp>()) {
        return cst.value();
    }
    if (auto cst = value.getDefiningOp<arith::ConstantOp>()) {
        if (auto intAttr = dyn_cast<IntegerAttr>(cst.getValue())) {
            return getIntegerAttrSignedValue(intAttr);
        }
    }
    return std::nullopt;
}

Value makeViewIndexConstant(ConversionPatternRewriter& rewriter, Location loc, int64_t value)
{
    return makeEmitCIntConstant(rewriter, loc, emitc::OpaqueType::get(rewriter.getContext(), "int64_t"), value);
}

bool parseIntegerTemplateList(StringRef token, StringRef marker, SmallVectorImpl<int64_t>& values)
{
    size_t pos = token.find(marker);
    if (pos == StringRef::npos) {
        return false;
    }
    pos += marker.size();
    size_t end = token.find('>', pos);
    if (end == StringRef::npos) {
        return false;
    }

    SmallVector<StringRef, mlir::pto::kValue8> parts;
    token.slice(pos, end).split(parts, ',');
    values.clear();
    for (StringRef part : parts) {
        int64_t value = 0;
        if (part.trim().getAsInteger(mlir::pto::kValue10, value)) {
            return false;
        }
        values.push_back(value);
    }
    return true;
}

bool partitionViewHasStaticResultShape(pto::PartitionViewOp op)
{
    auto resTy = dyn_cast<pto::PartitionTensorViewType>(op.getResult().getType());
    if (!resTy) {
        return false;
    }

    int64_t sourceRank = 0;
    if (auto srcTy = dyn_cast<pto::TensorViewType>(op.getSource().getType())) {
        sourceRank = srcTy.getRank();
    } else if (auto srcTy = dyn_cast<pto::PartitionTensorViewType>(op.getSource().getType())) {
        sourceRank = srcTy.getRank();
    } else {
        return false;
    }

    bool hasInvalidOffsets = op.getOffsets().size() != static_cast<size_t>(sourceRank);
    bool hasInvalidSizes = op.getSizes().size() != static_cast<size_t>(sourceRank);
    if (hasInvalidOffsets || hasInvalidSizes) {
        return false;
    }

    for (auto [idx, value] : llvm::enumerate(op.getSizes())) {
        auto cst = getStaticIndexLikeValue(value);
        if (!cst) {
            return false;
        }
        int64_t resultDim = resTy.getShape()[idx];
        if (resultDim != ShapedType::kDynamic && resultDim != *cst) {
            return false;
        }
    }
    return true;
}

FailureOr<std::string> getPipeDataTypeToken(Value value)
{
    auto opaqueTy = dyn_cast<emitc::OpaqueType>(value.getType());
    if (!opaqueTy) {
        return failure();
    }
    StringRef token = opaqueTy.getValue();
    if (!token.contains("Tile<") && !token.contains("GlobalTensor<")) {
        return failure();
    }
    return token.str();
}

LogicalResult getStaticTensorViewStrides(
    Value source, Value convertedSource, int64_t rank, SmallVectorImpl<int64_t>& strides)
{
    strides.clear();

    while (auto partition = source.getDefiningOp<pto::PartitionViewOp>()) {
        source = partition.getSource();
    }
    if (auto makeView = source.getDefiningOp<pto::MakeTensorViewOp>()) {
        if (static_cast<int64_t>(makeView.getStrides().size()) != rank) {
            return failure();
        }
        for (Value strideValue : makeView.getStrides()) {
            auto cst = getStaticIndexLikeValue(strideValue);
            if (!cst) {
                return failure();
            }
            strides.push_back(*cst);
        }
        return success();
    }

    Value src = peelUnrealized(convertedSource);
    auto opaqueTy = dyn_cast<emitc::OpaqueType>(src.getType());
    if (!opaqueTy) {
        return failure();
    }

    SmallVector<int64_t, kValue5> stride5D;
    StringRef token = opaqueTy.getValue();
    bool hasParsedStride = parseIntegerTemplateList(token, "pto::Stride<", stride5D) ||
                           parseIntegerTemplateList(token, "Stride<", stride5D);
    bool hasValidRank = rank >= 0 && static_cast<int64_t>(stride5D.size()) >= rank;
    if (!hasParsedStride || !hasValidRank) {
        return failure();
    }

    StringRef layoutEnum = token.rsplit(',').second.trim();
    bool hasMxRanks = rank == kTileRank && stride5D.size() == kValue5;
    bool hasLayoutEnum = layoutEnum.consume_back(">");
    auto mapping = (hasMxRanks && hasLayoutEnum) ? getNonPackedMxStrideMapping(layoutEnum) : std::nullopt;
    if (!mapping) {
        strides.append(stride5D.end() - rank, stride5D.end());
        return success();
    }

    int64_t physicalStride = stride5D[kNonPackedMxPhysicalStrideDim];
    if (physicalStride <= 0 || physicalStride % mapping->minorAddressStride != 0) {
        return failure();
    }
    strides.assign(kTileRank, 1);
    strides[mapping->majorDim] = physicalStride / mapping->minorAddressStride;
    return success();
}

} // namespace pto
} // namespace mlir
