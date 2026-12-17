// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Included by PTO.cpp as part of the PTO IR implementation translation unit.

static LogicalResult verifyAccInMatchesDst(Operation *op, Type accInTy,
                                           Type dstTy) {
  if (getElemTy(accInTy) != getElemTy(dstTy)) {
    return op->emitOpError(
        "expects acc_in and dst to have the same element type");
  }
  return verifyTileBufSameValidShape(op, accInTy, dstTy, "acc_in", "dst");
}

LogicalResult mlir::pto::TMatmulAccOp::verify() {
    auto verifyA2A3 = [this]() -> LogicalResult {
        if (failed(verifyAccTileCommon(*this, getAccIn().getType(), "acc_in")) ||
            failed(verifyMatTileOperands(*this, getLhs().getType(), getRhs().getType(), getDst().getType())) ||
            failed(verifyAccInMatchesDst(*this, getAccIn().getType(), getDst().getType()))) {
            return failure();
        }
        return success();
    };
    auto verifyA5 = [this]() -> LogicalResult {
        if (failed(verifyMatmulTypeTriple(
                *this, getElemTy(getLhs().getType()), getElemTy(getRhs().getType()), getElemTy(getDst().getType())))) {
            return failure();
        }
        if (failed(verifyAccTileCommon(*this, getAccIn().getType(), "acc_in")) ||
            failed(verifyMatTileOperands(
                *this, getLhs().getType(), getRhs().getType(), getDst().getType(),
                /*allowLowPrecision=*/true)) ||
            failed(verifyAccInMatchesDst(*this, getAccIn().getType(), getDst().getType()))) {
            return failure();
        }
        return success();
    };
    if (failed(dispatchVerifierByArch(getOperation(), verifyA2A3, verifyA5)))
        return failure();
    return verifyMatmulTf32Mode(getOperation(), getTf32Mode(), getLhs().getType(),
                                getRhs().getType(), getDst().getType());
}

LogicalResult mlir::pto::TGemvAccOp::verify() {
  auto verifyA2A3 = [this]() -> LogicalResult {
    if (failed(verifyAccTileCommon(*this, getAccIn().getType(), "acc_in"))) {
      return failure();
    }
    if (failed(verifyGemvTileOperands(*this, getLhs().getType(), getRhs().getType(),
                                      getDst().getType()))) {
      return failure();
    }
    return verifyAccInMatchesDst(*this, getAccIn().getType(), getDst().getType());
  };
  auto verifyA5 = [this]() -> LogicalResult {
    if (failed(verifyMatmulTypeTriple(
            *this, getElemTy(getLhs().getType()), getElemTy(getRhs().getType()),
            getElemTy(getDst().getType())))) {
      return failure();
    }
    if (failed(verifyAccTileCommon(*this, getAccIn().getType(), "acc_in"))) {
      return failure();
    }
    if (failed(verifyGemvTileOperands(*this, getLhs().getType(), getRhs().getType(),
                                      getDst().getType(),
                                      /*allowLowPrecision=*/true))) {
      return failure();
    }
    return verifyAccInMatchesDst(*this, getAccIn().getType(), getDst().getType());
  };
  return dispatchVerifierByArch(getOperation(), verifyA2A3, verifyA5);
}

//===----------------------------------------------------------------------===//
// inferReturnTypes() for matmul ops (keep your existing code)
//===----------------------------------------------------------------------===
[[maybe_unused]] static mlir::Type inferMatmulTileResult2DFromAB(MLIRContext *context, ValueRange operands) {
    if (operands.size() < mlir::pto::kValue2) {
        return mlir::Type();
    }

  auto lhsTile = dyn_cast<mlir::pto::TileType>(operands[0].getType());
  auto rhsTile = dyn_cast<mlir::pto::TileType>(operands[1].getType());
  if (!lhsTile || !rhsTile) {
    return mlir::Type();
  }

  Type elemTy = lhsTile.getElementType();

  if (operands.size() >= mlir::pto::kValue3) {
      if (auto biasTile = dyn_cast<mlir::pto::TileType>(operands[2].getType())) {
          return mlir::pto::TileType::get(context, biasTile.getShape(), elemTy);
      }
  }

  auto lhsShape = lhsTile.getShape();
  auto rhsShape = rhsTile.getShape();
  if (lhsShape.size() >= mlir::pto::kValue2 && rhsShape.size() >= mlir::pto::kValue2) {
      int64_t M = lhsShape[0];
      int64_t N = rhsShape[1];
      llvm::SmallVector<int64_t, mlir::pto::kValue2> outShape = {M, N};
      return mlir::pto::TileType::get(context, outShape, elemTy);
  }

  return mlir::Type();
}

[[maybe_unused]] static RankedTensorType inferMatmulResult2DFromAB(ValueRange operands) {
    if (operands.size() < mlir::pto::kValue2) {
        return RankedTensorType();
    }

  auto lhsTy = dyn_cast<RankedTensorType>(operands[0].getType());
  auto rhsTy = dyn_cast<RankedTensorType>(operands[1].getType());
  if (!lhsTy || !rhsTy) {
    return RankedTensorType();
  }

  Type elemTy = lhsTy.getElementType();

  if (operands.size() >= mlir::pto::kValue3) {
      if (auto biasRT = dyn_cast<RankedTensorType>(operands[2].getType())) {
          return RankedTensorType::get(biasRT.getShape(), elemTy);
      }
  }

  if (lhsTy.getRank() >= mlir::pto::kValue2 && rhsTy.getRank() >= mlir::pto::kValue2) {
      int64_t M = lhsTy.getDimSize(0);
      int64_t N = rhsTy.getDimSize(1);
      return RankedTensorType::get({M, N}, elemTy);
  }

  return RankedTensorType();
}

[[maybe_unused]] static RankedTensorType inferAccReturnFromAccIn(ValueRange operands) {
  if (operands.empty()) {
    return RankedTensorType();
  }
  if (auto accRT = dyn_cast<RankedTensorType>(operands[0].getType())) {
    return accRT;
  }
  return RankedTensorType();
}

namespace mlir {
namespace pto {
static LogicalResult parseShapeAndElem(AsmParser &parser,
                                       SmallVectorImpl<int64_t> &shape,
                                       Type &elementType,
                                       bool allowDynamic) {
  if (parser.parseLess()) {
    return failure();
  }

  if (parser.parseDimensionList(shape, allowDynamic)) {
    return failure();
  }

  if (parser.parseType(elementType)) {
    return failure();
  }

  if (parser.parseGreater()) {
    return failure();
  }

  return success();
}

static void printShapeAndElem(AsmPrinter &printer,
                              ArrayRef<int64_t> shape,
                              Type elementType) {
  printer << "<";
  for (auto d : shape) {
    if (d == ShapedType::kDynamic) {
      printer << "?";
    } else {
      printer << d;
}
    printer << "x";
  }
  printer.printType(elementType);
  printer << ">";
}

static LogicalResult parseViewShapeElemAndLayout(
    AsmParser &parser, SmallVectorImpl<int64_t> &shape, Type &elementType,
    Attribute &layout, bool allowDynamic) {
  bool parseFailed =
      parser.parseLess() || parser.parseDimensionList(shape, allowDynamic) ||
      parser.parseType(elementType);
  if (parseFailed) {
    return failure();
  }
  if (succeeded(parser.parseOptionalComma())) {
    // A view carries either a generic GlobalTensor layout (#pto.layout) or a
    // conv storage layout (#pto.conv_layout). The latter lets a GM view that
    // already holds conv-formatted data feed pto.tload straight into a
    // conv tile without an intermediate conversion.
    Attribute parsedLayout;
    if (parser.parseAttribute(parsedLayout)) {
      return failure();
    }
    if (!isa<LayoutAttr, ConvLayoutAttr>(parsedLayout)) {
      parser.emitError(parser.getCurrentLocation())
          << "view layout must be #pto.layout or #pto.conv_layout";
      return failure();
    }
    layout = parsedLayout;
  }
  return parser.parseGreater();
}

static void printViewShapeElemAndLayout(AsmPrinter &printer,
                                        ArrayRef<int64_t> shape,
                                        Type elementType, Attribute layout) {
  printer << "<";
  for (int64_t dim : shape) {
    if (dim == ShapedType::kDynamic) {
      printer << "?";
    } else {
      printer << dim;
    }
    printer << "x";
  }
  printer.printType(elementType);
  if (layout) {
    printer << ", ";
    printer.printAttribute(layout);
  }
  printer << ">";
}

// =============================================================================
// PartitionTensorViewType Implementation
// =============================================================================

Type PartitionTensorViewType::parse(AsmParser& odsParser)
{
    SmallVector<int64_t, mlir::pto::kValue4> shape;
    Type elemTy;
    Attribute layout;
    if (failed(parseViewShapeElemAndLayout(odsParser, shape, elemTy, layout, /*allowDynamic=*/true))) {
        return Type();
    }

    return PartitionTensorViewType::get(odsParser.getContext(), shape, elemTy, layout);
}

void PartitionTensorViewType::print(AsmPrinter& odsPrinter) const
{
    printViewShapeElemAndLayout(odsPrinter, getShape(), getElementType(), getLayout());
}

// ---- TileType ----
Type TileType::parse(AsmParser& odsParser)
{
    SmallVector<int64_t, mlir::pto::kValue4> shape;
    Type elemTy;
    if (failed(parseShapeAndElem(odsParser, shape, elemTy, /*allowDynamic=*/true))) {
        return Type();
    }
    return TileType::get(odsParser.getContext(), shape, elemTy);
}

void TileType::print(AsmPrinter& odsPrinter) const { printShapeAndElem(odsPrinter, getShape(), getElementType()); }

// ---- LocalArrayType ----
// Asm form: !pto.local_array<D1 x D2 x ... x Dk x T>
// Static shape only (no '?'). Element type must be a scalar; this is enforced
// by the type verifier below.
Type LocalArrayType::parse(AsmParser& odsParser)
{
    SmallVector<int64_t, mlir::pto::kValue4> shape;
    Type elemTy;
    if (failed(parseShapeAndElem(odsParser, shape, elemTy, /*allowDynamic=*/false))) {
        return Type();
    }
    return LocalArrayType::getChecked(
        [&odsParser]() { return odsParser.emitError(odsParser.getNameLoc()); }, odsParser.getContext(), shape, elemTy);
}

void LocalArrayType::print(AsmPrinter& odsPrinter) const
{
    printShapeAndElem(odsPrinter, getShape(), getElementType());
}

LogicalResult LocalArrayType::verify(
    llvm::function_ref<InFlightDiagnostic()> emitError,
    llvm::ArrayRef<int64_t> shape, Type elementType) {
  if (shape.empty()) {
    return emitError() << "'!pto.local_array' requires at least one dimension";
  }
  for (auto [i, d] : llvm::enumerate(shape)) {
    if (d <= 0) {
      return emitError()
             << "'!pto.local_array' dimension " << i
             << " must be a positive static size, got " << d;
    }
  }
    bool isScalarElement = elementType.isIntOrFloat();
    bool isVectorRegisterElement = mlir::isa<mlir::pto::VRegType, mlir::pto::VMIVRegType>(elementType);
    if (!isScalarElement && !isVectorRegisterElement) {
        return emitError() << "'!pto.local_array' element type must be a scalar integer or float, or a vector "
                              "register (!pto.vreg / !pto.vmi.vreg), got "
                           << elementType;
    }
  return success();
}