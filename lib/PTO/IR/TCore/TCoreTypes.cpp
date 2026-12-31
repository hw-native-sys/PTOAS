// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Type storage/builders/accessors and dialect dispatch are generated from ODS.
#include "PTO/IR/TCore/TCoreDialect.h"
#include "mlir/IR/Builders.h"
#include "llvm/Support/MathExtras.h"
#include <limits>
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

#include "PTO/IR/TCore/TCoreEnums.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "PTO/IR/TCore/TCoreTypes.cpp.inc"

namespace mlir::pto::tcore {

constexpr size_t kTCoreShapeRank = 2;
constexpr int64_t kN8ColumnAlignment = 8;

void PTODialect::initializeTypes()
{
    addTypes<
#define GET_TYPEDEF_LIST
#include "PTO/IR/TCore/TCoreTypes.cpp.inc"
    >();
}

constexpr int64_t maxTileBytes = 256 * 1024;
constexpr int64_t cellBytes = 128;

bool isInteger16Or32(Type type)
{
    return type.isSignlessInteger(16) || type.isSignlessInteger(32) || type.isUnsignedInteger(16) ||
           type.isUnsignedInteger(32);
}

int64_t getElementBitWidth(Type type)
{
    if (auto integer = dyn_cast<IntegerType>(type)) {
        unsigned width = integer.getWidth();
        if (!integer.isSigned() && (width == 8 || width == 16 || width == 32 || width == 64)) {
            return width;
        }
    }
    if (isa<F4E2M1x2Type, F4E1M2x2Type, HiF4x2Type, S4x2Type, U4x2Type>(type)) {
        return 4;
    }
    // PTO-C stores each six-bit floating-point element in one byte.
    if (isa<Float8E4M3FNType, Float8E5M2Type, HiF8Type, F8E8M0Type, F8E6M2Type, RcpE6M2Type, F6E3M2Type, F6E2M3Type>(
        type)) {
        return 8;
    }
    if (type.isF16() || type.isBF16()) {
        return 16;
    }
    if (isa<FloatTF32Type, HF32Type>(type)) {
        constexpr int64_t kFloat32StorageBits = 32;
        return kFloat32StorageBits;
    }
    if (type.isF32() || type.isF64()) {
        return type.getIntOrFloatBitWidth();
    }
    return 0;
}

static int64_t getMaxElements(Type elementType)
{
    switch (getElementBitWidth(elementType)) {
        case 4:
            return maxTileBytes * 2;
        case 8:
            return maxTileBytes;
        case 16:
            return maxTileBytes / 2;
        case 32:
            return maxTileBytes / 4;
        case 64:
            return maxTileBytes / 8;
        default:
            return 0;
    }
}

static LogicalResult verifyShape(function_ref<InFlightDiagnostic()> emitError,
                                 int64_t rows, int64_t cols, Type elementType)
{
    int64_t maxElements = getMaxElements(elementType);
    if (maxElements == 0) {
        return emitError() << "unsupported TCore element dtype: " << elementType;
    }
    // Bound both dimensions by at most 524288 before multiplying.
    if (rows <= 0 || cols <= 0 || rows > maxElements || cols > maxElements || rows * cols > maxElements) {
        return emitError() << "TCore requires positive rank-2 shapes with capacity at most 256 KiB";
    }
    return success();
}

static int64_t requiredBytes(TileLayout layout, int64_t rows, int64_t cols, int64_t bits)
{
    // The dimensions and their product are bounded by verifyShape. Compute
    // row and column extents in bits so every CELL divisor is a constant.
    switch (layout) {
        case TileLayout::RowMajor:
            // Packed rows have their own padding nibble when the column count is odd.
            return rows * llvm::divideCeil(cols * bits, 8);
        case TileLayout::M4:
            return llvm::divideCeil(rows, 4) * llvm::divideCeil(cols * bits, 256) * cellBytes;
        case TileLayout::M8:
            return llvm::divideCeil(rows, 8) * llvm::divideCeil(cols * bits, 128) * cellBytes;
        case TileLayout::M16:
            return llvm::divideCeil(rows, 16) * llvm::divideCeil(cols * bits, 64) * cellBytes;
        case TileLayout::M32:
            return llvm::divideCeil(rows, 32) * llvm::divideCeil(cols * bits, 32) * cellBytes;
        case TileLayout::N8:
            return llvm::divideCeil(rows * bits, 128) * llvm::divideCeil(cols, kN8ColumnAlignment) * cellBytes;
    }
    llvm_unreachable("invalid TCore tile layout");
}

int64_t getTileCapacity(TileRegType type)
{
    int64_t bytes =
        requiredBytes(type.getLayout(), type.getRows(), type.getCols(), getElementBitWidth(type.getElementType()));
    return llvm::PowerOf2Ceil(std::max(bytes, cellBytes));
}

static int64_t matrixRowLimit(TileLayout layout)
{
    switch (layout) {
        case TileLayout::M4:
            return 4;
        case TileLayout::M8:
            return 8;
        case TileLayout::M16:
            return 16;
        case TileLayout::M32:
            return 32;
        default:
            return 0;
    }
}

static LogicalResult verifyTileLayout(
    function_ref<InFlightDiagnostic()> emitError, TileLocation location, TileLayout layout, int64_t rows, int64_t bits)
{
    if (!symbolizeTileLayout(static_cast<uint32_t>(layout))) {
        return emitError() << "invalid TCore tile layout";
    }
    if (location == TileLocation::Shared && layout != TileLayout::RowMajor) {
        return emitError() << "shared tiles require row_major layout";
    }
    if (layout == TileLayout::M32 && bits == 64 && rows != 32) {
        return emitError() << "64-bit m32 TCore tiles require 32 rows";
    }
    int64_t limit = matrixRowLimit(layout);
    if (limit != 0 && rows > limit) {
        return emitError() << "matrix M layout rows must not exceed " << limit;
    }
    if (bits == 64 && layout != TileLayout::RowMajor && layout != TileLayout::M32 && layout != TileLayout::N8) {
        return emitError() << "64-bit M layouts require m32";
    }
    return success();
}

TileRegType getTileType(Type type)
{
    if (auto view = dyn_cast<ReinterpretViewType>(type)) {
        auto backing = cast<TileRegType>(view.getBacking());
        return TileRegType::get(
            type.getContext(), backing.getLocation(), backing.getLayout(), backing.getRows(), backing.getCols(),
            view.getElementType(), backing.getValidRows(), backing.getValidCols(), backing.getSplit(),
            backing.getSlot());
    }
    return dyn_cast<TileRegType>(type);
}

LogicalResult ReinterpretViewType::verify(function_ref<InFlightDiagnostic()> error, Type backing, Type element)
{
    auto geometry = mlir::dyn_cast<TileRegType>(backing);
    if (!geometry || geometry.getLocation() != TileLocation::Local) {
        return error() << "reinterpret requires a Local numeric tile";
    }
    int64_t bits = getElementBitWidth(element);
    if (bits <= 0 || bits != getElementBitWidth(geometry.getElementType())) {
        return error() << "reinterpret requires matching element widths";
    }
    return success();
}

TileLayout matrixLayout(TileRegType type)
{
    if (type.getLocation() == TileLocation::Shared || type.getLayout() != TileLayout::RowMajor) {
        return type.getLayout();
    }
    // A, B and bias each have their own physical row extent.
    auto rows = type.getRows();
    return rows <= 4 ? TileLayout::M4 : rows <= 8 ? TileLayout::M8 :
           rows <= 16 ? TileLayout::M16 : TileLayout::M32;
}

LogicalResult TileRegType::verify(
    function_ref<InFlightDiagnostic()> emitError, TileLocation location, TileLayout layout, int64_t rows, int64_t cols,
    Type elementType, int64_t validRows, int64_t validCols, bool split, int64_t slot)
{
    if (slot != -1 && (slot < 1 || slot > 31 || location != TileLocation::Shared)) {
        return emitError() << "explicit slots require a Shared tile and S1 through S31";
    }
    if (split && location == TileLocation::Shared) {
        return emitError() << "split bank distribution requires a Local tile";
    }
    if (location != TileLocation::Local && location != TileLocation::Shared) {
        return emitError() << "expected TCore tile location local or shared";
    }
    if (failed(verifyShape(emitError, rows, cols, elementType))) {
        return failure();
    }
    if (validRows <= 0 || validCols <= 0 || validRows > rows || validCols > cols) {
        return emitError() << "requires a positive static valid region within the TCore tile shape";
    }
    int64_t bits = getElementBitWidth(elementType);
    if (failed(verifyTileLayout(emitError, location, layout, rows, bits))) {
        return failure();
    }
    constexpr int64_t kLocalTileBytes = 64 * 1024;
    if (location == TileLocation::Local && requiredBytes(layout, rows, cols, bits) > kLocalTileBytes) {
        return emitError() << "TCore local tile physical capacity exceeds 64 KiB";
    }
    if (requiredBytes(layout, rows, cols, bits) > maxTileBytes) {
        return emitError() << "TCore tile physical capacity exceeds 256 KiB";
    }
    return success();
}

LogicalResult GMViewType::verify(function_ref<InFlightDiagnostic()> emitError,
                                 int64_t rows, int64_t cols, Type elementType)
{
    int64_t bits = getElementBitWidth(elementType);
    if (!bits) {
        return emitError() << "unsupported TCore element dtype: " << elementType;
    }
    constexpr int64_t kMaxDimension = std::numeric_limits<int32_t>::max();
    if (rows <= 0 || cols <= 0 || rows > kMaxDimension || cols > kMaxDimension) {
        return emitError() << "GM dimensions must be positive and fit the signed 32-bit shape and stride ABI";
    }
    // Each dimension fits int32 before the product. Count packed carriers per row.
    constexpr int64_t kBitsPerByte = 8;
    int64_t rowBytes = llvm::divideCeil(cols * bits, kBitsPerByte);
    int64_t span;
    if (llvm::MulOverflow(rows, rowBytes, span)) {
        return emitError() << "GM view byte span exceeds signed 64-bit addressability";
    }
    return success();
}

static ParseResult parseShape(AsmParser& parser, llvm::SMLoc loc, SmallVectorImpl<int64_t>& shape, Type& elementType)
{
    if (parser.parseDimensionList(shape, false, true) || parser.parseType(elementType)) {
        return failure();
    }
    if (shape.size() != kTCoreShapeRank) {
        parser.emitError(loc, "TCore requires a rank-2 shape");
        return failure();
    }
    return success();
}

static ParseResult parseTileModifiers(AsmParser& parser, llvm::SMLoc loc, SmallVectorImpl<int64_t>& valid,
                                      TileLayout& layout, bool& split, int64_t& slot)
{
    SmallVector<StringRef, 4> seen;
    while (succeeded(parser.parseOptionalComma())) {
        StringRef key;
        StringRef spelling;
        if (parser.parseKeyword(&key) || parser.parseEqual()) {
            return failure();
        }
        if (llvm::is_contained(seen, key)) {
            return parser.emitError(loc, "duplicate tile modifier");
        }
        seen.push_back(key);
        if (key == "valid") {
            valid.clear();
            if (parser.parseDimensionList(valid, false, false) || valid.size() != kTCoreShapeRank) {
                return parser.emitError(loc, "TCore requires a rank-2 valid region");
            }
        } else if (key == "blayout") {
            if (parser.parseKeyword(&spelling) || !symbolizeTileLayout(spelling)) {
                return parser.emitError(loc, "expected TCore layout row_major, m4, m8, m16, m32 or n8");
            }
            layout = *symbolizeTileLayout(spelling);
        } else if (key == "distribution") {
            if (parser.parseKeyword(&spelling) || (spelling != "continuous" && spelling != "split")) {
                return parser.emitError(loc, "expected continuous or split distribution");
            }
            split = spelling == "split";
        } else if (key == "slot") {
            if (parser.parseInteger(slot) || slot < 1 || slot > 31) {
                return parser.emitError(loc, "expected a Shared slot in 1..31");
            }
        } else {
            return parser.emitError(loc, "unknown TCore tile modifier");
        }
    }
    return success();
}

Type TileRegType::parse(AsmParser& parser)
{
    auto loc = parser.getCurrentLocation();
    StringRef spelling;
    if (parser.parseLess() || parser.parseKeyword(&spelling) || parser.parseComma()) {
        return {};
    }
    auto location = symbolizeTileLocation(spelling);
    if (!location) {
        parser.emitError(loc, "expected TCore tile location local or shared");
        return {};
    }
    SmallVector<int64_t> shape;
    Type elementType;
    if (parseShape(parser, loc, shape, elementType)) {
        return {};
    }
    SmallVector<int64_t> validShape = shape;
    TileLayout layout = TileLayout::RowMajor;
    bool split = false;
    int64_t slot = -1;
    if (parseTileModifiers(parser, loc, validShape, layout, split, slot) || parser.parseGreater()) {
        return {};
    }
    return parser.getChecked<TileRegType>(
        loc, parser.getContext(), *location, layout, shape[0], shape[1], elementType, validShape[0],
        validShape[1], split, slot);
}

Type GMViewType::parse(AsmParser& parser)
{
    auto loc = parser.getCurrentLocation();
    SmallVector<int64_t> shape;
    Type elementType;
    if (parser.parseLess() || parseShape(parser, loc, shape, elementType) || parser.parseGreater()) {
        return {};
    }
    return parser.getChecked<GMViewType>(loc, parser.getContext(), shape[0], shape[1], elementType);
}

void TileRegType::print(AsmPrinter& printer) const
{
    printer << "<" << stringifyTileLocation(getLocation()) << ", " << getRows() << "x" << getCols() << "x"
            << getElementType();
    if (getValidRows() != getRows() || getValidCols() != getCols()) {
        printer << ", valid=" << getValidRows() << "x" << getValidCols();
    }
    if (getLayout() != TileLayout::RowMajor) {
        printer << ", blayout=" << stringifyTileLayout(getLayout());
    }
    if (getSplit()) {
        printer << ", distribution=split";
    }
    if (getSlot() != -1) {
        printer << ", slot=" << getSlot();
    }
    printer << ">";
}

void GMViewType::print(AsmPrinter& printer) const
{
    printer << "<" << getRows() << "x" << getCols() << "x" << getElementType() << ">";
}

} // namespace mlir::pto::tcore
