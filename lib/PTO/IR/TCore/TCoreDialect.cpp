// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Local TCore operation contracts.
#include "PTO/IR/TCore/TCoreDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/Builders.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/MathExtras.h"
#include "PTO/IR/TCore/TCoreDialect.cpp.inc"

#define GET_ATTRDEF_CLASSES
#include "PTO/IR/TCore/TCoreAttrs.cpp.inc"

#define GET_OP_CLASSES
#include "PTO/IR/TCore/TCoreOps.cpp.inc"

namespace mlir::pto::tcore {

void PTODialect::initialize()
{
    initializeTypes();
    addAttributes<
#define GET_ATTRDEF_LIST
#include "PTO/IR/TCore/TCoreAttrs.cpp.inc"
        >();
    addOperations<
#define GET_OP_LIST
#include "PTO/IR/TCore/TCoreOps.cpp.inc"
        >();
}

Attribute PTODialect::parseAttribute(DialectAsmParser& parser, Type type) const
{
    StringRef mnemonic;
    Attribute attr;
    auto parsed = generatedAttributeParser(parser, &mnemonic, type, attr);
    if (parsed.has_value()) {
        return succeeded(*parsed) ? attr : Attribute{};
    }
    if (mnemonic != "tcore") {
        parser.emitError(parser.getNameLoc(), "unknown PTO attribute mnemonic: ") << mnemonic;
        return {};
    }
    StringRef spelling;
    if (parser.parseLess()) {
        return {};
    }
    if (parser.parseKeyword(&spelling)) {
        return {};
    }
    if (parser.parseGreater()) {
        return {};
    }
    if (auto pad = symbolizeTmaPad(spelling)) {
        return TmaPadAttr::get(getContext(), *pad);
    }
    parser.emitError(parser.getNameLoc(), "unknown TCore attribute keyword: ") << spelling;
    return {};
}

void PTODialect::printAttribute(Attribute attr, DialectAsmPrinter& printer) const
{
    auto keyword = llvm::TypeSwitch<Attribute, StringRef>(attr)
        .Case<TmaPadAttr>([](auto pad) { return stringifyTmaPad(pad.getValue()); })
        .Default([](Attribute) { return StringRef{}; });
    if (!keyword.empty()) {
        printer << "tcore<" << keyword << '>';
        return;
    }
    if (failed(generatedAttributePrinter(attr, printer))) {
        llvm_unreachable("unknown TCore attribute");
    }
}

Value getTileBacking(Value value)
{
    if (auto view = value.getDefiningOp<ReinterpretTileOp>()) {
        return view.getSource();
    }
    return value;
}

bool mayAliasTile(Value lhs, Value rhs) { return getTileBacking(lhs) == getTileBacking(rhs); }

LogicalResult ReinterpretTileOp::verify()
{
    if (getSource().getType() != getView().getType().getBacking()) {
        return emitOpError("reinterpret backing type must match the source");
    }
    return success();
}

static LogicalResult verifyTransfer(Operation* op, Type tileType, Type gmType)
{
    auto tile = getTileType(tileType);
    auto gm = dyn_cast<GMViewType>(gmType);
    if (!tile || !gm || tile.getValidRows() != gm.getRows() || tile.getValidCols() != gm.getCols()) {
        return op->emitOpError("requires matching TCore tile and GM view shapes");
    }
    if (tile.getElementType() != gm.getElementType()) {
        return op->emitOpError("requires matching TCore tile and GM view element types");
    }
    if (tile.getLayout() != TileLayout::RowMajor && isa<HiF4x2Type>(tile.getElementType())) {
        return op->emitOpError("CUBE transfers do not support HiF4x2");
    }
    return success();
}
constexpr unsigned kBitWidth8 = 8;
constexpr unsigned kBitWidth16 = 16;
constexpr unsigned kBitWidth32 = 32;
constexpr unsigned kBitWidth64 = 64;

static bool isIndexedOffsetType(Type type)
{
    return type.isSignlessInteger(kBitWidth32) || type.isUnsignedInteger(kBitWidth32) ||
           type.isSignlessInteger(kBitWidth64) || type.isUnsignedInteger(kBitWidth64);
}

LogicalResult TMatmulOp::verify()
{
    if (!llvm::all_of(getOperands(), [](Value v) { return isa<TileRegType>(v.getType()); })) {
        return emitOpError("matrix operands require complete tiles");
    }
    auto lhs = getTileType(getLhs().getType());
    auto rhs = getTileType(getRhs().getType());
    auto dst = getTileType(getDst().getType());
    if (lhs.getLocation() != TileLocation::Local || rhs.getLocation() != TileLocation::Local ||
        dst.getLocation() != TileLocation::Local) {
        return emitOpError("currently requires local matrix operands and destination");
    }
    if (matrixLayout(lhs) != matrixLayout(dst) || lhs.getLayout() == TileLayout::N8 ||
        rhs.getLayout() == TileLayout::N8) {
        return emitOpError("requires matching Local A and destination M layouts");
    }
    if ((!lhs.getElementType().isF32() && !lhs.getElementType().isF16()) ||
        lhs.getElementType() != rhs.getElementType() || !dst.getElementType().isF32()) {
        return emitOpError("requires matching f16/f32 inputs and f32 destination");
    }
    bool matchingK = lhs.getValidCols() == rhs.getValidRows();
    if (!matchingK || dst.getValidRows() != lhs.getValidRows() || dst.getValidCols() != rhs.getValidCols()) {
        return emitOpError("requires lhs MxK, rhs KxN and dst MxN shapes");
    }
    if (getDst() == getLhs() || getDst() == getRhs()) {
        return emitOpError("destination must not alias either matrix input");
    }
    return success();
}
static TileRegType tileType(Value value) { return getTileType(value.getType()); }

static bool isBaseFloat(Type type)
{
    return type.isF16() || type.isBF16() || type.isF32() || type.isF64() ||
           isa<FloatTF32Type, HF32Type, Float8E4M3FNType, Float8E5M2Type>(type);
}

static bool isBaseArithmetic(Type type) { return isa<IntegerType>(type) || isBaseFloat(type); }

LogicalResult TAddOp::verify()
{
    auto dst = tileType(getDst());
    if (tileType(getLhs()) != dst || tileType(getRhs()) != dst) {
        return emitOpError("requires identical TCore tile types for inputs and output");
    }
    if (dst.getLayout() == TileLayout::N8 || !isBaseArithmetic(dst.getElementType())) {
        return emitOpError("requires a supported row_major, m16 or m32 arithmetic tile");
    }
    if (mayAliasTile(getLhs(), getDst()) || mayAliasTile(getRhs(), getDst())) {
        return emitOpError("in-place TADD is not supported by this TCore profile");
    }
    return success();
}

static LogicalResult verifyLocalArithmetic(Operation* op)
{
    Value dst = op->getOperands().back();
    auto type = tileType(dst);
    if (type.getLayout() == TileLayout::N8 || !isBaseArithmetic(type.getElementType())) {
        return op->emitOpError("requires an arithmetic tile with row_major, m16 or m32 layout");
    }
    for (Value value : op->getOperands()) {
        auto input = tileType(value);
        if (getTileType(value.getType()).getLocation() != TileLocation::Local ||
            input.getLayout() != type.getLayout() || input.getElementType() != type.getElementType()) {
            return op->emitOpError("requires local tiles with matching layouts and element types");
        }
    }
    for (Value input : op->getOperands().drop_back()) {
        if (mayAliasTile(input, dst)) {
            return op->emitOpError("in-place operation is not supported by this TCore profile");
        }
    }
    return success();
}

LogicalResult TExpOp::verify()
{
    auto dst = tileType(getDst());
    if (tileType(getSrc()) != dst || !isBaseFloat(dst.getElementType())) {
        return emitOpError("requires identical TCore tile types with floating-point elements");
    }
    return verifyLocalArithmetic(*this);
}

static LogicalResult verifyRowPair(Operation* op, Value full, Value row)
{
    if (failed(verifyLocalArithmetic(op))) {
        return failure();
    }
    auto src = tileType(full);
    auto vec = tileType(row);
    if (src.getValidRows() != vec.getValidRows() || vec.getValidCols() != 1) {
        return op->emitOpError("result must have the axis-reduced valid shape and corresponding physical columns");
    }
    return success();
}

static LogicalResult verifyRowReduction(Operation* op, Value src, Value dst)
{
    if (auto view = dyn_cast<ReinterpretViewType>(src.getType())) {
        if (isa<RcpE6M2Type>(getTileType(view.getBacking()).getElementType())) {
            return op->emitOpError("RCPE6M2 backing storage cannot be used for reductions");
        }
    }
    auto source = tileType(src);
    auto result = tileType(dst);
    bool physical = source.getLayout() == TileLayout::RowMajor ? result.getCols() == 1 :
                                                                getTileCapacity(source) == getTileCapacity(result);
    if (!physical) {
        return op->emitOpError("result must have the axis-reduced valid shape and corresponding physical columns");
    }
    return verifyRowPair(op, src, dst);
}

LogicalResult TRowMaxOp::verify() { return verifyRowReduction(*this, getSrc(), getDst()); }
LogicalResult TRowSumOp::verify() { return verifyRowReduction(*this, getSrc(), getDst()); }

static LogicalResult verifyRowExpand(Operation* op, Value src, Value row, Value dst)
{
    if (tileType(src) != tileType(dst)) {
        return op->emitOpError("full source and destination must have matching valid shapes and tile geometry");
    }
    return verifyRowPair(op, dst, row);
}

LogicalResult TRowExpandSubOp::verify() { return verifyRowExpand(*this, getSrc(), getRow(), getDst()); }
LogicalResult TRowExpandDivOp::verify() { return verifyRowExpand(*this, getSrc(), getRow(), getDst()); }

LogicalResult TCIOp::verify()
{
    auto dst = tileType(getDst());
    auto element = dst.getElementType();
    if (dst.getLocation() != TileLocation::Local || dst.getLayout() == TileLayout::N8) {
        return emitOpError("requires a Local destination");
    }
    if (dst.getCols() > kMaxTCoreDimension || dst.getRows() > kMaxTCoreDimension) {
        return emitOpError("declared dimensions exceed the 16-bit TCore B.DIM field");
    }
    bool supported = element.isSignlessInteger(8) || element.isSignlessInteger(16) ||
                     element.isSignlessInteger(32) || element.isF16() || element.isBF16() || element.isF32();
    auto args = getParams();
    if (!supported || args.size() > 2 || (!args.empty() && args.front().getType() != element)) {
        return emitOpError("requires optional matching start (i8/i16/i32/f16/bf16/f32) and step2d");
    }
    if (args.size() == 2) {
        if (!isControlWord(args.back())) {
            return emitOpError("step2d requires a ui64 argument or i64 constant");
        }
        if (auto constant = args.back().getDefiningOp<arith::ConstantIntOp>()) {
            uint64_t bits = constant.value();
            auto valid = [](uint32_t step) { return step <= 1 || step == UINT32_MAX; };
            if (!valid(bits) || !valid(bits >> 32)) {
                return emitOpError("row and column steps must be -1, 0 or 1");
            }
        }
    }
    return success();
}

constexpr int64_t kM16CellRows = 16;
constexpr int64_t kM32CellRows = 32;
constexpr int64_t kWordBytes = 4;
constexpr unsigned kWordShift = 2;
constexpr unsigned kByteShift = 3;
constexpr uint64_t kControlByteMask = 0xff;
constexpr unsigned kSecondControlByte = 8;
constexpr unsigned kThirdControlByte = 16;
constexpr unsigned kPackMaxPrefix = kWordBytes - 1;

static bool isCubeLayout(TileLayout layout)
{
    return layout == TileLayout::M4 || layout == TileLayout::M8 || layout == TileLayout::M16 ||
           layout == TileLayout::M32;
}

static LogicalResult verifyLocalCube(Operation* op, TileRegType type)
{
    auto location = type.getLocation();
    if (location != TileLocation::Local || !isCubeLayout(type.getLayout())) {
        return op->emitOpError("requires a Local M4, M8, M16 or M32 tile");
    }
    return success();
}

bool isControlWord(Value value)
{
    Type type = value.getType();
    if (type.isUnsignedInteger(kBitWidth64)) {
        return true;
    }
    return type.isSignlessInteger(kBitWidth64) && value.getDefiningOp<arith::ConstantOp>();
}

static IntegerAttr getControlConstant(Value value)
{
    if (auto op = value.getDefiningOp<arith::ConstantOp>()) {
        return dyn_cast<IntegerAttr>(op.getValue());
    }
    return {};
}

static LogicalResult verifyRearrangeTiles(Operation* op, Value output)
{
    auto dst = tileType(output);
    if (failed(verifyLocalCube(op, dst))) {
        return failure();
    }
    for (Value value : op->getOperands().drop_back()) {
        auto tile = getTileType(value.getType());
        if (!tile) {
            continue;
        }
        if (mayAliasTile(value, output)) {
            return op->emitOpError("destination must not alias an input tile");
        }
        auto location = tile.getLocation();
        auto layout = tile.getLayout();
        auto rows = tile.getValidRows();
        bool matchingShape = layout == dst.getLayout() && tile.getSplit() == dst.getSplit() &&
                             rows == dst.getValidRows();
        if (location != TileLocation::Local || !matchingShape) {
            return op->emitOpError("requires local tiles with matching layouts and valid rows");
        }
    }
    return success();
}

static bool isPackSource(TileRegType tile)
{
    auto width = getElementBitWidth(tile.getElementType());
    return width == kBitWidth8 || width == kBitWidth16 || width == kBitWidth32 ||
           (width == kBitWidth64 && tile.getLayout() == TileLayout::M32);
}

static int64_t rearrangeRowBytes(TileRegType type)
{
    // Tile type verification bounds the total element count before multiplication.
    auto rowBits = type.getValidCols() * getElementBitWidth(type.getElementType());
    return (rowBits + kBitWidth8 - 1) >> kByteShift;
}

static int64_t rawWords(TileRegType type)
{
    return (rearrangeRowBytes(type) + kWordBytes - 1) >> kWordShift;
}

int64_t getLastWordBytes(TileRegType type)
{
    return rearrangeRowBytes(type) - (rawWords(type) - 1) * kWordBytes;
}

static LogicalResult verifyPackShape(Operation* op, TileRegType src, TileRegType dst)
{
    Type dstElement = dst.getElementType();
    if (!dstElement.isUnsignedInteger(kBitWidth32) || !isPackSource(src)) {
        return op->emitOpError("requires non-packed sources and a ui32 destination, with 64-bit elements only on m32");
    }
    auto cols = rawWords(src);
    auto dstCols = dst.getValidCols();
    if (dstCols != cols) {
        return op->emitOpError("requires a destination valid column count matching the source raw-word shape");
    }
    return success();
}

static LogicalResult verifyRearrangeControl(Operation* op, Value control,
                                            llvm::function_ref<LogicalResult(uint64_t)> verifyConstant)
{
    if (!isControlWord(control)) {
        return op->emitOpError("requires a ui64 control argument or i64 constant");
    }
    if (auto attr = getControlConstant(control)) {
        return verifyConstant(attr.getValue().getZExtValue());
    }
    return success();
}

static LogicalResult verifyPackControl(TPackOp op, TileRegType lhs, TileRegType rhs, uint64_t word)
{
    auto left = static_cast<int64_t>(word & kControlByteMask);
    auto right = static_cast<int64_t>((word >> kSecondControlByte) & kControlByteMask);
    bool reservedBits = (word >> kBitWidth32) != 0;
    if (reservedBits || left < 1 || left > kPackMaxPrefix || right < 1 ||
        right > kPackMaxPrefix || left + right > kWordBytes) {
        return op.emitOpError("invalid TPACK byte selection");
    }
    if (left > getLastWordBytes(lhs) || right > getLastWordBytes(rhs)) {
        return op.emitOpError("TPACK prefix extends beyond the valid source bytes");
    }
    return success();
}

LogicalResult TPackOp::verify()
{
    if (failed(verifyRearrangeTiles(*this, getDst()))) {
        return failure();
    }
    auto src0 = tileType(getSrc0());
    auto src1 = tileType(getSrc1());
    if (failed(verifyPackShape(*this, src0, tileType(getDst())))) {
        return failure();
    }
    auto rhsWords = rawWords(src1);
    bool legalRhs = isPackSource(src1);
    if (!legalRhs || rhsWords != rawWords(src0)) {
        return emitOpError("requires non-packed sources with matching raw-word counts");
    }
    auto verifyControl = [&](uint64_t word) { return verifyPackControl(*this, src0, src1, word); };
    return verifyRearrangeControl(*this, getControl(), verifyControl);
}

static LogicalResult verifyUnpackControl(TUnpackOp op, int64_t tailBytes, uint64_t word)
{
    uint64_t offset = word & kControlByteMask;
    uint64_t count = (word >> kSecondControlByte) & kControlByteMask;
    bool reservedBits = (word >> kBitWidth32) != 0;
    if (reservedBits || count == 0 || offset + count > kWordBytes) {
        return op.emitOpError("invalid TUNPACK byte selection");
    }
    if (offset + count > static_cast<uint64_t>(tailBytes)) {
        return op.emitOpError("TUNPACK selection extends beyond the valid source bytes");
    }
    return success();
}

LogicalResult TUnpackOp::verify()
{
    if (failed(verifyRearrangeTiles(*this, getDst()))) {
        return failure();
    }
    auto src = tileType(getSrc());
    if (failed(verifyPackShape(*this, src, tileType(getDst())))) {
        return failure();
    }
    auto verifyControl = [&](uint64_t word) { return verifyUnpackControl(*this, getLastWordBytes(src), word); };
    return verifyRearrangeControl(*this, getControl(), verifyControl);
}

static LogicalResult verifyRearrangeDataTile(Operation* op, TileRegType src, TileRegType dst)
{
    if (src != dst) {
        return op->emitOpError("requires matching data dtypes and identical declared and valid shapes");
    }
    return success();
}

static LogicalResult verifyRearrangeControlTile(Operation* op, TileRegType control, TileRegType data)
{
    bool sameRows = control.getRows() == data.getRows();
    bool sameCapacity = getTileCapacity(control) == getTileCapacity(data);
    if (!sameRows || !sameCapacity) {
        return op->emitOpError("requires the control tile and data tile to have the same declared rows and CELL count");
    }
    return success();
}

LogicalResult TPermuteOp::verify()
{
    if (failed(verifyRearrangeTiles(*this, getDst()))) {
        return failure();
    }
    auto dst = tileType(getDst());
    if (failed(verifyRearrangeDataTile(*this, tileType(getSrc0()), dst))) {
        return failure();
    }
    if (failed(verifyRearrangeDataTile(*this, tileType(getSrc1()), dst))) {
        return failure();
    }
    bool aliasesData = mayAliasTile(getIndices(), getSrc0()) || mayAliasTile(getIndices(), getSrc1());
    if (aliasesData) {
        return emitOpError("indices must not alias either data source");
    }
    auto idx = tileType(getIndices());
    auto elementType = idx.getElementType();
    auto cols = idx.getValidCols();
    bool isByte = elementType.isUnsignedInteger(kBitWidth8);
    if (!isByte || cols != rearrangeRowBytes(dst)) {
        return emitOpError("requires one ui8 index per destination byte");
    }
    return verifyRearrangeControlTile(*this, idx, dst);
}

static LogicalResult verifyShufControl(TShuffleOp op, TileLayout layout, uint64_t word)
{
    constexpr uint64_t kShufModeCount = 4;
    constexpr uint64_t kShufSegmentCount = 5;
    constexpr uint64_t kShufBoundaryCount = 2;
    constexpr uint64_t kSmallestShufSegment = 2;
    uint64_t mode = word & kControlByteMask;
    uint64_t segment = (word >> kSecondControlByte) & kControlByteMask;
    uint64_t boundary = (word >> kThirdControlByte) & kControlByteMask;
    bool reservedBits = (word >> kBitWidth32) != 0;
    if (reservedBits || mode >= kShufModeCount || segment >= kShufSegmentCount ||
        boundary >= kShufBoundaryCount) {
        return op.emitOpError("invalid TSHUFFLE control word");
    }
    uint64_t cellRows = layout == TileLayout::M4 ? 4 : layout == TileLayout::M8 ? 8 :
                        layout == TileLayout::M16 ? kM16CellRows : kM32CellRows;
    auto segmentRows = kSmallestShufSegment << segment;
    if (segmentRows > cellRows) {
        return op.emitOpError("TSHUFFLE segment exceeds the CELL rows");
    }
    return success();
}

LogicalResult TShuffleOp::verify()
{
    if (failed(verifyRearrangeTiles(*this, getDst()))) {
        return failure();
    }
    auto dst = tileType(getDst());
    if (failed(verifyRearrangeDataTile(*this, tileType(getSrc()), dst))) {
        return failure();
    }
    auto controls = tileType(getControls());
    auto elementType = controls.getElementType();
    auto cols = controls.getValidCols();
    bool isWord = elementType.isUnsignedInteger(kBitWidth32);
    if (!isWord || cols != rawWords(dst)) {
        return emitOpError("requires one ui32 shuffle control per source raw word");
    }
    if (failed(verifyRearrangeControlTile(*this, controls, dst))) {
        return failure();
    }
    auto verifyControl = [this, dst](uint64_t word) { return verifyShufControl(*this, dst.getLayout(), word); };
    return verifyRearrangeControl(*this, getControl(), verifyControl);
}

LogicalResult TLoadOp::verify()
{
    auto type = getTileType(getDst().getType());
    if (type.getSplit() && getPadAttr() && getPadAttr().getValue() != TmaPad::Zero) {
        return emitOpError("Split TLOAD requires zero padding");
    }
    if (getPadAttr() && (type.getLocation() != TileLocation::Local || type.getLayout() == TileLayout::RowMajor)) {
        return emitOpError("pad requires a Local CUBE destination");
    }
    auto element = type.getElementType();
    if (type.getLayout() == TileLayout::N8 && getElementBitWidth(element) == kBitWidth64 &&
        !element.isUnsignedInteger(kBitWidth64)) {
        return emitOpError("64-bit n8 TLOAD requires a ui64 parameter tile");
    }
    return verifyTransfer(*this, type, getSrc().getType());
}
LogicalResult TStoreOp::verify()
{
    auto src = getTileType(getSrc().getType());
    if (src.getLocation() != TileLocation::Local) {
        return emitOpError("TSTORE requires a Local source");
    }
    if (src.getLayout() == TileLayout::N8 && getElementBitWidth(src.getElementType()) == kBitWidth64) {
        return emitOpError("64-bit n8 tiles do not support TCore TSTORE");
    }
    return verifyTransfer(*this, src, getDst().getType());
}

LogicalResult TMovOp::verify()
{
    if (getNumOperands() == 0) {
        return success();
    }
    if (getNumOperands() != 2) {
        return emitOpError("requires either zero or two operands");
    }
    auto src = tileType(getSrc());
    if (src != tileType(getDst())) {
        return emitOpError("requires identical source and destination tile types");
    }
    auto layout = src.getLayout();
    auto location = getTileType(getSrc().getType()).getLocation();
    auto target = getTileType(getDst().getType()).getLocation();
    bool supportedLayout = layout == TileLayout::RowMajor || isCubeLayout(layout);
    if (location != TileLocation::Local || target != TileLocation::Local || !supportedLayout) {
        return emitOpError("requires Local row_major or M tiles");
    }
    if (mayAliasTile(getSrc(), getDst())) {
        return emitOpError("destination must not alias the source tile");
    }
    return success();
}

static bool isValidLeaGeometry(TileRegType src, TileRegType dst)
{
    bool local = src.getLocation() == TileLocation::Local && dst.getLocation() == TileLocation::Local;
    bool sameShape = src.getValidRows() == dst.getValidRows() && src.getValidCols() == dst.getValidCols();
    bool offsetLayout = dst.getLayout() == TileLayout::RowMajor || dst.getLayout() == TileLayout::M32;
    return local && sameShape && offsetLayout && src.getLayout() != TileLayout::N8 && dst.getRows() == 32;
}

LogicalResult TLeaOp::verify()
{
    auto src = getTileType(getSrc().getType());
    auto dst = getTileType(getDst().getType());

    if (src.getElementType() != getTileType(getTileBacking(getSrc()).getType()).getElementType()) {
        return emitOpError("TLEA index dtype must match its backing tile");
    }
    auto offset = dyn_cast<IntegerType>(dst.getElementType());
    constexpr unsigned kWordBits = 32;
    constexpr unsigned kOffsetBits = 64;
    if (!isIndexedOffsetType(src.getElementType()) || !offset || offset.getWidth() != kOffsetBits ||
        !offset.isUnsigned()) {
        return emitOpError("requires 32/64-bit indices and ui64 offsets");
    }
    if (!isValidLeaGeometry(src, dst)) {
        return emitOpError("requires Local M indices, 32-row U64 destination and matching valid shapes");
    }
    constexpr unsigned kByteBits = 8;
    constexpr unsigned kHalfBits = 16;
    if (!getElementBits().getType().isUnsignedInteger(32) &&
        !(getElementBits().getType().isSignlessInteger(32) && getControlConstant(getElementBits()))) {
        return emitOpError("element_bits requires a ui32 argument or i32 constant");
    }
    if (auto attr = getControlConstant(getElementBits())) {
        int64_t bits = attr.getInt();
        if (bits != kByteBits && bits != kHalfBits && bits != kWordBits && bits != kOffsetBits) {
            return emitOpError("element_bits must be 8, 16, 32 or 64");
        }
    }
    return success();
}

LogicalResult TPrefetchOp::verify()
{
    auto gm = getSrc().getType();
    constexpr int64_t kByteBits = 8;
    if (getElementBitWidth(gm.getElementType()) < kByteBits) {
        return emitOpError("PTO-C prefetch requires a non-packed element type");
    }
    if (getDimensions().empty()) {
        return success();
    }
    if (getDimensions().size() > 2) {
        return emitOpError("prefetch accepts at most valid_col and valid_row");
    }
    int64_t bounds[] = {gm.getCols(), gm.getRows()};
    for (auto [i, dim] : llvm::enumerate(getDimensions())) {
        if (auto value = getControlConstant(dim)) {
            int64_t count = value.getInt();
            if (count <= 0 || count > bounds[i]) {
                return emitOpError("valid prefetch rectangle is outside the GM view");
            }
        }
    }
    return success();
}

static IntegerAttr getParentPartitionPitch(PartitionViewOp part)
{
    while (auto parent = part.getBase().getDefiningOp<PartitionViewOp>()) {
        // MLIR checks dominance after op verification. Only follow earlier definitions.
        if (!part->getBlock() || parent->getBlock() != part->getBlock() || !parent->isBeforeInBlock(part)) {
            break;
        }
        if (parent.getPitch()) {
            return getControlConstant(parent.getPitch());
        }
        part = parent;
    }
    return {};
}

LogicalResult PartitionViewOp::verify()
{
    auto src = getBase().getType();
    auto dst = getView().getType();
    if (src.getElementType() != dst.getElementType()) {
        return emitOpError("partition cannot change element type");
    }
    std::array<int64_t, 2> limits{src.getRows(), src.getCols()};
    std::array<int64_t, 2> extents{dst.getRows(), dst.getCols()};
    for (auto [offset, size, limit, extent] :
         llvm::zip(getOperands().slice(1, 2), getOperands().slice(3, 2),
                   limits, extents)) {
        auto pos = getControlConstant(offset);
        auto count = getControlConstant(size);
        if (extent > limit || (count && count.getInt() != extent) ||
            (pos && (pos.getInt() < 0 || pos.getInt() > limit - extent))) {
            return emitOpError("partition offsets or sizes outside GM view");
        }
    }
    auto col = getControlConstant(getCol());
    if (getElementBitWidth(src.getElementType()) == 4 && col && (col.getInt() & 1)) {
        return emitOpError("packed GM partitions must start on a byte boundary");
    }
    auto pitch = getPitch() ? getControlConstant(getPitch()) : IntegerAttr{};
    if (!pitch || pitch.getInt() == 0) {
        return success();
    }
    if (pitch.getInt() < src.getCols() || pitch.getInt() > INT32_MAX) {
        return emitOpError("nonzero partition row stride must fit i32 and cover the parent GM columns");
    }
    auto parentPitch = getParentPartitionPitch(*this);
    if (parentPitch && pitch.getInt() != parentPitch.getInt()) {
        return emitOpError("partition row stride must be zero or match the parent GM view");
    }
    return success();
}

} // namespace mlir::pto::tcore
