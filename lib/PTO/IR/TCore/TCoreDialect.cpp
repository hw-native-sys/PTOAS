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
#include <algorithm>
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
    if (auto layout = symbolizeWeightLayout(spelling)) {
        return WeightLayoutAttr::get(getContext(), *layout);
    }
    parser.emitError(parser.getNameLoc(), "unknown TCore attribute keyword: ") << spelling;
    return {};
}

void PTODialect::printAttribute(Attribute attr, DialectAsmPrinter& printer) const
{
    auto keyword = llvm::TypeSwitch<Attribute, StringRef>(attr)
        .Case<TmaPadAttr>([](auto pad) { return stringifyTmaPad(pad.getValue()); })
        .Case<WeightLayoutAttr>([](auto layout) { return stringifyWeightLayout(layout.getValue()); })
        .Default([](Attribute) { return StringRef{}; });
    if (!keyword.empty()) {
        printer << "tcore<" << keyword << '>';
        return;
    }
    if (failed(generatedAttributePrinter(attr, printer))) {
        llvm_unreachable("unknown TCore attribute");
    }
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

enum class AtomicDTypeClass {
    Cas,
    Add,
    MinMax,
    Bitwise,
    U32Only,
};

static bool isAtomicDTypeSupported(Type type, AtomicDTypeClass kind)
{
    bool isU32 = type.isUnsignedInteger(kBitWidth32);
    bool isU64 = type.isUnsignedInteger(kBitWidth64);
    bool isI32 = type.isSignlessInteger(kBitWidth32);
    switch (kind) {
        case AtomicDTypeClass::Cas:
            return type.isUnsignedInteger(kBitWidth16) || isU32 || isU64;
        case AtomicDTypeClass::Add:
            return type.isF16() || type.isBF16() || type.isF32() || type.isF64() || isI32 || isU32 || isU64;
        case AtomicDTypeClass::MinMax:
            return isI32 || type.isSignlessInteger(kBitWidth64) || isU32 || isU64;
        case AtomicDTypeClass::Bitwise:
            return isU32 || isU64;
        case AtomicDTypeClass::U32Only:
            return isU32;
    }
    llvm_unreachable("unknown TCore atomic dtype class");
}

static bool isIndexedOffsetType(Type type)
{
    return type.isSignlessInteger(kBitWidth32) || type.isUnsignedInteger(kBitWidth32) ||
           type.isSignlessInteger(kBitWidth64) || type.isUnsignedInteger(kBitWidth64);
}

static TileBufType tileType(Value value) { return getTileType(value.getType()); }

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
        if (getTileParentType(value.getType()).getLocation() != TileLocation::Local ||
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

static bool isSequenceInteger(Type type)
{
    return isInteger16Or32(type) || type.isSignlessInteger(kBitWidth64) || type.isUnsignedInteger(kBitWidth64);
}

LogicalResult TCIOp::verify()
{
    auto dst = tileType(getDst());
    if (dst.getLocation() != TileLocation::Local || dst.getLayout() != TileLayout::RowMajor ||
        dst.getValidRows() != 1) {
        return emitOpError("requires a local row_major destination with one valid row");
    }
    auto columns = dst.getCols();
    if (columns > kMaxTCoreDimension) {
        return emitOpError("declared columns exceed the 16-bit TCore B.DIM field");
    }
    if (!isSequenceInteger(dst.getElementType()) || getStart().getType() != dst.getElementType()) {
        return emitOpError("requires matching start and destination dtypes (i16, i32, i64, ui16, ui32 or ui64)");
    }
    return success();
}

static LogicalResult verifySharedPeMask(Operation* op, int64_t mask);

constexpr int64_t kM16CellRows = 16;
constexpr int64_t kM32CellRows = 32;
constexpr int64_t kM16CellBytes = 8;
constexpr int64_t kM32CellBytes = 4;
constexpr int64_t kWordBytes = 4;
constexpr unsigned kWordShift = 2;
constexpr unsigned kByteShift = 3;
constexpr uint64_t kControlByteMask = 0xff;
constexpr unsigned kSecondControlByte = 8;
constexpr unsigned kThirdControlByte = 16;
constexpr unsigned kPackMaxPrefix = kWordBytes - 1;

static bool isCubeLayout(TileLayout layout)
{
    return layout == TileLayout::M16 || layout == TileLayout::M32;
}

static LogicalResult verifyLocalCube(Operation* op, TileBufType type)
{
    auto location = type.getLocation();
    if (location != TileLocation::Local || !isCubeLayout(type.getLayout())) {
        return op->emitOpError("requires a local m16 or m32 tile");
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
        bool matchingShape = layout == dst.getLayout() && rows == dst.getValidRows();
        if (location != TileLocation::Local || !matchingShape) {
            return op->emitOpError("requires local tiles with matching layouts and valid rows");
        }
    }
    return success();
}

static bool isPackSource(TileBufType tile)
{
    auto width = getElementBitWidth(tile.getElementType());
    return width == kBitWidth8 || width == kBitWidth16 || width == kBitWidth32 ||
           (width == kBitWidth64 && tile.getLayout() == TileLayout::M32);
}

static int64_t rearrangeRowBytes(TileBufType type)
{
    // Tile type verification bounds the total element count before multiplication.
    auto rowBits = type.getValidCols() * getElementBitWidth(type.getElementType());
    return (rowBits + kBitWidth8 - 1) >> kByteShift;
}

static int64_t rawWords(TileBufType type)
{
    return (rearrangeRowBytes(type) + kWordBytes - 1) >> kWordShift;
}

int64_t getLastWordBytes(TileBufType type)
{
    return rearrangeRowBytes(type) - (rawWords(type) - 1) * kWordBytes;
}

static LogicalResult verifyPackShape(Operation* op, TileBufType src, TileBufType dst)
{
    Type dstElement = dst.getElementType();
    bool unsignedCarrier =
        dstElement.isUnsignedInteger(kBitWidth8) || dstElement.isUnsignedInteger(kBitWidth16) ||
        dstElement.isUnsignedInteger(kBitWidth32) ||
        (dstElement.isUnsignedInteger(kBitWidth64) && dst.getLayout() == TileLayout::M32);
    if (!unsignedCarrier || !isPackSource(src)) {
        return op->emitOpError(
            "requires non-packed sources and an unsigned pack destination, with 64-bit elements only on m32");
    }
    auto dstBytes = getElementBitWidth(dstElement) >> kByteShift;
    auto outputBytes = rawWords(src) * kWordBytes;
    if ((outputBytes & (dstBytes - 1)) != 0) {
        return op->emitOpError("ui64 pack destination requires an even source raw-word count");
    }
    auto cols = outputBytes >> llvm::Log2_64(dstBytes);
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

static LogicalResult verifyPackControl(TPackOp op, TileBufType lhs, TileBufType rhs, uint64_t word)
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

static LogicalResult verifyRearrangeDataTile(Operation* op, TileBufType src, TileBufType dst)
{
    if (src != dst) {
        return op->emitOpError("requires matching data dtypes and identical declared and valid shapes");
    }
    return success();
}

static LogicalResult verifyRearrangeControlTile(Operation* op, TileBufType control, TileBufType data)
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

static LogicalResult verifyShufControl(TShufOp op, TileLayout layout, uint64_t word)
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
        return op.emitOpError("invalid TSHUF control word");
    }
    uint64_t cellRows = layout == TileLayout::M16 ? kM16CellRows : kM32CellRows;
    auto segmentRows = kSmallestShufSegment << segment;
    if (segmentRows > cellRows) {
        return op.emitOpError("TSHUF segment exceeds the CELL rows");
    }
    return success();
}

LogicalResult TShufOp::verify()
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

LogicalResult TGpr2TOp::verify()
{
    auto dst = tileType(getDst());
    if (failed(verifyLocalCube(*this, dst))) {
        return failure();
    }
    auto layout = dst.getLayout();
    auto elementType = dst.getElementType();
    int64_t rows = layout == TileLayout::M16 ? kM16CellRows : kM32CellRows;
    int64_t cols = layout == TileLayout::M16 ? kM16CellBytes : kM32CellBytes;
    bool isByte = elementType.isUnsignedInteger(kBitWidth8);
    bool fullCell = rows == dst.getValidRows() && cols == dst.getValidCols();
    if (!isByte || !fullCell) {
        return emitOpError("requires a ui8 destination with m16 valid=16x8 or m32 valid=32x4");
    }
    for (Value value : getOperation()->getOperands().drop_back()) {
        if (!isControlWord(value)) {
            return emitOpError("requires ui64 GPR arguments or i64 constants");
        }
    }
    return success();
}

constexpr uint64_t kCorePeCount = 4;
constexpr int64_t kPe3Mask = 1;
constexpr int64_t kPe2Mask = 2;
constexpr int64_t kPe1Mask = 4;
constexpr int64_t kPe0Mask = 8;
constexpr int64_t kFirstTwoPeMask = kPe0Mask | kPe1Mask;
constexpr int64_t kFirstThreePeMask = kFirstTwoPeMask | kPe2Mask;
constexpr int64_t kCore4Mask = kFirstThreePeMask | kPe3Mask;

static bool isValidSinglePeMask(int64_t mask)
{
    return mask == kPe0Mask || mask == kPe1Mask || mask == kPe2Mask || mask == kPe3Mask;
}

static bool isValidSharedPeMask(int64_t mask)
{
    return isValidSinglePeMask(mask) || mask == kFirstTwoPeMask || mask == kFirstThreePeMask || mask == kCore4Mask;
}

static LogicalResult verifySharedPeMask(Operation* op, int64_t mask)
{
    if (mask != 0 && !isValidSharedPeMask(mask)) {
        return op->emitOpError("requires a shared pe_mask in {0, 1, 2, 4, 8, 12, 14, 15}");
    }
    return success();
}

static bool haveSameTileGeometry(TileBufType src, TileBufType dst)
{
    return src.getLayout() == dst.getLayout() && src.getElementType() == dst.getElementType() &&
           src.getRows() == dst.getRows() && src.getCols() == dst.getCols() &&
           src.getValidRows() == dst.getValidRows() && src.getValidCols() == dst.getValidCols();
}

LogicalResult GMovOp::verify()
{
    Value source = getSrc();
    Value output = getDst();
    auto src = tileType(source);
    auto dst = tileType(output);
    if (mayAliasTile(source, output)) {
        return emitOpError("destination must not alias the input tile");
    }
    if (getTileParentType(source.getType()).getLocation() != TileLocation::Local ||
        getTileParentType(output.getType()).getLocation() != TileLocation::Local || src != dst) {
        return emitOpError("requires identical local source and destination tiles");
    }
    auto layout = src.getLayout();
    if (layout == TileLayout::N8) {
        return emitOpError("requires a row_major, m16 or m32 tile");
    }
    if (isa<RcpE6M2Type>(src.getElementType())) {
        return emitOpError("GMOV requires an architectural numeric payload; RCPE6M2 is a conversion input");
    }
    if (!isControlWord(getPeerTid())) {
        return emitOpError("requires a ui64 peer_tid argument or i64 constant");
    }
    if (auto peer = getControlConstant(getPeerTid()); peer && peer.getValue().uge(kCorePeCount)) {
        return emitOpError("peer_tid must identify a Core4 PE in [0, 3]");
    }
    return getPeMaskAttr() ? verifySharedPeMask(*this, getPeMaskAttr().getInt()) : success();
}

constexpr int64_t kConvChannelBits = 256;
constexpr int64_t kCore4Participants = 4;

LogicalResult WriterCore4Op::verify()
{
    auto parent = getTileParentType(getView().getType());
    auto part = getTileType(getView().getType());
    auto writerParent = getWriter().getType().getParent();
    if (writerParent != parent || TileLocation::Shared != parent.getLocation()) {
        return emitOpError("requires a Shared writer and a write view of the same parent");
    }
    auto offsets = getCellOffsets();
    auto stages = getStages();
    bool hasFourEntries = offsets.size() == kCore4Participants && stages.size() == kCore4Participants;
    if (!hasFourEntries) {
        return emitOpError("requires one stage and CELL offset for each of four PEs");
    }
    constexpr int64_t kCellBytes = 128;
    int64_t lastOffset = (getTileCapacity(parent) - getTileCapacity(part)) / kCellBytes;
    for (auto [stage, offset] : llvm::zip(stages, offsets)) {
        auto name = cast<StringAttr>(stage).getValue();
        if (name != "first" && name != "middle" && name != "last" && name != "single") {
            return emitOpError("stages must be first, middle, last or single");
        }
        if (offset < 0 || offset > lastOffset) {
            return emitOpError("per-PE fragment exceeds the Shared parent");
        }
    }
    return success();
}

static LogicalResult verifyWeightGeometry(Operation* op, Value gm, TileBufType dst)
{
    auto weight = dyn_cast<WeightViewType>(gm.getType());
    Type sourceType = weight ? weight.getElementType() : cast<GMViewType>(gm.getType()).getElementType();
    if (sourceType != dst.getElementType()) {
        return op->emitOpError("requires matching GM and tile element types");
    }
    auto bits = getElementBitWidth(sourceType);
    auto channels = kConvChannelBits >> llvm::Log2_64(bits);
    auto cols = dst.getValidCols();
    auto remainder = cols & (channels - 1);
    if (remainder != 0) {
        return op->emitOpError("requires valid columns aligned to C0");
    }
    return success();
}

static bool isWeightElementType(Type type)
{
    if (isa<IntegerType>(type)) {
        auto bits = getElementBitWidth(type);
        return bits == kBitWidth8 || bits == kBitWidth16 || bits == kBitWidth32;
    }
    return isa<Float32Type, FloatTF32Type, HF32Type, Float16Type, BFloat16Type, HiF8Type, Float8E4M3FNType,
               Float8E5M2Type, F8E8M0Type>(type);
}

static LogicalResult verifySinglePe(Operation* op, int64_t mask)
{
    if (!isValidSinglePeMask(mask)) {
        return op->emitOpError("requires a single PE pe_mask");
    }
    return success();
}

struct WeightShape {
    uint64_t ci;
    uint64_t co;
    uint64_t spatial;
    uint64_t paddedCi;
};

static FailureOr<WeightShape> decodeWeightShape(Operation* op, IntegerAttr attr, uint64_t c0)
{
    constexpr unsigned kHeightOffset = kBitWidth32;
    constexpr unsigned kWidthOffset = kHeightOffset + kBitWidth8;
    constexpr unsigned kReservedOffset = kWidthOffset + kBitWidth8;
    const auto& packed = attr.getValue();
    auto ci = packed.extractBitsAsZExtValue(kBitWidth16, 0);
    auto co = packed.extractBitsAsZExtValue(kBitWidth16, kBitWidth16);
    auto height = packed.extractBitsAsZExtValue(kBitWidth8, kHeightOffset);
    auto width = packed.extractBitsAsZExtValue(kBitWidth8, kWidthOffset);
    if (!ci || !co || !height || !width || !packed.lshr(kReservedOffset).isZero()) {
        return op->emitOpError("invalid packed weight shape word");
    }
    return WeightShape{ci, co, height * width, (ci + c0 - 1) & ~(c0 - 1)};
}

// Each spatial position contains paddedCi K lanes. Only the first ci lanes read GM.
static uint64_t lastWeightElement(const WeightShape& shape, WeightLayout layout, uint64_t lastN,
                                  uint64_t firstK, uint64_t lastK)
{
    // The checked K lane lies in [lastSpatial * paddedCi, limit * paddedCi).
    uint64_t lastSpatial = 0;
    uint64_t limit = shape.spatial;
    while (lastSpatial + 1 < limit) {
        uint64_t middle = lastSpatial + ((limit - lastSpatial) >> 1);
        if (middle * shape.paddedCi <= lastK) {
            lastSpatial = middle;
        } else {
            limit = middle;
        }
    }
    uint64_t firstLane = lastSpatial * shape.paddedCi;
    uint64_t lastChannel = std::min(shape.ci - 1, lastK - firstLane);
    uint64_t base = lastN * shape.ci * shape.spatial;
    if (layout == WeightLayout::Ohwi2Nk) {
        return base + lastSpatial * shape.ci + lastChannel;
    }
    uint64_t last = lastChannel * shape.spatial + lastSpatial;
    if (firstK < firstLane) {
        // In OIHW order the preceding spatial position can reach a higher channel.
        last = std::max(last, (shape.ci - 1) * shape.spatial + lastSpatial - 1);
    }
    return base + last;
}

static LogicalResult verifyWeightWindow(Operation* op, WeightViewType src, TileBufType dst,
                                        ValueRange words, WeightLayout layout)
{
    auto shapeWord = getControlConstant(words.front());
    auto start = getControlConstant(words.back());
    uint64_t c0 = kConvChannelBits >> llvm::Log2_64(getElementBitWidth(dst.getElementType()));
    uint64_t startWord = start ? start.getValue().getZExtValue() : 0;
    uint64_t kStart = startWord >> kBitWidth32;
    uint64_t nStart = static_cast<uint32_t>(startWord);
    uint64_t misalignment = kStart & (c0 - 1);
    if (misalignment != 0) {
        return op->emitOpError("requires a C0-aligned weight K start");
    }
    if (!shapeWord) {
        return success();
    }
    auto shape = decodeWeightShape(op, shapeWord, c0);
    if (failed(shape)) {
        return failure();
    }
    uint64_t endN = nStart + dst.getValidRows();
    uint64_t endK = kStart + dst.getValidCols();
    if (endN > shape->co || endK > shape->spatial * shape->paddedCi) {
        return op->emitOpError("weight window exceeds the packed source shape");
    }
    uint64_t capacity = src.getElements();
    if (start && capacity <= lastWeightElement(*shape, layout, endN - 1, kStart, endK - 1)) {
        return op->emitOpError("weight window exceeds the contiguous source element count");
    }
    return success();
}

static LogicalResult verifyWeightLoad(TLoadOp op, TileBufType tile)
{
    constexpr unsigned kWeightWordCount = 2;
    auto words = op.getWeightWords();
    auto order = op.getWeightLayoutAttr();
    if (!order || words.size() != kWeightWordCount || !isa<TileBufType>(op.getDst().getType()) ||
        tile.getLocation() != TileLocation::Shared) {
        return op.emitOpError("weight TLOAD requires a shared destination, weight_layout and two parameter words");
    }
    auto mask = op.getPeMaskAttr();
    if (mask && failed(verifySinglePe(op, mask.getInt()))) {
        return failure();
    }
    auto src = op.getSrc();
    auto weight = dyn_cast<WeightViewType>(src.getType());
    if (!weight) {
        return op.emitOpError("weight TLOAD requires a contiguous weight_view source");
    }
    auto weightType = weight.getElementType();
    if (!isWeightElementType(weightType)) {
        return op.emitOpError("requires an 8/16/32-bit weight element type");
    }
    if (!llvm::isPowerOf2_64(tile.getCols())) {
        return op.emitOpError("weight TLOAD requires power-of-two physical columns");
    }
    for (Value param : words) {
        if (!isControlWord(param)) {
            return op.emitOpError("requires ui64 weight parameters or i64 constants");
        }
    }
    if (failed(verifyWeightGeometry(op, src, tile))) {
        return failure();
    }
    return verifyWeightWindow(op, weight, tile, words, order.getValue());
}

LogicalResult TLoadOp::verify()
{
    auto dst = getTileType(getDst().getType());
    auto mask = getPeMaskAttr();
    auto location = getTileParentType(getDst().getType()).getLocation();
    if (getPadAttr() && (location != TileLocation::Local || dst.getLayout() == TileLayout::RowMajor)) {
        return emitOpError("pad requires a Local CUBE destination");
    }
    auto element = dst.getElementType();
    if (dst.getLayout() == TileLayout::N8 && getElementBitWidth(element) == kBitWidth64 &&
        !element.isUnsignedInteger(kBitWidth64)) {
        return emitOpError("64-bit n8 TLOAD requires a ui64 parameter tile");
    }
    if (getWeightLayoutAttr() || !getWeightWords().empty()) {
        return verifyWeightLoad(*this, dst);
    }
    if (!isa<GMViewType>(getSrc().getType())) {
        return emitOpError("ordinary TLOAD requires a partition_tensor_view source");
    }
    if (mask && location == TileLocation::Local) {
        return emitOpError("pe_mask requires a shared destination tile");
    }
    if (mask && failed(verifySharedPeMask(*this, mask.getInt()))) {
        return failure();
    }
    if (location == TileLocation::Shared && isa<TileBufType>(getDst().getType()) && mask &&
        !isValidSinglePeMask(mask.getInt())) {
        return emitOpError("whole Shared TLOAD requires an explicit single producer PE");
    }
    auto transfer = location == TileLocation::Shared ? getTileParentType(getDst().getType()) : dst;
    return verifyTransfer(*this, transfer, getSrc().getType());
}

LogicalResult TLoadSharedOp::verify()
{
    auto tile = getTile().getType();
    if (TileLocation::Shared != tile.getLocation()) {
        return emitOpError("requires a complete Shared tile result");
    }
    if (failed(verifySinglePe(*this, getPeMaskAttr().getInt()))) {
        return failure();
    }
    return verifyTransfer(*this, tile, getSrc().getType());
}

LogicalResult TStoreOp::verify()
{
    auto src = getTileType(getSrc().getType());
    auto mask = getPeMaskAttr();
    auto location = getTileParentType(getSrc().getType()).getLocation();
    if (mask && location == TileLocation::Local) {
        return emitOpError("pe_mask requires a shared source tile");
    }
    if (mask && failed(verifySharedPeMask(*this, mask.getInt()))) {
        return failure();
    }
    bool wide = getElementBitWidth(src.getElementType()) == kBitWidth64;
    if (wide && TileLayout::N8 == src.getLayout()) {
        return emitOpError("64-bit n8 tiles do not support TCore TSTORE");
    }
    return verifyTransfer(*this, src, getDst().getType());
}

static bool isLocalRowMajor(TileBufType type)
{
    return type.getLocation() == TileLocation::Local && type.getLayout() == TileLayout::RowMajor;
}

static bool sharedMoveGeometry(Value source, Value output)
{
    auto src = tileType(source);
    auto dst = tileType(output);
    if (src.getElementType() != dst.getElementType()) {
        return false;
    }
    auto parent = getTileParentType(output.getType());
    bool sharedWriter = parent.getLocation() == TileLocation::Shared && isa<WriteViewType>(output.getType());
    if (sharedWriter && src.getLayout() == TileLayout::RowMajor) {
        return getTileCapacity(src) == getTileCapacity(parent) && src.getCols() == parent.getCols() &&
               dst.getCols() == parent.getCols() && dst.getValidRows() <= src.getValidRows() &&
               dst.getValidCols() == src.getValidCols();
    }
    if (src.getLayout() == dst.getLayout()) {
        return haveSameTileGeometry(src, dst);
    }
    auto cube = src.getLayout() == TileLayout::RowMajor ? dst : src;
    auto nd = src.getLayout() == TileLayout::RowMajor ? src : dst;
    constexpr int64_t kByteBits = 8;
    constexpr int64_t kM16Rows = 16;
    constexpr int64_t kM32Rows = 32;
    auto cubeRows = cube.getLayout() == TileLayout::M16 ? kM16Rows : kM32Rows;
    return nd.getLayout() == TileLayout::RowMajor && cube.getLayout() != TileLayout::N8 &&
           !isa<RcpE6M2Type>(cube.getElementType()) &&
           nd.getRows() == cubeRows && nd.getCols() * cubeRows * getElementBitWidth(src.getElementType()) ==
           getTileCapacity(cube) * kByteBits && getTileCapacity(nd) == getTileCapacity(cube) &&
           nd.getValidRows() == cube.getValidRows() && nd.getValidCols() == cube.getValidCols();
}

LogicalResult TMovOp::verify()
{
    auto src = tileType(getSrc());
    auto dst = tileType(getDst());
    bool sourceShared = getTileParentType(getSrc().getType()).getLocation() == TileLocation::Shared;
    bool destShared = getTileParentType(getDst().getType()).getLocation() == TileLocation::Shared;
    auto mask = getPeMaskAttr();
    if (sourceShared && destShared) {
        return emitOpError("requires local tiles with row_major, m16 or m32 layout for a local copy, "
                           "or one shared peer");
    }
    bool matching = (sourceShared || destShared) ? sharedMoveGeometry(getSrc(), getDst()) :
                                                  haveSameTileGeometry(src, dst);
    if (!matching) {
        return emitOpError("requires identical source and destination tile types for local copy "
                           "and matching geometry for Shared transfer");
    }
    if (src.getLayout() == TileLayout::N8) {
        return emitOpError("requires local tiles with row_major, m16 or m32 layout");
    }
    if (!sourceShared && !destShared && mask) {
        return emitOpError("pe_mask requires a shared operand");
    }
    if (mask && failed(verifySharedPeMask(*this, mask.getInt()))) {
        return failure();
    }
    if (destShared && (!mask || (isa<TileBufType>(getDst().getType()) && mask.getInt() &&
                                 !isValidSinglePeMask(mask.getInt())))) {
        return emitOpError("whole Shared TMOV requires an explicit single producer PE or zero mask");
    }
    if (sourceShared && dst.getLayout() != TileLayout::RowMajor && !isa<TileBufType>(getDst().getType())) {
        return emitOpError("Shared-to-cube TMOV requires a complete local destination tile");
    }
    Value input = getSrc();
    Value output = getDst();
    if (mayAliasTile(input, output)) {
        return emitOpError("destination must not alias the source tile");
    }
    return success();
}

LogicalResult TTriOp::verify()
{
    auto dst = tileType(getDst());
    if (!isLocalRowMajor(dst)) {
        return emitOpError("requires a local row_major destination tile");
    }
    auto type = dst.getElementType();
    bool supported = type.isF64() || type.isF32() || type.isF16() || isSequenceInteger(type);
    if (!supported) {
        return emitOpError("requires f16, f32, f64, i16, i32, i64, ui16, ui32 or ui64 elements");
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
    if (getDimensions().size() != 2 || !llvm::isPowerOf2_64(gm.getCols())) {
        return emitOpError("explicit prefetch requires valid_col, valid_row and power-of-two physical columns");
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

static LogicalResult verifyLocalIndexedTiles(Operation* op, Value src, Value indices, Value dst)
{
    if (mayAliasTile(dst, src) || mayAliasTile(dst, indices)) {
        return op->emitOpError("destination must not alias an input tile");
    }
    if (!isLocalRowMajor(tileType(src)) || !isLocalRowMajor(tileType(indices))) {
        return op->emitOpError("requires local row_major tiles for the source and indices");
    }
    auto output = tileType(dst);
    if (isa<TGatherOp>(op)) {
        if (output.getLocation() != TileLocation::Local || output.getLayout() == TileLayout::N8) {
            return op->emitOpError("requires a local row_major, m16 or m32 gather destination");
        }
    } else if (!isLocalRowMajor(output)) {
        return op->emitOpError("requires local row_major tiles for scatter");
    }
    auto element = tileType(src).getElementType();
    auto outputElement = tileType(dst).getElementType();
    auto bits = getElementBitWidth(element);
    if (element != outputElement || bits < kBitWidth8) {
        return op->emitOpError("requires matching source and destination dtypes of at least 8 bits");
    }
    auto indexType = tileType(indices).getElementType();
    if (!isSequenceInteger(indexType)) {
        return op->emitOpError("requires i16, ui16, i32, ui32, i64 or ui64 indices");
    }
    return success();
}

static LogicalResult verifyLocalIndexedShape(Operation* op, TileBufType indices, TileBufType peer, TileBufType other)
{
    auto cols = indices.getValidCols();
    auto otherCols = other.getValidCols();
    bool matching = indices.getValidRows() == peer.getValidRows() && cols == peer.getValidCols();
    bool covered = isa<TGatherOp>(op) ? cols <= otherCols : cols == otherCols;
    if (!matching || !covered) {
        return op->emitOpError("requires matching valid columns and a valid shape matching the indexed tile");
    }
    return success();
}

LogicalResult TGatherOp::verify()
{
    if (failed(verifyLocalIndexedTiles(*this, getSrc(), getIndices(), getDst()))) {
        return failure();
    }
    return verifyLocalIndexedShape(*this, tileType(getIndices()), tileType(getDst()), tileType(getSrc()));
}

LogicalResult TScatterOp::verify()
{
    if (failed(verifyLocalIndexedTiles(*this, getSrc(), getIndices(), getDst()))) {
        return failure();
    }
    auto src = tileType(getSrc());
    auto dst = tileType(getDst());
    // Each column must map its source rows to distinct valid destination rows.
    if (src.getValidRows() > dst.getValidRows()) {
        return emitOpError("requires at least as many valid destination rows as source rows");
    }
    return verifyLocalIndexedShape(*this, tileType(getIndices()), src, dst);
}

LogicalResult IndexedByteRangeOp::verify()
{
    auto min = getMin().getDefiningOp<arith::ConstantIntOp>();
    auto max = getMax().getDefiningOp<arith::ConstantIntOp>();
    bool reversed = min && max && min.value() > max.value();
    if (reversed) {
        return emitOpError("requires minimum byte displacement <= maximum byte displacement");
    }
    return success();
}

static LogicalResult verifyIndexedOffsetTile(Operation* op, TileBufType tile)
{
    auto columns = tile.getCols();
    auto rows = tile.getValidRows();
    if (columns > kMaxTCoreDimension || rows > kMaxTCoreDimension) {
        return op->emitOpError("index dimensions exceed the 16-bit TCore B.DIM field");
    }
    if (!isIndexedOffsetType(tile.getElementType())) {
        return op->emitOpError("requires i32, ui32, i64 or ui64 indices");
    }
    return success();
}

static LogicalResult verifyIndexedLayout(Operation* op, Value reference, bool scatter)
{
    auto type = getTileType(reference.getType());
    if (getTileParentType(reference.getType()).getLocation() != TileLocation::Local) {
        return op->emitOpError("requires local tile operands");
    }
    if (type.getLayout() == TileLayout::N8) {
        return op->emitOpError("requires row_major, m16 or m32 layout for ") << (scatter ? "MSCATTER" : "MGATHER");
    }
    return success();
}

static LogicalResult verifyIndexedPeerTile(Operation* op, Value peer, TileBufType reference, int64_t expectedCols)
{
    auto type = getTileType(peer.getType());
    if (getTileParentType(peer.getType()).getLocation() != TileLocation::Local) {
        return op->emitOpError("requires local tile operands");
    }
    if (type.getLayout() != reference.getLayout()) {
        return op->emitOpError("requires matching tile layouts");
    }
    if (type.getValidRows() != reference.getValidRows() || type.getValidCols() != expectedCols) {
        return op->emitOpError("requires matching valid tile shapes for offsets, masks and payload lanes");
    }
    return success();
}

static LogicalResult verifyIndexedMask(Operation* op, Value mask, TileBufType index)
{
    auto type = getTileType(mask.getType());
    if (isPredicatePart(mask.getType()) ? type.getLayout() == TileLayout::RowMajor :
        !type.getElementType().isUnsignedInteger(kBitWidth8)) {
        return op->emitOpError("requires a ui8 mask or a CUBE predicate");
    }
    return verifyIndexedPeerTile(op, mask, index, index.getValidCols());
}

static LogicalResult verifyPlainIndexed(Operation* op, Value payload, Value indices, Value mask, Value gm, bool scatter)
{
    if (failed(verifyIndexedLayout(op, payload, scatter))) {
        return failure();
    }
    auto type = getTileType(payload.getType());
    auto index = getTileType(indices.getType());
    if (cast<GMViewType>(gm.getType()).getElementType() != type.getElementType()) {
        return op->emitOpError(scatter ? "requires matching source and GM element types" :
                                         "requires matching GM and destination element types");
    }
    if (!scatter && (mayAliasTile(indices, payload) || (mask && mayAliasTile(mask, payload)))) {
        return op->emitOpError("destination must not alias an input tile");
    }
    int64_t cols = type.getValidCols();
    if (getElementBitWidth(type.getElementType()) < kBitWidth8) {
        if (cols & 1) {
            return op->emitOpError("packed indexed payload must have an even valid column count");
        }
        cols >>= 1;
    }
    if (failed(verifyIndexedOffsetTile(op, index)) || failed(verifyIndexedPeerTile(op, indices, type, cols))) {
        return failure();
    }
    return mask ? verifyIndexedMask(op, mask, index) : success();
}

static LogicalResult verifyAtomicMGather(Operation* op, Value src, Value indices, Value dst, AtomicDTypeClass kind)
{
    if (failed(verifyIndexedLayout(op, dst, false))) {
        return failure();
    }
    auto result = getTileType(dst.getType());
    auto element = result.getElementType();
    if (element != cast<GMViewType>(src.getType()).getElementType()) {
        return op->emitOpError("requires matching GM and destination element types");
    }
    if (!isAtomicDTypeSupported(element, kind)) {
        return op->emitOpError("does not support element type ") << element;
    }
    for (auto [i, input] : llvm::enumerate(op->getOperands().drop_front().drop_back())) {
        if (isa<IndexedByteRangeType>(input.getType())) {
            continue;
        }
        if (mayAliasTile(input, dst)) {
            return op->emitOpError("destination must not alias an input tile");
        }
        if (failed(verifyIndexedPeerTile(op, input, result, result.getValidCols()))) {
            return failure();
        }
        if (i != 0 && element != getTileType(input.getType()).getElementType()) {
            return op->emitOpError("requires matching GM, data and destination element types");
        }
    }
    return verifyIndexedOffsetTile(op, getTileType(indices.getType()));
}

LogicalResult MGatherOp::verify()
{
    return verifyPlainIndexed(*this, getDst(), getIndices(), {}, getSrc(), false);
}
LogicalResult MGatherMaskOp::verify()
{
    return verifyPlainIndexed(*this, getDst(), getIndices(), getMask(), getSrc(), false);
}
LogicalResult MGatherCasOp::verify()
{
    return verifyAtomicMGather(*this, getSrc(), getIndices(), getDst(), AtomicDTypeClass::Cas);
}
LogicalResult MGatherExchOp::verify()
{
    return verifyAtomicMGather(*this, getSrc(), getIndices(), getDst(), AtomicDTypeClass::Bitwise);
}
LogicalResult MGatherAddOp::verify()
{
    return verifyAtomicMGather(*this, getSrc(), getIndices(), getDst(), AtomicDTypeClass::Add);
}
LogicalResult MGatherMinOp::verify()
{
    return verifyAtomicMGather(*this, getSrc(), getIndices(), getDst(), AtomicDTypeClass::MinMax);
}
LogicalResult MGatherMaxOp::verify()
{
    return verifyAtomicMGather(*this, getSrc(), getIndices(), getDst(), AtomicDTypeClass::MinMax);
}
LogicalResult MGatherAndOp::verify()
{
    return verifyAtomicMGather(*this, getSrc(), getIndices(), getDst(), AtomicDTypeClass::Bitwise);
}
LogicalResult MGatherOrOp::verify()
{
    return verifyAtomicMGather(*this, getSrc(), getIndices(), getDst(), AtomicDTypeClass::Bitwise);
}
LogicalResult MGatherXorOp::verify()
{
    return verifyAtomicMGather(*this, getSrc(), getIndices(), getDst(), AtomicDTypeClass::Bitwise);
}
LogicalResult MGatherIncOp::verify()
{
    return verifyAtomicMGather(*this, getSrc(), getIndices(), getDst(), AtomicDTypeClass::U32Only);
}
LogicalResult MGatherDecOp::verify()
{
    return verifyAtomicMGather(*this, getSrc(), getIndices(), getDst(), AtomicDTypeClass::U32Only);
}

static LogicalResult verifyScatterElementType(Operation* op, Type type, Value dst)
{
    auto gm = cast<GMViewType>(dst.getType());
    if (type != gm.getElementType()) {
        return op->emitOpError("requires matching source and GM element types");
    }
    return success();
}

static LogicalResult verifyScatterAtomicIndex(Operation* op, Value indices)
{
    if (failed(verifyIndexedLayout(op, indices, true))) {
        return failure();
    }
    return verifyIndexedOffsetTile(op, getTileType(indices.getType()));
}

static LogicalResult verifyAtomicMScatter(Operation* op, Value indices, Value operand, Value dst, AtomicDTypeClass kind)
{
    auto index = getTileType(indices.getType());
    auto value = getTileType(operand.getType());
    if (failed(verifyScatterAtomicIndex(op, indices))) {
        return failure();
    }
    if (failed(verifyIndexedPeerTile(op, operand, index, index.getValidCols()))) {
        return failure();
    }
    Type elementType = value.getElementType();
    if (!isAtomicDTypeSupported(elementType, kind)) {
        return op->emitOpError("does not support element type ") << elementType;
    }
    return verifyScatterElementType(op, elementType, dst);
}

LogicalResult MScatterOp::verify()
{
    return verifyPlainIndexed(*this, getSrc(), getIndices(), {}, getDst(), true);
}
LogicalResult MScatterMaskOp::verify()
{
    return verifyPlainIndexed(*this, getSrc(), getIndices(), getMask(), getDst(), true);
}
LogicalResult MScatterAddOp::verify()
{
    return verifyAtomicMScatter(*this, getIndices(), getValue(), getDst(), AtomicDTypeClass::Add);
}
LogicalResult MScatterMinOp::verify()
{
    return verifyAtomicMScatter(*this, getIndices(), getValue(), getDst(), AtomicDTypeClass::MinMax);
}
LogicalResult MScatterMaxOp::verify()
{
    return verifyAtomicMScatter(*this, getIndices(), getValue(), getDst(), AtomicDTypeClass::MinMax);
}
LogicalResult MScatterAndOp::verify()
{
    return verifyAtomicMScatter(*this, getIndices(), getValue(), getDst(), AtomicDTypeClass::Bitwise);
}
LogicalResult MScatterOrOp::verify()
{
    return verifyAtomicMScatter(*this, getIndices(), getValue(), getDst(), AtomicDTypeClass::Bitwise);
}
LogicalResult MScatterXorOp::verify()
{
    return verifyAtomicMScatter(*this, getIndices(), getValue(), getDst(), AtomicDTypeClass::Bitwise);
}
LogicalResult MScatterIncOp::verify()
{
    return verifyAtomicMScatter(*this, getIndices(), getValue(), getDst(), AtomicDTypeClass::U32Only);
}
LogicalResult MScatterDecOp::verify()
{
    return verifyAtomicMScatter(*this, getIndices(), getValue(), getDst(), AtomicDTypeClass::U32Only);
}
LogicalResult MScatterPopcOp::verify()
{
    if (failed(verifyScatterAtomicIndex(*this, getIndices()))) {
        return failure();
    }
    auto gm = cast<GMViewType>(getDst().getType());
    auto elementType = gm.getElementType();
    if (!isAtomicDTypeSupported(elementType, AtomicDTypeClass::U32Only)) {
        return emitOpError("requires a ui32 GM element type");
    }
    return success();
}

} // namespace mlir::pto::tcore
