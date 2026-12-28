// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "PTO/IR/TCore/TCoreDialect.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/Support/MathExtras.h"
#include <optional>
#include <utility>

namespace mlir::pto::tcore {
namespace {
constexpr unsigned kByteBits = 8;
constexpr unsigned kCellBits = 1024;
constexpr unsigned kM16 = 16;
constexpr unsigned kM32 = 32;
constexpr unsigned kN8 = 8;
constexpr unsigned kNibbleBits = 4;
constexpr unsigned kWordBits = 32;
constexpr unsigned kDoubleBits = 64;

std::optional<unsigned> constantIndex(Value value)
{
    llvm::APInt n;
    if (matchPattern(value, m_ConstantInt(&n))) {
        return n.getZExtValue();
    }
    return std::nullopt;
}

// Bit position within the selected Part, independent of the parent allocation.
unsigned elementBit(TileBufType t, bool pred, unsigned r, unsigned c)
{
    unsigned width = pred ? kByteBits : getElementBitWidth(t.getElementType());
    auto layout = t.getLayout();
    if (layout == TileLayout::RowMajor) {
        if (pred) {
            return r * t.getCols() + c;
        }
        return r * llvm::alignTo(t.getCols() * width, kByteBits) + c * width;
    }
    if (layout == TileLayout::N8) {
        unsigned shift = llvm::Log2_32(kCellBits / kN8) - llvm::Log2_32(width);
        unsigned cellRows = 1u << shift;
        unsigned groups = (t.getRows() + cellRows - 1) >> shift;
        return ((c / kN8 * groups + (r >> shift)) * kCellBits + ((c % kN8) * cellRows + (r & (cellRows - 1))) * width);
    }
    if (width == kDoubleBits) {
        return c * (2 * kCellBits) + r * kWordBits;
    }
    unsigned height = layout == TileLayout::M16 ? kM16 : kM32;
    unsigned shift = llvm::Log2_32(kCellBits) - llvm::Log2_32(height) - llvm::Log2_32(width);
    unsigned perRow = 1u << shift;
    unsigned inner = c & (perRow - 1);
    if (height == kM16 && width == kNibbleBits && inner >= kNibbleBits && inner < kM16 - kNibbleBits) {
        inner ^= kNibbleBits | kByteBits;
    }
    return (c >> shift) * kCellBits + (r * perRow + inner) * width;
}

struct Window {
    unsigned rows;
    unsigned cols;
};

Window getWindow(Type type, ValueRange coords, bool guaranteed)
{
    auto tile = getTileType(type);
    unsigned rows = tile.getValidRows();
    unsigned cols = tile.getValidCols();
    if (coords.size() > 1) {
        rows = constantIndex(coords[1]).value_or(guaranteed ? 0 : tile.getRows());
        cols = constantIndex(coords[2]).value_or(guaranteed ? 0 : tile.getCols());
    }
    return {rows, cols};
}

llvm::BitVector rectangle(Type type, Window window)
{
    auto tile = getTileType(type);
    bool pred = isPredicatePart(type);
    auto [rows, cols] = window;
    llvm::BitVector result(getFragmentCapacity(type) * kByteBits);
    unsigned bits =
        pred ? (tile.getLayout() == TileLayout::RowMajor ? 1 : kByteBits) : getElementBitWidth(tile.getElementType());
    bool paired = tile.getLayout() == TileLayout::M32 && bits == kDoubleBits;
    for (unsigned r = 0; r < rows; ++r) {
        if (cols && tile.getLayout() == TileLayout::RowMajor) {
            unsigned begin = elementBit(tile, pred, r, 0);
            result.set(begin, begin + cols * bits);
            continue;
        }
        for (unsigned c = 0; c < cols; ++c) {
            unsigned begin = elementBit(tile, pred, r, c);
            result.set(begin, begin + (paired ? kWordBits : bits));
            if (paired) {
                result.set(begin + kCellBits, begin + kCellBits + kWordBits);
            }
        }
    }
    return result;
}

// TPERMUTE reads one index per output byte and may select any byte of
// either source's CELL row. The ui8 index tile has the same CELL geometry.
llvm::BitVector permuteReadBits(TPermuteOp op, bool indices)
{
    Value dst = op.getDst();
    ValueRange coords;
    if (isa<WriteViewType>(dst.getType())) {
        coords = dst.getDefiningOp()->getOperands().drop_front();
    }
    auto type = getTileType(dst.getType());
    auto [rows, cols] = getWindow(dst.getType(), coords, false);
    unsigned bytes = llvm::divideCeil(cols * getElementBitWidth(type.getElementType()), kByteBits);
    if (!indices) {
        unsigned height = type.getLayout() == TileLayout::M16 ? kM16 : kM32;
        bytes = llvm::alignTo(bytes, kCellBits / height / kByteBits);
    }
    return rectangle(op.getIndices().getType(), {rows, bytes});
}

void markPaddedCube(llvm::BitVector& cells, TileBufType tile)
{
    if (tile.getLayout() == TileLayout::M16 || tile.getLayout() == TileLayout::M32) {
        cells.set();
    } else if (tile.getLayout() == TileLayout::N8) {
        // The N8 descriptor covers its rounded K/N envelope, not the capacity tail.
        auto rowGroups = llvm::divideCeil(tile.getRows() * getElementBitWidth(tile.getElementType()), kCellBits / kN8);
        auto colGroups = llvm::divideCeil(tile.getCols(), kN8);
        cells.set(0, rowGroups * colGroups * kCellBits);
    }
}

llvm::BitVector writtenPart(Value view)
{
    auto coords = view.getDefiningOp()->getOperands().drop_front();
    auto part = rectangle(view.getType(), getWindow(view.getType(), coords, true));
    auto* producer = *view.getUsers().begin();
    auto load = dyn_cast<TLoadOp>(producer);
    if (isa<MGatherOp, MGatherMaskOp>(producer) || (load && load.getPad() != TmaPad::Null)) {
        markPaddedCube(part, getTileType(view.getType()));
    }
    return part;
}

llvm::BitVector writtenBits(WriterFinishOp finished)
{
    llvm::BitVector available(getFragmentCapacity(finished.getTile().getType()) * kByteBits);
    uint64_t prefixBits = 0;
    bool fullParts = true;
    for (Operation* descriptor : finished.getWriter().getUsers()) {
        if (descriptor == finished || descriptor->getNumResults() != 1) {
            continue;
        }
        Value view = descriptor->getResult(0);
        if (!isa<WriteViewType>(view.getType()) || !view.hasOneUse()) {
            continue;
        }
        auto coords = descriptor->getOperands().drop_front();
        auto part = writtenPart(view);
        prefixBits += part.size();
        fullParts &= part.all();
        if (auto start = constantIndex(coords.front())) {
            part.resize(available.size());
            part <<= *start * kCellBits;
            available |= part;
        }
    }
    // The SDK verifies a non-overlapping contiguous prefix on LAST/SINGLE, even with runtime offsets.
    if (fullParts && prefixBits <= available.size()) {
        available.set(0, prefixBits);
    }
    return available;
}

bool sameCoordinate(Value lhs, Value rhs)
{
    if (lhs == rhs) {
        return true;
    }
    auto a = constantIndex(lhs);
    return a && a == constantIndex(rhs);
}

llvm::BitVector availableBits(Value parent, WriterFinishOp finished, Value match, CellPadding padding)
{
    // An identical descriptor lets us check coverage relative to the part,
    // even when its absolute CELL offset is unknown.
    if (match) {
        return writtenPart(match);
    }
    if (finished) {
        return writtenBits(finished);
    }
    auto window = getWindow(parent.getType(), {}, true);
    auto tile = getTileType(parent.getType());
    if (padding == CellPadding::RowTail) {
        unsigned height = tile.getLayout() == TileLayout::M16 ? kM16 : kM32;
        unsigned width = kCellBits / height / getElementBitWidth(tile.getElementType());
        window.cols = llvm::alignTo(window.cols, width);
    }
    auto bits = rectangle(parent.getType(), window);
    if (padding == CellPadding::Full) {
        markPaddedCube(bits, tile);
    }
    return bits;
}

bool isWindowArithmetic(Operation* op)
{
    return isa<TAddOp, TExpOp, TRowMaxOp, TRowSumOp, TRowExpandSubOp, TRowExpandDivOp>(op);
}

// Only extend the same-window proof to transfers and TTRI when the
// consumer respects the selected dimensions. TPERMUTE is checked separately
// against the actual bytes it may access within the matching part.
bool canMatchWindow(Operation* producer, Operation& consumer)
{
    if (isWindowArithmetic(producer)) {
        return true;
    }
    return isa<TTriOp, TMovOp, TLoadOp>(producer) &&
           (isWindowArithmetic(&consumer) || isa<TStoreOp, TMovOp, TPermuteOp>(consumer));
}

// Identical descriptors name the same bytes even when the offset or valid shape is dynamic.
Value matchingWrite(TileReadOp read, WriterFinishOp finished, Operation& consumer)
{
    for (Operation* op : finished.getWriter().getUsers()) {
        if (op->getNumResults() != 1 || !isa<WriteViewType>(op->getResult(0).getType())) {
            continue;
        }
        Value part = op->getResult(0);
        if (cast<WriteViewType>(part.getType()).getPart() != read.getView().getType().getPart() || !part.hasOneUse()) {
            continue;
        }
        if (!canMatchWindow(*part.getUsers().begin(), consumer)) {
            continue;
        }
        if (llvm::equal(op->getOperands().drop_front(), read.getCoords(), sameCoordinate)) {
            return part;
        }
    }
    return {};
}

bool covered(llvm::BitVector required, const llvm::BitVector& available, std::optional<unsigned> offset)
{
    unsigned partBits = required.size();
    if (partBits > available.size()) {
        return false;
    }
    required.resize(available.size());
    if (offset) {
        required <<= *offset * kCellBits;
        return !required.test(available);
    }
    // Without a known CELL offset, every in-bounds placement must be safe.
    for (unsigned pos = 0; pos <= available.size() - partBits; pos += kCellBits) {
        if (required.test(available)) {
            return false;
        }
        required <<= kCellBits;
    }
    return true;
}
} // namespace

LogicalResult verifyFragmentRead(Operation& consumer, Value operand, bool writerLimited, CellPadding padding)
{
    auto permute = dyn_cast<TPermuteOp>(consumer);
    bool indices = permute && operand == permute.getIndices();
    if (auto cast = operand.getDefiningOp<ReinterpretTileOp>()) {
        operand = cast.getSource();
    }
    auto view = operand.getDefiningOp<TileReadOp>();
    if (!writerLimited && !view && (!permute || padding == CellPadding::Full)) {
        return success();
    }
    Value parent = getTileBacking(operand);
    if (getTileParentType(parent.getType()).getLocation() != TileLocation::Local) {
        return success();
    }
    auto finished = writerLimited ? parent.getDefiningOp<WriterFinishOp>() : WriterFinishOp{};
    Value match = finished && view ? matchingWrite(view, finished, consumer) : Value{};
    if (match && !permute) {
        return success();
    }
    auto available = availableBits(parent, finished, match, padding);
    if (available.all()) {
        return success();
    }
    ValueRange coords;
    std::optional<unsigned> offset = 0;
    if (view) {
        coords = view.getCoords();
        if (!match) {
            offset = constantIndex(coords.front());
        }
    }
    auto required = permute ? permuteReadBits(permute, indices) :
                             rectangle(operand.getType(), getWindow(operand.getType(), coords, false));
    if (covered(std::move(required), available, offset)) {
        return success();
    }
    if (permute && !indices) {
        return consumer.emitOpError("can select an undefined source CELL tail; "
                                    "initialize both sources with defined padding");
    }
    return consumer.emitOpError("reads outside the defined Local fragment footprint");
}
} // namespace mlir::pto::tcore
