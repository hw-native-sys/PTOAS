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
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include <optional>

namespace mlir::pto::tcore {

constexpr int64_t kCellBytes = 128;
constexpr unsigned kFullCoordinates = 3;

static Type partType(Type type)
{
    if (auto read = dyn_cast<ReadViewType>(type)) {
        return read.getPart();
    }
    if (auto write = dyn_cast<WriteViewType>(type)) {
        return write.getPart();
    }
    return type;
}

bool isPredicatePart(Type type) { return isa<PredicateRefType>(partType(type)); }

TileBufType getTileType(Type type)
{
    if (auto view = dyn_cast<ReinterpretViewType>(type)) {
        auto backing = getTileType(view.getBacking());
        return TileBufType::get(
            type.getContext(), backing.getLocation(), backing.getLayout(), backing.getRows(), backing.getCols(),
            view.getElementType(), backing.getValidRows(), backing.getValidCols());
    }
    Type part = partType(type);
    if (auto predicate = dyn_cast<PredicateRefType>(part)) {
        part = predicate.getBasis();
    }
    return dyn_cast<TileBufType>(part);
}

int64_t getFragmentCapacity(Type type)
{
    auto geometry = getTileType(type);
    if (!isPredicatePart(type)) {
        return getTileCapacity(geometry);
    }
    constexpr int64_t kByteBits = 8;
    constexpr int64_t kM16Rows = 16;
    constexpr int64_t kM32Rows = 32;
    int64_t bytes = 0;
    if (geometry.getLayout() == TileLayout::RowMajor) {
        bytes = (geometry.getRows() * geometry.getCols() + kByteBits - 1) >> 3;
    } else {
        int64_t physicalRows = geometry.getLayout() == TileLayout::M16 ? kM16Rows : kM32Rows;
        bytes = llvm::alignTo(physicalRows * geometry.getCols(), kCellBytes);
    }
    return llvm::PowerOf2Ceil(std::max(bytes, kCellBytes));
}

TileBufType getTileParentType(Type type)
{
    if (auto read = dyn_cast<ReadViewType>(type)) {
        type = read.getParent();
    } else if (auto write = dyn_cast<WriteViewType>(type)) {
        type = write.getParent();
    }
    return getTileType(type);
}

using DiagnosticEmitter = llvm::function_ref<InFlightDiagnostic()>;

static LogicalResult verifyParent(DiagnosticEmitter error, Type parent)
{
    if (!isa<TileBufType, PredicateRefType>(parent)) {
        return error() << "requires a TCore parent tile";
    }
    return success();
}

LogicalResult ReaderType::verify(DiagnosticEmitter error, Type parent) { return verifyParent(error, parent); }
LogicalResult WriterType::verify(DiagnosticEmitter error, Type parent)
{
    if (!mlir::isa<TileBufType>(parent)) {
        return error() << "writer requires an owned tile parent";
    }
    return success();
}

static LogicalResult verifyPart(DiagnosticEmitter error, Type parent, Type part)
{
    auto parentTile = getTileType(parent);
    auto partTile = getTileType(part);
    if (isPredicatePart(parent) != isPredicatePart(part) || !isa<TileBufType, PredicateRefType>(parent) ||
        !isa<TileBufType, PredicateRefType>(part) || !parentTile || !partTile ||
        partTile.getLocation() != TileLocation::Local) {
        return error() << "requires a parent tile and a local fragment shape";
    }
    if (parentTile.getLayout() != partTile.getLayout() || parentTile.getElementType() != partTile.getElementType()) {
        return error() << "fragment layout and element type must match its parent";
    }
    if (getFragmentCapacity(part) > getFragmentCapacity(parent)) {
        return error() << "fragment exceeds parent CELL capacity";
    }
    return success();
}

LogicalResult ReadViewType::verify(DiagnosticEmitter error, Type parent, Type part)
{
    return verifyPart(error, parent, part);
}

LogicalResult WriteViewType::verify(DiagnosticEmitter error, Type parent, Type part)
{
    if (mlir::isa<PredicateRefType>(parent)) {
        return error() << "cannot write to a borrowed predicate";
    }
    return verifyPart(error, parent, part);
}

LogicalResult ReinterpretViewType::verify(DiagnosticEmitter error, Type backing, Type element)
{
    auto geometry = getTileType(backing);
    if (!mlir::isa<TileBufType, ReadViewType>(backing) || isPredicatePart(backing) || !geometry ||
        getTileParentType(backing).getLocation() != TileLocation::Local) {
        return error() << "reinterpret requires a Local numeric tile or reader fragment";
    }
    int64_t bits = getElementBitWidth(element);
    if (bits <= 0 || bits != getElementBitWidth(geometry.getElementType())) {
        return error() << "reinterpret requires matching element widths";
    }
    return success();
}

LogicalResult ReinterpretTileOp::verify()
{
    if (getSource().getType() != getView().getType().getBacking()) {
        return emitOpError("reinterpret backing type must match the source");
    }
    return success();
}

LogicalResult TileReaderOp::verify()
{
    if (getReader().getType().getParent() != getSource().getType()) {
        return emitOpError("reader parent must match its source type");
    }
    return success();
}

LogicalResult WriterFinishOp::verify()
{
    if (getWriter().getType().getParent() != getTile().getType()) {
        return emitOpError("finished tile must match its writer parent type");
    }
    return success();
}

static std::optional<int64_t> coordinate(Value value)
{
    llvm::APInt integer;
    if (matchPattern(value, m_ConstantInt(&integer))) {
        return integer.getSExtValue();
    }
    return std::nullopt;
}

struct TileBorrow {
    Value parent;
    std::optional<int64_t> start;
    int64_t cells;
};

static TileBorrow borrowRange(Value value)
{
    if (auto view = value.getDefiningOp<ReinterpretTileOp>()) {
        value = view.getSource();
    }
    auto type = getTileType(value.getType());
    int64_t cells = type ? getFragmentCapacity(value.getType()) / kCellBytes : 0;
    if (auto read = value.getDefiningOp<TileReadOp>()) {
        auto reader = read.getOwner().getDefiningOp<TileReaderOp>();
        if (reader && !read.getCoords().empty()) {
            return {reader.getSource(), coordinate(read.getCoords().front()), cells};
        }
    }
    return {value, 0, cells};
}

Value getTileBacking(Value value) { return borrowRange(value).parent; }

bool mayAliasTile(Value lhs, Value rhs)
{
    if (lhs == rhs) {
        return true;
    }
    const auto a = borrowRange(lhs);
    const auto b = borrowRange(rhs);
    if (a.parent != b.parent) {
        return false;
    }
    return !a.start || !b.start || (*a.start < *b.start + b.cells && *b.start < *a.start + a.cells);
}

static LogicalResult verifyCoordinates(Operation* op, OperandRange coords, Type parent, Type partType)
{
    if (coords.size() != 1 && coords.size() != kFullCoordinates) {
        return op->emitOpError("requires a CELL offset and optionally valid rows and columns");
    }
    auto part = getTileType(partType);
    const int64_t cells = getFragmentCapacity(partType) / kCellBytes;
    const int64_t limits[] = {getFragmentCapacity(parent) / kCellBytes - cells, part.getRows(), part.getCols()};
    unsigned dim = 0;
    for (Value value : coords) {
        if (auto literal = coordinate(value)) {
            int64_t v = *literal;
            if (v < 0 || v > limits[dim]) {
                return op->emitOpError("fragment coordinate exceeds parent or part geometry");
            }
            constexpr unsigned kPairedWidth = 64;
            if (dim == 0 && !isPredicatePart(partType) && part.getLayout() == TileLayout::M32 &&
                getElementBitWidth(part.getElementType()) == kPairedWidth && ((v | cells) & 1)) {
                return op->emitOpError("64-bit m32 fragment requires aligned CELL pairs");
            }
        }
        ++dim;
    }
    return success();
}

template <class Op>
static LogicalResult verifyFragmentOp(Op op)
{
    auto view = op.getView().getType();
    if (view.getParent() != op.getOwner().getType().getParent()) {
        return op.emitOpError("fragment parent must match its reader or writer");
    }
    return verifyCoordinates(op, op.getCoords(), view.getParent(), view.getPart());
}

LogicalResult TileReadOp::verify() { return verifyFragmentOp(*this); }
LogicalResult WriterFirstOp::verify() { return verifyFragmentOp(*this); }
LogicalResult WriterMiddleOp::verify() { return verifyFragmentOp(*this); }
LogicalResult WriterLastOp::verify() { return verifyFragmentOp(*this); }
LogicalResult WriterSingleOp::verify() { return verifyFragmentOp(*this); }

LogicalResult TLeaOp::verify()
{
    auto src = getTileType(getSrc().getType());
    auto dst = getTileType(getDst().getType());
    auto index = dyn_cast<IntegerType>(src.getElementType());
    auto offset = dyn_cast<IntegerType>(dst.getElementType());
    constexpr unsigned kWordBits = 32;
    constexpr unsigned kOffsetBits = 64;
    if (!index || !offset || offset.getWidth() != kOffsetBits ||
        (index.getWidth() != kWordBits && index.getWidth() != kOffsetBits) ||
        index.isUnsigned() != offset.isUnsigned()) {
        return emitOpError("requires 32/64-bit indices and 64-bit offsets with matching signedness");
    }
    if (src.getLayout() != dst.getLayout() ||
        (src.getLayout() != TileLayout::RowMajor && src.getLayout() != TileLayout::M32) ||
        src.getValidRows() != dst.getValidRows() || src.getValidCols() != dst.getValidCols() ||
        getTileParentType(getSrc().getType()).getLocation() != TileLocation::Local ||
        getTileParentType(getDst().getType()).getLocation() != TileLocation::Local) {
        return emitOpError("requires local matching row_major or m32 layouts and valid shapes");
    }
    constexpr unsigned kByteBits = 8;
    constexpr unsigned kHalfBits = 16;
    auto bits = coordinate(getElementBits());
    if (bits && !(*bits == kByteBits || *bits == kHalfBits || *bits == kWordBits || *bits == kOffsetBits)) {
        return emitOpError("element_bits must be 8, 16, 32 or 64");
    }
    return success();
}

struct WriterProgress {
    llvm::BitVector covered;
    llvm::DenseSet<Value> dynamicOffsets;
    bool started = false;
    bool complete = false;
    bool finished = false;
    bool dynamic = false;
    unsigned sharedMask = 0;
    int64_t submittedCells = 0;
};

static LogicalResult recordWriterRange(Operation& consumer, Value offset, int64_t cells, WriterProgress& state)
{
    auto start = coordinate(offset);
    if (start) {
        int64_t end = *start + cells;
        if (state.covered.find_first_in(*start, end) >= 0) {
            return consumer.emitOpError("overlapping writer CELL ranges");
        }
        state.covered.set(*start, end);
    } else {
        if (!state.dynamicOffsets.insert(offset).second) {
            return consumer.emitOpError("overlapping writer CELL ranges at the same dynamic offset");
        }
        state.dynamic = true;
    }
    return success();
}

static LogicalResult recordSharedSubmission(Operation& consumer, Value offset, int64_t cells, WriterProgress& state)
{
    constexpr unsigned kAllPes = 15;
    auto mask = consumer.getAttrOfType<IntegerAttr>("pe_mask");
    unsigned participants = mask ? static_cast<unsigned>(mask.getInt()) : kAllPes;
    if (state.sharedMask && state.sharedMask != participants) {
        return consumer.emitOpError("Shared writer mask must be constant throughout the generation");
    }
    unsigned count = llvm::popcount(participants);
    if (coordinate(offset) && count > 1) {
        return consumer.emitOpError("constant CELL offset overlaps across selected Shared producers");
    }
    state.sharedMask = participants;
    state.submittedCells += cells * count;
    return success();
}

static LogicalResult submitFragment(Operation& consumer, Value value, WriterProgress& state)
{
    Operation* descriptor = value.getDefiningOp();
    if (usesCore4Writer(descriptor->getOperand(0))) {
        if (state.finished) {
            return consumer.emitOpError("writer descriptor used after finish");
        }
        state.started = true;
        return success();
    }
    bool first = isa<WriterFirstOp, WriterSingleOp>(descriptor);
    bool last = isa<WriterLastOp, WriterSingleOp>(descriptor);
    bool shared = getTileParentType(value.getType()).getLocation() == TileLocation::Shared;
    if (state.finished || state.complete || (first == state.started)) {
        return consumer.emitOpError("invalid writer stage for this generation");
    }
    auto mask = consumer.getAttrOfType<IntegerAttr>("pe_mask");
    if (mask && mask.getInt() == 0) {
        return consumer.emitOpError("a zero PE mask cannot submit a writer fragment");
    }
    const int64_t cells = getFragmentCapacity(value.getType()) / kCellBytes;
    if (shared && failed(recordSharedSubmission(consumer, descriptor->getOperand(1), cells, state))) {
        return failure();
    }
    if (failed(recordWriterRange(consumer, descriptor->getOperand(1), cells, state))) {
        return failure();
    }
    if (last && !state.dynamic && !shared) {
        int gap = state.covered.find_first_unset();
        if (gap >= 0 && state.covered.find_next(gap) >= 0) {
            return consumer.emitOpError("writer leaves a hole in its CELL prefix");
        }
    }
    state.started = true;
    state.complete = last;
    return success();
}

// A Shared descriptor has a Local Part type while retaining a Shared parent.
static LogicalResult checkLocalFragmentAccess(Operation& op)
{
    bool local = isa<TAddOp, TExpOp, TTriOp, TCIOp, TGpr2TOp,
                     TGatherOp, TScatterOp, TPackOp, TUnpackOp, TShufOp, TPermuteOp>(op);
    if (local) {
        for (Value value : op.getOperands()) {
            if (isa<ReadViewType, WriteViewType>(value.getType()) &&
                getTileParentType(value.getType()).getLocation() == TileLocation::Shared) {
                return op.emitOpError("requires a Local fragment parent");
            }
        }
    }
    return success();
}

// The SDK accepts a separate runtime valid shape on every reader and writer part.
using FragmentExtent = std::pair<Value, int64_t>;

static FragmentExtent effectiveExtent(Value value, bool rows)
{
    if (auto reinterpret = value.getDefiningOp<ReinterpretTileOp>()) {
        value = reinterpret.getSource();
    }
    if (isa<ReadViewType, WriteViewType>(value.getType())) {
        Operation* descriptor = value.getDefiningOp();
        if (descriptor && descriptor->getNumOperands() == 1 + kFullCoordinates) {
            Value extent = descriptor->getOperand(rows ? 2 : 3);
            if (auto known = coordinate(extent)) {
                return {{}, *known};
            }
            return {extent, 0};
        }
    }
    auto tile = getTileType(value.getType());
    return {{}, rows ? tile.getValidRows() : tile.getValidCols()};
}

static LogicalResult checkTransferExtent(Operation& op, Value tile, Value global)
{
    auto gm = dyn_cast<GMViewType>(global.getType());
    if (!gm || isa<TileBufType>(tile.getType())) {
        return success();
    }
    // Explicit coordinates override the Part's static valid shape. A smaller
    // window is legal. The backend checks runtime dimensions against the GM.
    auto [dynamicRows, rows] = effectiveExtent(tile, true);
    auto [dynamicCols, cols] = effectiveExtent(tile, false);
    if ((!dynamicRows && rows > gm.getRows()) || (!dynamicCols && cols > gm.getCols())) {
        return op.emitOpError("effective fragment dimensions exceed the GM view");
    }
    return success();
}

static LogicalResult checkGatherWindow(Operation& op, Value indices, Value dst, Value mask = {})
{
    auto rows = effectiveExtent(indices, true);
    auto cols = effectiveExtent(indices, false);
    if (mask && (rows != effectiveExtent(mask, true) || cols != effectiveExtent(mask, false))) {
        return op.emitOpError("requires matching effective index and mask dimensions");
    }
    auto outputCols = effectiveExtent(dst, false);
    constexpr int64_t kNibbleBits = 4;
    bool packed = getElementBitWidth(getTileType(dst.getType()).getElementType()) == kNibbleBits;
    bool matchingCols = packed ? !cols.first && !outputCols.first && 2 * cols.second == outputCols.second :
                                 cols == outputCols;
    if (rows != effectiveExtent(dst, true) || !matchingCols) {
        return op.emitOpError("requires matching effective index and payload dimensions after packing");
    }
    return success();
}

static LogicalResult checkRearrangementWindow(Operation& op)
{
    if (auto permute = dyn_cast<TPermuteOp>(op)) {
        // CPU-SIM lowers a B64 destination to a statically shaped U32 pair.
        // Do not let the temporary read more indices than the verified window.
        constexpr unsigned kDoubleWordBits = 64;
        Value dst = permute.getDst();
        auto tile = getTileType(dst.getType());
        if (getElementBitWidth(tile.getElementType()) == kDoubleWordBits &&
            (effectiveExtent(dst, true) != FragmentExtent{{}, tile.getValidRows()} ||
             effectiveExtent(dst, false) != FragmentExtent{{}, tile.getValidCols()})) {
            return op.emitOpError("requires the declared valid shape for the B64 destination fragment");
        }
        return success();
    }
    // Byte selection and shuffle control are verified against the Part
    // type. A shorter runtime window would invalidate those proofs.
    for (Value value : op.getOperands()) {
        auto tile = getTileType(value.getType());
        if (tile && (effectiveExtent(value, true) != FragmentExtent{{}, tile.getValidRows()} ||
                     effectiveExtent(value, false) != FragmentExtent{{}, tile.getValidCols()})) {
            return op.emitOpError("requires the declared valid shape for each rearrangement fragment");
        }
    }
    return success();
}

static LogicalResult checkElementwiseWindow(Operation& op)
{
    bool reduce = isa<TRowSumOp, TRowMaxOp>(op);
    bool expand = isa<TRowExpandSubOp, TRowExpandDivOp>(op);
    if (!reduce && !expand && !isa<TAddOp, TExpOp, TMovOp>(op)) {
        return success();
    }
    Value output = op.getOperands().back();
    auto rows = effectiveExtent(output, true);
    auto cols = effectiveExtent(output, false);
    const FragmentExtent oneColumn{{}, 1};
    if (reduce && cols != oneColumn) {
        return op.emitOpError("row reduction requires one effective destination column");
    }
    for (auto [i, input] : llvm::enumerate(op.getOperands().drop_back())) {
        auto requiredCols = expand && i == 1 ? oneColumn : cols;
        auto inputRows = effectiveExtent(input, true);
        // A Shared writer consumes just the destination's rows of a larger ND source.
        bool coversRows = isa<TMovOp>(op) && isa<WriteViewType>(output.getType()) &&
                          getTileParentType(output.getType()).getLocation() == TileLocation::Shared &&
                          getTileType(input.getType()).getLayout() == TileLayout::RowMajor &&
                          !inputRows.first && !rows.first && inputRows.second >= rows.second;
        if ((!coversRows && inputRows != rows) || (!reduce && effectiveExtent(input, false) != requiredCols)) {
            return op.emitOpError("requires matching effective fragment dimensions on the selected axes");
        }
    }
    return success();
}

static LogicalResult checkFragmentDimensions(Operation& op)
{
    if (auto load = dyn_cast<TLoadOp>(op)) {
        return checkTransferExtent(op, load.getDst(), load.getSrc());
    }
    if (auto store = dyn_cast<TStoreOp>(op)) {
        return checkTransferExtent(op, store.getSrc(), store.getDst());
    }
    if (isa<TPermuteOp, TPackOp, TUnpackOp, TShufOp>(op)) {
        return checkRearrangementWindow(op);
    }
    if (auto gather = dyn_cast<MGatherOp>(op)) {
        return checkGatherWindow(op, gather.getIndices(), gather.getDst());
    }
    if (auto gather = dyn_cast<MGatherMaskOp>(op)) {
        return checkGatherWindow(op, gather.getIndices(), gather.getDst(), gather.getMask());
    }
    if (auto gather = dyn_cast<TGatherOp>(op)) {
        for (bool rows : {true, false}) {
            if (effectiveExtent(gather.getIndices(), rows) != effectiveExtent(gather.getDst(), rows)) {
                return op.emitOpError("requires matching effective index and destination dimensions");
            }
        }
        return success();
    }
    return checkElementwiseWindow(op);
}

static LogicalResult finishWriter(WriterFinishOp finish, WriterProgress& state)
{
    bool shared = getTileType(finish.getTile().getType()).getLocation() == TileLocation::Shared;
    bool core4 = usesCore4Writer(finish.getWriter());
    if (shared && !core4 && state.submittedCells != state.covered.size()) {
        return finish.emitOpError("Shared writer must cover every parent CELL exactly once");
    }
    if (state.finished || !(core4 ? state.started : state.complete)) {
        return finish.emitOpError("writer must complete a generation before finish");
    }
    state.finished = true;
    return success();
}

static LogicalResult checkWriterOperation(Operation& op, llvm::DenseMap<Value, WriterProgress>& writers)
{
    if (auto create = dyn_cast<TileWriterOp>(op)) {
        bool core4 = usesCore4Writer(create.getWriter());
        if (core4 && failed(verifyCore4WriterState(create))) {
            return failure();
        }
        auto parent = create.getWriter().getType().getParent();
        writers[create.getWriter()].covered.resize(getFragmentCapacity(parent) / kCellBytes);
    } else if (auto finish = dyn_cast<WriterFinishOp>(op)) {
        return finishWriter(finish, writers[finish.getWriter()]);
    } else if (op.getNumResults() == 1 && isa<WriteViewType>(op.getResult(0).getType())) {
        if (!op.getResult(0).hasOneUse()) {
            return op.emitOpError("each writer descriptor must be consumed exactly once");
        }
    } else {
        for (Value value : op.getOperands()) {
            if (isa<WriteViewType>(value.getType()) &&
                failed(submitFragment(op, value, writers[value.getDefiningOp()->getOperand(0)]))) {
                return failure();
            }
        }
    }
    return success();
}

LogicalResult verifyFragmentState(Block& body)
{
    llvm::DenseMap<Value, WriterProgress> writers;
    for (Operation& op : body) {
        if (failed(checkLocalFragmentAccess(op)) || failed(checkFragmentDimensions(op)) ||
            failed(checkWriterOperation(op, writers))) {
            return failure();
        }
    }
    for (const auto& entry : writers) {
        if (!entry.second.finished) {
            return entry.first.getDefiningOp()->emitOpError("writer has no finish");
        }
    }
    return success();
}
} // namespace mlir::pto::tcore
