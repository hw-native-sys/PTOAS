// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// A5 UB-to-L1 NZ writes can cover a contiguous band of whole C0 blocks.
// Narrow only the instruction's access records, never the descriptor's binding.
#include "TInsertWriteRegion.h"
#include "TileSubviewAddress.h"
#include "PTO/IR/PTOLayoutUtils.h"
#include "PTO/IR/PTOTileStorage.h"
#include "PTO/IR/PTOTypeUtils.h"
#include "PTO/IR/TileProvenance.h"
#include "PTO/Support/CodeConstants.h"
#include "PTO/Transforms/InsertSync/PTOIRTranslator.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>

using namespace mlir;
using namespace mlir::pto;

namespace {

bool isTileIn(TileBufType type, AddressSpace space)
{
    auto attr = type ? dyn_cast_if_present<AddressSpaceAttr>(type.getMemorySpace()) : AddressSpaceAttr{};
    return attr && attr.getAddressSpace() == space;
}

bool isMatType(Type type)
{
    if (auto ptr = dyn_cast<pto::PtrType>(type)) {
        return ptr.getMemorySpace().getAddressSpace() == AddressSpace::MAT;
    }
    if (auto multi = dyn_cast<MultiTileBufType>(type)) {
        return isTileIn(multi.getSlotType(), AddressSpace::MAT);
    }
    if (auto conv = dyn_cast<ConvTileBufType>(type)) {
        auto space = conv.getMemorySpace();
        return !space || space.getAddressSpace() == AddressSpace::MAT;
    }
    return isTileIn(dyn_cast<TileBufType>(type), AddressSpace::MAT);
}

// Match EmitC's isA5NoSplitPipeOp: a vector section with such a FIFO
// transfer can execute only on subblock zero.
bool isNoSplitFifo(Operation* op)
{
    auto noSplit = [](auto fifo) { return fifo.getSplit() == 0; };
    return llvm::TypeSwitch<Operation*, bool>(op)
        .Case<TAllocOp, TPushOp, TPopOp, TFreeOp, TAllocToAivOp, TAllocToAicOp, TPushToAivOp, TPushToAicOp,
              TPopFromAivOp, TPopFromAicOp, TFreeFromAivOp, TFreeFromAicOp>(noSplit)
        .Default(false);
}

// A loop-carried or rebound MAT reader can move into the written band even
// when the destination is stable. Joins also require structured control flow.
WalkResult checkTileBindings(Operation* op)
{
    if (isa<CallOpInterface, SimtLaunchOp>(op)) {
        return WalkResult::interrupt();
    }
    // A barrier in an unmodelled arm or after a while condition may be skipped.
    const bool structured =
        isa<func::FuncOp, scf::ForOp, scf::IfOp, FusionRegionOp, SectionVectorOp, SectionCubeOp>(op);
    if (!structured && op->getNumRegions()) {
        return WalkResult::interrupt();
    }
    const bool loop = isa<LoopLikeOpInterface>(op);
    const bool rebind = isa<TAssignOp, TPopOp>(op);
    if (rebind && llvm::any_of(op->getOperandTypes(), isMatType)) {
        return WalkResult::interrupt();
    }
    // A MAT view can retain the parent's physical shape after sync. Its
    // boxed interval may understate reads or writes on any pipeline.
    const bool view = isa<SubViewOp>(op) || op->hasAttr(kStridedTileSubviewAttrName);
    const bool unsafeResult = loop || rebind || view;
    if (unsafeResult && llvm::any_of(op->getResultTypes(), isMatType)) {
        return WalkResult::interrupt();
    }
    for (Region& region : op->getRegions()) {
        if (region.empty()) {
            continue;
        }
        if (!region.hasOneBlock()) {
            return WalkResult::interrupt();
        }
        if (loop && llvm::any_of(region.getArgumentTypes(), isMatType)) {
            return WalkResult::interrupt();
        }
    }
    return WalkResult::advance();
}

bool isStaticMatrix(TileBufType type)
{
    return type && type.getShape().size() == kValue2 && type.getShape()[0] > 0 && type.getShape()[1] > 0;
}

bool hasNzLayout(TileBufType type)
{
    return isStaticMatrix(type) && type.getBLayoutValueI32() == static_cast<int32_t>(BLayout::ColMajor) &&
           type.getSLayoutValueI32() == static_cast<int32_t>(SLayout::RowMajor) &&
           type.getSFractalSizeI32() == kValue512;
}

bool supportsNzTransfer(Type type)
{
    if (auto integer = dyn_cast<IntegerType>(type)) {
        return !integer.isUnsigned() && (integer.getWidth() == kValue8 || integer.getWidth() == kValue32);
    }
    return isa<Float8E4M3FNType, Float8E5M2Type, Float16Type, BFloat16Type, Float32Type>(type);
}

bool isMultipleOf(int64_t value, int64_t alignment)
{
    return alignment > 0 && value % alignment == 0;
}

int64_t nzColsPerBlock(Type elem)
{
    const int64_t bytes = getPTOStorageElemByteSize(elem);
    return bytes > 0 && kValue32 % bytes == 0 ? kValue32 / bytes : 0;
}

bool hasAlignedShape(TileBufType type, int64_t rows, int64_t cols)
{
    auto shape = type.getShape();
    return isMultipleOf(shape[0], rows) && isMultipleOf(shape[1], cols);
}

bool isNzMatDestination(TileBufType dst)
{
    return hasNzLayout(dst) && dst.getCompactModeI32() == static_cast<int32_t>(CompactMode::Null) &&
           hasAlignedShape(dst, kValue16, nzColsPerBlock(dst.getElementType()));
}

std::pair<int64_t, int64_t> boundedValidShape(Value tile, Operation* op)
{
    auto shape = cast<TileBufType>(tile.getType()).getShape();
    auto [rows, cols] = getKnownTileValidShapeAt(tile, op);
    if (!rows || !cols || *rows <= 0 || *cols <= 0 || *rows > shape[0] || *cols > shape[1]) {
        return {};
    }
    return {*rows, *cols};
}

bool isProvenVecToMatWithinDst(TInsertOp insert, TileBufType src, TileBufType dst, int64_t row, int64_t col)
{
    Type elem = src.getElementType();
    const int64_t c0 = nzColsPerBlock(elem);
    const bool supported = elem == dst.getElementType() && supportsNzTransfer(elem);
    auto [rows, cols] = boundedValidShape(insert.getSrc(), insert);
    if (!supported || !rows || !isMultipleOf(col, c0)) {
        return false;
    }
    auto mode = insert.getTinsertModeAttr();
    const auto shape = dst.getShape();
    const uint64_t writtenRows = mode ? llvm::alignTo(rows, kValue16) : static_cast<uint64_t>(rows);
    const uint64_t writtenCols = llvm::alignTo(cols, c0);
    const uint64_t remainingRows = shape[0] - row;
    const uint64_t remainingCols = shape[1] - col;
    if (writtenRows > remainingRows || writtenCols > remainingCols) {
        return false;
    }
    if (!mode) {
        return true;
    }
    // Split DMA rounds the row count up and issues at least one burst per part.
    const bool fixedStride = src.getCompactModeI32() == static_cast<int32_t>(CompactMode::Null);
    if (fixedStride &&
        (!isMultipleOf(src.getShape()[0], kValue16) || !hasMatchingTilePhysicalShape(insert.getSrc()))) {
        return false;
    }
    const uint64_t burst = c0;
    return (mode.getValue() == TInsertMode::SPLIT2 && writtenCols >= kValue2 * burst) ||
           (mode.getValue() == TInsertMode::SPLIT4 && writtenCols >= kValue4 * burst);
}

// A5 Fixpipe writes all physical ACC rows and rounds valid columns to C0.
bool isProvenAccToMatWithinDst(Operation* op, Value source, TileBufType dst, int64_t row, int64_t col)
{
    auto src = cast<TileBufType>(source.getType());
    const int64_t c0 = nzColsPerBlock(dst.getElementType());
    const bool physical = hasNzLayout(src) && hasMatchingTilePhysicalShape(source);
    const auto shape = dst.getShape();
    const bool fitsRows = src.getShape()[0] <= shape[0] - row;
    if (!physical || !fitsRows || !isMultipleOf(col, c0)) {
        return false;
    }
    const int64_t cols = boundedValidShape(source, op).second;
    return cols > 0 && llvm::alignTo(cols, c0) <= static_cast<uint64_t>(shape[1] - col);
}

bool isProvenWithinMatDst(TInsertOp insert)
{
    auto dst = dyn_cast<TileBufType>(insert.getDst().getType());
    auto src = dyn_cast<TileBufType>(insert.getSrc().getType());
    const bool mat = isTileIn(dst, AddressSpace::MAT) && isNzMatDestination(dst);
    if (!mat || !hasMatchingTilePhysicalShape(insert.getDst())) {
        return false;
    }
    int64_t row = 0;
    int64_t col = 0;
    const bool known = getConstIndexValue(insert.getIndexRow(), row) && getConstIndexValue(insert.getIndexCol(), col);
    const auto shape = dst.getShape();
    constexpr int64_t maxDim = std::numeric_limits<uint16_t>::max();
    if (!known || row < 0 || col < 0 || row >= shape[0] || col >= shape[1] ||
        shape[0] > maxDim || shape[1] > maxDim) {
        return false;
    }
    if (isTileIn(src, AddressSpace::VEC)) {
        return hasNzLayout(src) && isProvenVecToMatWithinDst(insert, src, dst, row, col);
    }
    return isTileIn(src, AddressSpace::ACC) && isProvenAccToMatWithinDst(insert, insert.getSrc(), dst, row, col);
}

template <typename Op>
bool isProvenMatWrite(Op op, TileBufType src, TileBufType dst)
{
    // VEC moves and extracts are not modelled on their hardware MTE3 pipe.
    const bool acc = isTileIn(src, AddressSpace::ACC);
    if (!acc || !isNzMatDestination(dst)) {
        return false;
    }
    if constexpr (std::is_same_v<Op, TExtractOp>) {
        return hasNzLayout(src) && hasMatchingTilePhysicalShape(op.getSrc()) &&
               boundedValidShape(op.getSrc(), op).first > 0 && boundedValidShape(op.getDst(), op).first > 0;
    }
    return isProvenAccToMatWithinDst(op, op.getSrc(), dst, 0, 0);
}

bool isProvenReadWindow(TileBufType src, TileBufType dst, TExtractOp extract)
{
    auto from = src.getShape();
    auto to = dst.getShape();
    if (!extract) {
        return from == to;
    }
    if (to[0] > from[0] || to[1] > from[1]) {
        return false;
    }
    int64_t row = 0;
    int64_t col = 0;
    return (!getConstIndexValue(extract.getIndexRow(), row) || (row >= 0 && row <= from[0] - to[0])) &&
           (!getConstIndexValue(extract.getIndexCol(), col) || (col >= 0 && col <= from[1] - to[1]));
}

// TExtractToAVector moves whole 512-byte blocks, including the starting offset.
bool isProvenVectorRead(TileBufType src, TileBufType dst, TExtractOp extract, int64_t c0)
{
    const int64_t block = kValue16 * c0;
    auto shape = dst.getShape();
    const bool aligned = isMultipleOf(src.getShape()[1], block) && isMultipleOf(shape[1], block);
    if (shape[0] != 1 || !aligned) {
        return false;
    }
    int64_t row = 0;
    int64_t col = 0;
    return !extract || (getConstIndexValue(extract.getIndexRow(), row) && row == 0 &&
                        getConstIndexValue(extract.getIndexCol(), col) && isMultipleOf(col, block));
}

bool isProvenMatCubeRead(TileBufType src, TileBufType dst, TExtractOp extract)
{
    const bool left = isTileIn(dst, AddressSpace::LEFT);
    if (!left && !isTileIn(dst, AddressSpace::RIGHT)) {
        return false;
    }
    Type elem = src.getElementType();
    const int64_t c0 = nzColsPerBlock(elem);
    const bool sameType = elem == dst.getElementType() && !isPTOFloat4PackedType(elem);
    constexpr auto noneBox = static_cast<int32_t>(SLayout::NoneBox);
    const bool boxed = src.getSLayoutValueI32() != noneBox && dst.getSLayoutValueI32() != noneBox &&
                       src.getSFractalSizeI32() == kValue512 && dst.getSFractalSizeI32() == kValue512;
    if (!sameType || c0 == 0 || !boxed) {
        return false;
    }
    const bool vector = src.getShape()[0] == 1 && src.getBLayoutValueI32() == static_cast<int32_t>(BLayout::RowMajor);
    if (left && vector) {
        return isProvenVectorRead(src, dst, extract, c0);
    }
    // Transposed i8 reads round both dimensions to 32, including NZ -> RIGHT.
    const int64_t align = std::max<int64_t>(kValue16, c0);
    const bool transpose = src.getSLayoutValueI32() != dst.getSLayoutValueI32();
    if (transpose) {
        return hasAlignedShape(src, align, align) && hasAlignedShape(dst, align, align);
    }
    if (left) {
        return hasNzLayout(src) && hasAlignedShape(src, kValue16, c0) && hasAlignedShape(dst, kValue16, c0);
    }
    return hasAlignedShape(src, c0, kValue16) && hasAlignedShape(dst, c0, kValue16);
}

// A compact MX destination selects the rounded transfer from MAT.
uint64_t mxTransferFootprint(TileBufType type, MxScaleBank bank, uint64_t storageBytes)
{
    auto shape = type.getShape();
    uint64_t rows = shape[0];
    uint64_t cols = shape[1];
    if (bank == MxScaleBank::Left) {
        if (rows == 1) {
            return std::max(storageBytes, llvm::alignTo(cols, kA5MxScaleAlignBytes));
        }
        rows = llvm::alignTo(rows, kValue16);
    } else {
        // Right GEMV consumes pairs of K scale groups.
        rows = llvm::alignTo(rows, kValue2);
        cols = llvm::alignTo(cols, kValue16);
    }
    uint64_t rounded = 0;
    if (__builtin_mul_overflow(rows, cols, &rounded)) {
        return 0;
    }
    return std::max(storageBytes, rounded);
}

bool isProvenScaleRead(TileBufType src, TileBufType dst, TExtractOp extract)
{
    auto bank = getMxScaleBank(src.getElementType(), src.getConfigAttr());
    if (!bank || bank != getMxScaleBank(dst.getElementType(), dst.getConfigAttr())) {
        return false;
    }
    if (!extract) {
        return true;
    }
    auto footprint = [bank](TileBufType type) {
        auto storage = getPTOTileStorageBytes(type);
        return succeeded(storage) ? mxTransferFootprint(type, *bank, *storage) : 0;
    };
    const uint64_t bytes = footprint(dst);
    return bytes > 0 && bytes <= footprint(src);
}

template <typename Op>
bool isProvenMatTransfer(Op op)
{
    auto src = dyn_cast<TileBufType>(op.getSrc().getType());
    auto dst = dyn_cast<TileBufType>(op.getDst().getType());
    const bool matrices = isStaticMatrix(src) && isStaticMatrix(dst);
    if (!matrices || !hasMatchingTilePhysicalShape(op.getDst())) {
        return false;
    }
    if (isTileIn(dst, AddressSpace::MAT)) {
        return isProvenMatWrite(op, src, dst);
    }
    auto extract = dyn_cast<TExtractOp>(op.getOperation());
    const bool mat = isTileIn(src, AddressSpace::MAT) && hasMatchingTilePhysicalShape(op.getSrc());
    const bool full = src.getCompactModeI32() == static_cast<int32_t>(CompactMode::Null);
    if (!mat || !full || !isProvenReadWindow(src, dst, extract)) {
        return false;
    }
    if (!extract && isTileIn(dst, AddressSpace::BIAS)) {
        return src.getShape()[0] == 1 && isMultipleOf(src.getShape()[1], nzColsPerBlock(src.getElementType()));
    }
    if (!boundedValidShape(op.getDst(), op).first) {
        return false;
    }
    if (isTileIn(dst, AddressSpace::SCALING)) {
        return isProvenScaleRead(src, dst, extract);
    }
    return isProvenMatCubeRead(src, dst, extract);
}

bool isProvenMatLoad(TLoadOp load)
{
    auto src = dyn_cast<PartitionTensorViewType>(load.getSrc().getType());
    auto dst = dyn_cast<TileBufType>(load.getDst().getType());
    const bool mat = isTileIn(dst, AddressSpace::MAT) && isStaticMatrix(dst) &&
                     hasMatchingTilePhysicalShape(load.getDst());
    const bool direct = src && !load.getOffset();
    if (!direct || !mat || !boundedValidShape(load.getDst(), load).first) {
        return false;
    }
    Type elem = dst.getElementType();
    const bool sameWidth = getPTOStorageElemByteSize(src.getElementType()) == getPTOStorageElemByteSize(elem);
    auto from = src.getShape();
    const bool positive = llvm::all_of(from, [](int64_t dim) { return dim > 0; });
    if (!sameWidth || !positive || isPTOFloat4PackedType(elem)) {
        return false;
    }
    // A5 TLOAD takes the ND row count and NZ burst counts from the source view.
    auto to = dst.getShape();
    const bool nz = isNzMatDestination(dst);
    const auto rank = from.size();
    if (rank == kValue5 && nz) {
        const int64_t c0 = nzColsPerBlock(elem);
        return c0 > 0 && from[0] == 1 && from[1] <= to[1] / c0 && from[kValue2] == 1 &&
               from[kValue3] == kValue16 && from[kValue4] == c0;
    }
    if (rank != kValue2 || from[0] > to[0] || from[1] > to[1]) {
        return false;
    }
    const bool full = dst.getCompactModeI32() == static_cast<int32_t>(CompactMode::Null);
    return nz || (full && getMxScaleBank(elem, dst.getConfigAttr()).has_value());
}

// Every MAT access must fit its descriptor before any write can be narrowed.
// Descriptor views may have effects on metadata but do not transfer tile data.
bool isProvenMatAccess(Operation* op)
{
    const bool touchesMat = llvm::any_of(op->getOperandTypes(), isMatType) ||
                            llvm::any_of(op->getResultTypes(), isMatType);
    if (!touchesMat || isa<AllocTileOp, BitcastOp, TReshapeOp, CopyTileDescriptorOp>(op)) {
        return true;
    }
    auto effects = dyn_cast<MemoryEffectOpInterface>(op);
    const bool access =
        effects && (effects.hasEffect<MemoryEffects::Read>() || effects.hasEffect<MemoryEffects::Write>());
    if (!access && !isa<OpPipeInterface>(op)) {
        return true;
    }
    return llvm::TypeSwitch<Operation*, bool>(op)
        .Case<TInsertOp>(isProvenWithinMatDst)
        .Case<TMovOp, TExtractOp>([](auto transfer) { return isProvenMatTransfer(transfer); })
        .Case<TLoadOp>(isProvenMatLoad)
        .Default(false);
}

struct TInsertWriteRange {
    uint64_t offsetBytes;
    uint64_t lengthBytes;
    uint64_t dstTotalBytes;
};

// The function-wide proof bounds the DMA. Narrow only whole physical column bands.
std::optional<TInsertWriteRange> computeA5NzTInsertWriteRange(TInsertOp insert, TileBufType src, TileBufType dst)
{
    const bool converted = insert.getFp() || insert.getPreQuantScalar() || insert.getAccToVecModeAttr();
    if (converted || ReluPreMode::NoRelu != insert.getReluPreMode()) {
        return std::nullopt;
    }
    int64_t row = 0;
    int64_t col = 0;
    const bool known = getConstIndexValue(insert.getIndexRow(), row) && getConstIndexValue(insert.getIndexCol(), col);
    const auto srcShape = src.getShape();
    const auto dstShape = dst.getShape();
    const int64_t colsPerBlock = nzColsPerBlock(src.getElementType());
    if (!known || row != 0 || srcShape[0] > dstShape[0] || col > dstShape[1] - srcShape[1] ||
        !isMultipleOf(srcShape[1], colsPerBlock)) {
        return std::nullopt;
    }
    // Include padding and all rows, even when the valid extent is smaller.
    const uint64_t bytesPerColumn =
        static_cast<uint64_t>(dstShape[0]) * getPTOStorageElemByteSize(src.getElementType());
    return TInsertWriteRange{col * bytesPerColumn, srcShape[1] * bytesPerColumn, dstShape[1] * bytesPerColumn};
}

bool matchesAllocation(const BaseMemInfo& info, TileBufType dst, uint64_t size, Block& entry)
{
    if (!info.rootBuffer || info.scope != AddressSpace::MAT || info.impreciseBase ||
        info.baseAddresses.size() != 1 || info.allocateSize != size ||
        info.baseAddresses.front() > std::numeric_limits<uint64_t>::max() - size) {
        return false;
    }
    auto alloc = info.rootBuffer.getDefiningOp<AllocTileOp>();
    if (!alloc || (!info.hasKnownPhysicalAddresses && &entry != alloc->getBlock())) {
        return false;
    }
    auto root = dyn_cast<TileBufType>(info.rootBuffer.getType());
    return isTileIn(root, AddressSpace::MAT) && hasNzLayout(root) && root.getShape() == dst.getShape() &&
           root.getElementType() == dst.getElementType() && root.getCompactModeI32() == dst.getCompactModeI32();
}

} // namespace

// A5 MX loads can read past the logical MAT table. Bound the source by its
// full shape because the destination selects the compact transfer mode.
uint64_t mlir::pto::getMatTileFootprintBytes(TileBufType type, uint64_t storageBytes)
{
    if (storageBytes == 0 || !isTileIn(type, AddressSpace::MAT)) {
        return storageBytes;
    }
    auto bank = getMxScaleBank(type.getElementType(), type.getConfigAttr());
    if (!bank || !isStaticMatrix(type)) {
        return storageBytes;
    }
    return mxTransferFootprint(type, *bank, storageBytes);
}

// A bitcast or reshape can expose an MX scale table over a smaller raw
// allocation. Widen only the view's copy, preserving the parent binding.
void mlir::pto::widenMatViewAccessFootprint(Value view, BaseMemInfo& info)
{
    if (info.scope != AddressSpace::MAT || info.allocateSize == 0) {
        return;
    }
    auto tile = dyn_cast<TileBufType>(view.getType());
    if (!tile) {
        return;
    }
    auto storage = getPTOTileStorageBytes(tile);
    const uint64_t footprint = succeeded(storage) ? getMatTileFootprintBytes(tile, *storage) : 0;
    if (footprint == 0) {
        info.allocateSize = 0;
        info.aliasesUnknownRange = true;
        return;
    }
    if (footprint <= info.allocateSize) {
        return;
    }
    const uint64_t lastBase = std::numeric_limits<uint64_t>::max() - footprint;
    if (llvm::any_of(info.baseAddresses, [lastBase](uint64_t base) { return base > lastBase; })) {
        info.allocateSize = 0;
        info.aliasesUnknownRange = true;
        return;
    }
    info.allocateSize = footprint;
}

// ResolveBufferSelect runs after sync. Only use a logical TEXTRACT window
// if every incoming descriptor will also have that shape after lowering.
bool mlir::pto::hasMatchingTilePhysicalShape(Value tile)
{
    SmallVector<Value> pending{tile};
    DenseSet<Value> visited;
    while (!pending.empty()) {
        Value current = pending.pop_back_val();
        if (!visited.insert(current).second) {
            continue;
        }
        Operation* def = current.getDefiningOp();
        if (!def || def->hasAttr(kStridedTileSubviewAttrName)) {
            return false;
        }
        if (isa<AllocTileOp>(def)) {
            continue;
        }
        if (auto view = dyn_cast<SubViewOp>(def)) {
            auto physical = getTileSubviewPhysicalType(view, view.getSource().getType());
            auto logicalShape = view.getResult().getType().getShape();
            if (logicalShape != physical.getShape()) {
                return false;
            }
        }
        auto sources = getTileSources(current);
        if (sources.kind != TileSourceKind::View && sources.kind != TileSourceKind::Selection) {
            return false;
        }
        for (const auto& edge : sources.edges) {
            pending.push_back(edge.source);
        }
    }
    return true;
}

bool mlir::pto::canRefineTInsertWrites(func::FuncOp func)
{
    const bool matArgument = llvm::any_of(func.getArgumentTypes(), isMatType);
    if (matArgument || !isTargetArchA5(func.getOperation())) {
        return false;
    }
    // A barrier must execute on the same subblocks as the writes it orders.
    // Track unsectioned MTE3 ops even when they precede the first section.
    bool hasSections = false;
    bool outsideVector = false;
    auto result = func.walk([&](Operation* op) {
        if (!isProvenMatAccess(op)) {
            return WalkResult::interrupt();
        }
        hasSections |= isa<SectionVectorOp, SectionCubeOp>(op);
        const bool noSplit = isNoSplitFifo(op);
        if (noSplit && op->getParentOfType<SectionVectorOp>()) {
            return WalkResult::interrupt();
        }
        auto pipe = dyn_cast<OpPipeInterface>(op);
        const bool mte3 = pipe && pipe.getPipe() == PIPE::PIPE_MTE3;
        if (mte3) {
            if (op->getParentOfType<SectionCubeOp>()) {
                return WalkResult::interrupt();
            }
            outsideVector |= !op->getParentOfType<SectionVectorOp>();
        }
        return checkTileBindings(op);
    });
    return !result.wasInterrupted() && !(hasSections && outsideVector);
}

bool PTOIRTranslator::tryAppendA5NzTInsertWriteRegion(
    Operation* op, Value dest, SmallVectorImpl<const BaseMemInfo*>& writes)
{
    auto insert = dyn_cast<TInsertOp>(op);
    if (!insert || dest != insert.getDst()) {
        return false;
    }
    auto src = dyn_cast<TileBufType>(insert.getSrc().getType());
    auto dst = dyn_cast<TileBufType>(dest.getType());
    const bool vecToMat = isTileIn(src, AddressSpace::VEC) && isTileIn(dst, AddressSpace::MAT);
    if (!vecToMat) {
        return false;
    }
    auto range = computeA5NzTInsertWriteRange(insert, src, dst);
    if (!range || !isLocallyBoundTile(dest)) {
        return false;
    }
    auto it = buffer2MemInfoMap_.find(dest);
    const bool found = it != buffer2MemInfoMap_.end();
    if (!found || it->second.empty()) {
        return false;
    }
    // Prove all select/if alternatives before publishing any access.
    for (const auto& info : it->second) {
        if (!info || !matchesAllocation(*info, dst, range->dstTotalBytes, func_.getBody().front())) {
            return false;
        }
    }
    for (const auto& info : it->second) {
        auto access = info->clone(dest);
        access->baseAddresses.front() += range->offsetBytes;
        access->allocateSize = range->lengthBytes;
        appendOwnedAccess(std::move(access), writes);
    }
    return true;
}
