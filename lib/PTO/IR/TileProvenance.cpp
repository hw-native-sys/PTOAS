// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "PTO/IR/TileProvenance.h"
#include "PTO/IR/PTO.h"
#include "PTO/IR/PTOTileStorage.h"
#include "PTO/IR/PTOTypeUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/MathExtras.h"
#include <limits>
#include <numeric>

using namespace mlir;

Value pto::getTileViewSource(Value tile)
{
    if (!tile || !isa<TileBufType>(tile.getType())) {
        return {};
    }
    if (auto view = dyn_cast_or_null<ViewLikeOpInterface>(tile.getDefiningOp())) {
        return view.getViewSource();
    }
    return {};
}

static Value getYieldSource(Region &region, unsigned index)
{
    if (!region.hasOneBlock() || region.front().empty()) {
        return {};
    }
    auto yield = dyn_cast<scf::YieldOp>(region.front().getTerminator());
    return yield && index < yield.getNumOperands() ? yield.getOperand(index) : Value();
}

static Value getWhileConditionSource(scf::WhileOp loop, unsigned index)
{
    Region &region = loop.getBefore();
    if (!region.hasOneBlock() || region.front().empty()) {
        return {};
    }
    auto condition = dyn_cast<scf::ConditionOp>(region.front().getTerminator());
    return condition && index < condition.getArgs().size() ? condition.getArgs()[index] : Value();
}

static pto::TileSources getLoopSources(scf::ForOp loop, unsigned index)
{
    Value yielded = getYieldSource(loop.getRegion(), index);
    if (!yielded || index >= loop.getInitArgs().size()) {
        return {};
    }
    return {pto::TileSourceKind::Loop,
            {{loop.getInitArgs()[index], {}, true},
             {yielded, {}, true}}};
}

static pto::TileSources getWhileBeforeSources(scf::WhileOp loop, unsigned index)
{
    Value yielded = getYieldSource(loop.getAfter(), index);
    if (!yielded || index >= loop.getInits().size()) {
        return {};
    }
    return {pto::TileSourceKind::Loop,
            {{loop.getInits()[index], {}, true}, {yielded, {}, true}}};
}

pto::TileSources pto::getTileSources(Value tile)
{
    if (!tile || !isa<TileBufType>(tile.getType())) {
        return {};
    }
    if (Value source = getTileViewSource(tile)) {
        return {TileSourceKind::View, {{source, {}, true}}};
    }
    if (auto argument = dyn_cast<BlockArgument>(tile)) {
        auto loop = dyn_cast_or_null<scf::ForOp>(argument.getOwner()->getParentOp());
        if (loop && argument.getArgNumber() > 0) {
            return getLoopSources(loop, argument.getArgNumber() - 1);
        }
        if (auto whileOp = dyn_cast_or_null<scf::WhileOp>(argument.getOwner()->getParentOp())) {
            unsigned index = argument.getArgNumber();
            if (argument.getParentRegion() == &whileOp.getBefore()) {
                return getWhileBeforeSources(whileOp, index);
            }
            return {TileSourceKind::Loop, {{getWhileConditionSource(whileOp, index), {}, true}}};
        }
        return {};
    }
    auto result = cast<OpResult>(tile);
    Operation *op = result.getOwner();
    unsigned index = result.getResultNumber();
    // Frontend pops bind FIFO-backed local descriptors before pipe lowering
    // materializes them as declare_tile plus TPOP (issue #1724).
    if (isa<AllocTileOp, DeclareTileOp, TPopFromAicOp, TPopFromAivOp>(op)) {
        return {TileSourceKind::LocalRoot, {}};
    }
    if (auto selection = dyn_cast<scf::IfOp>(op)) {
        Value thenSource = getYieldSource(selection.getThenRegion(), index);
        Value elseSource = getYieldSource(selection.getElseRegion(), index);
        if (!thenSource || !elseSource) {
            return {};
        }
        return {TileSourceKind::Selection,
                {{thenSource, selection.getCondition(), true},
                 {elseSource, selection.getCondition(), false}}};
    }
    if (auto selection = dyn_cast<arith::SelectOp>(op)) {
        return {TileSourceKind::Selection,
                {{selection.getTrueValue(), selection.getCondition(), true},
                 {selection.getFalseValue(), selection.getCondition(), false}}};
    }
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
        return getLoopSources(loop, index);
    }
    if (auto loop = dyn_cast<scf::WhileOp>(op)) {
        return {TileSourceKind::Loop, {{getWhileConditionSource(loop, index), {}, true}}};
    }
    return {};
}

enum class SubviewWindow { SingleMajor, Contiguous, Strided };

static SubviewWindow classifySubviewWindow(pto::SubViewOp subview)
{
    auto parent = subview.getSource().getType();
    auto parentShape = parent.getShape();
    auto window = subview.getResult().getType().getShape();
    const bool plainRank2 = parent.getSLayoutValueI32() == static_cast<int32_t>(pto::SLayout::NoneBox) &&
        parentShape.size() == pto::kValue2 && window.size() == pto::kValue2;
    if (!plainRank2) {
        return SubviewWindow::Strided;
    }
    const bool colMajor = parent.getBLayoutValueI32() == static_cast<int32_t>(pto::BLayout::ColMajor);
    const bool hasPadding = parent.getCompactModeI32() == static_cast<int32_t>(pto::CompactMode::RowPlusOne);
    const unsigned outerDim = colMajor ? 1 : 0;
    const unsigned innerDim = colMajor ? 0 : 1;
    if (window[outerDim] == 1) {
        return SubviewWindow::SingleMajor;
    }
    const bool strided = hasPadding || window[innerDim] != parentShape[innerDim];
    return strided ? SubviewWindow::Strided : SubviewWindow::Contiguous;
}

bool pto::hasStridedTileSubview(Value tile)
{
    // A plain slice covering one row or column does not use the inherited
    // pitch. Carry that fact through descriptor aliases, but not reshapes.
    struct PitchQuery {
        Value tile;
        bool ignoresPitch;
    };
    SmallVector<PitchQuery> pending{{tile, false}};
    llvm::DenseSet<Value> checkedWithPitch;
    llvm::DenseSet<Value> checkedWithoutPitch;
    while (!pending.empty()) {
        auto [current, ignoresPitch] = pending.pop_back_val();
        auto& visited = ignoresPitch ? checkedWithoutPitch : checkedWithPitch;
        if (!current || !visited.insert(current).second) {
            continue;
        }
        if (auto subview = current.getDefiningOp<SubViewOp>()) {
            const auto window = classifySubviewWindow(subview);
            const bool strided = !ignoresPitch && window == SubviewWindow::Strided;
            if (strided) {
                return true;
            }
            pending.push_back({subview.getSource(), ignoresPitch || window == SubviewWindow::SingleMajor});
            continue;
        }
        auto alloc = current.getDefiningOp<AllocTileOp>();
        const bool strided = !ignoresPitch && alloc && alloc->hasAttrOfType<UnitAttr>(kStridedTileSubviewAttrName);
        if (strided) {
            return true;
        }
        const auto sources = getTileSources(current);
        const bool preservesCoordinates = sources.kind != TileSourceKind::View ||
            current.getDefiningOp<CopyTileDescriptorOp>();
        for (const TileSourceEdge& edge : sources.edges) {
            pending.push_back({edge.source, ignoresPitch && preservesCoordinates});
        }
    }
    return false;
}

static uint64_t getLayoutStrideAlignment(pto::TileBufType type, unsigned dim)
{
    auto shape = type.getShape();
    const unsigned elementBits = pto::getPTOTilePhysicalElemBitWidth(type);
    const bool plain = type.getSLayoutValueI32() == static_cast<int32_t>(pto::SLayout::NoneBox);
    const bool byteAddressable = elementBits != 0 && elementBits % pto::kValue8 == 0;
    const bool hasLinearStrides = plain && shape.size() == pto::kValue2 && byteAddressable;
    if (!hasLinearStrides) {
        return 1;
    }
    const bool colMajor = type.getBLayoutValueI32() == static_cast<int32_t>(pto::BLayout::ColMajor);
    const unsigned innerDim = colMajor ? 0 : 1;
    const uint64_t elementBytes = elementBits / pto::kValue8;
    const uint64_t boundary = pto::kVecTileBaseAlignmentBytes;
    if (dim == innerDim || shape[innerDim] < 0) {
        return std::gcd(boundary, elementBytes);
    }
    const bool padded = type.getCompactModeI32() == static_cast<int32_t>(pto::CompactMode::RowPlusOne);
    const auto pitch = static_cast<uint64_t>(shape[innerDim]) + padded;
    return std::gcd(boundary, (pitch % boundary) * elementBytes);
}

static uint64_t getTileStrideAlignment(Value tile, unsigned dim)
{
    SmallVector<Value> pending{tile};
    llvm::DenseSet<Value> visited;
    uint64_t alignment = pto::kVecTileBaseAlignmentBytes;
    while (!pending.empty()) {
        Value current = pending.pop_back_val();
        if (!current || !visited.insert(current).second) {
            continue;
        }
        auto sources = pto::getTileSources(current);
        const bool inheritsPitch = sources.kind == pto::TileSourceKind::Selection ||
            sources.kind == pto::TileSourceKind::Loop ||
            isa_and_nonnull<pto::SubViewOp, pto::CopyTileDescriptorOp>(current.getDefiningOp());
        if (inheritsPitch) {
            for (const auto& edge : sources.edges) {
                pending.push_back(edge.source);
            }
            continue;
        }
        auto type = cast<pto::TileBufType>(current.getType());
        alignment = std::gcd(alignment, getLayoutStrideAlignment(type, dim));
    }
    return alignment;
}

static uint64_t getTileBaseAlignment(Value tile, unsigned depth);

// Only the low bits of the address are needed. Capping each factor at the
// vec boundary also bounds the arithmetic used to combine offsets.
static uint64_t getAddressAlignment(Value value, unsigned depth)
{
    constexpr auto boundary = pto::kVecTileBaseAlignmentBytes;
    if (!value || depth >= pto::kValue32) {
        return 1;
    }
    if (auto constant = getConstantIntValue(value)) {
        return std::gcd(boundary, static_cast<uint64_t>(*constant));
    }
    if (auto cast = value.getDefiningOp<pto::CastPtrOp>()) {
        return getAddressAlignment(cast.getInput(), depth + 1);
    }
    if (auto addr = value.getDefiningOp<pto::TileBufAddrOp>()) {
        Value source = addr.getSrc();
        return isa<pto::TileBufType>(source.getType()) ? getTileBaseAlignment(source, depth + 1) : 1;
    }
    if (auto cast = value.getDefiningOp<arith::IndexCastOp>()) {
        return getAddressAlignment(cast.getIn(), depth + 1);
    }
    if (auto add = value.getDefiningOp<arith::AddIOp>()) {
        return std::gcd(getAddressAlignment(add.getLhs(), depth + 1), getAddressAlignment(add.getRhs(), depth + 1));
    }
    if (auto sub = value.getDefiningOp<arith::SubIOp>()) {
        return std::gcd(getAddressAlignment(sub.getLhs(), depth + 1), getAddressAlignment(sub.getRhs(), depth + 1));
    }
    if (auto shift = value.getDefiningOp<arith::ShLIOp>()) {
        const unsigned alignmentBits = llvm::Log2_64(boundary);
        auto amount = getConstantIntValue(shift.getRhs());
        if (amount && *amount >= 0) {
            auto shiftAlignment = uint64_t{1} << std::min<uint64_t>(*amount, alignmentBits);
            return std::gcd(boundary, getAddressAlignment(shift.getLhs(), depth + 1) * shiftAlignment);
        }
    }
    if (auto mul = value.getDefiningOp<arith::MulIOp>()) {
        const auto lhs = getAddressAlignment(mul.getLhs(), depth + 1);
        const auto rhs = getAddressAlignment(mul.getRhs(), depth + 1);
        return std::gcd(boundary, lhs * rhs);
    }
    if (auto select = value.getDefiningOp<arith::SelectOp>()) {
        return std::gcd(
            getAddressAlignment(select.getTrueValue(), depth + 1),
            getAddressAlignment(select.getFalseValue(), depth + 1));
    }
    return 1;
}

static uint64_t getSubviewOffsetAlignment(pto::SubViewOp subview, unsigned depth)
{
    constexpr auto boundary = pto::kVecTileBaseAlignmentBytes;
    uint64_t alignment = boundary;
    for (auto [dim, offset] : llvm::enumerate(subview.getOffsets())) {
        const auto constant = getConstantIntValue(offset);
        if (constant && *constant == 0) {
            continue;
        }
        const auto indexAlignment = getAddressAlignment(offset, depth);
        const auto strideAlignment = getTileStrideAlignment(subview.getSource(), dim);
        alignment = std::gcd(alignment, indexAlignment * strideAlignment);
    }
    return alignment;
}

static uint64_t getTileBaseAlignment(Value tile, unsigned depth)
{
    constexpr auto boundary = pto::kVecTileBaseAlignmentBytes;
    if (depth >= pto::kValue32) {
        return 1;
    }
    SmallVector<Value> pending{tile};
    llvm::DenseSet<Value> visited;
    uint64_t alignment = boundary;
    while (!pending.empty()) {
        Value current = pending.pop_back_val();
        if (!current || !visited.insert(current).second) {
            continue;
        }
        if (auto alloc = current.getDefiningOp<pto::AllocTileOp>()) {
            if (Value addr = alloc.getAddr()) {
                alignment = std::gcd(alignment, getAddressAlignment(addr, depth + 1));
            }
            continue;
        }
        if (auto multi = current.getDefiningOp<pto::AllocMultiTileOp>()) {
            // Explicit slot offsets are already aligned to the vec tile boundary.
            if (Value addr = multi.getAddr()) {
                alignment = std::gcd(alignment, getAddressAlignment(addr, depth + 1));
            }
            continue;
        }
        if (auto subview = current.getDefiningOp<pto::SubViewOp>()) {
            alignment = std::gcd(alignment, getSubviewOffsetAlignment(subview, depth + 1));
        }
        for (const auto& edge : pto::getTileSources(current).edges) {
            pending.push_back(edge.source);
        }
    }
    return alignment;
}

pto::VecTileStorage pto::getVecTileStorage(Value tile)
{
    const bool contiguous = !hasStridedTileSubview(tile);
    std::optional<uint64_t> bytes;
    if (contiguous) {
        auto type = cast<TileBufType>(tile.getType());
        auto shape = type.getShape();
        const unsigned elementBits = getPTOTilePhysicalElemBitWidth(type);
        const bool staticByteTile = shape.size() == kValue2 && shape[0] > 0 && shape[1] > 0 &&
            elementBits != 0 && elementBits % kValue8 == 0;
        if (staticByteTile) {
            // The flat descriptor exposes only Rows * Cols elements even
            // when its standalone allocation reserves extra stride padding.
            int64_t elements = 0;
            int64_t size = 0;
            const bool overflow = llvm::MulOverflow(shape[0], shape[1], elements) ||
                llvm::MulOverflow(elements, static_cast<int64_t>(elementBits / kValue8), size);
            if (!overflow) {
                bytes = static_cast<uint64_t>(size);
            }
        }
    }
    return {contiguous, bytes, getTileBaseAlignment(tile, 0)};
}

pto::TileOrigins pto::getTileOrigins(Value tile, bool followLoops)
{
    TileOrigins origins;
    SmallVector<Value> pending{tile};
    llvm::DenseSet<Value> visited;
    while (!pending.empty()) {
        Value current = pending.pop_back_val();
        if (!visited.insert(current).second) {
            continue;
        }
        TileSources sources = getTileSources(current);
        if (sources.kind == TileSourceKind::LocalRoot) {
            origins.roots.push_back(current);
        } else if (sources.kind == TileSourceKind::Unknown ||
                   (sources.kind == TileSourceKind::Loop && !followLoops)) {
            origins.complete = false;
        } else {
            for (const TileSourceEdge &edge : sources.edges) {
                pending.push_back(edge.source);
            }
        }
    }
    origins.complete = origins.complete && !origins.roots.empty();
    return origins;
}

bool pto::isLocallyBoundTile(Value tile)
{
    // Mutation of loop-carried descriptors requires a separate backend contract.
    return getTileOrigins(tile, /*followLoops=*/false).complete;
}

namespace {
struct TileDescriptorResource final : SideEffects::Resource::Base<TileDescriptorResource> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TileDescriptorResource)
    StringRef getName() final { return "pto.tile_descriptor"; }
};

using Effects = SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>;

void addDescriptorEffects(OpOperand &source, Value result, Effects &effects)
{
    auto type = dyn_cast<pto::TileBufType>(result.getType());
    if (!type) {
        return; // Scalar/vector bitcasts remain pure.
    }
    effects.emplace_back(MemoryEffects::Read::get(), &source);
    // Static valid extents do not make the address immutable: TPOP may
    // rebind a tile view. Preserve descriptor identity for every tile type.
    effects.emplace_back(MemoryEffects::Allocate::get(), cast<OpResult>(result),
                         TileDescriptorResource::get());
}
} // namespace

std::optional<pto::MxScaleBank> pto::getMxScaleBank(Type elementType, TileBufConfigAttr config)
{
    if (!config || !isPTOF8E8M0Type(elementType)) {
        return std::nullopt;
    }
    auto fractal = config.getSFractalSize();
    const bool hasMxFractal = fractal && fractal.getInt() == kValue32;
    if (!hasMxFractal) {
        return std::nullopt;
    }
    auto block = dyn_cast<BLayoutAttr>(config.getBLayout());
    auto subBlock = dyn_cast<SLayoutAttr>(config.getSLayout());
    if (!subBlock) {
        return std::nullopt;
    }
    const auto blockLayout = block ? block.getValue() : BLayout::RowMajor;
    const auto subBlockLayout = subBlock.getValue();
    if (blockLayout == BLayout::RowMajor && subBlockLayout == SLayout::RowMajor) {
        return MxScaleBank::Left;
    }
    if (blockLayout == BLayout::ColMajor && subBlockLayout == SLayout::ColMajor) {
        return MxScaleBank::Right;
    }
    return std::nullopt;
}

bool pto::isScalingTile(Value tile)
{
    if (!tile) {
        return false;
    }
    auto type = dyn_cast<TileBufType>(tile.getType());
    auto space = type ? dyn_cast_or_null<AddressSpaceAttr>(type.getMemorySpace()) : AddressSpaceAttr{};
    return space && space.getAddressSpace() == AddressSpace::SCALING;
}

std::optional<pto::MxScaleBank> pto::getMxScaleBank(Value tile)
{
    if (!isScalingTile(tile)) {
        return std::nullopt;
    }
    auto type = cast<TileBufType>(tile.getType());
    return getMxScaleBank(type.getElementType(), type.getConfigAttr());
}

std::optional<pto::MxScaleBank> pto::getPotentialMxScaleStorageBank(TileBufType type)
{
    auto space = dyn_cast_if_present<AddressSpaceAttr>(type.getMemorySpace());
    const bool canBackMxScale = space && space.getAddressSpace() == AddressSpace::SCALING &&
        getPTOTilePhysicalElemBitWidth(type) >= kValue8;
    if (!canBackMxScale) {
        return std::nullopt;
    }
    return getMxScaleBank(F8E8M0Type::get(type.getContext()), type.getConfigAttr());
}

static uint64_t getScaleExtent(pto::TileBufType type, unsigned axis, bool useValid)
{
    const auto valid = type.getValidShape();
    // Dynamic valid extents are bounded by the corresponding physical extents.
    const int64_t extent = useValid && valid.size() == pto::kValue2 && valid[axis] >= 0 ?
        valid[axis] : type.getShape()[axis];
    return extent > 0 ? static_cast<uint64_t>(extent) : 0;
}

uint64_t pto::getMxScaleTransferSizeBytes(TileBufType type, MxScaleBank bank, uint64_t footprint)
{
    const auto shape = type.getShape();
    const size_t rank = shape.size();
    if (rank != kValue2) {
        return 0;
    }
    const bool left = bank == MxScaleBank::Left;
    if (left && shape[0] == 1) {
        return llvm::alignTo(getScaleExtent(type, 1, true), kA5MxScaleAlignBytes);
    }
    const bool compact = type.getCompactModeI32() == static_cast<int32_t>(CompactMode::Normal);
    if (!compact && footprint != 0) {
        return footprint;
    }
    const uint64_t extent = getScaleExtent(type, left ? 0 : 1, compact);
    // The A5 compact copy rounds the M or N extent to a full 16-element fractal.
    const uint64_t outer = compact ? llvm::alignTo(extent, kValue16) : extent;
    const uint64_t groups = getScaleExtent(type, left ? 1 : 0, compact);
    constexpr uint64_t maxSize = std::numeric_limits<uint64_t>::max();
    if (groups == 0 || outer > maxSize / groups) {
        return 0;
    }
    return outer * groups;
}

void pto::TReshapeOp::getEffects(Effects &effects)
{
    addDescriptorEffects(getSrcMutable(), getResult(), effects);
}

void pto::BitcastOp::getEffects(Effects &effects)
{
    addDescriptorEffects(getSrcMutable(), getResult(), effects);
}

Speculation::Speculatability pto::BitcastOp::getSpeculatability()
{
    return isa<TileBufType>(getResult().getType()) ? Speculation::NotSpeculatable
                                                 : Speculation::Speculatable;
}

void pto::SubViewOp::getEffects(Effects &effects)
{
    addDescriptorEffects(getSourceMutable(), getResult(), effects);
}

void pto::CopyTileDescriptorOp::getEffects(Effects &effects)
{
    addDescriptorEffects(getSourceMutable(), getResult(), effects);
}
