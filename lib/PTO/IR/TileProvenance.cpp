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
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/MathExtras.h"
#include <limits>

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
