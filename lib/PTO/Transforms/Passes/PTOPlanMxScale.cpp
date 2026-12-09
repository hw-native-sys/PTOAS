// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "PTOPlanMxScale.h"
#include "PTO/IR/PTOTileStorage.h"
#include "../InsertSync/SyncHelperCall.h"
#include "../Support/MxScaleAccess.h"
#include "../Support/TileSubviewAddress.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/TypeSwitch.h"
#include <algorithm>

using namespace mlir;
using namespace mlir::pto;

namespace {

struct TilePlacement {
    Value root;
    Value slot;
    TileBufType physicalType;
    std::optional<uint64_t> offset;
};

void applyTileView(Value tile, TilePlacement& placement)
{
    if (auto subview = tile.getDefiningOp<SubViewOp>()) {
        auto offset = getStaticTileSubviewByteOffset(subview, placement.physicalType);
        constexpr uint64_t payloadLimit = kA5MxScaleBankBytes << kMxScaleAddressShift;
        const bool representable = offset && placement.offset && *offset < payloadLimit &&
                                   *placement.offset < payloadLimit - *offset;
        placement.offset = representable ? std::optional<uint64_t>(*placement.offset + *offset) : std::nullopt;
        if (placement.physicalType) {
            placement.physicalType = getTileSubviewPhysicalType(subview, placement.physicalType);
        }
    } else if (!tile.getDefiningOp<CopyTileDescriptorOp>()) {
        placement.physicalType = cast<TileBufType>(tile.getType());
    }
}

TilePlacement getTilePlacement(Value tile)
{
    auto type = dyn_cast<TileBufType>(tile.getType());
    if (!type) {
        return {};
    }
    if (tile.getDefiningOp<AllocTileOp>()) {
        return {tile, {}, type, 0};
    }
    if (auto get = tile.getDefiningOp<MultiTileGetOp>()) {
        return {get.getSource(), get.getSlot(), type, 0};
    }
    if (Value source = getTileViewSource(tile)) {
        auto placement = getTilePlacement(source);
        applyTileView(tile, placement);
        return placement;
    }
    return {{}, {}, type, std::nullopt};
}

struct AllocationOrigins {
    MxScaleRoots roots;
    bool mayBeExternal = false;
};

AllocationOrigins getAllocationOrigins(Value tile, llvm::function_ref<MxScaleRoots(Value)> getRoots)
{
    AllocationOrigins origins{getRoots(tile)};
    SmallVector<Value> pending{tile};
    DenseSet<Value> visited;
    while (!pending.empty()) {
        Value current = pending.pop_back_val();
        if (!current) {
            origins.mayBeExternal = true;
            continue;
        }
        if (!visited.insert(current).second) {
            continue;
        }
        if (auto slot = current.getDefiningOp<MultiTileGetOp>()) {
            pending.push_back(slot.getSource());
            continue;
        }
        const auto roots = getRoots(current);
        if (llvm::is_contained(roots, current)) {
            if (!llvm::is_contained(origins.roots, current)) {
                origins.roots.push_back(current);
            }
            continue;
        }
        const auto sources = getTileSources(current);
        origins.mayBeExternal |= sources.edges.empty();
        for (const auto& edge : sources.edges) {
            pending.push_back(edge.source);
        }
    }
    origins.mayBeExternal |= origins.roots.empty();
    return origins;
}

using TilePlacements = SmallVector<TilePlacement>;

void mergePlacement(TilePlacements& placements, const TilePlacement& added)
{
    auto match = llvm::find_if(placements, [&added](const TilePlacement& existing) {
        return existing.root == added.root && existing.physicalType == added.physicalType;
    });
    if (match == placements.end()) {
        placements.push_back(added);
        return;
    }
    if (!match->offset || !added.offset) {
        match->offset = std::nullopt;
        return;
    }
    match->offset = std::max(*match->offset, *added.offset);
}

struct PlacementPaths {
    TilePlacements placements;
    bool visitedBackedge = false;
};

struct WritePlacementState {
    ArrayRef<Value> roots;
    DenseMap<Value, unsigned> active{};
    DenseMap<Value, TilePlacements> cache{};
};

FailureOr<PlacementPaths> collectWritePlacementSources(Value tile, unsigned views, WritePlacementState& state);

FailureOr<PlacementPaths> collectWritePlacements(Value tile, unsigned views, WritePlacementState& state)
{
    if (!tile) {
        return PlacementPaths{};
    }
    auto cached = state.cache.find(tile);
    if (cached != state.cache.end()) {
        return PlacementPaths{cached->second};
    }
    const auto [previous, inserted] = state.active.try_emplace(tile, views);
    if (!inserted) {
        // A forwarding backedge adds no placement. A backedge with a view
        // can change the address again every iteration.
        if (previous->second != views) {
            return failure();
        }
        return PlacementPaths{{}, true};
    }
    auto paths = collectWritePlacementSources(tile, views, state);
    state.active.erase(tile);
    const bool cacheable = succeeded(paths) && !paths->visitedBackedge;
    if (cacheable) {
        state.cache.try_emplace(tile, paths->placements);
    }
    return paths;
}

FailureOr<PlacementPaths> collectWritePlacementSources(Value tile, unsigned views, WritePlacementState& state)
{
    // A multi-tile get selects a slot within the ring. Its view source is
    // the ring itself, which has no per-tile physical shape to propagate.
    if (auto slot = tile.getDefiningOp<MultiTileGetOp>()) {
        if (llvm::is_contained(state.roots, slot.getSource())) {
            return PlacementPaths{{getTilePlacement(tile)}};
        }
        return PlacementPaths{};
    }
    if (Value source = getTileViewSource(tile)) {
        auto paths = collectWritePlacements(source, views + 1, state);
        if (failed(paths)) {
            return failure();
        }
        for (TilePlacement& placement : paths->placements) {
            applyTileView(tile, placement);
        }
        return paths;
    }
    auto leaf = getTilePlacement(tile);
    if (llvm::is_contained(state.roots, leaf.root)) {
        return PlacementPaths{{leaf}};
    }
    PlacementPaths result;
    for (const auto& edge : getTileSources(tile).edges) {
        auto paths = collectWritePlacements(edge.source, views, state);
        if (failed(paths)) {
            return failure();
        }
        result.visitedBackedge |= paths->visitedBackedge;
        for (const TilePlacement& placement : paths->placements) {
            mergePlacement(result.placements, placement);
        }
    }
    return result;
}

LogicalResult appendMxScaleWriteRequirements(Operation* op, Value dst, MxScaleBank bank,
                                             ArrayRef<Value> roots, SmallVectorImpl<ScaleWriteRequirement>& writes)
{
    WritePlacementState state{roots};
    auto paths = collectWritePlacements(dst, 0, state);
    if (failed(paths)) {
        return op->emitError("cannot bound a loop-carried MX scale write; use level3 with explicit addresses");
    }
    DenseSet<Value> covered;
    for (const TilePlacement& placement : paths->placements) {
        if (!placement.offset || !placement.physicalType) {
            return op->emitError("cannot bound a local MX scale write offset; use level3 with explicit addresses");
        }
        const uint64_t bytes = getMxScaleTransferSizeBytes(placement.physicalType, bank, 0);
        if (bytes == 0) {
            return op->emitError("cannot bound a local MX scale write size; use level3 with explicit addresses");
        }
        covered.insert(placement.root);
        // An oversized transfer cannot fit at any address in its bank.
        writes.push_back({placement.root, bank, *placement.offset + std::min(bytes, kA5MxScaleBankBytes + 1)});
    }
    const bool allRootsCovered = covered.size() == roots.size();
    if (!allRootsCovered) {
        return op->emitError("cannot find every local MX scale write address; use level3 with explicit addresses");
    }
    return success();
}

bool selectSameSlot(Value lhs, Value rhs)
{
    if (lhs == rhs) {
        return true;
    }
    if (!lhs || !rhs) {
        return false;
    }
    auto lhsIndex = getConstantIntValue(lhs);
    auto rhsIndex = getConstantIntValue(rhs);
    return lhsIndex && lhsIndex == rhsIndex;
}

unsigned getSlotCount(Value root)
{
    auto multi = dyn_cast<MultiTileBufType>(root.getType());
    return multi ? multi.getCount() : 1;
}

bool hasAlignedOffset(std::optional<uint64_t> offset, uint64_t alignment)
{
    if (alignment == 0 || !offset) {
        return false;
    }
    return *offset % alignment == 0;
}

FailureOr<uint64_t> getScaleReadFootprint(TileBufType type, MxScaleBank bank, uint64_t readBytes)
{
    if (!type || readBytes == 0) {
        return failure();
    }
    const auto slotBytes = getA5MxScaleSlotFootprint(type, bank);
    if (failed(slotBytes)) {
        return failure();
    }
    return std::max(readBytes, *slotBytes);
}

struct PairCollector {
    explicit PairCollector(llvm::function_ref<MxScaleRoots(Value)> resolver) : getRoots(resolver) {}

    llvm::function_ref<MxScaleRoots(Value)> getRoots;
    MxScalePlan plan;
    DenseMap<Value, size_t> linkByScale;
    DenseMap<Value, Value> scaleByPayload;

    LogicalResult addPair(Operation* op, Value payload, Value scale, MxScaleBank bank, uint64_t readBytes);
    LogicalResult addIndirectReads(Operation* op, Value payload, uint64_t scaleBytes, ArrayRef<Value> roots);
    LogicalResult addLocalPair(
        Operation* op, const TilePlacement& payload, const TilePlacement& scale, MxScaleBank bank, uint64_t scaleBytes);
    LogicalResult addLink(Operation* op, const MxScaleAllocationLink& link);
};

LogicalResult PairCollector::addLink(Operation* op, const MxScaleAllocationLink& link)
{
    const auto existingScale = linkByScale.find(link.scale);
    if (existingScale != linkByScale.end()) {
        auto& existing = plan.links[existingScale->second];
        if (existing.payload == link.payload && existing.scaleDelta == link.scaleDelta && existing.bank == link.bank) {
            existing.scaleEnd = std::max(existing.scaleEnd, link.scaleEnd);
            return success();
        }
    } else if (!scaleByPayload.contains(link.payload)) {
        linkByScale.try_emplace(link.scale, plan.links.size());
        scaleByPayload.try_emplace(link.payload, link.scale);
        plan.links.push_back(link);
        return success();
    }
    return op->emitError("MX scale and payload allocations must pair one-to-one. "
                         "Use separate scale allocations or paired alloc_multi_tile slots");
}

static FailureOr<uint64_t> getIndirectReadStart(Value root, const TilePlacement& placement, uint64_t payloadBytes)
{
    if (placement.root == root && placement.offset) {
        return *placement.offset >> kMxScaleAddressShift;
    }
    // An untracked view may start at the last position where the payload fits.
    const auto rootType = getMxScaleAllocationSlotType(root);
    const auto rootBytes = rootType ? getPTOTileStorageBytes(rootType) : FailureOr<uint64_t>(failure());
    const bool invalid = failed(rootBytes) || payloadBytes > *rootBytes;
    if (invalid) {
        return failure();
    }
    return (*rootBytes - payloadBytes) >> kMxScaleAddressShift;
}

LogicalResult PairCollector::addIndirectReads(Operation* op, Value payload, uint64_t scaleBytes,
                                              ArrayRef<Value> roots)
{
    const auto payloadType = dyn_cast<TileBufType>(payload.getType());
    const auto payloadBytes = payloadType ? getPTOTileStorageBytes(payloadType) : FailureOr<uint64_t>(failure());
    if (failed(payloadBytes)) {
        return op->emitError("cannot bound an external MX scale read; use level3 with explicit addresses");
    }
    const auto placement = getTilePlacement(payload);
    for (Value root : roots) {
        const auto start = getIndirectReadStart(root, placement, *payloadBytes);
        const bool exceedsBank = failed(start) || *start > kA5MxScaleBankBytes - scaleBytes;
        if (exceedsBank) {
            return op->emitError("external MX scale read may exceed its bank; use level3 with explicit addresses");
        }
        uint64_t& end = plan.indirectReads[root];
        end = std::max(end, *start + scaleBytes);
    }
    return success();
}

LogicalResult PairCollector::addPair(Operation* op, Value payload, Value scale, MxScaleBank bank, uint64_t readBytes)
{
    const auto scaleOrigins = getAllocationOrigins(scale, getRoots);
    const auto payloadOrigins = getAllocationOrigins(payload, getRoots);
    const auto& scaleRoots = scaleOrigins.roots;
    const auto& payloadRoots = payloadOrigins.roots;
    const bool externalScale = scaleRoots.empty();
    if (externalScale && payloadOrigins.mayBeExternal) {
        // An incoming payload can read anywhere in this bank.
        plan.externalReadBanks.insert(bank);
    }
    const bool bothExternal = externalScale && payloadRoots.empty();
    if (bothExternal) {
        return success();
    }
    const bool wrongLocalBank = !externalScale && getMxScaleBank(scale) != bank;
    if (wrongLocalBank) {
        return op->emitError("MX scale bank does not match the operand position");
    }
    if (!externalScale && payloadOrigins.mayBeExternal) {
        return op->emitError("local MX scale requires a local payload allocation. "
                             "Pass the paired scale as an argument");
    }

    const auto scalePlacement = getTilePlacement(scale);
    const auto scaleBytes = getScaleReadFootprint(scalePlacement.physicalType, bank, readBytes);
    const bool unresolvedMixedRead = externalScale && payloadOrigins.mayBeExternal && failed(scaleBytes);
    if (unresolvedMixedRead) {
        // Report a conflicting local scale allocation first, if there is one.
        plan.unboundedExternalRead = op;
        return success();
    }
    const bool cannotFitScale = failed(scaleBytes) || *scaleBytes > kA5MxScaleBankBytes;
    if (cannotFitScale) {
        return op->emitError("cannot bound the MX scale footprint within its 4096-byte bank; "
                             "use level3 with explicit addresses");
    }
    if (externalScale) {
        return addIndirectReads(op, payload, *scaleBytes, payloadRoots);
    }
    const auto payloadPlacement = getTilePlacement(payload);
    const bool singlePair = !scaleOrigins.mayBeExternal && payloadRoots.size() == 1 && scaleRoots.size() == 1 &&
        payloadRoots.front() == payloadPlacement.root && scaleRoots.front() == scalePlacement.root;
    if (!singlePair) {
        return op->emitError("MX scale pairing requires identifiable local allocations. Use paired alloc_tile "
                             "or alloc_multi_tile operations");
    }
    return addLocalPair(op, payloadPlacement, scalePlacement, bank, *scaleBytes);
}

LogicalResult PairCollector::addLocalPair(
    Operation* op, const TilePlacement& payload, const TilePlacement& scale, MxScaleBank bank, uint64_t scaleBytes)
{
    const bool slotsMatch = getSlotCount(payload.root) == getSlotCount(scale.root) &&
                            selectSameSlot(payload.slot, scale.slot);
    if (!slotsMatch) {
        return op->emitError("MX scale and payload rings must select the same slot and have the same slot count");
    }
    if (!hasAlignedOffset(payload.offset, kA5MxPayloadAlignBytes)) {
        return op->emitError("MX scale pairing requires a static, 512-byte-aligned payload subview offset. "
                             "Use paired subviews or alloc_multi_tile slots");
    }
    const uint64_t payloadShadow = *payload.offset >> kMxScaleAddressShift;
    const bool scaleOffsetFits = hasAlignedOffset(scale.offset, kA5MxScaleAlignBytes) &&
                                 *scale.offset <= payloadShadow;
    if (!scaleOffsetFits) {
        return op->emitError("MX scale subview must stay within the payload allocation's shadow");
    }
    if (*scale.offset > kA5MxScaleBankBytes - scaleBytes) {
        return op->emitError("MX scale subview footprint exceeds its 4096-byte bank");
    }
    const uint64_t scaleDelta = payloadShadow - *scale.offset;
    const uint64_t scaleEnd = *scale.offset + scaleBytes;
    return addLink(op, {payload.root, scale.root, bank, scaleDelta, scaleEnd});
}

} // namespace

TileBufType mlir::pto::getMxScaleAllocationSlotType(Value root)
{
    if (auto multi = dyn_cast<MultiTileBufType>(root.getType())) {
        return multi.getSlotType();
    }
    return dyn_cast<TileBufType>(root.getType());
}

LogicalResult mlir::pto::verifyNoImplicitMxScaleAccessForPlanning(
    func::FuncOp func, bool hasLocalScale, llvm::function_ref<MxScaleRoots(Value)> getRoots)
{
    bool usesLocalScale = hasLocalScale;
    Operation* implicitAccess = nullptr;
    constexpr bool inspectHelperBodies = true;
    auto result = func.walk([&](Operation* op) {
        const bool implicitCall = isa<CallOpInterface>(op) &&
            classifyA5MxScaleCall(op, inspectHelperBodies) != A5MxScaleCallKind::Unrelated;
        // A typed scale view may be backed by an allocation of another type.
        // An implicit helper can create that view from a raw call operand.
        usesLocalScale = usesLocalScale || llvm::any_of(op->getOperands(), [&](Value operand) {
            const auto type = dyn_cast<TileBufType>(operand.getType());
            const bool canBackScale = getMxScaleBank(operand) ||
                (implicitCall && type && getPotentialMxScaleStorageBank(type));
            return canBackScale && !getAllocationOrigins(operand, getRoots).roots.empty();
        });
        const bool implicit = !implicitAccess && (implicitCall || hasImplicitMxScaleAccess(op));
        if (implicit) {
            implicitAccess = op;
        }
        return usesLocalScale && implicitAccess ? WalkResult::interrupt() : WalkResult::advance();
    });
    if (result.wasInterrupted()) {
        return implicitAccess->emitOpError("cannot plan local MX scale storage across an implicit MX access; "
                                           "use level3 with explicit addresses");
    }
    return success();
}

FailureOr<MxScalePlan> mlir::pto::collectMxScalePlan(
    func::FuncOp func, llvm::function_ref<MxScaleRoots(Value)> getRoots)
{
    PairCollector collector(getRoots);
    auto collectScalePairs = [&collector](auto mx) {
        Operation* op = mx.getOperation();
        const bool isGemv = isa<TGemvMxOp, TGemvMxAccOp, TGemvMxBiasOp>(op);
        constexpr bool boundDynamicValid = true;
        const auto left = getA5MxScaleReadSize(mx.getA(), mx.getB(), MxScaleBank::Left, isGemv, boundDynamicValid);
        if (failed(collector.addPair(op, mx.getA(), mx.getAScale(), MxScaleBank::Left, left))) {
            return WalkResult::interrupt();
        }
        const auto right = getA5MxScaleReadSize(mx.getA(), mx.getB(), MxScaleBank::Right, isGemv, boundDynamicValid);
        const auto added = collector.addPair(op, mx.getB(), mx.getBScale(), MxScaleBank::Right, right);
        return failed(added) ? WalkResult::interrupt() : WalkResult::advance();
    };
    auto result = func.walk([&collectScalePairs](Operation* op) {
        return llvm::TypeSwitch<Operation*, WalkResult>(op)
            .Case<TMatmulMxOp, TMatmulMxAccOp, TMatmulMxBiasOp>(collectScalePairs)
            .Case<TGemvMxOp, TGemvMxAccOp, TGemvMxBiasOp>(collectScalePairs)
            .Default(WalkResult::advance());
    });
    if (result.wasInterrupted()) {
        return failure();
    }
    return std::move(collector.plan);
}

FailureOr<SmallVector<ScaleWriteRequirement>> mlir::pto::collectScaleWriteRequirements(
    func::FuncOp func, llvm::function_ref<MxScaleRoots(Value)> getRoots)
{
    SmallVector<ScaleWriteRequirement> requirements;
    auto result = func.walk([&](Operation* op) {
        Value dst = llvm::TypeSwitch<Operation*, Value>(op)
            .Case<TMovOp, TExtractOp>([](auto transfer) { return transfer.getDst(); })
            .Default(Value{});
        if (!isScalingTile(dst)) {
            return WalkResult::advance();
        }
        const auto origins = getAllocationOrigins(dst, getRoots);
        if (origins.roots.empty()) {
            return WalkResult::advance();
        }
        const auto bank = getMxScaleBank(dst);
        if (bank) {
            const auto collected = appendMxScaleWriteRequirements(op, dst, *bank, origins.roots, requirements);
            return failed(collected) ? WalkResult::interrupt() : WalkResult::advance();
        }
        for (Value root : origins.roots) {
            requirements.push_back({root, std::nullopt, 0});
        }
        return WalkResult::advance();
    });
    if (result.wasInterrupted()) {
        return failure();
    }
    return requirements;
}
