// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "MxScaleAccess.h"
#include "TileSubviewAddress.h"
#include "PTO/IR/PTO.h"
#include "PTO/IR/TileProvenance.h"
#include "PTO/Support/CodeConstants.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>

using namespace mlir;
using namespace mlir::pto;

namespace {
constexpr uint64_t kMxScaleFragmentBytes = 32;
constexpr uint64_t kMxScaleKGroup = 32;
constexpr uint64_t kMxScaleFractalRows = 16;
constexpr uint64_t kMxScaleFractalKGroups = 2;

static TileBufType getMxPayloadPhysicalType(Value payload, DenseMap<Value, TileBufType>& knownTypes);

static Value getLoopCarriedArgument(Value payload)
{
    if (auto loop = payload.getDefiningOp<scf::ForOp>()) {
        return loop.getRegionIterArgs()[cast<OpResult>(payload).getResultNumber()];
    }
    return payload;
}

static bool isUnchangedLoopEdge(Value source, Value carried)
{
    while (source) {
        if (source == carried) {
            return true;
        }
        auto copy = source.getDefiningOp<CopyTileDescriptorOp>();
        if (!copy) {
            return false;
        }
        source = copy.getSource();
    }
    return false;
}

static TileBufType resolveMxPayloadPhysicalType(Value payload, DenseMap<Value, TileBufType>& knownTypes)
{
    if (auto subview = payload.getDefiningOp<SubViewOp>()) {
        auto parent = getMxPayloadPhysicalType(subview.getSource(), knownTypes);
        return parent ? getTileSubviewPhysicalType(subview, parent) : TileBufType{};
    }
    if (auto copy = payload.getDefiningOp<CopyTileDescriptorOp>()) {
        return getMxPayloadPhysicalType(copy.getSource(), knownTypes);
    }
    const auto sources = getTileSources(payload);
    const bool loop = sources.kind == TileSourceKind::Loop;
    if (sources.kind == TileSourceKind::Selection || loop) {
        Value carried = loop ? getLoopCarriedArgument(payload) : Value{};
        TileBufType physicalType;
        for (const auto& edge : sources.edges) {
            if (carried && isUnchangedLoopEdge(edge.source, carried)) {
                continue;
            }
            auto candidate = getMxPayloadPhysicalType(edge.source, knownTypes);
            if (!candidate || (physicalType && physicalType != candidate)) {
                return {};
            }
            physicalType = candidate;
        }
        return physicalType;
    }
    // These views lower to descriptors with their declared result types.
    const bool hasResultType = isa_and_nonnull<MultiTileGetOp, BitcastOp, TReshapeOp>(payload.getDefiningOp());
    const bool unknownView = sources.kind == TileSourceKind::View && !hasResultType;
    return unknownView ? TileBufType{} : dyn_cast<TileBufType>(payload.getType());
}

static TileBufType getMxPayloadPhysicalType(Value payload, DenseMap<Value, TileBufType>& knownTypes)
{
    auto [entry, inserted] = knownTypes.try_emplace(payload, TileBufType{});
    if (!inserted || !payload) {
        return entry->second;
    }
    auto physicalType = resolveMxPayloadPhysicalType(payload, knownTypes);
    knownTypes.find(payload)->second = physicalType;
    return physicalType;
}

static uint64_t getBoundedExtent(int64_t extent)
{
    if (extent <= 0 || extent > kValue4095) {
        return 0;
    }
    return static_cast<uint64_t>(extent);
}

static uint64_t getRuntimeExtentUpperBound(int64_t physicalExtent)
{
    return getBoundedExtent(std::min<int64_t>(physicalExtent, kValue4095));
}

static int64_t getValidExtent(TileBufType type, unsigned dim)
{
    const auto shape = type.hasValidShape() ? type.getValidShape() : type.getShape();
    return shape[dim];
}

static uint64_t getMxReadK(TileBufType lhs, TileBufType rhs, bool boundDynamicValid)
{
    constexpr unsigned kLeftKDim = 1;
    const auto lhsShape = lhs.getShape();
    const int64_t validK = getValidExtent(lhs, kLeftKDim);
    if (!ShapedType::isDynamic(validK)) {
        // EmitC uses physical K for multi-row LEFT tiles with static valid K.
        return getBoundedExtent(lhsShape.front() == 1 ? validK : lhsShape[kLeftKDim]);
    }
    if (!boundDynamicValid) {
        return 0;
    }
    // Memory planning reserves storage for the declared payload extents.
    const int64_t lhsK = lhsShape[kLeftKDim];
    const int64_t rhsK = rhs ? rhs.getShape().front() : ShapedType::kDynamic;
    if (ShapedType::isDynamic(lhsK)) {
        return getRuntimeExtentUpperBound(rhsK);
    }
    return getRuntimeExtentUpperBound(ShapedType::isDynamic(rhsK) ? lhsK : std::min(lhsK, rhsK));
}
} // namespace

uint64_t mlir::pto::getA5MxScaleReadSize(Value lhs, Value rhs, MxScaleBank bank, bool isGemv, bool boundDynamicValid)
{
    // Resolve the physical type before buffer selection updates the IR.
    DenseMap<Value, TileBufType> knownTypes;
    auto lhsType = getMxPayloadPhysicalType(lhs, knownTypes);
    auto rhsType = getMxPayloadPhysicalType(rhs, knownTypes);
    const bool validLhsRank = lhsType && lhsType.getRank() == mlir::pto::kValue2;
    const bool validRhsRank = !rhsType || rhsType.getRank() == mlir::pto::kValue2;
    if (!validLhsRank || !validRhsRank) {
        return 0;
    }
    const uint64_t k = getMxReadK(lhsType, rhsType, boundDynamicValid);
    if (k == 0) {
        return 0;
    }
    const uint64_t groups = llvm::divideCeil(k, kMxScaleKGroup);
    const bool left = bank == MxScaleBank::Left;
    if (isGemv && left) {
        return llvm::alignTo(groups, kMxScaleFragmentBytes);
    }
    auto type = left ? lhsType : rhsType;
    if (!type) {
        return 0;
    }
    const unsigned outerDim = left ? 0 : 1;
    const int64_t validOuter = getValidExtent(type, outerDim);
    const bool dynamicOuter = ShapedType::isDynamic(validOuter);
    if (dynamicOuter && !boundDynamicValid) {
        return 0;
    }
    const uint64_t extent = dynamicOuter ?
        getRuntimeExtentUpperBound(type.getShape()[outerDim]) : getBoundedExtent(validOuter);
    return llvm::alignTo(extent, kMxScaleFractalRows) * llvm::alignTo(groups, kMxScaleFractalKGroups);
}
