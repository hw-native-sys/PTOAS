// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#ifndef PTO_TRANSFORMS_PLANMXSCALE_H
#define PTO_TRANSFORMS_PLANMXSCALE_H

#include "PTO/IR/PTO.h"
#include "PTO/IR/TileProvenance.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLFunctionalExtras.h"

namespace mlir::pto {

struct MxScaleAllocationLink {
    Value payload;
    Value scale;
    MxScaleBank bank;
    uint64_t scaleDelta;
    // Exclusive end of the required storage relative to the scale slot.
    uint64_t scaleEnd;
};

struct MxScalePlan {
    SmallVector<MxScaleAllocationLink> links;
    // Minimum scale shadow end in bytes, relative to each payload slot.
    DenseMap<Value, uint64_t> indirectReads{};
    DenseSet<MxScaleBank> externalReadBanks;
    Operation* unboundedExternalRead = nullptr;
};

struct ScaleWriteRequirement {
    Value root;
    std::optional<MxScaleBank> bank;
    uint64_t end;
};

using MxScaleRoots = SmallVector<Value, kValue4>;

TileBufType getMxScaleAllocationSlotType(Value root);
// PlanMemory owns the module when it inspects helper bodies.
LogicalResult verifyNoImplicitMxScaleAccessForPlanning(
    func::FuncOp func, bool hasLocalScale, llvm::function_ref<MxScaleRoots(Value)> getRoots);

FailureOr<MxScalePlan> collectMxScalePlan(
    func::FuncOp func, llvm::function_ref<MxScaleRoots(Value)> getRoots);
FailureOr<SmallVector<ScaleWriteRequirement>> collectScaleWriteRequirements(
    func::FuncOp func, llvm::function_ref<MxScaleRoots(Value)> getRoots);

} // namespace mlir::pto

#endif
