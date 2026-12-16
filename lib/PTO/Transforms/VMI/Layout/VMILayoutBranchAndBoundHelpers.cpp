// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "VMILayoutBranchAndBound.h"
#include <algorithm>

using namespace mlir;
using namespace mlir::pto;

FailureOr<LayoutAssignmentCost> LayoutAssignmentCost::fromScopeCost(
    const VMILayoutScopeCost& cost, uint64_t materializations)
{
    if (cost.total < 0 || cost.memoryTotal < 0 || cost.rearrangements < 0 || cost.merges < 0 ||
        cost.interleaves < 0 || cost.deinterleaves < 0) {
        return failure();
    }

    int64_t couplings = 0;
    auto addCouplings = [&](int64_t count) {
        const int64_t remaining = std::numeric_limits<int64_t>::max() - couplings;
        couplings = count > remaining ? std::numeric_limits<int64_t>::max() : couplings + count;
    };
    addCouplings(cost.merges);
    addCouplings(cost.interleaves);
    addCouplings(cost.deinterleaves);
    addCouplings(cost.rearrangements);

    return LayoutAssignmentCost{static_cast<uint64_t>(cost.total),
                                static_cast<uint64_t>(cost.memoryTotal),
                                static_cast<uint64_t>(couplings),
                                std::min(materializations, LayoutAssignmentCost::kMaxCost)};
}

FailureOr<LayoutAssignmentCost> LayoutAssignmentCost::getRelationCost(const VMILayoutOpRelation& relation)
{
    auto result = getVMILayoutRelationCost(relation);
    if (failed(result)) {
        return failure();
    }
    return fromScopeCost(*result);
}

FailureOr<LayoutAssignmentCost> LayoutAssignmentCost::getConversionCost(
    OpOperand& operand, VMILayoutAttr source, VMILayoutAttr target)
{
    auto result = getVMILayoutConversionCost(operand, source, target);
    if (failed(result)) {
        return failure();
    }
    return fromScopeCost(*result, source != target ? 1u : 0u);
}
