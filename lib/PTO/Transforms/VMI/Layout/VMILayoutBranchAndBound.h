// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under
// the terms and conditions of CANN Open Software License Agreement Version 2.0
// (the "License"). Please refer to the License for details. You may not use
// this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
// AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
// FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
// for the full text of the License.

//===- VMILayoutBranchAndBound.h - Layout assignment search -*- C++ -*-===//

#ifndef PTO_VMI_LAYOUT_BRANCH_AND_BOUND_H
#define PTO_VMI_LAYOUT_BRANCH_AND_BOUND_H

#include "PTO/Transforms/VMILayoutConflictSolver.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include <cstdint>
#include <limits>
#include <variant>

namespace mlir::pto {

struct LayoutAssignmentCost {
    uint64_t physicalCost = 0;
    uint64_t memoryCost = 0;
    uint64_t dataCouplings = 0;
    uint64_t materializations = 0;
    static constexpr uint64_t kInf = std::numeric_limits<uint64_t>::max();
    static constexpr uint64_t kMaxCost = std::numeric_limits<int64_t>::max();

    static constexpr LayoutAssignmentCost addCost(LayoutAssignmentCost a, LayoutAssignmentCost b)
    {
        if (a.physicalCost == kInf || b.physicalCost == kInf) {
            return {kInf};
        }
        auto add = [](uint64_t lhs, uint64_t rhs) constexpr {
            return lhs >= kMaxCost || rhs >= kMaxCost || lhs > kMaxCost - rhs ? kMaxCost : lhs + rhs;
        };
        return {add(a.physicalCost, b.physicalCost),
                add(a.memoryCost, b.memoryCost),
                add(a.dataCouplings, b.dataCouplings),
                add(a.materializations, b.materializations)};
    }

    static FailureOr<LayoutAssignmentCost> fromScopeCost(
        const VMILayoutScopeCost& cost, uint64_t materializations = 0);
    static FailureOr<LayoutAssignmentCost> getRelationCost(const VMILayoutOpRelation& relation);
    static FailureOr<LayoutAssignmentCost> getConversionCost(
        OpOperand& operand, VMILayoutAttr source, VMILayoutAttr target);

    constexpr bool operator==(LayoutAssignmentCost other) const
    {
        return physicalCost == other.physicalCost && memoryCost == other.memoryCost &&
               dataCouplings == other.dataCouplings && materializations == other.materializations;
    }
    constexpr bool operator!=(LayoutAssignmentCost other) const { return !(*this == other); }
    constexpr bool operator<(LayoutAssignmentCost other) const
    {
        if (physicalCost != other.physicalCost) {
            return physicalCost < other.physicalCost;
        }
        if (memoryCost != other.memoryCost) {
            return memoryCost < other.memoryCost;
        }
        if (dataCouplings != other.dataCouplings) {
            return dataCouplings < other.dataCouplings;
        }
        return materializations < other.materializations;
    }
    constexpr bool operator<=(LayoutAssignmentCost other) const { return !(other < *this); }
    constexpr bool operator>(LayoutAssignmentCost other) const { return other < *this; }
    constexpr bool operator>=(LayoutAssignmentCost other) const { return !(*this < other); }
};

struct LayoutRelationChoice {
    Operation* op = nullptr;
    unsigned relationId = 0;
    uint32_t patternId = UINT32_MAX;
    int group = -1;
    unsigned groupChoice = 0;
    LayoutAssignmentCost cost;
    DenseMap<Value, VMILayoutAttr> values;
    DenseMap<OpOperand*, VMILayoutAttr> uses;
};

struct RelationLayoutDecision {
    SmallVector<LayoutRelationChoice, 4> relations;

    LayoutAssignmentCost minRelationCost() const
    {
        return relations.empty() ? LayoutAssignmentCost{LayoutAssignmentCost::kInf} : relations.front().cost;
    }
};

struct TreeAssignmentLayoutDecision {
    unsigned treeId;
    LayoutAssignmentCost minimumCost;

    LayoutAssignmentCost minRelationCost() const { return minimumCost; }
};

struct LayoutDecision {
    std::variant<RelationLayoutDecision, TreeAssignmentLayoutDecision> action;
    SmallVector<unsigned, 4> dependencies;

    LayoutAssignmentCost minRelationCost() const
    {
        return std::visit([](const auto& decision) { return decision.minRelationCost(); }, action);
    }
};
struct LayoutSearchContext;

class VMILayoutBranchAndBound {
public:
    VMILayoutBranchAndBound(LayoutSearchContext& context, unsigned currentDecision = 0, LayoutAssignmentCost cost = {});
    LayoutAssignmentCost heuristic() const;
    void explore();

private:
    void exploreChoices(ArrayRef<const LayoutRelationChoice*> choices);
    void exploreDecision();
    LayoutSearchContext& context;
    ArrayRef<LayoutDecision> decisions;
    unsigned currentDecision;
    LayoutAssignmentCost cost;
};

bool useVMILayoutBranchAndBoundSolver();
LogicalResult buildLayoutDecisionGraph(
    ArrayRef<VMILayoutSolverOp> ops, const VMILayoutConflictSolverOptions& options,
    ArrayRef<int> opDecisionGroups, SmallVectorImpl<LayoutDecision>& decisions, VMILayoutPlan& plan,
    std::string& error);
void printVMILayoutSolverCost(ArrayRef<VMILayoutSolverOp> ops, const VMILayoutPlan& plan);
FailureOr<VMILayoutPlan> solveVMILayoutBranchAndBoundComponent(
    ArrayRef<VMILayoutSolverOp> ops, const VMILayoutConflictSolverOptions& options,
    ArrayRef<int> opDecisionGroups, std::string* reason);

} // namespace mlir::pto
#endif // PTO_VMI_LAYOUT_BRANCH_AND_BOUND_H
