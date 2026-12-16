// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "VMILayoutBranchAndBound.h"
#include "PTO/IR/VMIUtils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"

using namespace mlir;
using namespace mlir::pto;

namespace {
bool supportsLayout(Type type, VMILayoutAttr layout)
{
    if (auto reg = dyn_cast<VMIVRegType>(type)) {
        if (layout.isGroupSlots() && layout.getNumGroups() != reg.getElementCount()) {
            return false;
        }
        auto assigned = VMIVRegType::get(type.getContext(), reg.getElementCount(), reg.getElementType(), layout);
        return succeeded(getVMIPhysicalArity(assigned));
    }
    if (auto mask = dyn_cast<VMIMaskType>(type); mask && !mask.isPred()) {
        auto assigned = VMIMaskType::get(type.getContext(), mask.getElementCount(), mask.getGranularity(), layout);
        return succeeded(getVMIPhysicalArity(assigned));
    }
    return false;
}

VMILayoutAttr getFixedLayout(Value value)
{
    if (auto layout = getVMIExplicitLayout(value.getType())) {
        return layout;
    }
    auto argument = dyn_cast<BlockArgument>(value);
    if (!argument) {
        return {};
    }
    auto function = dyn_cast<func::FuncOp>(argument.getOwner()->getParentOp());
    return function && argument.getOwner() == &function.getBody().front() ?
               VMILayoutAttr::getContiguous(value.getContext()) :
               VMILayoutAttr{};
}

class VMILayoutBranchAndBoundGraph {
public:
    VMILayoutBranchAndBoundGraph(SmallVectorImpl<LayoutDecision>& decisions, VMILayoutPlan& plan, std::string& error)
        : decisions(decisions), plan(plan), error(error)
    {}

    LogicalResult build(
        ArrayRef<VMILayoutSolverOp> ops, const VMILayoutConflictSolverOptions& options,
        ArrayRef<int> opDecisionGroups)
    {
        for (auto [index, op] : llvm::enumerate(ops)) {
            int group = opDecisionGroups[index];
            ArrayRef<unsigned> mapping;
            if (group >= 0) {
                const auto& shared = options.decisionGroups[group];
                auto member = llvm::find(shared.opIndices, index) - shared.opIndices.begin();
                mapping = shared.memberRelationIndices[member];
            }
            if (failed(addOperation(op, index, group, mapping))) {
                return failure();
            }
        }
        if (failed(assignFixedLayouts(options)) || failed(addEqualityDecisions(options.equalityConstraints))) {
            return failure();
        }
        indexEndpoints();
        connectDependencies();
        return success();
    }

private:
    LogicalResult fail(StringRef message)
    {
        error = message.str();
        return failure();
    }

    void rememberValue(Value value)
    {
        if (value && isa<VMIVRegType, VMIMaskType>(value.getType()) && seen.insert(value).second) {
            values.push_back(value);
        }
    }

    void rememberLayout(Value value, VMILayoutAttr layout)
    {
        if (!value || !layout) {
            return;
        }
        layoutsByType[value.getType()].insert(layout);
    }

    void addRelation(RelationLayoutDecision& decision, const VMILayoutOpRelation& relation, unsigned relationId)
    {
        auto cost = LayoutAssignmentCost::getRelationCost(relation);
        if (failed(cost)) {
            return;
        }
        for (const auto& port : relation.ports) {
            Value value = port.kind == VMILayoutPortKind::Operand ? relation.op->getOperand(port.index) :
                                                                    relation.op->getResult(port.index);
            rememberLayout(value, port.layout);
        }
        for (const auto& endpoint : relation.endpoints) {
            Value value = getVMILayoutEndpointValue(endpoint);
            rememberValue(value);
            rememberLayout(value, endpoint.layout);
        }
        decision.relations.push_back(makeChoice(relation, relationId, *cost));
    }

    LayoutRelationChoice makeChoice(const VMILayoutOpRelation& relation, unsigned relationId, LayoutAssignmentCost cost)
    {
        LayoutRelationChoice choice;
        choice.op = relation.op;
        choice.relationId = relationId;
        choice.patternId = relation.patternId;
        choice.cost = cost;
        for (const auto& port : relation.ports) {
            if (port.kind == VMILayoutPortKind::Operand) {
                choice.uses[&relation.op->getOpOperand(port.index)] = port.layout;
            } else {
                choice.values[relation.op->getResult(port.index)] = port.layout;
            }
        }
        for (const auto& endpoint : relation.endpoints) {
            if (endpoint.use) {
                choice.uses[endpoint.use] = endpoint.layout;
            } else {
                choice.values[endpoint.value] = endpoint.layout;
            }
        }
        return choice;
    }

    LogicalResult addOperation(
        const VMILayoutSolverOp& op, unsigned index, int group, ArrayRef<unsigned> mapping)
    {
        if (!op.op || !indices.try_emplace(op.op, index).second) {
            return fail("invalid or duplicate solver operation");
        }
        RelationLayoutDecision decision;
        for (Value value : op.op->getOperands()) {
            rememberValue(value);
            ++consumers[value];
        }
        for (Value value : op.op->getResults()) {
            rememberValue(value);
        }
        for (auto [relationId, relation] : llvm::enumerate(op.relations)) {
            if (relation.op != op.op) {
                return fail("layout relation belongs to a different operation");
            }
            if (!relation.equalities.empty()) {
                return fail("VMI layout branch-and-bound does not support per-relation equality constraints");
            }
            addRelation(decision, relation, relationId);
        }
        // Map the original relation index before cost sorting. A shared
        // ordinal can denote different relation indices on different members.
        if (group >= 0) {
            llvm::erase_if(decision.relations, [&](LayoutRelationChoice& row) {
                auto it = llvm::find(mapping, row.relationId);
                if (it == mapping.end()) {
                    return true;
                }
                row.group = group;
                row.groupChoice = it - mapping.begin();
                return false;
            });
        }
        if (decision.relations.empty()) {
            return fail("operation has no supported layout relations");
        }
        llvm::stable_sort(decision.relations, [](const auto& a, const auto& b) { return a.cost < b.cost; });
        decisions.push_back({std::move(decision), {}});
        return success();
    }

    LogicalResult assignFixedLayouts(const VMILayoutConflictSolverOptions& options)
    {
        SmallVector<VMILayoutFixedAssignment, 8> fixed(options.fixedAssignments);
        for (const auto& equality : options.equalityConstraints) {
            rememberValue(equality.source);
            rememberValue(equality.destination);
        }
        for (const auto& assignment : fixed) {
            rememberValue(assignment.value);
        }
        for (Value value : values) {
            if (auto layout = getFixedLayout(value)) {
                fixed.push_back({value, layout});
            }
        }
        for (const auto& assignment : fixed) {
            if (!assignment.value || !assignment.layout) {
                return fail("invalid fixed layout assignment");
            }
            rememberLayout(assignment.value, assignment.layout);
            auto [it, inserted] = plan.valueLayouts.try_emplace(assignment.value, assignment.layout);
            if (!inserted && it->second != assignment.layout) {
                return fail("conflicting fixed layouts");
            }
        }
        return success();
    }

    LogicalResult addEquality(Value lhs, Value rhs)
    {
        if (!lhs || !rhs) {
            return fail("invalid layout equality");
        }
        auto left = plan.valueLayouts.lookup(lhs);
        auto right = plan.valueLayouts.lookup(rhs);
        if (left && right && left != right) {
            return fail("conflicting fixed layouts for equal values");
        }
        // A fixed layout constrains both ends, even if a use requires a conversion.
        LayoutSet candidates;
        if (left || right) {
            candidates.insert(left ? left : right);
        } else {
            candidates = layoutsByType.lookup(lhs.getType());
            if (lhs.getType() != rhs.getType()) {
                const auto& other = layoutsByType[rhs.getType()];
                candidates.insert(other.begin(), other.end());
            }
        }
        unsigned id = decisions.size();
        RelationLayoutDecision decision;
        for (VMILayoutAttr layout : candidates) {
            if (!supportsLayout(lhs.getType(), layout) ||
                (lhs.getType() != rhs.getType() && !supportsLayout(rhs.getType(), layout))) {
                continue;
            }
            LayoutRelationChoice choice;
            choice.values[lhs] = layout;
            choice.values[rhs] = layout;
            decision.relations.push_back(std::move(choice));
        }
        if (decision.relations.empty()) {
            return fail("no compatible layout for equal values");
        }
        decisions.push_back({std::move(decision), {}});
        sources.try_emplace(lhs, id);
        sources.try_emplace(rhs, id);
        return success();
    }

    LogicalResult addEqualityDecisions(ArrayRef<VMILayoutEqualityConstraint> equalities)
    {
        for (const auto& equality : equalities) {
            if (failed(addEquality(equality.source, equality.destination))) {
                return failure();
            }
        }
        for (Value value : values) {
            if (sources.contains(value)) {
                continue;
            }
            auto producer = indices.find(value.getDefiningOp());
            if (producer == indices.end()) {
                if (failed(addEquality(value, value))) {
                    return failure();
                }
                continue;
            }
            // Consumers already depend on the producer. Guessing a shared result's layout
            // before selecting its defining row multiplies the search by every candidate
            // layout. Keep a separate choice only if a row leaves the result open.
            if (consumers.lookup(value) > 1) {
                const auto& decision = std::get<RelationLayoutDecision>(decisions[producer->second].action);
                if (llvm::any_of(decision.relations, [&](const auto& row) { return !row.values.contains(value); }) &&
                    failed(addEquality(value, value))) {
                    return failure();
                }
            }
        }
        return success();
    }

    void indexEndpoints()
    {
        for (auto [id, decision] : llvm::enumerate(decisions)) {
            for (const auto& choice : std::get<RelationLayoutDecision>(decision.action).relations) {
                for (const auto& [value, ignored] : choice.values) {
                    auto producer = indices.find(value.getDefiningOp());
                    sources.try_emplace(value, producer == indices.end() ? id : producer->second);
                }
                for (const auto& [use, ignored] : choice.uses) {
                    targets.try_emplace(use, id);
                }
            }
        }
    }

    void addDependency(unsigned id, unsigned dependency)
    {
        auto& dependencies = decisions[id].dependencies;
        if (dependency != id && !llvm::is_contained(dependencies, dependency)) {
            dependencies.push_back(dependency);
        }
    }

    void connectDependencies()
    {
        for (unsigned id = 0; id < decisions.size(); ++id) {
            for (const auto& choice : std::get<RelationLayoutDecision>(decisions[id].action).relations) {
                for (const auto& [value, ignored] : choice.values) {
                    addDependency(id, sources.lookup(value));
                }
                for (const auto& [use, ignored] : choice.uses) {
                    addDependency(id, targets.lookup(use));
                    auto source = sources.find(use->get());
                    if (source != sources.end()) {
                        addDependency(id, source->second);
                    }
                    auto producer = indices.find(use->get().getDefiningOp());
                    if (producer != indices.end()) {
                        addDependency(id, producer->second);
                    }
                }
            }
        }
    }

    SmallVectorImpl<LayoutDecision>& decisions;
    VMILayoutPlan& plan;
    std::string& error;
    DenseMap<Operation*, unsigned> indices;
    SmallVector<Value, 8> values;
    DenseSet<Value> seen;
    DenseMap<Value, unsigned> consumers;
    using LayoutSet = llvm::SmallSetVector<VMILayoutAttr, 8>;
    DenseMap<Type, LayoutSet> layoutsByType;
    DenseMap<Value, unsigned> sources;
    DenseMap<OpOperand*, unsigned> targets;
};
} // namespace

LogicalResult mlir::pto::buildLayoutDecisionGraph(
    ArrayRef<VMILayoutSolverOp> ops, const VMILayoutConflictSolverOptions& options,
    ArrayRef<int> opDecisionGroups, SmallVectorImpl<LayoutDecision>& decisions, VMILayoutPlan& plan,
    std::string& error)
{
    return VMILayoutBranchAndBoundGraph(decisions, plan, error).build(ops, options, opDecisionGroups);
}
