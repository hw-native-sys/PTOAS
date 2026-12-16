// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under
// the terms and conditions of CANN Open Software License Agreement Version 2.0
// (the "License"). Please refer to the License for details. You may not use
// this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
// AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
// FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
// for the full text of the License.

//===- VMILayoutConflictSolver.cpp - VMI layout cost solver --------------===//
//===----------------------------------------------------------------------===//

#include "PTO/Transforms/VMILayoutConflictSolver.h"
#include "VMILayoutBranchAndBound.h"

#include "PTO/IR/VMIUtils.h"
#include "PTO/Transforms/VMILayoutSupport.h"
#include "PTO/Transforms/VMIPATPatterns.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Dominance.h"

#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/Debug.h"

#include <algorithm>
#include <limits>
#include <optional>
#include <string>
#include <tuple>

using namespace mlir;
using namespace mlir::pto;

#define DEBUG_TYPE "vmi-layout-conflict-solver"

int mlir::pto::compareVMILayoutScopeCosts(const VMILayoutScopeCost& lhs, const VMILayoutScopeCost& rhs)
{
    // Preserve the original objective: charged compute/rearrangements, weighted memory, then couplings.
    // instructionTotal is diagnostic data, not a selection priority.
    if (lhs.total != rhs.total) {
        return lhs.total < rhs.total ? -1 : 1;
    }
    int64_t lhsMemory = lhs.memoryTotal;
    int64_t rhsMemory = rhs.memoryTotal;
    if (lhsMemory != rhsMemory) {
        return lhsMemory < rhsMemory ? -1 : 1;
    }
    auto couplings = [](const VMILayoutScopeCost& cost) {
        int64_t total = 0;
        for (int64_t value : {cost.merges, cost.interleaves, cost.deinterleaves, cost.rearrangements}) {
            total = value > std::numeric_limits<int64_t>::max() - total ? std::numeric_limits<int64_t>::max() :
                                                                          total + value;
        }
        return total;
    };
    int64_t lhsCouplings = couplings(lhs);
    int64_t rhsCouplings = couplings(rhs);
    if (lhsCouplings != rhsCouplings) {
        return lhsCouplings < rhsCouplings ? -1 : 1;
    }
    return 0;
}

FailureOr<const VMIPATPattern*> mlir::pto::selectCheapestVMIPATFragment(
    ArrayRef<const VMIPATPattern*> candidates, MLIRContext* context, Operation* root)
{
    if (candidates.empty()) {
        return nullptr;
    }
    if (!context) {
        return failure();
    }
    const VMIPATPattern* best = nullptr;
    VMILayoutScopeCost bestCost;
    for (const VMIPATPattern* candidate : candidates) {
        if (!candidate) {
            return failure();
        }
        FailureOr<VMILayoutScopeCost> cost = getVMIPATFragmentCost(*candidate, context, root);
        if (failed(cost)) {
            return failure();
        }
        int order = best ? compareVMILayoutScopeCosts(*cost, bestCost) : -1;
        if (order < 0 || (order == 0 && getVMIPATPatternOrder(candidate->id) < getVMIPATPatternOrder(best->id))) {
            best = candidate;
            bestCost = *cost;
        }
    }
    return best;
}

namespace {

static Value getRelationPortValue(const VMILayoutOpRelation& relation, const VMILayoutPortAssignment& port)
{
    if (!relation.op) {
        return {};
    }
    if (port.kind == VMILayoutPortKind::Operand && port.index < relation.op->getNumOperands()) {
        return relation.op->getOperand(port.index);
    }
    if (port.kind == VMILayoutPortKind::Result && port.index < relation.op->getNumResults()) {
        return relation.op->getResult(port.index);
    }
    return {};
}

} // namespace

namespace mlir::pto {

VMILayoutRelationConstraintState::VMILayoutRelationConstraintState(
    ArrayRef<VMILayoutEqualityConstraint> equalities, ArrayRef<VMILayoutFixedAssignment> fixedAssignments)
{
    for (const VMILayoutEqualityConstraint& equality : equalities) {
        if (failed(unite(equality.source, equality.destination))) {
            valid = false;
            return;
        }
    }
    for (const VMILayoutFixedAssignment& fixed : fixedAssignments) {
        if (!fixed.value || !fixed.layout) {
            valid = false;
            return;
        }
        parent.try_emplace(fixed.value, fixed.value);
        if (failed(assign(fixed.value, fixed.layout))) {
            valid = false;
            return;
        }
    }
}

Value VMILayoutRelationConstraintState::find(Value value)
{
    auto it = parent.find(value);
    if (it == parent.end() || it->second == value) {
        return value;
    }
    Value root = find(it->second);
    it->second = root;
    return root;
}

LogicalResult VMILayoutRelationConstraintState::unite(Value lhs, Value rhs)
{
    if (!lhs || !rhs) {
        return failure();
    }
    parent.try_emplace(lhs, lhs);
    parent.try_emplace(rhs, rhs);
    Value left = find(lhs);
    Value right = find(rhs);
    if (left != right) {
        auto leftLayout = assignedLayouts.find(left);
        auto rightLayout = assignedLayouts.find(right);
        if (leftLayout != assignedLayouts.end() && rightLayout != assignedLayouts.end() &&
            leftLayout->second != rightLayout->second) {
            return failure();
        }
        parent[right] = left;
        if (leftLayout == assignedLayouts.end() && rightLayout != assignedLayouts.end()) {
            assignedLayouts[left] = rightLayout->second;
        }
        assignedLayouts.erase(right);
    }
    return success();
}

LogicalResult VMILayoutRelationConstraintState::assign(Value value, VMILayoutAttr layout)
{
    if (!value || !layout || !parent.count(value)) {
        return success();
    }
    Value root = find(value);
    auto [it, inserted] = assignedLayouts.try_emplace(root, layout);
    return inserted || it->second == layout ? success() : failure();
}

LogicalResult VMILayoutRelationConstraintState::accept(const VMILayoutOpRelation& relation, const VMILayoutPlan& plan)
{
    (void)plan;
    for (const VMILayoutEqualityConstraint& equality : relation.equalities) {
        if (failed(unite(equality.source, equality.destination))) {
            return failure();
        }
    }
    for (const VMILayoutPortAssignment& port : relation.ports) {
        // Operand layout belongs to a use and may differ from its source value.
        if (port.kind == VMILayoutPortKind::Result &&
            failed(assign(getRelationPortValue(relation, port), port.layout))) {
            return failure();
        }
    }
    for (const VMILayoutRelationEndpoint& endpoint : relation.endpoints) {
        if (!endpoint.use && failed(assign(endpoint.value, endpoint.layout))) {
            return failure();
        }
    }
    return success();
}

LogicalResult VMILayoutRelationConstraintState::materialize(VMILayoutPlan& plan) const
{
    auto findRoot = [&](Value value) {
        Value current = value;
        for (auto it = parent.find(current); it != parent.end() && it->second != current; it = parent.find(current)) {
            current = it->second;
        }
        return current;
    };
    for (const auto& [value, ignored] : parent) {
        (void)ignored;
        Value root = findRoot(value);
        auto layout = assignedLayouts.find(root);
        if (layout == assignedLayouts.end()) {
            continue;
        }
        auto [it, inserted] = plan.valueLayouts.try_emplace(value, layout->second);
        if (!inserted && it->second != layout->second) {
            return failure();
        }
    }
    return success();
}

FailureOr<std::string> VMILayoutRelationConstraintState::fingerprint() const
{
    SmallVector<size_t, mlir::pto::kValue8> entries;
    entries.reserve(assignedLayouts.size());
    for (const auto& [value, layout] : assignedLayouts) {
        if (!value || !layout) {
            return failure();
        }
        entries.push_back(static_cast<size_t>(llvm::hash_combine(value, layout)));
    }
    llvm::sort(entries);
    std::string result;
    llvm::raw_string_ostream stream(result);
    for (size_t entry : entries) {
        stream << entry << ';';
    }
    return stream.str();
}

} // namespace mlir::pto

namespace {

struct SolverState {
    SmallVector<llvm::SmallBitVector, mlir::pto::kValue8> domains;
};

struct FrontierEntry {
    VMILayoutPlan plan;
    VMILayoutPhysicalState physicalState;
    VMILayoutRelationConstraintState constraints;
    uint64_t materializationPositionScore = 0;
    DenseMap<unsigned, unsigned> selectedDecisionGroups;
};

static VMILayoutAttr getPortLayout(const VMILayoutOpRelation& relation, VMILayoutPortKind kind, unsigned index)
{
    for (const VMILayoutPortAssignment& port : relation.ports) {
        if (port.kind == kind && port.index == index) {
            return port.layout;
        }
    }
    return {};
}

static VMILayoutAttr getUseLayout(const VMILayoutOpRelation& relation, OpOperand& use)
{
    if (VMILayoutAttr layout = getPortLayout(relation, VMILayoutPortKind::Operand, use.getOperandNumber())) {
        return layout;
    }
    for (const VMILayoutRelationEndpoint& endpoint : relation.endpoints) {
        if (endpoint.use == &use) {
            return endpoint.layout;
        }
    }
    return {};
}

static VMILayoutAttr getResultLayout(const VMILayoutOpRelation& relation, OpResult result)
{
    if (VMILayoutAttr layout = getPortLayout(relation, VMILayoutPortKind::Result, result.getResultNumber())) {
        return layout;
    }
    for (const VMILayoutRelationEndpoint& endpoint : relation.endpoints) {
        if (!endpoint.use && endpoint.value == result) {
            return endpoint.layout;
        }
    }
    return {};
}

static bool isLayoutBearingType(Type type) { return isa<VMIVRegType, VMIMaskType>(type); }

static bool canMaterialize(Value value, VMILayoutAttr source, VMILayoutAttr target)
{
    if (!value || !source || !target) {
        return false;
    }
    if (source == target) {
        return true;
    }
    VMILayoutSupport support;
    if (auto type = dyn_cast<VMIVRegType>(value.getType())) {
        auto sourceType = VMIVRegType::get(type.getContext(), type.getElementCount(), type.getElementType(), source);
        auto targetType = VMIVRegType::get(type.getContext(), type.getElementCount(), type.getElementType(), target);
        return succeeded(support.getEnsureLayoutFact(sourceType, targetType));
    }
    if (auto type = dyn_cast<VMIMaskType>(value.getType())) {
        auto sourceType = VMIMaskType::get(type.getContext(), type.getElementCount(), type.getGranularity(), source);
        auto targetType = VMIMaskType::get(type.getContext(), type.getElementCount(), type.getGranularity(), target);
        return succeeded(support.getEnsureMaskLayoutFact(sourceType, targetType));
    }
    return false;
}

static VMILayoutAttr getBoundaryLayout(Value value)
{
    auto argument = dyn_cast<BlockArgument>(value);
    if (!argument || !isLayoutBearingType(value.getType())) {
        return {};
    }
    auto function = dyn_cast<func::FuncOp>(argument.getOwner()->getParentOp());
    if (!function || argument.getOwner() != &function.getBody().front()) {
        return {};
    }
    if (VMILayoutAttr explicitLayout = getVMIExplicitLayout(value.getType())) {
        return explicitLayout;
    }
    return VMILayoutAttr::getContiguous(value.getContext());
}

// A memory access and an element-type cast realize a layout change through
// their own lowering: the access carries a lane-strided layout in its
// distribution mode, and the cast rewrites every element anyway.  A lane-stride
// or a conversion that only such an operation consumes therefore costs nothing
// extra.  A layout cast is *not* in this set: an explicit ensure_layout has to
// move the lanes it converts.
static bool absorbsLayoutInOwnLowering(Operation* op)
{
    if (!op) {
        return false;
    }
    // Element-type conversions (extend, truncate,
    // float <-> integer) absorb their lane stride.
    if (isa<VMIExtFOp, VMIExtSIOp, VMIExtUIOp, VMITruncFOp, VMITruncIOp, VMIFPToSIOp, VMIFPToUIOp, VMISIToFPOp>(op)) {
        return true;
    }
    return isa<
        VMIBitcastOp, VMIVinterpretCastOp, VMICvtOp, VMILoadOp, VMIMaskedLoadOp, VMIDeinterleaveLoadOp, VMIGroupLoadOp,
        VMIGroupSlotLoadOp, VMIGroupBroadcastLoadOp, VMIStrideLoadOp, VMIExpandLoadOp, VMIvLoadOp, VMIStoreOp,
        VMIMaskedStoreOp, VMIInterleaveStoreOp, VMIGroupStoreOp, VMIStrideStoreOp, VMICompressStoreOp, VMIvStoreOp>(op);
}

[[maybe_unused]] static unsigned countMaterializations(const VMILayoutPlan& plan)
{
    unsigned count = 0;
    for (const auto& [operand, useLayout] : plan.useLayouts) {
        if (!operand) {
            continue;
        }
        auto valueLayout = plan.valueLayouts.find(operand->get());
        if (valueLayout != plan.valueLayouts.end() && valueLayout->second != useLayout) {
            ++count;
        }
    }
    return count;
}

static auto getScopeCostDimensions(const VMILayoutScopeCost& cost)
{
    return std::make_tuple(
        cost.total, cost.memoryTotal, cost.instructionTotal, cost.rearrangements, cost.merges, cost.memoryReads,
        cost.memoryWrites, cost.memorySetups, cost.semantics, cost.layoutRearrangements, cost.predicateSetups,
        cost.deinterleaves, cost.unpacks, cost.packs, cost.interleaves);
}

// Layer 3: how many lane-strided values a compute consumer actually has to
// carry.  Fewer lane-strided values is better, but only where the compute chain
// has to carry them: a lane-strided layout packs a wider carrier into fewer
// registers and is free on a load, a store, or an element-type cast, yet a plain
// compute op that receives it has to keep splitting it back out.  Counting the
// layouts that a memory access or a type cast already absorbs would contradict
// the per-operation layout preferences instead of refining them.
// Filtering criterion: a value counts only when it carries a lane_stride, its
// producer does not absorb that lane_stride in its own lowering, and at least
// one compute consumer sees it (a use whose owner does not absorb the layout
// either).  Values absorbed by their producer, and values no compute consumer
// sees, are excluded from this count.
static unsigned countComputeVisibleLaneStrideValues(const VMILayoutPlan& plan)
{
    unsigned count = 0;
    for (const auto& [value, layout] : plan.valueLayouts) {
        if (!layout || !layout.hasLaneStride()) {
            continue;
        }
        if (absorbsLayoutInOwnLowering(value.getDefiningOp())) {
            continue;
        }
        bool consumedByCompute = false;
        for (OpOperand& use : value.getUses()) {
            if (!absorbsLayoutInOwnLowering(use.getOwner())) {
                consumedByCompute = true;
                break;
            }
        }
        if (consumedByCompute) {
            ++count;
        }
    }
    return count;
}

// The lane-stride factor tie breaker: the stride factors of every
// lane-strided value in the plan, including the ones a memory access or a type
// cast absorbs. It only separates plans with equal physical and coupling
// costs, and then a smaller sum wins.
// Unfiltered criterion: unlike layer 2, nothing is dropped here.  Every value
// that carries a lane_stride contributes its factor, whether or not a producer
// absorbs it and whether or not a compute consumer sees it.
static unsigned sumLaneStrideFactors(const VMILayoutPlan& plan)
{
    unsigned weight = 0;
    for (const auto& [value, layout] : plan.valueLayouts) {
        (void)value;
        if (layout && layout.hasLaneStride()) {
            weight += layout.getLaneStride();
        }
    }
    return weight;
}

// The layout decision hierarchy, expressed as one chain that both the ordered
// search (solveOrdered) and the Pareto frontier (insertPareto) order entries
// through.  Returns a negative value when `lhs` is preferred over `rhs`, a
// positive value when `rhs` is preferred, and zero when the chain cannot
// separate them.
//  1. total physical rearrangements. All candidate relations use the same
//     physical graph; no cast-chain shape or pattern name receives priority.
//  2. physical memory actions.  Among equally cheap rearrangements, fewer
//     reads and writes wins; group_slot_load slots=8 reads one packet whereas
//     slots=1 reads each group separately.
//  3. data couplings - Merge + Interleave + Deinterleave actions.  A "vor"
//     merge, a "vintlv" interleave and a "vdintlv" deinterleave all join or
//     split data that a layout spreads over separate registers, so each counts
//     once; two plans that only pick a different coupling op tie here.
//  4. compute lane-strides - lane-strided values a compute operation has to
//     carry.  Loads, stores and type casts absorb their own lane-strides, so
//     only the ones a compute op must split back out are counted.
//  5. lane-stride weight - the sum of the lane strides of every lane-strided
//     value, absorbed ones included.  A wider stride packs more elements into
//     one carrier and splits the stream more finely, so lane_stride = 4 costs
//     more than = 2; fewer wins.
//  6. materialization position - sum of the topological positions of the
//     plan's conversions; materializing later is the deterministic finish.
static int compareFrontierEntries(const FrontierEntry& lhs, const FrontierEntry& rhs)
{
    VMILayoutScopeCost lhsCost = getVMILayoutPhysicalCost(lhs.physicalState);
    VMILayoutScopeCost rhsCost = getVMILayoutPhysicalCost(rhs.physicalState);
    int physicalOrder = compareVMILayoutScopeCosts(lhsCost, rhsCost);
    if (physicalOrder != 0) {
        return physicalOrder;
    }
    unsigned lhsComputeVisibleLaneStrides = countComputeVisibleLaneStrideValues(lhs.plan);
    unsigned rhsComputeVisibleLaneStrides = countComputeVisibleLaneStrideValues(rhs.plan);
    if (lhsComputeVisibleLaneStrides != rhsComputeVisibleLaneStrides) {
        return lhsComputeVisibleLaneStrides < rhsComputeVisibleLaneStrides ? -1 : 1;
    }
    unsigned lhsLaneStrideFactorSum = sumLaneStrideFactors(lhs.plan);
    unsigned rhsLaneStrideFactorSum = sumLaneStrideFactors(rhs.plan);
    if (lhsLaneStrideFactorSum != rhsLaneStrideFactorSum) {
        return lhsLaneStrideFactorSum < rhsLaneStrideFactorSum ? -1 : 1;
    }
    if (lhs.materializationPositionScore != rhs.materializationPositionScore) {
        return lhs.materializationPositionScore > rhs.materializationPositionScore ? -1 : 1;
    }
    return 0;
}

class VMILayoutConflictSolver {
public:
    VMILayoutConflictSolver(
        ArrayRef<VMILayoutSolverOp> ops, const VMILayoutConflictSolverOptions& options, std::string* reason)
        : ops(ops), options(options), reason(reason)
    {
        for (auto [index, op] : llvm::enumerate(ops)) {
            opIndices[op.op] = index;
        }
        opDecisionGroups.assign(ops.size(), -1);
        auto components = getVMILayoutDecisionComponents(ops);
        initializeDecisionGroups(components);
        initialConstraints = VMILayoutRelationConstraintState(options.equalityConstraints, options.fixedAssignments);
    }

    bool groupIsConnected(const VMILayoutDecisionGroup& group, ArrayRef<unsigned> components) const
    {
        unsigned firstOp = group.opIndices.front();
        return firstOp < ops.size() && llvm::all_of(group.opIndices, [&](unsigned opIndex) {
                   return opIndex < ops.size() && components[opIndex] == components[firstOp];
               });
    }

    void initializeDecisionGroups(ArrayRef<unsigned> components)
    {
        for (auto [groupIndex, group] : llvm::enumerate(options.decisionGroups)) {
            if (group.opIndices.size() != group.memberRelationIndices.size() || group.opIndices.empty()) {
                continue;
            }
            if (!groupIsConnected(group, components)) {
                continue;
            }
            bool valid = true;
            for (auto indexedOp : llvm::enumerate(group.opIndices)) {
                const unsigned member = indexedOp.index();
                const unsigned opIndex = indexedOp.value();
                if (opIndex >= ops.size() || opDecisionGroups[opIndex] != -1 ||
                    group.memberRelationIndices[member].empty() ||
                    group.memberRelationIndices[member].size() != group.memberRelationIndices.front().size() ||
                    llvm::any_of(group.memberRelationIndices[member], [this, opIndex](unsigned relationIndex) {
                        return relationIndex >= this->ops[opIndex].relations.size();
                    })) {
                    valid = false;
                    break;
                }
                opDecisionGroups[opIndex] = groupIndex;
            }
            if (!valid) {
                for (unsigned opIndex : group.opIndices) {
                    if (opIndex < ops.size() && opDecisionGroups[opIndex] == static_cast<int>(groupIndex)) {
                        opDecisionGroups[opIndex] = -1;
                    }
                }
            }
        }
    }

    FailureOr<VMILayoutPlan> solve()
    {
        if (!hasValidInput()) {
            return failure();
        }
        if (useVMILayoutBranchAndBoundSolver()) {
            return solveVMILayoutBranchAndBoundComponent(ops, options, opDecisionGroups, reason);
        }
        SolverState state;
        for (const VMILayoutSolverOp& op : ops) {
            state.domains.emplace_back(op.relations.size(), true);
        }
        if (!propagate(state)) {
            return failure();
        }
        auto order = getTopologicalOrder();
        if (failed(order)) {
            return failure();
        }
        topologicalPositions.assign(ops.size(), 0);
        for (auto [position, opIndex] : llvm::enumerate(*order)) {
            topologicalPositions[opIndex] = position;
        }
        // Both searches retain mainline's shared decision-group choices. The
        // exact pass also preserves pending group choices when merging states;
        // the pilot supplies a legal cost upper bound for that grouped domain.
        transitions = 0;
        costUpperBound.reset();
        std::optional<FrontierEntry> pilotEntry;
        SearchFailure pilotFailure = SearchFailure::ContractViolation;
        auto pilot = solveOrdered(state, *order, false, pilotFailure, &pilotEntry);
        if (succeeded(pilot)) {
            auto pilotCost = evaluateFullPlanCost(*pilot);
            if (succeeded(pilotCost)) {
                costUpperBound = static_cast<uint64_t>(pilotCost->total);
            }
        }
        transitions = 0;
        SearchFailure exactFailure = SearchFailure::ContractViolation;
        auto exact = solveOrdered(state, *order, true, exactFailure);
        if (succeeded(exact)) {
            return exact;
        }
        return validatedPilotFallback(exactFailure, succeeded(pilot), pilotEntry);
    }

private:
    enum class SearchFailure {
        None,
        TransitionBudgetExhausted,
        FrontierBudgetExhausted,
        ContractViolation,
    };

    FailureOr<VMILayoutPlan> validatedPilotFallback(
        SearchFailure exactFailure, bool pilotSucceeded, const std::optional<FrontierEntry>& pilotEntry)
    {
        // The pilot is only a fallback when the exact pass stopped because a
        // bounded-search limit was reached.  A contract, cost-consistency or
        // constraint-materialization failure means the exact pass found a genuine
        // invariant violation; returning the pilot there would hide it.
        if (!isBudgetExhaustion(exactFailure) || !pilotSucceeded || !pilotEntry) {
            if (reason && isBudgetExhaustion(exactFailure)) {
                const bool transition = exactFailure == SearchFailure::TransitionBudgetExhausted;
                *reason = std::string("VMI layout search ") + (transition ? "transition" : "frontier") +
                          " budget exhausted (limit=" +
                          std::to_string(transition ? options.maxTransitions : options.maxFrontierEntries) + ")";
            }
            return failure();
        }
        // The pilot entry already passed final validation before it was returned.
        // Re-run the same full-cost/physical-state consistency check and the
        // constraint materialization on a fresh plan so the fallback carries the
        // same proof as an exact result.
        VMILayoutPlan fallback;
        if (failed(validateFinalPlan(*pilotEntry, fallback))) {
            return failure();
        }
        LLVM_DEBUG(
            llvm::dbgs() << "layout exact search exhausted its "
                         << (exactFailure == SearchFailure::TransitionBudgetExhausted ? "transition" : "frontier")
                         << " budget; returning the validated pilot plan\n");
        return fallback;
    }

    static bool isBudgetExhaustion(SearchFailure failure)
    {
        return failure == SearchFailure::TransitionBudgetExhausted || failure == SearchFailure::FrontierBudgetExhausted;
    }

    LogicalResult validateFinalPlan(const FrontierEntry& entry, VMILayoutPlan& result) const
    {
        auto fullCost = evaluateFullPlanCost(entry.plan);
        if (failed(fullCost) || getScopeCostDimensions(*fullCost) !=
                                    getScopeCostDimensions(getVMILayoutPhysicalCost(entry.physicalState))) {
            return failure();
        }
        result = entry.plan;
        return entry.constraints.materialize(result);
    }

    static LogicalResult collectRelationRequests(
        const VMILayoutOpRelation& future, llvm::function_ref<void(OpOperand*, VMILayoutAttr)> rememberRequest)
    {
        for (const auto& port : future.ports) {
            if (port.kind == VMILayoutPortKind::Operand) {
                if (!future.op || port.index >= future.op->getNumOperands()) {
                    return failure();
                }
                rememberRequest(&future.op->getOpOperand(port.index), port.layout);
            }
        }
        for (const auto& endpoint : future.endpoints) {
            if (endpoint.use) {
                rememberRequest(endpoint.use, endpoint.layout);
            }
        }
        return success();
    }

    LogicalResult collectFutureRequests(
        const SolverState& state, ArrayRef<unsigned> order, SmallVectorImpl<Operation*>& remainingOps,
        SmallVectorImpl<VMILayoutFutureOperandRequest>& requests) const
    {
        DenseMap<OpOperand*, SmallVector<VMILayoutAttr>> seenRequests;
        auto rememberRequest = [&](OpOperand* use, VMILayoutAttr layout) {
            auto& layouts = seenRequests[use];
            if (!llvm::is_contained(layouts, layout)) {
                layouts.push_back(layout);
                requests.push_back({use, layout});
            }
        };
        for (unsigned remaining : order) {
            remainingOps.push_back(ops[remaining].op);
            const auto& futureDomain = state.domains[remaining];
            for (int index = futureDomain.find_first(); index >= 0; index = futureDomain.find_next(index)) {
                const auto& future = ops[remaining].relations[index];
                if (failed(collectRelationRequests(future, rememberRequest))) {
                    return failure();
                }
            }
        }
        return success();
    }

    FailureOr<VMILayoutPlan> selectFinalPlan(
        ArrayRef<FrontierEntry> frontier, SearchFailure& failureKind, std::optional<FrontierEntry>* finalEntry) const
    {
        if (frontier.empty()) {
            return failure();
        }
        const FrontierEntry* best = &frontier.front();
        for (const FrontierEntry& candidate : llvm::drop_begin(frontier)) {
            int comparison = compareFrontierEntries(candidate, *best);
            if (comparison < 0) {
                best = &candidate;
            }
        }
        VMILayoutPlan result;
        if (failed(validateFinalPlan(*best, result))) {
            return failure();
        }
        failureKind = SearchFailure::None;
        if (finalEntry) {
            *finalEntry = *best;
        }
        return result;
    }

    FailureOr<VMILayoutPlan> solveOrdered(
        const SolverState& state, ArrayRef<unsigned> order, bool preservePendingDecisionGroups,
        SearchFailure& failureKind, std::optional<FrontierEntry>* finalEntry = nullptr)
    {
        failureKind = SearchFailure::ContractViolation;
        pendingBudgetFailure = SearchFailure::None;
        SmallVector<FrontierEntry, mlir::pto::kValue8> frontier;
        frontier.emplace_back();
        frontier.back().constraints = initialConstraints;
        if (failed(frontier.back().constraints.materialize(frontier.back().plan))) {
            return failure();
        }
        for (auto [position, opIndex] : llvm::enumerate(order)) {
            SmallVector<Operation*, mlir::pto::kValue16> remainingOps;
            SmallVector<VMILayoutFutureOperandRequest> requests;
            if (failed(collectFutureRequests(state, order.drop_front(position + 1), remainingOps, requests))) {
                return failure();
            }
            auto next = extend(
                frontier, opIndex, state.domains[opIndex], remainingOps, requests, preservePendingDecisionGroups);
            if (failed(next)) {
                if (pendingBudgetFailure != SearchFailure::None) {
                    failureKind = pendingBudgetFailure;
                }
                LLVM_DEBUG(
                    llvm::dbgs() << "layout frontier failed at " << ops[opIndex].op->getName()
                                 << " transitions=" << transitions << "\n");
                return failure();
            }
            frontier = std::move(*next);
            LLVM_DEBUG(
                llvm::dbgs() << "layout frontier " << ops[opIndex].op->getName() << " entries=" << frontier.size()
                             << " transitions=" << transitions << "\n");
        }
        return selectFinalPlan(frontier, failureKind, finalEntry);
    }

    static bool hasValidRelation(const VMILayoutSolverOp& solverOp, const VMILayoutOpRelation& relation)
    {
        if (relation.op != solverOp.op || (relation.ports.empty() && relation.endpoints.empty())) {
            return false;
        }
        if (relation.ports.empty() && !relation.endpoints.empty()) {
            return true;
        }
        llvm::SmallBitVector operandPorts(solverOp.op->getNumOperands());
        llvm::SmallBitVector resultPorts(solverOp.op->getNumResults());
        for (const VMILayoutPortAssignment& port : relation.ports) {
            llvm::SmallBitVector* ports = nullptr;
            switch (port.kind) {
                case VMILayoutPortKind::Operand:
                    ports = &operandPorts;
                    break;
                case VMILayoutPortKind::Result:
                    ports = &resultPorts;
                    break;
            }
            if (!ports || !port.layout || port.index >= ports->size() || (*ports)[port.index]) {
                return false;
            }
            ports->set(port.index);
        }
        // Every layout-bearing SSA port must participate in the relation.
        // Allowing an omitted port would turn an operation relation into an
        // under-constrained candidate and could make the solver select a plan
        // that the applier cannot validate.
        for (unsigned index = 0; index < solverOp.op->getNumOperands(); ++index) {
            if (isLayoutBearingType(solverOp.op->getOperand(index).getType()) && !operandPorts[index]) {
                return false;
            }
        }
        for (unsigned index = 0; index < solverOp.op->getNumResults(); ++index) {
            if (isLayoutBearingType(solverOp.op->getResult(index).getType()) && !resultPorts[index]) {
                return false;
            }
        }
        return true;
    }

    bool hasValidInput() const
    {
        if (!initialConstraints.isValid() || opIndices.size() != ops.size()) {
            return false;
        }
        for (const VMILayoutSolverOp& solverOp : ops) {
            if (!solverOp.op || solverOp.relations.empty()) {
                return false;
            }
            for (const VMILayoutOpRelation& relation : solverOp.relations) {
                if (!hasValidRelation(solverOp, relation)) {
                    return false;
                }
            }
        }
        return true;
    }

    bool resultHasSupport(Operation* op, const VMILayoutPortAssignment& port, const SolverState& state) const
    {
        Value result = op->getResult(port.index);
        // An explicit SSA result layout is a boundary contract, not a demand
        // that the defining op itself produce it.  A representation-only
        // producer may keep the relation's natural layout if an independent
        // ensure_layout can restore the annotated form at the observing uses.
        // The cost model (VMILayoutCostModel::buildOperand) prices that
        // conversion when it builds the consuming relation; the use loop
        // below only checks that each consumer can materialize it.  Memory and
        // structural producers keep the hard pin because their result layout
        // selects the physical access/transfer shape.
        if (VMILayoutAttr explicitLayout = getVMIExplicitLayout(result.getType());
            explicitLayout && explicitLayout != port.layout) {
            bool normalizable = isVMILayoutRepresentationOp(op) && canMaterialize(result, port.layout, explicitLayout);
            if (!normalizable) {
                return false;
            }
        }
        for (OpOperand& use : result.getUses()) {
            auto consumerIt = opIndices.find(use.getOwner());
            if (consumerIt == opIndices.end()) {
                continue;
            }
            unsigned consumerIndex = consumerIt->second;
            bool supported = false;
            for (int candidate = state.domains[consumerIndex].find_first(); candidate >= 0;
                 candidate = state.domains[consumerIndex].find_next(candidate)) {
                VMILayoutAttr targetLayout = getUseLayout(ops[consumerIndex].relations[candidate], use);
                supported |= canMaterialize(result, port.layout, targetLayout);
            }
            if (!supported) {
                return false;
            }
        }
        return true;
    }

    bool relationHasSupport(unsigned opIndex, unsigned relationIndex, const SolverState& state) const
    {
        const VMILayoutOpRelation& relation = ops[opIndex].relations[relationIndex];
        Operation* op = relation.op;
        for (const VMILayoutPortAssignment& port : relation.ports) {
            if (port.kind == VMILayoutPortKind::Result) {
                if (!resultHasSupport(op, port, state)) {
                    return false;
                }
                continue;
            }
            Value source = op->getOperand(port.index);
            Operation* producer = source.getDefiningOp();
            auto producerIt = opIndices.find(producer);
            if (producerIt == opIndices.end()) {
                VMILayoutAttr explicitLayout = getBoundaryLayout(source);
                if (auto type = dyn_cast<VMIVRegType>(source.getType())) {
                    if (type.getLayoutAttr()) {
                        explicitLayout = type.getLayoutAttr();
                    }
                } else if (auto type = dyn_cast<VMIMaskType>(source.getType())) {
                    if (type.getLayoutAttr()) {
                        explicitLayout = type.getLayoutAttr();
                    }
                }
                if (explicitLayout && !canMaterialize(source, explicitLayout, port.layout)) {
                    return false;
                }
                continue;
            }
            unsigned producerIndex = producerIt->second;
            bool supported = false;
            for (int candidate = state.domains[producerIndex].find_first(); candidate >= 0;
                 candidate = state.domains[producerIndex].find_next(candidate)) {
                VMILayoutAttr sourceLayout =
                    getResultLayout(ops[producerIndex].relations[candidate], cast<OpResult>(source));
                supported |= canMaterialize(source, sourceLayout, port.layout);
            }
            if (!supported) {
                return false;
            }
        }
        return true;
    }

    bool propagate(SolverState& state) const
    {
        bool changed;
        do {
            changed = false;
            for (auto [opIndex, domain] : llvm::enumerate(state.domains)) {
                for (int relation = domain.find_first(); relation >= 0; relation = domain.find_next(relation)) {
                    if (relationHasSupport(opIndex, relation, state)) {
                        continue;
                    }
                    domain.reset(relation);
                    changed = true;
                }
                if (domain.none()) {
                    return false;
                }
            }
        } while (changed);
        return true;
    }

    using DependencyLists = SmallVector<SmallVector<unsigned, mlir::pto::kValue4>, mlir::pto::kValue16>;

    void collectDependencies(DependencyLists& predecessors, DependencyLists& successors) const
    {
        auto addDependency = [&](unsigned producer, unsigned consumer) {
            if (producer == consumer || llvm::is_contained(successors[producer], consumer)) {
                return;
            }
            successors[producer].push_back(consumer);
            predecessors[consumer].push_back(producer);
        };
        for (auto [consumerIndex, solverOp] : llvm::enumerate(ops)) {
            SmallPtrSet<Operation*, mlir::pto::kValue4> producers;
            for (Value operand : solverOp.op->getOperands()) {
                Operation* producer = operand.getDefiningOp();
                auto producerIt = opIndices.find(producer);
                if (producerIt == opIndices.end() || !producers.insert(producer).second) {
                    continue;
                }
                addDependency(producerIt->second, consumerIndex);
            }
        }
        DominanceInfo dominance;
        for (const VMILayoutEqualityConstraint& equality : options.equalityConstraints) {
            Operation* producer = equality.source.getDefiningOp();
            auto producerIt = opIndices.find(producer);
            if (producerIt == opIndices.end()) {
                continue;
            }
            auto argument = dyn_cast<BlockArgument>(equality.destination);
            if (argument && argument.getOwner()->getParent() == producer->getParentRegion() &&
                dominance.dominates(argument.getOwner(), producer->getBlock())) {
                // A backedge transports the value into the next iteration. Keep its
                // layout equality, but do not create a same-iteration dependency.
                continue;
            }
            for (Operation* consumer : equality.destination.getUsers()) {
                auto consumerIt = opIndices.find(consumer);
                if (consumerIt != opIndices.end()) {
                    addDependency(producerIt->second, consumerIt->second);
                }
            }
        }
    }

    FailureOr<SmallVector<unsigned, mlir::pto::kValue16>> getDependencyDepths(
        const DependencyLists& predecessors, const DependencyLists& successors) const
    {
        SmallVector<unsigned, mlir::pto::kValue16> indegree(ops.size());
        for (auto [index, preds] : llvm::enumerate(predecessors)) {
            indegree[index] = preds.size();
        }
        SmallVector<unsigned, mlir::pto::kValue16> ready;
        for (auto [index, degree] : llvm::enumerate(indegree)) {
            if (degree == 0) {
                ready.push_back(index);
            }
        }
        SmallVector<unsigned, mlir::pto::kValue16> topo;
        topo.reserve(ops.size());
        while (!ready.empty()) {
            unsigned current = ready.pop_back_val();
            topo.push_back(current);
            for (unsigned successor : successors[current]) {
                if (--indegree[successor] == 0) {
                    ready.push_back(successor);
                }
            }
        }
        if (topo.size() != ops.size()) {
            return failure();
        }
        SmallVector<unsigned, mlir::pto::kValue16> depth(ops.size(), 0);
        for (unsigned current : topo) {
            for (unsigned successor : successors[current]) {
                depth[successor] = std::max(depth[successor], depth[current] + 1);
            }
        }
        return depth;
    }

    void deferIsolatedRoots(
        DependencyLists& predecessors, const DependencyLists& successors, ArrayRef<unsigned> depth) const
    {
        // A single-use source operation that feeds only this consumer is a pure
        // independent root: starting its live layout before the other producer
        // cones would multiply the frontier until this consumer is reached.
        // Defer such an isolated root behind a cone that has its own dependencies
        // (for example the second load in front of a reduce/broadcast chain), but
        // leave every other predecessor order untouched.  This is a structural
        // rule: no operation name is inspected, and every operation and candidate
        // relation is still visited in a valid topological order.
        auto isIsolatedRoot = [&](unsigned index) {
            return predecessors[index].empty() && successors[index].size() == 1;
        };
        for (unsigned consumerIndex = 0; consumerIndex < predecessors.size(); ++consumerIndex) {
            // Multi-result consumers couple their result layouts; revisiting their
            // inputs would perturb an already-good order without removing an
            // independent frontier multiplier.
            if (ops[consumerIndex].op->getNumResults() != 1) {
                continue;
            }
            auto& preds = predecessors[consumerIndex];
            bool hasDeferredRoot = false;
            bool hasDependentOther = false;
            for (unsigned pred : preds) {
                if (isIsolatedRoot(pred)) {
                    hasDeferredRoot = true;
                } else if (!predecessors[pred].empty()) {
                    hasDependentOther = true;
                }
            }
            if (hasDeferredRoot && hasDependentOther) {
                llvm::stable_sort(preds, [&](unsigned lhs, unsigned rhs) {
                    bool lhsRoot = isIsolatedRoot(lhs);
                    bool rhsRoot = isIsolatedRoot(rhs);
                    if (lhsRoot != rhsRoot) {
                        return !lhsRoot;
                    }
                    return depth[lhs] > depth[rhs];
                });
            }
        }
    }

    FailureOr<SmallVector<unsigned, mlir::pto::kValue16>> visitDependencies(
        const DependencyLists& predecessors, const DependencyLists& successors) const
    {
        enum class VisitState { Unvisited, Active, Finished };
        SmallVector<unsigned, mlir::pto::kValue16> order;
        SmallVector<VisitState, mlir::pto::kValue16> states(ops.size(), VisitState::Unvisited);
        auto visit = [&](unsigned root) {
            if (states[root] == VisitState::Finished) {
                return success();
            }
            SmallVector<std::pair<unsigned, unsigned>, mlir::pto::kValue16> stack;
            states[root] = VisitState::Active;
            stack.emplace_back(root, 0);
            while (!stack.empty()) {
                auto& [current, nextPredecessor] = stack.back();
                if (nextPredecessor < predecessors[current].size()) {
                    unsigned predecessor = predecessors[current][nextPredecessor++];
                    if (states[predecessor] == VisitState::Active) {
                        return failure();
                    }
                    if (states[predecessor] == VisitState::Unvisited) {
                        states[predecessor] = VisitState::Active;
                        stack.emplace_back(predecessor, 0);
                    }
                    continue;
                }
                states[current] = VisitState::Finished;
                order.push_back(current);
                stack.pop_back();
            }
            return success();
        };
        // Traverse backwards from consumers so each producer cone is closed by its
        // relation factor before unrelated roots multiply the live frontier.
        for (unsigned index = 0; index < ops.size(); ++index) {
            if (successors[index].empty() && failed(visit(index))) {
                return failure();
            }
        }
        for (unsigned index = 0; index < ops.size(); ++index) {
            if (failed(visit(index))) {
                return failure();
            }
        }
        if (order.size() != ops.size()) {
            return failure();
        }
        return order;
    }

    FailureOr<SmallVector<unsigned, mlir::pto::kValue16>> getTopologicalOrder() const
    {
        DependencyLists predecessors(ops.size());
        DependencyLists successors(ops.size());
        collectDependencies(predecessors, successors);
        auto depth = getDependencyDepths(predecessors, successors);
        if (failed(depth)) {
            return failure();
        }
        deferIsolatedRoots(predecessors, successors, *depth);
        return visitDependencies(predecessors, successors);
    }

    static LogicalResult addRelationToPlan(
        const VMILayoutOpRelation& relation, unsigned relationIndex, VMILayoutPlan& plan)
    {
        if (!relation.op) {
            return failure();
        }
        for (const VMILayoutPortAssignment& port : relation.ports) {
            if (!port.layout) {
                return failure();
            }
            if (port.kind == VMILayoutPortKind::Operand) {
                if (port.index >= relation.op->getNumOperands()) {
                    return failure();
                }
                plan.useLayouts[&relation.op->getOpOperand(port.index)] = port.layout;
                Value source = relation.op->getOperand(port.index);
                if (VMILayoutAttr boundary = getBoundaryLayout(source)) {
                    plan.valueLayouts.try_emplace(source, boundary);
                }
            } else {
                if (port.index >= relation.op->getNumResults()) {
                    return failure();
                }
                plan.valueLayouts[relation.op->getResult(port.index)] = port.layout;
            }
        }
        for (const VMILayoutRelationEndpoint& endpoint : relation.endpoints) {
            if (!endpoint.value || !endpoint.layout) {
                return failure();
            }
            if (endpoint.use) {
                plan.useLayouts[endpoint.use] = endpoint.layout;
            } else {
                plan.valueLayouts[endpoint.value] = endpoint.layout;
            }
        }
        plan.selectedRelations[relation.op] = relationIndex;
        if ((relation.patternId == UINT32_MAX)) {
            plan.selectedPatterns.erase(relation.op);
        } else {
            plan.selectedPatterns[relation.op] = relation.patternId;
        }
        return success();
    }

    static bool isInstructionFreeConversion(Value value, VMILayoutAttr source, VMILayoutAttr target)
    {
        if (auto type = dyn_cast<VMIVRegType>(value.getType())) {
            auto sourceType =
                VMIVRegType::get(type.getContext(), type.getElementCount(), type.getElementType(), source);
            auto targetType =
                VMIVRegType::get(type.getContext(), type.getElementCount(), type.getElementType(), target);
            auto pattern = findVMIPATDataConversionPattern(sourceType, targetType);
            return succeeded(pattern) && *pattern && (*pattern)->instructionTotal == 0;
        }
        if (auto type = dyn_cast<VMIMaskType>(value.getType())) {
            auto sourceType =
                VMIMaskType::get(type.getContext(), type.getElementCount(), type.getGranularity(), source);
            auto targetType =
                VMIMaskType::get(type.getContext(), type.getElementCount(), type.getGranularity(), target);
            auto pattern = findVMIPATMaskConversionPattern("pto.vmi.ensure_mask_layout", sourceType, targetType);
            return succeeded(pattern) && *pattern && (*pattern)->instructionTotal == 0;
        }
        return false;
    }

    uint64_t getMaterializationPositionScore(const VMILayoutPlan& plan) const
    {
        uint64_t score = 0;
        for (const auto& [operand, useLayout] : plan.useLayouts) {
            if (!operand) {
                continue;
            }
            auto valueLayout = plan.valueLayouts.find(operand->get());
            if (valueLayout == plan.valueLayouts.end() || valueLayout->second == useLayout) {
                continue;
            }
            // Prefer later placement only when a conversion emits instructions.
            // Different layout names can describe the same physical live lanes;
            // rewarding those aliases would bias otherwise equal compute choices.
            if (isInstructionFreeConversion(operand->get(), valueLayout->second, useLayout)) {
                continue;
            }
            auto opIndex = opIndices.find(operand->getOwner());
            if (opIndex != opIndices.end()) {
                uint64_t position = topologicalPositions[opIndex->second];
                if (position > std::numeric_limits<uint64_t>::max() - score) {
                    return std::numeric_limits<uint64_t>::max();
                }
                score += position;
            }
        }
        return score;
    }

    std::string getDecisionContinuationKey(const FrontierEntry& entry, const llvm::SmallBitVector& liveGroups) const
    {
        std::string key;
        llvm::raw_string_ostream stream(key);
        for (unsigned groupIndex = 0; groupIndex < options.decisionGroups.size(); ++groupIndex) {
            auto selected = entry.selectedDecisionGroups.find(groupIndex);
            if (selected == entry.selectedDecisionGroups.end()) {
                continue;
            }
            if (liveGroups.test(groupIndex)) {
                stream << groupIndex << '=' << selected->second << ';';
            }
        }
        return key;
    }

    static void insertPareto(
        FrontierEntry candidate, StringRef key, llvm::StringMap<SmallVector<FrontierEntry, mlir::pto::kValue2>>& groups)
    {
        auto& entries = groups[key];
        for (const FrontierEntry& entry : entries) {
            int comparison = compareFrontierEntries(entry, candidate);
            if (comparison <= 0) {
                return;
            }
        }
        llvm::erase_if(
            entries, [&](const FrontierEntry& entry) { return compareFrontierEntries(candidate, entry) <= 0; });
        entries.push_back(std::move(candidate));
    }

    llvm::SmallBitVector getLiveDecisionGroups(
        ArrayRef<Operation*> remainingOps, bool preservePendingDecisionGroups) const
    {
        llvm::SmallBitVector liveDecisionGroups(options.decisionGroups.size());
        if (preservePendingDecisionGroups) {
            for (Operation* remainingOp : remainingOps) {
                auto opIndexIt = opIndices.find(remainingOp);
                if (opIndexIt == opIndices.end()) {
                    continue;
                }
                int groupIndex = opDecisionGroups[opIndexIt->second];
                if (groupIndex >= 0) {
                    liveDecisionGroups.set(static_cast<unsigned>(groupIndex));
                }
            }
        }
        return liveDecisionGroups;
    }

    SmallVector<unsigned, mlir::pto::kValue4> getRelationCandidates(
        const FrontierEntry& entry, const llvm::SmallBitVector& domain, unsigned groupIndex, int memberIndex) const
    {
        SmallVector<unsigned, mlir::pto::kValue4> candidates;
        if (memberIndex >= 0 && entry.selectedDecisionGroups.count(groupIndex)) {
            unsigned selected = entry.selectedDecisionGroups.lookup(groupIndex);
            if (selected < options.decisionGroups[groupIndex].memberRelationIndices[memberIndex].size()) {
                unsigned mapped = options.decisionGroups[groupIndex].memberRelationIndices[memberIndex][selected];
                if (domain.test(mapped)) {
                    candidates.push_back(mapped);
                }
            }
        } else if (memberIndex >= 0) {
            for (unsigned selected = 0;
                 selected < options.decisionGroups[groupIndex].memberRelationIndices[memberIndex].size(); ++selected) {
                unsigned mapped = options.decisionGroups[groupIndex].memberRelationIndices[memberIndex][selected];
                if (domain.test(mapped)) {
                    candidates.push_back(mapped);
                }
            }
        } else {
            for (int relationIndex = domain.find_first(); relationIndex >= 0;
                 relationIndex = domain.find_next(relationIndex)) {
                candidates.push_back(static_cast<unsigned>(relationIndex));
            }
        }
        return candidates;
    }

    FailureOr<SmallVector<FrontierEntry, mlir::pto::kValue8>> gatherFrontierGroups(
        llvm::StringMap<SmallVector<FrontierEntry, mlir::pto::kValue2>>& groups, ArrayRef<std::string> groupOrder,
        bool preservePendingDecisionGroups)
    {
        SmallVector<FrontierEntry, mlir::pto::kValue8> result;
        for (const std::string& key : groupOrder) {
            auto group = groups.find(key);
            if (group == groups.end()) {
                return failure();
            }
            result.append(std::make_move_iterator(group->second.begin()), std::make_move_iterator(group->second.end()));
            constexpr unsigned pilotFrontierLimit = 32;
            const unsigned frontierLimit = preservePendingDecisionGroups ?
                                               options.maxFrontierEntries :
                                               std::min(options.maxFrontierEntries, pilotFrontierLimit);
            if (result.size() > frontierLimit) {
                if (preservePendingDecisionGroups) {
                    pendingBudgetFailure = SearchFailure::FrontierBudgetExhausted;
                    return failure();
                }
                // The pilot only supplies a legal upper-bound witness. Pruning its
                // frontier does not constrain the exact pass's candidate domain.
                llvm::stable_sort(result, [](const FrontierEntry& lhs, const FrontierEntry& rhs) {
                    return compareFrontierEntries(lhs, rhs) < 0;
                });
                result.resize(frontierLimit);
            }
        }
        return result;
    }

    FailureOr<std::optional<FrontierEntry>> buildFrontierCandidate(
        const FrontierEntry& entry, unsigned opIndex, unsigned relationIndex, unsigned groupIndex, int memberIndex)
    {
        const VMILayoutOpRelation& relation = ops[opIndex].relations[relationIndex];
        FrontierEntry candidate = entry;
        if (memberIndex >= 0 && !candidate.selectedDecisionGroups.count(groupIndex)) {
            unsigned selected = 0;
            const auto& memberRelations = options.decisionGroups[groupIndex].memberRelationIndices[memberIndex];
            while (selected < memberRelations.size() && memberRelations[selected] != relationIndex) {
                ++selected;
            }
            if (selected == options.decisionGroups[groupIndex].memberRelationIndices[memberIndex].size()) {
                return std::optional<FrontierEntry>{};
            }
            candidate.selectedDecisionGroups[groupIndex] = selected;
        }
        if (failed(addRelationToPlan(relation, relationIndex, candidate.plan))) {
            return failure();
        }
        if (failed(candidate.constraints.accept(relation, candidate.plan))) {
            return std::optional<FrontierEntry>{};
        }
        // Keep the partial plan consistent with structural equality classes
        // before evaluating its physical cost.  Otherwise block arguments and
        // region-carried values appear as unconstrained fresh inputs until the
        // final plan is materialized, hiding conversions at structural edges.
        if (failed(candidate.constraints.materialize(candidate.plan))) {
            return std::optional<FrontierEntry>{};
        }
        candidate.materializationPositionScore = getMaterializationPositionScore(candidate.plan);
        auto physicalState = appendVMILayoutPhysicalRelation(entry.physicalState, relation, candidate.plan);
        if (failed(physicalState)) {
            return std::optional<FrontierEntry>{};
        }
        candidate.physicalState = std::move(*physicalState);
        if (costUpperBound &&
            static_cast<uint64_t>(getVMILayoutPhysicalCost(candidate.physicalState).total) > *costUpperBound) {
            return std::optional<FrontierEntry>{};
        }
        return std::optional<FrontierEntry>{std::move(candidate)};
    }

    LogicalResult mergeFrontierCandidate(
        FrontierEntry candidate, ArrayRef<Operation*> remainingOps, ArrayRef<VMILayoutFutureOperandRequest> requests,
        bool preservePendingDecisionGroups, const llvm::SmallBitVector& liveDecisionGroups,
        llvm::StringMap<SmallVector<FrontierEntry, mlir::pto::kValue2>>& groups,
        SmallVectorImpl<std::string>& groupOrder)
    {
        auto key = getVMILayoutContinuationKey(candidate.physicalState, remainingOps, requests);
        // A key-size limit disables merging; it does not make a legal
        // physical candidate infeasible. Keep this branch in its own group.
        if (failed(key)) {
            key = std::string("unmerged=") + std::to_string(groupOrder.size());
        }
        auto constraintKey = candidate.constraints.fingerprint();
        if (failed(constraintKey)) {
            return failure();
        }
        std::string combinedKey = *key;
        if (preservePendingDecisionGroups) {
            combinedKey += "|decisions=" + getDecisionContinuationKey(candidate, liveDecisionGroups);
        }
        combinedKey += "|constraints=" + *constraintKey;
        if (!groups.contains(combinedKey)) {
            groupOrder.push_back(combinedKey);
        }
        insertPareto(std::move(candidate), combinedKey, groups);
        return success();
    }

    unsigned getStageBudget(size_t remainingCount, bool isPilot) const
    {
        // The pilot exists only to produce one legal upper-bound witness; the
        // exact pass keeps the full grouped candidate domain.  A single stage can expose
        // thousands of generated relations (for example a one-lane broadcast),
        // and expanding every frontier entry before pruning spends the whole
        // global transition budget before the later stages are reached.  Give
        // each pilot stage a fair share of the remaining budget, and stop a stage
        // before spending its next transition once at least one valid next state
        // exists and its share is used.  Checking before the transition, not only
        // after a successful insertion, also covers the case where an early
        // candidate is valid and a long suffix of later candidates is invalid:
        // the suffix cannot bypass the stage boundary and consume the global
        // budget.  The strict global limit remains the final guard.  This never
        // removes a candidate from the exact pass and never prefers an operation
        // ID or geometry: the stage order is the existing structural order.
        const unsigned stageCount = remainingCount + 1;
        unsigned stageBudget = std::numeric_limits<unsigned>::max();
        if (isPilot) {
            unsigned remainingBudget = transitions < options.maxTransitions ? options.maxTransitions - transitions : 0;
            stageBudget = std::max(1u, remainingBudget / stageCount);
        }
        return stageBudget;
    }

    int getDecisionMemberIndex(unsigned groupIndex, unsigned opIndex) const
    {
        int memberIndex = -1;
        if (groupIndex != std::numeric_limits<unsigned>::max()) {
            memberIndex = llvm::find(options.decisionGroups[groupIndex].opIndices, opIndex) -
                          options.decisionGroups[groupIndex].opIndices.begin();
        }
        return memberIndex;
    }

    LogicalResult consumeTransition()
    {
        if (transitions >= options.maxTransitions) {
            pendingBudgetFailure = SearchFailure::TransitionBudgetExhausted;
            return failure();
        }
        ++transitions;
        return success();
    }

    FailureOr<SmallVector<FrontierEntry, mlir::pto::kValue8>> extend(
        ArrayRef<FrontierEntry> frontier, unsigned opIndex, const llvm::SmallBitVector& domain,
        ArrayRef<Operation*> remainingOps, ArrayRef<VMILayoutFutureOperandRequest> requests,
        bool preservePendingDecisionGroups)
    {
        llvm::StringMap<SmallVector<FrontierEntry, mlir::pto::kValue2>> groups;
        SmallVector<std::string, mlir::pto::kValue8> groupOrder;
        auto liveDecisionGroups = getLiveDecisionGroups(remainingOps, preservePendingDecisionGroups);
        // Match mainline: members of a decision group share a mapped candidate
        // ordinal in both searches. Pending-state preservation controls frontier
        // merging, not whether the group constraint applies.
        unsigned groupIndex = opDecisionGroups.empty() ? std::numeric_limits<unsigned>::max() :
                                                         static_cast<unsigned>(opDecisionGroups[opIndex]);
        int memberIndex = getDecisionMemberIndex(groupIndex, opIndex);
        const bool isPilot = !preservePendingDecisionGroups;
        const unsigned stageBudget = getStageBudget(remainingOps.size(), isPilot);
        const unsigned stageStartTransitions = transitions;
        bool pilotStageComplete = false;
        bool hasValidNextState = false;
        for (const FrontierEntry& entry : frontier) {
            auto candidates = getRelationCandidates(entry, domain, groupIndex, memberIndex);
            for (unsigned relationIndex : candidates) {
                // Enforce the pilot stage boundary before spending the next
                // transition.  A valid next state can be followed by any number of
                // invalid candidates; checking only after a successful insertion
                // would let that invalid suffix consume the global budget.
                if (isPilot && hasValidNextState && transitions - stageStartTransitions >= stageBudget) {
                    pilotStageComplete = true;
                    break;
                }
                if (failed(consumeTransition())) {
                    return failure();
                }
                auto built = buildFrontierCandidate(entry, opIndex, relationIndex, groupIndex, memberIndex);
                if (failed(built)) {
                    return failure();
                }
                if (!*built) {
                    continue;
                }
                FrontierEntry candidate = std::move(**built);
                auto status = mergeFrontierCandidate(
                    std::move(candidate), remainingOps, requests, preservePendingDecisionGroups, liveDecisionGroups,
                    groups, groupOrder);
                if (failed(status)) {
                    return failure();
                }
                hasValidNextState = true;
            }
            if (pilotStageComplete) {
                break;
            }
        }
        if (isPilot && !hasValidNextState) {
            // A pilot stage with no legal next state cannot produce an upper-bound
            // witness.  Keep this an explicit failure; the exact pass still runs
            // with its full candidate domain and reports its own result.
            return failure();
        }
        return gatherFrontierGroups(groups, groupOrder, preservePendingDecisionGroups);
    }

    FailureOr<VMILayoutScopeCost> evaluateFullPlanCost(const VMILayoutPlan& plan) const
    {
        SmallVector<VMILayoutOpRelation, mlir::pto::kValue16> relations;
        relations.reserve(ops.size());
        for (const VMILayoutSolverOp& solverOp : ops) {
            auto selected = plan.selectedRelations.find(solverOp.op);
            if (selected == plan.selectedRelations.end() || selected->second >= solverOp.relations.size()) {
                return failure();
            }
            relations.push_back(solverOp.relations[selected->second]);
        }
        return evaluateVMILayoutPlanCost(relations, plan);
    }

    ArrayRef<VMILayoutSolverOp> ops;
    const VMILayoutConflictSolverOptions& options;
    std::string* reason = nullptr;
    DenseMap<Operation*, unsigned> opIndices;
    SmallVector<int, mlir::pto::kValue8> opDecisionGroups;
    SmallVector<unsigned, mlir::pto::kValue8> topologicalPositions;
    VMILayoutRelationConstraintState initialConstraints;
    std::optional<uint64_t> costUpperBound;
    unsigned transitions = 0;
    SearchFailure pendingBudgetFailure = SearchFailure::None;
};

} // namespace

FailureOr<VMILayoutPlan> mlir::pto::solveVMILayoutConflictComponent(
    ArrayRef<VMILayoutSolverOp> ops, const VMILayoutConflictSolverOptions& options, std::string* reason)
{
    if (reason) {
        reason->clear();
    }
    if (ops.empty() || options.maxFrontierEntries == 0 || options.maxTransitions == 0) {
        return failure();
    }
    auto plan = VMILayoutConflictSolver(ops, options, reason).solve();
    if (succeeded(plan) && !useVMILayoutBranchAndBoundSolver()) {
        printVMILayoutSolverCost(ops, *plan);
    }
    return plan;
}
