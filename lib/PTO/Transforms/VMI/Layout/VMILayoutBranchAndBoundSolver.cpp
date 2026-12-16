// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under
// the terms and conditions of CANN Open Software License Agreement Version 2.0
// (the "License"). Please refer to the License for details. You may not use
// this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
// AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
// FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
// for the full text of the License.

#include "VMILayoutBranchAndBound.h"
#include "VMILayoutStateUpdate.h"
#include "VMILayoutTreeDp.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"
#include <optional>
#include <tuple>

using namespace mlir;
using namespace mlir::pto;

namespace {
enum class SolverStrategy { Frontier, BranchAndBound };
llvm::cl::opt<SolverStrategy> solverStrategy(
    "vmi-layout-solver", llvm::cl::desc("VMI layout solving strategy"),
    llvm::cl::values(
        clEnumValN(SolverStrategy::Frontier, "frontier", "Frontier search"),
        clEnumValN(SolverStrategy::BranchAndBound, "branch-and-bound", "Branch and bound solver"),
        clEnumValN(SolverStrategy::BranchAndBound, "branch_and_bound", "Branch and bound solver")),
    llvm::cl::init(SolverStrategy::Frontier));
llvm::cl::opt<unsigned> searchLimit(
    "vmi-layout-search-limit", llvm::cl::init(100000000), llvm::cl::desc("Maximum branch-and-bound transitions"));
llvm::cl::opt<bool> greedyCompletion(
    "vmi-layout-greedy-completion", llvm::cl::init(true),
    llvm::cl::desc("Try greedy completion until the first feasible layout plan is found"));
llvm::cl::opt<bool> treeDpEnabled(
    "vmi-layout-tree-dp", llvm::cl::init(true),
    llvm::cl::desc("Solve private decision trees with dynamic programming"));
llvm::cl::opt<bool> solverStats(
    "vmi-layout-solver-stats", llvm::cl::init(false), llvm::cl::desc("Print VMI layout physical costs"));

} // namespace

struct mlir::pto::LayoutSearchContext {
    using ConversionKey = std::tuple<Value, VMILayoutAttr, VMILayoutAttr, Block*>;
    struct GreedyScore {
        LayoutAssignmentCost operationCost;
        LayoutAssignmentCost totalCost;
    };
    struct GreedyChoice {
        VMILayoutTreeDp::Assignment rows;
        LayoutAssignmentCost operationCost;
    };
    SmallVector<LayoutDecision, 8> decisions;
    SmallVector<unsigned, 8> decisionOrder;
    SmallVector<LayoutAssignmentCost, 8> minimumRemaining;
    VMILayoutTreeDp treeDp;
    DenseMap<int, unsigned> selectedGroups;
    LayoutAssignmentCost bestCost{LayoutAssignmentCost::kInf};
    VMILayoutPlan plan;
    DenseMap<ConversionKey, FailureOr<LayoutAssignmentCost>> conversionCosts;
    std::optional<VMILayoutPlan> bestPlan;
    unsigned branches = 0, pruned = 0;
    uint64_t greedyAttempts = 0, greedyCompleted = 0, greedyImprovements = 0;
    bool exhausted = false;
    std::string error;

    LogicalResult initialize(
        ArrayRef<VMILayoutSolverOp> ops, const VMILayoutConflictSolverOptions& options, ArrayRef<int> opDecisionGroups);
    LogicalResult orderDecisions();
    void completeGreedily(unsigned currentDecision, LayoutAssignmentCost cost);
    FailureOr<GreedyScore> scoreGreedyAssignment(
        ArrayRef<const LayoutRelationChoice*> assignment, LayoutAssignmentCost cost);
    ArrayRef<VMILayoutTreeDp::Assignment> greedyAssignments(
        const LayoutDecision& decision, SmallVectorImpl<VMILayoutTreeDp::Assignment>& storage);
    std::optional<GreedyChoice> chooseGreedily(const LayoutDecision& decision, LayoutAssignmentCost cost);
    bool saveSolution(LayoutAssignmentCost cost, LayoutAssignmentCost conversions);
    FailureOr<LayoutAssignmentCost> conversionCost(
        OpOperand& operand, VMILayoutAttr source, VMILayoutAttr target);
    FailureOr<LayoutAssignmentCost> materializationCost(bool complete);

    bool beginBranch()
    {
        if (branches >= searchLimit) {
            exhausted = true;
            return false;
        }
        ++branches;
        return true;
    }
};

LogicalResult LayoutSearchContext::initialize(
    ArrayRef<VMILayoutSolverOp> ops, const VMILayoutConflictSolverOptions& options, ArrayRef<int> opDecisionGroups)
{
    if (failed(buildLayoutDecisionGraph(ops, options, opDecisionGroups, decisions, plan, error))) {
        return failure();
    }
    if (treeDpEnabled) {
        treeDp.compress(decisions);
    }
    if (failed(orderDecisions())) {
        return failure();
    }
    minimumRemaining.resize(decisionOrder.size() + 1);
    for (unsigned i = decisionOrder.size(); i > 0; --i) {
        auto minimum = decisions[decisionOrder[i - 1]].minRelationCost();
        minimumRemaining[i - 1] = LayoutAssignmentCost::addCost(minimum, minimumRemaining[i]);
    }
    return success();
}

LogicalResult LayoutSearchContext::orderDecisions()
{
    SmallVector<unsigned, 8> indegree(decisions.size(), 0);
    SmallVector<SmallVector<unsigned, 4>, 8> users(decisions.size());
    for (auto [id, decision] : llvm::enumerate(decisions)) {
        indegree[id] = decision.dependencies.size();
        for (unsigned dependency : decision.dependencies) {
            users[dependency].push_back(id);
        }
    }
    for (unsigned i = 0; i < decisions.size(); ++i) {
        if (!indegree[i]) {
            decisionOrder.push_back(i);
        }
    }
    for (unsigned cursor = 0; cursor < decisionOrder.size(); ++cursor) {
        for (unsigned user : users[decisionOrder[cursor]]) {
            if (--indegree[user] == 0) {
                decisionOrder.push_back(user);
            }
        }
    }
    if (decisionOrder.size() != decisions.size()) {
        error = "layout decision dependency graph is cyclic";
        return failure();
    }
    return success();
}

FailureOr<LayoutAssignmentCost> LayoutSearchContext::conversionCost(
    OpOperand& operand, VMILayoutAttr source, VMILayoutAttr target)
{
    ConversionKey key{operand.get(), source, target, operand.getOwner()->getBlock()};
    auto [it, inserted] = conversionCosts.try_emplace(key, failure());
    if (inserted) {
        it->second = LayoutAssignmentCost::getConversionCost(operand, source, target);
    }
    return it->second;
}

FailureOr<LayoutAssignmentCost> LayoutSearchContext::materializationCost(bool complete)
{
    LayoutAssignmentCost total;
    DenseSet<ConversionKey> shared;
    for (const auto& [use, target] : plan.useLayouts) {
        Value value = use->get();
        VMILayoutAttr source = plan.valueLayouts.lookup(value);
        if (!source) {
            if (complete) {
                return failure();
            }
            continue;
        }
        if (source == target) {
            continue;
        }
        Operation* placement = use->getOwner();
        ConversionKey key{value, source, target, placement->getBlock()};
        if (!isa<VMIMaskType>(value.getType()) && !shared.insert(key).second) {
            continue;
        }
        auto cost = conversionCost(*use, source, target);
        if (failed(cost)) {
            return failure();
        }
        total = LayoutAssignmentCost::addCost(total, *cost);
    }
    return total;
}

bool LayoutSearchContext::saveSolution(LayoutAssignmentCost cost, LayoutAssignmentCost conversions)
{
    auto candidate = LayoutAssignmentCost::addCost(cost, conversions);
    if (bestPlan && candidate >= bestCost) {
        return false;
    }
    bestCost = candidate;
    bestPlan = plan;
    return true;
}

FailureOr<LayoutSearchContext::GreedyScore> LayoutSearchContext::scoreGreedyAssignment(
    ArrayRef<const LayoutRelationChoice*> assignment, LayoutAssignmentCost cost)
{
    VMILayoutStateUpdate trial(plan, selectedGroups);
    GreedyScore score;
    for (const auto* row : assignment) {
        if (failed(trial.apply(*row))) {
            return failure();
        }
        score.operationCost = LayoutAssignmentCost::addCost(score.operationCost, row->cost);
    }
    auto conversions = materializationCost(false);
    if (failed(conversions)) {
        return failure();
    }
    score.totalCost =
        LayoutAssignmentCost::addCost(cost, LayoutAssignmentCost::addCost(score.operationCost, *conversions));
    return score;
}

ArrayRef<VMILayoutTreeDp::Assignment> LayoutSearchContext::greedyAssignments(
    const LayoutDecision& decision, SmallVectorImpl<VMILayoutTreeDp::Assignment>& storage)
{
    if (const auto* relation = std::get_if<RelationLayoutDecision>(&decision.action)) {
        for (const auto& row : relation->relations) {
            storage.push_back({&row});
        }
        return storage;
    }
    return treeDp.solve(
        std::get<TreeAssignmentLayoutDecision>(decision.action).treeId, plan,
        [&](OpOperand& operand, VMILayoutAttr source, VMILayoutAttr target) {
            return conversionCost(operand, source, target);
        });
}

std::optional<LayoutSearchContext::GreedyChoice> LayoutSearchContext::chooseGreedily(
    const LayoutDecision& decision, LayoutAssignmentCost cost)
{
    SmallVector<VMILayoutTreeDp::Assignment, 4> storage;
    const VMILayoutTreeDp::Assignment* best = nullptr;
    GreedyScore bestScore;
    for (const auto& assignment : greedyAssignments(decision, storage)) {
        auto score = scoreGreedyAssignment(assignment, cost);
        if (failed(score)) {
            continue;
        }
        if (!best || score->totalCost < bestScore.totalCost) {
            best = &assignment;
            bestScore = *score;
        }
    }
    if (!best) {
        return std::nullopt;
    }
    return GreedyChoice{*best, bestScore.operationCost};
}

void LayoutSearchContext::completeGreedily(unsigned currentDecision, LayoutAssignmentCost cost)
{
    if (!greedyCompletion || bestPlan) {
        return;
    }
    ++greedyAttempts;
    VMILayoutStateUpdate completion(plan, selectedGroups);
    for (unsigned index = currentDecision; index < decisionOrder.size(); ++index) {
        auto choice = chooseGreedily(decisions[decisionOrder[index]], cost);
        if (!choice) {
            return;
        }
        for (const auto* row : choice->rows) {
            if (failed(completion.apply(*row))) {
                return;
            }
        }
        cost = LayoutAssignmentCost::addCost(cost, choice->operationCost);
    }
    auto conversions = materializationCost(true);
    if (failed(conversions)) {
        return;
    }
    ++greedyCompleted;
    if (saveSolution(cost, *conversions)) {
        ++greedyImprovements;
    }
}

VMILayoutBranchAndBound::VMILayoutBranchAndBound(
    LayoutSearchContext& context, unsigned currentDecision, LayoutAssignmentCost cost)
    : context(context), decisions(context.decisions), currentDecision(currentDecision), cost(cost)
{}

LayoutAssignmentCost VMILayoutBranchAndBound::heuristic() const
{
    return LayoutAssignmentCost::addCost(cost, context.minimumRemaining[currentDecision]);
}

void VMILayoutBranchAndBound::exploreChoices(ArrayRef<const LayoutRelationChoice*> choices)
{
    // Skip group conflicts before charging the branch budget. Tree assignments
    // list the root last, and only the root can belong to a decision group.
    const auto* root = choices.back();
    if (root->group >= 0) {
        auto selected = context.selectedGroups.find(root->group);
        if (selected != context.selectedGroups.end() && selected->second != root->groupChoice) {
            return;
        }
    }
    if (!context.beginBranch()) {
        return;
    }
    VMILayoutStateUpdate update(context.plan, context.selectedGroups);
    LayoutAssignmentCost nextCost = cost;
    for (const auto* choice : choices) {
        if (failed(update.apply(*choice))) {
            return;
        }
        nextCost = LayoutAssignmentCost::addCost(nextCost, choice->cost);
    }
    VMILayoutBranchAndBound child(context, currentDecision + 1, nextCost);
    child.explore();
}

void VMILayoutBranchAndBound::explore()
{
    if (context.exhausted) {
        return;
    }
    const auto& bestCost = context.bestCost;
    bool complete = currentDecision == context.decisionOrder.size();
    auto conversions = context.materializationCost(complete);
    if (failed(conversions)) {
        return;
    }
    auto bound = LayoutAssignmentCost::addCost(heuristic(), *conversions);
    if (context.bestPlan && bound >= bestCost) {
        ++context.pruned;
        return;
    }
    if (complete) {
        context.saveSolution(cost, *conversions);
        return;
    }
    context.completeGreedily(currentDecision, cost);
    if (solverStats && greedyCompletion && currentDecision == 0) {
        llvm::errs() << "VMI_LAYOUT_GREEDY_ROOT found=" << static_cast<bool>(context.bestPlan);
        if (context.bestPlan) {
            llvm::errs() << " total=" << bestCost.physicalCost << " materializations=" << bestCost.materializations
                         << " memory=" << bestCost.memoryCost << " data_couplings=" << bestCost.dataCouplings;
        }
        llvm::errs() << "\n";
    }
    if (context.bestPlan && bound >= bestCost) {
        ++context.pruned;
        return;
    }
    exploreDecision();
}

void VMILayoutBranchAndBound::exploreDecision()
{
    const auto& action = decisions[context.decisionOrder[currentDecision]].action;
    if (const auto* decision = std::get_if<RelationLayoutDecision>(&action)) {
        for (const auto& choice : decision->relations) {
            exploreChoices({&choice});
            if (context.exhausted) {
                return;
            }
        }
    } else {
        const auto& tree = std::get<TreeAssignmentLayoutDecision>(action);
        auto assignments = context.treeDp.solve(
            tree.treeId, context.plan,
            [&](OpOperand& operand, VMILayoutAttr source, VMILayoutAttr target) {
                return context.conversionCost(operand, source, target);
            });
        for (const auto& assignment : assignments) {
            exploreChoices(assignment);
            if (context.exhausted) {
                return;
            }
        }
    }
}

bool mlir::pto::useVMILayoutBranchAndBoundSolver() { return solverStrategy == SolverStrategy::BranchAndBound; }

static std::string formatCost(const LayoutAssignmentCost& cost)
{
    std::string text;
    llvm::raw_string_ostream os(text);
    os << "total=" << cost.physicalCost << " materializations=" << cost.materializations
       << " memory=" << cost.memoryCost << " data_couplings=" << cost.dataCouplings;
    return text;
}

static FailureOr<LayoutAssignmentCost> evaluateCost(ArrayRef<VMILayoutSolverOp> ops, const VMILayoutPlan& plan)
{
    SmallVector<VMILayoutOpRelation, 16> relations;
    for (const auto& op : ops) {
        auto selected = plan.selectedRelations.find(op.op);
        if (selected == plan.selectedRelations.end() || selected->second >= op.relations.size()) {
            return failure();
        }
        relations.push_back(op.relations[selected->second]);
    }
    auto physical = evaluateVMILayoutPlanCost(relations, plan);
    if (failed(physical)) {
        return failure();
    }
    DenseSet<LayoutSearchContext::ConversionKey> shared;
    uint64_t count = 0;
    for (const auto& [use, target] : plan.useLayouts) {
        Value value = use->get();
        auto source = plan.valueLayouts.lookup(value);
        if (!source || source == target) {
            continue;
        }
        if (isa<VMIMaskType>(value.getType()) ||
            shared.insert({value, source, target, use->getOwner()->getBlock()}).second) {
            ++count;
        }
    }
    return LayoutAssignmentCost::fromScopeCost(*physical, count);
}

void mlir::pto::printVMILayoutSolverCost(ArrayRef<VMILayoutSolverOp> ops, const VMILayoutPlan& plan)
{
    if (solverStats) {
        if (auto cost = evaluateCost(ops, plan); succeeded(cost)) {
            llvm::errs() << "VMI_LAYOUT_COST " << formatCost(*cost) << "\n";
        }
    }
}

FailureOr<VMILayoutPlan> mlir::pto::solveVMILayoutBranchAndBoundComponent(
    ArrayRef<VMILayoutSolverOp> ops, const VMILayoutConflictSolverOptions& options,
    ArrayRef<int> opDecisionGroups, std::string* reason)
{
    LayoutSearchContext context;
    auto fail = [&](StringRef message) -> FailureOr<VMILayoutPlan> {
        if (reason) {
            *reason = message.str();
        }
        return failure();
    };
    if (failed(context.initialize(ops, options, opDecisionGroups))) {
        return fail(context.error);
    }
    VMILayoutBranchAndBound root(context);
    root.explore();
    if (!context.bestPlan) {
        if (context.exhausted) {
            return fail("VMI layout branch-and-bound search budget exhausted before finding a complete plan. "
                        "Increase --vmi-layout-search-limit or use --vmi-layout-solver=frontier");
        }
        return fail("no complete legal VMI layout plan exists for this component");
    }
    // Never commit a decomposed cost that disagrees with the planner's full
    // physical graph, including a saved incumbent returned on exhaustion.
    auto checked = evaluateCost(ops, *context.bestPlan);
    if (failed(checked)) {
        return fail("Could not evaluate the complete physical plan for the VMI layout branch-and-bound solution");
    }
    if (*checked != context.bestCost) {
        return fail("VMI layout branch-and-bound cost (" + formatCost(context.bestCost) +
                    ") disagrees with the complete physical plan cost (" + formatCost(*checked) + ")");
    }
    if (solverStats) {
        const auto& bestCost = context.bestCost;
        llvm::errs() << "VMI_LAYOUT_SEARCH branches=" << context.branches << " pruned=" << context.pruned
                     << " materializations=" << bestCost.materializations
                     << " exhausted=" << context.exhausted << " memory=" << bestCost.memoryCost
                     << " data_couplings=" << bestCost.dataCouplings << "\n";
        if (treeDpEnabled) {
            context.treeDp.printStatistics(llvm::errs());
        }
        if (greedyCompletion) {
            llvm::errs() << "VMI_LAYOUT_GREEDY attempts=" << context.greedyAttempts
                         << " completed=" << context.greedyCompleted << " improvements=" << context.greedyImprovements
                         << "\n";
        }
        llvm::errs() << "VMI_LAYOUT_COST " << formatCost(bestCost) << "\n";
    }
    return std::move(*context.bestPlan);
}
