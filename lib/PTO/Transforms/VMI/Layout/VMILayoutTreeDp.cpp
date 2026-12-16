// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under
// the terms and conditions of CANN Open Software License Agreement Version 2.0
// (the "License"). Please refer to the License for details. You may not use
// this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
// AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
// FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
// for the full text of the License.

#include "VMILayoutTreeDp.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"
#include <utility>
#include <tuple>

using namespace mlir;
using namespace mlir::pto;

namespace {
llvm::cl::opt<unsigned> treeCacheLimit(
    "vmi-layout-tree-cache-limit", llvm::cl::Hidden, llvm::cl::init(64),
    llvm::cl::desc("Maximum cache entries per VMI layout tree (0 for unlimited)"));

bool hasPrivateInputs(ArrayRef<LayoutRelationChoice> relations)
{
    return llvm::all_of(relations, [](const auto& row) {
        // A shared decision must remain visible to the other group members.
        if (row.group >= 0) {
            return false;
        }
        return llvm::all_of(row.uses, [](const auto& input) {
            if (!isa<VMIVRegType>(input.first->get().getType())) {
                return true;
            }
            return llvm::all_of(
                input.first->get().getUsers(), [&](Operation* user) { return user == input.first->getOwner(); });
        });
    });
}
} // namespace

struct VMILayoutTreeDp::Compression {
    Compression(VMILayoutTreeDp& solver, SmallVectorImpl<LayoutDecision>& decisions)
        : solver(solver),
          decisions(decisions),
          users(decisions.size()),
          children(decisions.size()),
          interior(decisions.size(), false),
          representative(decisions.size())
    {}

    void run()
    {
        findChildren();
        for (unsigned root = 0; root < decisions.size(); ++root) {
            if (!interior[root] && !children[root].empty()) {
                buildTree(root);
            }
        }
        if (!solver.trees.empty()) {
            contract();
        }
    }

    void findChildren()
    {
        for (auto [id, decision] : llvm::enumerate(decisions)) {
            for (unsigned dependency : decision.dependencies) {
                users[dependency].push_back(id);
            }
        }
        for (unsigned id = 0; id < decisions.size(); ++id) {
            representative[id] = id;
            if (users[id].size() != 1) {
                continue;
            }
            const auto& relations = std::get<RelationLayoutDecision>(decisions[id].action).relations;
            // Shared vector conversions can couple choices in different trees.
            if (hasPrivateInputs(relations)) {
                interior[id] = true;
                children[users[id].front()].push_back(id);
            }
        }
    }

    unsigned collectNode(unsigned id, unsigned root, Tree& tree, LayoutAssignmentCost& minimum)
    {
        Node node;
        for (unsigned child : children[id]) {
            node.children.push_back(collectNode(child, root, tree, minimum));
        }
        auto& decision = std::get<RelationLayoutDecision>(decisions[id].action);
        minimum = LayoutAssignmentCost::addCost(minimum, decision.minRelationCost());
        node.relations = std::move(decision.relations);
        representative[id] = root;
        unsigned index = tree.nodes.size();
        tree.nodes.push_back(std::move(node));
        return index;
    }

    void collectEndpoints(Tree& tree)
    {
        llvm::SmallSetVector<Value, 8> values;
        llvm::SmallSetVector<OpOperand*, 8> uses;
        for (const auto& node : tree.nodes) {
            for (const auto& row : node.relations) {
                for (const auto& [value, layout] : row.values) {
                    values.insert(value);
                }
                for (const auto& [use, layout] : row.uses) {
                    uses.insert(use);
                    values.insert(use->get());
                }
            }
        }
        tree.values.append(values.begin(), values.end());
        tree.uses.append(uses.begin(), uses.end());
    }

    void buildTree(unsigned root)
    {
        Tree tree;
        LayoutAssignmentCost minimum;
        collectNode(root, root, tree, minimum);
        collectEndpoints(tree);
        decisions[root].action = TreeAssignmentLayoutDecision{static_cast<unsigned>(solver.trees.size()), minimum};
        solver.trees.push_back(std::move(tree));
    }

    void contract()
    {
        SmallVector<SmallVector<unsigned, 4>, 8> dependencies(decisions.size());
        for (unsigned id = 0; id < decisions.size(); ++id) {
            unsigned root = representative[id];
            for (unsigned dependency : decisions[id].dependencies) {
                unsigned source = representative[dependency];
                // Drop contracted tree edges, retaining self dependencies from cycles.
                if (source == root && dependency != root) {
                    continue;
                }
                if (!llvm::is_contained(dependencies[root], source)) {
                    dependencies[root].push_back(source);
                }
            }
        }
        compact(dependencies);
    }

    void compact(SmallVectorImpl<SmallVector<unsigned, 4>>& dependencies)
    {
        SmallVector<LayoutDecision, 8> compressed;
        SmallVector<unsigned, 8> newIds(decisions.size());
        for (unsigned id = 0; id < decisions.size(); ++id) {
            if (representative[id] != id) {
                continue;
            }
            newIds[id] = compressed.size();
            decisions[id].dependencies = std::move(dependencies[id]);
            compressed.push_back(std::move(decisions[id]));
        }
        for (auto& decision : compressed) {
            for (unsigned& dependency : decision.dependencies) {
                dependency = newIds[dependency];
            }
        }
        decisions = std::move(compressed);
    }

    VMILayoutTreeDp& solver;
    SmallVectorImpl<LayoutDecision>& decisions;
    SmallVector<SmallVector<unsigned, 4>, 8> users, children;
    SmallVector<bool, 8> interior;
    SmallVector<unsigned, 8> representative;
};

void VMILayoutTreeDp::compress(SmallVectorImpl<LayoutDecision>& decisions) { Compression(*this, decisions).run(); }

namespace {
template <typename Key>
bool compatible(const DenseMap<Key, VMILayoutAttr>& assignments, const DenseMap<Key, VMILayoutAttr>& knownLayouts)
{
    return llvm::all_of(assignments, [&](const auto& assignment) {
        auto known = knownLayouts.lookup(assignment.first);
        return !known || known == assignment.second;
    });
}
} // namespace

struct VMILayoutTreeDp::DynamicProgram {
    struct Entry {
        LayoutAssignmentCost cost{LayoutAssignmentCost::kInf};
        SmallVector<unsigned, 4> children;
    };

    DynamicProgram(Tree& tree, const VMILayoutPlan& plan, ConversionCost conversionCost, uint64_t& states)
        : tree(tree), plan(plan), conversionCost(conversionCost), states(states), dp(tree.nodes.size())
    {}

    LayoutAssignmentCost price(
        const DenseMap<OpOperand*, VMILayoutAttr>& targets, const DenseMap<Value, VMILayoutAttr>& sources,
        bool internal = false)
    {
        LayoutAssignmentCost total;
        DenseSet<std::tuple<Value, VMILayoutAttr, VMILayoutAttr, Block*>> shared;
        for (const auto& [use, target] : targets) {
            Value value = use->get();
            if (internal && plan.valueLayouts.contains(value)) {
                continue;
            }
            auto source = sources.find(value);
            if (source == sources.end() || source->second == target) {
                continue;
            }
            auto key = std::make_tuple(value, source->second, target, use->getOwner()->getBlock());
            if (!isa<VMIMaskType>(value.getType()) && !shared.insert(key).second) {
                continue;
            }
            auto cost = conversionCost(*use, source->second, target);
            if (failed(cost)) {
                return {LayoutAssignmentCost::kInf};
            }
            total = LayoutAssignmentCost::addCost(total, *cost);
        }
        return total;
    }

    std::pair<LayoutAssignmentCost, unsigned> bestChild(unsigned child, const LayoutRelationChoice& row)
    {
        LayoutAssignmentCost best{LayoutAssignmentCost::kInf};
        unsigned bestChoice = 0;
        for (auto [choiceId, childRow] : llvm::enumerate(tree.nodes[child].relations)) {
            if (!compatible(childRow.values, row.values) || !compatible(childRow.uses, row.uses)) {
                continue;
            }
            auto cost = LayoutAssignmentCost::addCost(dp[child][choiceId].cost, price(row.uses, childRow.values, true));
            if (cost < best) {
                best = cost;
                bestChoice = choiceId;
            }
        }
        return {best, bestChoice};
    }

    Entry evaluate(const Node& node, const LayoutRelationChoice& row)
    {
        Entry entry;
        if (!compatible(row.values, plan.valueLayouts) || !compatible(row.uses, plan.useLayouts)) {
            return entry;
        }
        entry.cost = LayoutAssignmentCost::addCost(row.cost, price(row.uses, plan.valueLayouts));
        for (unsigned child : node.children) {
            auto [best, bestChoice] = bestChild(child, row);
            entry.cost = LayoutAssignmentCost::addCost(entry.cost, best);
            entry.children.push_back(bestChoice);
        }
        return entry;
    }

    void collect(unsigned nodeId, unsigned choiceId, Assignment& assignment)
    {
        for (auto [index, child] : llvm::enumerate(tree.nodes[nodeId].children)) {
            collect(child, dp[nodeId][choiceId].children[index], assignment);
        }
        assignment.push_back(&tree.nodes[nodeId].relations[choiceId]);
    }

    SmallVector<Assignment, 4> run()
    {
        for (const auto& [nodeId, node] : llvm::enumerate(tree.nodes)) {
            for (const auto& row : node.relations) {
                ++states;
                dp[nodeId].push_back(evaluate(node, row));
            }
        }

        unsigned root = tree.nodes.size() - 1;
        SmallVector<unsigned, 4> choices;
        for (unsigned choice = 0; choice < dp[root].size(); ++choice) {
            if (dp[root][choice].cost.physicalCost != LayoutAssignmentCost::kInf) {
                choices.push_back(choice);
            }
        }
        llvm::stable_sort(choices, [&](unsigned lhs, unsigned rhs) { return dp[root][lhs].cost < dp[root][rhs].cost; });

        SmallVector<Assignment, 4> solutions;
        solutions.reserve(choices.size());
        for (unsigned choice : choices) {
            Assignment assignment;
            collect(root, choice, assignment);
            solutions.push_back(std::move(assignment));
        }
        return solutions;
    }

    Tree& tree;
    const VMILayoutPlan& plan;
    ConversionCost conversionCost;
    uint64_t& states;
    SmallVector<SmallVector<Entry, 4>, 8> dp;
};

ArrayRef<VMILayoutTreeDp::Assignment> VMILayoutTreeDp::solve(
    unsigned treeId, const VMILayoutPlan& plan, ConversionCost conversionCost)
{
    auto& tree = trees[treeId];
    // Include every plan lookup used below, including absent layouts after rollback.
    Layouts layouts;
    layouts.reserve(tree.values.size() + tree.uses.size());
    for (Value value : tree.values) {
        layouts.push_back(plan.valueLayouts.lookup(value));
    }
    for (OpOperand* use : tree.uses) {
        layouts.push_back(plan.useLayouts.lookup(use));
    }
    if (auto found = tree.cache.find(layouts); found != tree.cache.end()) {
        ++cacheHits;
        return found->second;
    }
    ++cacheMisses;
    auto solutions = DynamicProgram(tree, plan, conversionCost, states).run();
    if (treeCacheLimit && tree.cache.size() >= treeCacheLimit) {
        tree.cache.erase(*tree.insertionOrder.front());
        tree.insertionOrder.pop();
        ++cacheEvictions;
    }
    auto entry = tree.cache.emplace(std::move(layouts), std::move(solutions)).first;
    tree.insertionOrder.push(&entry->first);
    return entry->second;
}

void VMILayoutTreeDp::printStatistics(llvm::raw_ostream& os) const
{
    unsigned decisions = 0;
    for (const auto& tree : trees) {
        decisions += tree.nodes.size();
    }
    os << "VMI_LAYOUT_TREE_DP trees=" << trees.size() << " decisions=" << decisions << " states=" << states << "\n";
    os << "VMI_LAYOUT_TREE_DP_CACHE hits=" << cacheHits << " misses=" << cacheMisses
       << " evictions=" << cacheEvictions << "\n";
}
