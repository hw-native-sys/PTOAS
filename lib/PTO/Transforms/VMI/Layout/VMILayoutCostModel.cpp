// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

//===- VMILayoutCostModel.cpp - VMI physical layout cost model -----------===//
//===----------------------------------------------------------------------===//

#include "PTO/Transforms/VMILayoutCostModel.h"

#include "PTO/IR/PTOTypeUtils.h"
#include "PTO/IR/VMIUtils.h"
#include "PTO/Transforms/VMILayoutSupport.h"
#include "PTO/Transforms/VMIPATPatterns.h"
#include "../VMIPATNativeLowering.h"

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <iterator>
#include <limits>
#include <optional>

#include "PTO/IR/PTO.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace mlir::pto {

namespace {

static OwningOpRef<ModuleOp> makeNativeCostFunc(const VMIPATPattern& p, MLIRContext* c, Operation* root)
{
    if (!root || !c) {
        return {};
    }
    PatternRewriter b(c);
    auto loc = root->getLoc();
    OwningOpRef<ModuleOp> m(ModuleOp::create(loc));
    auto f = func::FuncOp::create(loc, "native_cost", b.getFunctionType({}, {}));
    m->push_back(f);
    f->setAttr("pto.vmipat.specialized", b.getUnitAttr());
    b.setInsertionPointToStart(f.addEntryBlock());
    SmallVector<Value> out;
    if (!buildVMIPATDenseFragment(p.id, root, {}, {}, b, out)) {
        return {};
    }
    SmallVector<Type> types;
    for (auto v : out) {
        types.push_back(v.getType());
    }
    f.setType(b.getFunctionType({}, types));
    b.create<func::ReturnOp>(loc, out);
    return m;
}
enum class PhysicalActionKind {
    MemoryRead,
    MemoryWrite,
    MemorySetup,
    Semantic,
    Compute,
    Rearrange,
    LayoutRearrangement,
    PredicateSetup,
    View,
    Interleave,
    Deinterleave,
    Unpack,
    Pack,
    Merge,
};

struct PhysicalValue {
    unsigned id = 0;
};

struct PhysicalAction {
    PhysicalActionKind kind = PhysicalActionKind::Semantic;
    Region* scope = nullptr;
    SmallVector<unsigned, mlir::pto::kValue4> inputs;
    SmallVector<PhysicalValue, mlir::pto::kValue4> results;
};

static FailureOr<PhysicalActionKind> physicalKindForRole(StringRef role)
{
    if (role == "rearrange") {
        return PhysicalActionKind::Rearrange;
    }
    if (role == "compute") {
        return PhysicalActionKind::Compute;
    }
    if (role == "semantic") {
        return PhysicalActionKind::Semantic;
    }
    // Explicit layout subgraph role.  The generated Python fragment decides
    // which nodes are coordinate/lane work; the planner never derives that from
    // the pattern root or the operation name.
    if (role == "layoutRearrangement") {
        return PhysicalActionKind::LayoutRearrangement;
    }
    if (role == "memoryRead") {
        return PhysicalActionKind::MemoryRead;
    }
    if (role == "memoryWrite") {
        return PhysicalActionKind::MemoryWrite;
    }
    if (role == "memorySetup") {
        return PhysicalActionKind::MemorySetup;
    }
    if (role == "predicateSetup") {
        return PhysicalActionKind::PredicateSetup;
    }
    if (role == "view") {
        return PhysicalActionKind::View;
    }
    if (role == "interleave") {
        return PhysicalActionKind::Interleave;
    }
    if (role == "deinterleave") {
        return PhysicalActionKind::Deinterleave;
    }
    if (role == "unpack") {
        return PhysicalActionKind::Unpack;
    }
    if (role == "pack") {
        return PhysicalActionKind::Pack;
    }
    if (role == "merge") {
        return PhysicalActionKind::Merge;
    }
    return failure();
}

static Region* getDynamicScope(Operation* op) { return op ? op->getParentRegion() : nullptr; }

static FailureOr<int64_t> getArity(VMIVRegType type, VMILayoutAttr layout)
{
    if (!type || !layout) {
        return failure();
    }
    auto assigned = VMIVRegType::get(type.getContext(), type.getElementCount(), type.getElementType(), layout);
    return getVMIPhysicalArity(assigned);
}

static FailureOr<int64_t> getMaskArity(VMIMaskType type, VMILayoutAttr layout)
{
    if (!type || !layout) {
        return failure();
    }
    auto assigned = VMIMaskType::get(type.getContext(), type.getElementCount(), type.getGranularity(), layout);
    return getVMIPhysicalArity(assigned);
}

static FailureOr<int64_t> getPatternPortArity(Type type, VMILayoutAttr layout)
{
    if (auto data = dyn_cast<VMIVRegType>(type)) {
        return getArity(data, layout);
    }
    if (auto mask = dyn_cast<VMIMaskType>(type)) {
        return getMaskArity(mask, layout);
    }
    return failure();
}

class PhysicalGraph {
public:
    LogicalResult addRearrangementCost(int64_t cost, Region* scope)
    {
        if (cost < 0 || rearrangementCost > std::numeric_limits<int64_t>::max() - cost) {
            return failure();
        }
        rearrangementCost += cost;
        rearrangementCosts.push_back({cost, scope});
        return success();
    }

    SmallVector<PhysicalValue, mlir::pto::kValue4> createInputs(unsigned count)
    {
        SmallVector<PhysicalValue, mlir::pto::kValue4> inputs;
        for (unsigned index = 0; index < count; ++index) {
            inputs.push_back(PhysicalValue{nextValueId++});
        }
        return inputs;
    }

    SmallVector<PhysicalValue, mlir::pto::kValue4> addAction(
        PhysicalActionKind kind, Region* scope, ArrayRef<PhysicalValue> inputs, uint32_t, unsigned resultCount = 1)
    {
        SmallVector<unsigned, mlir::pto::kValue4> inputIds;
        for (PhysicalValue input : inputs) {
            inputIds.push_back(input.id);
        }
        PhysicalAction action;
        action.kind = kind;
        action.scope = scope;
        action.inputs = std::move(inputIds);
        for (unsigned result = 0; result < resultCount; ++result) {
            action.results.push_back(PhysicalValue{nextValueId++});
        }
        actions.push_back(std::move(action));
        return actions.back().results;
    }

    static bool countAction(const PhysicalAction& action, VMILayoutScopeCost& cost)
    {
        switch (action.kind) {
            case PhysicalActionKind::MemoryRead:
                ++cost.memoryReads;
                cost.memoryTotal = saturatingAdd(cost.memoryTotal, scopeWeight(action.scope));
                return false;
            case PhysicalActionKind::MemoryWrite:
                ++cost.memoryWrites;
                cost.memoryTotal = saturatingAdd(cost.memoryTotal, scopeWeight(action.scope));
                return false;
            case PhysicalActionKind::MemorySetup:
                ++cost.memorySetups;
                return false;
            case PhysicalActionKind::Semantic:
                ++cost.semantics;
                return false;
            case PhysicalActionKind::Rearrange:
                ++cost.rearrangements;
                return true;
            case PhysicalActionKind::Compute:
                ++cost.semantics;
                return true;
            case PhysicalActionKind::LayoutRearrangement:
                ++cost.layoutRearrangements;
                return true;
            case PhysicalActionKind::PredicateSetup:
                ++cost.predicateSetups;
                return false;
            case PhysicalActionKind::View:
                return false;
            case PhysicalActionKind::Interleave:
                ++cost.interleaves;
                return true;
            case PhysicalActionKind::Deinterleave:
                ++cost.deinterleaves;
                return true;
            case PhysicalActionKind::Unpack:
                ++cost.unpacks;
                return true;
            case PhysicalActionKind::Pack:
                ++cost.packs;
                return true;
            case PhysicalActionKind::Merge:
                ++cost.merges;
                return true;
        }
        return false;
    }

    VMILayoutScopeCost getCost() const
    {
        VMILayoutScopeCost cost;
        for (const auto& [value, scope] : rearrangementCosts) {
            cost.total = saturatingAdd(cost.total, saturatingMultiply(value, scopeWeight(scope)));
        }
        cost.rearrangements = rearrangementCost;
        for (const PhysicalAction& action : actions) {
            if (action.kind == PhysicalActionKind::View) {
                continue;
            }
            ++cost.instructionTotal;
            // Preserve mainline pricing: explicitly charged compute and rearrangements
            // form the primary objective; weighted reads/writes break ties.
            // Semantic baselines, predicates and memory setup are diagnostic only.
            if (!countAction(action, cost)) {
                continue;
            }
            cost.total = saturatingAdd(cost.total, scopeWeight(action.scope));
        }
        return cost;
    }

private:
    static int64_t saturatingAdd(int64_t lhs, int64_t rhs)
    {
        return lhs > std::numeric_limits<int64_t>::max() - rhs ? std::numeric_limits<int64_t>::max() : lhs + rhs;
    }

    static int64_t saturatingMultiply(int64_t lhs, int64_t rhs)
    {
        if (lhs == 0 || rhs == 0) {
            return 0;
        }
        return lhs > std::numeric_limits<int64_t>::max() / rhs ? std::numeric_limits<int64_t>::max() : lhs * rhs;
    }

    static int64_t loopIterations(scf::ForOp loop)
    {
        constexpr int64_t kEstimatedLoopIterations = 2;
        std::optional<int64_t> lower = getConstantIntValue(loop.getLowerBound());
        std::optional<int64_t> upper = getConstantIntValue(loop.getUpperBound());
        std::optional<int64_t> step = getConstantIntValue(loop.getStep());
        if (!lower || !upper || !step || *step <= 0) {
            return kEstimatedLoopIterations;
        }
        if (*upper <= *lower) {
            return 0;
        }
        // Unsigned subtraction represents the positive span even when signed
        // bounds straddle zero. Ceiling division avoids overflowing span + step.
        uint64_t span = static_cast<uint64_t>(*upper) - static_cast<uint64_t>(*lower);
        uint64_t unsignedStep = static_cast<uint64_t>(*step);
        uint64_t count = span / unsignedStep + (span % unsignedStep != 0 ? 1 : 0);
        return static_cast<int64_t>(std::min<uint64_t>(count, std::numeric_limits<int64_t>::max()));
    }

    static int64_t scopeWeight(Region* scope)
    {
        int64_t weight = 1;
        Operation* parent = scope ? scope->getParentOp() : nullptr;
        while (parent) {
            if (auto loop = dyn_cast<scf::ForOp>(parent)) {
                weight = saturatingMultiply(weight, loopIterations(loop));
            }
            parent = parent->getParentOp();
        }
        return weight;
    }

    SmallVector<std::pair<int64_t, Region*>, mlir::pto::kValue4> rearrangementCosts;
    SmallVector<PhysicalAction, mlir::pto::kValue16> actions;
    unsigned nextValueId = 1;
    int64_t rearrangementCost = 0;
};

static FailureOr<Attribute> validateNativeCostBinding(Operation* root, StringRef source, int64_t index, Type carrier)
{
    if (!root || index < 0) {
        return failure();
    }
    Attribute value;
    if (auto array = root->getAttrOfType<DenseI64ArrayAttr>(source)) {
        if (index >= array.size()) {
            return failure();
        }
        value = IntegerAttr::get(IntegerType::get(root->getContext(), 64), array.asArrayRef()[index]);
    } else {
        auto dense = root->getAttrOfType<DenseElementsAttr>(source);
        if (!dense || index >= dense.getNumElements()) {
            return failure();
        }
        value = dense.getValues<Attribute>()[index];
    }
    if (auto integer = dyn_cast<IntegerAttr>(value)) {
        auto target = dyn_cast<IntegerType>(carrier);
        if (!target || target.getWidth() < integer.getValue().getBitWidth()) {
            return failure();
        }
        return Attribute(IntegerAttr::get(target, integer.getValue().zext(target.getWidth())));
    }
    if (auto floating = dyn_cast<FloatAttr>(value)) {
        if (floating.getType() == carrier) {
            return value;
        }
        auto target = dyn_cast<IntegerType>(carrier);
        APInt bits = floating.getValue().bitcastToAPInt();
        if (target && target.getWidth() == bits.getBitWidth()) {
            return Attribute(IntegerAttr::get(target, bits));
        }
    }
    return failure();
}
struct NativeCostState {
    PhysicalGraph& graph;
    const VMIPATPattern& pattern;
    Operation* root;
    Region* scope;
    SmallVector<PhysicalValue> values;
    SmallVector<PhysicalValue, mlir::pto::kValue4> outputs;
};
#include "VMIPATNativeCost.gen.inc"
struct PhysicalStateStorage {
    struct SharedMaterialization {
        Value source;
        VMILayoutAttr sourceLayout;
        VMILayoutAttr resultLayout;
        Block* block = nullptr;
        SmallVector<PhysicalValue, mlir::pto::kValue4> result;
    };

    PhysicalGraph graph;
    DenseMap<Value, SmallVector<PhysicalValue, mlir::pto::kValue4>> values;
    DenseMap<Value, VMILayoutAttr> layouts;
    DenseMap<Operation*, VMILayoutOpRelation> selectedRelations;
    DenseSet<Operation*> builtOps;
    SmallVector<SharedMaterialization, mlir::pto::kValue4> sharedMaterializations;
};

class PlanGraphBuilder {
public:
    PlanGraphBuilder(ArrayRef<VMILayoutOpRelation> relations, const VMILayoutPlan& plan) : plan(plan)
    {
        for (const VMILayoutOpRelation& relation : relations) {
            selectedRelations[relation.op] = relation;
        }
    }

    PlanGraphBuilder(
        const PhysicalStateStorage& initial, const VMILayoutOpRelation& relation, const VMILayoutPlan& plan)
        : plan(plan),
          values(initial.values),
          layouts(initial.layouts),
          builtOps(initial.builtOps),
          sharedMaterializations(initial.sharedMaterializations),
          graph(initial.graph)
    {
        selectedRelations = initial.selectedRelations;
        selectedRelations[relation.op] = relation;
    }

    FailureOr<VMILayoutScopeCost> build()
    {
        for (const auto& entry : selectedRelations) {
            if (failed(buildOp(entry.first))) {
                return failure();
            }
        }
        return graph.getCost();
    }

    FailureOr<VMILayoutScopeCost> priceRelation()
    {
        independentInputs = true;
        return build();
    }

    FailureOr<VMILayoutScopeCost> priceConversion(OpOperand& operand, VMILayoutAttr target)
    {
        if (failed(buildOperand(operand, target))) {
            return failure();
        }
        return graph.getCost();
    }

    FailureOr<VMILayoutScopeCost> priceFragment(const VMIPATPattern& pattern, MLIRContext* context, Operation* root)
    {
        auto row = pattern.id;
        if (row >= std::size(nativeCostRows)) {
            return failure();
        }
        auto recipe = nativeCostRows[row];
        if (recipe != 65535) {
            auto inputs = graph.createInputs(nativeCostInputs[recipe]);
            // Standalone fragment pricing historically has no enclosing dynamic scope.
            if (failed(appendCostGraph(pattern, inputs, root, true))) {
                return failure();
            }
            return graph.getCost();
        }
        auto fragment = makeNativeCostFunc(pattern, context, root);
        if (!fragment) {
            return failure();
        }
        auto functions = fragment->getOps<func::FuncOp>();
        if (std::distance(functions.begin(), functions.end()) != 1) {
            return failure();
        }
        func::FuncOp function = *functions.begin();
        if (!function.getBody().hasOneBlock()) {
            return failure();
        }
        auto inputs = graph.createInputs(function.getNumArguments());
        DenseMap<Value, PhysicalValue> physical;
        if (failed(appendPTODSLActions(function, inputs, pattern, function.getOperation(), physical))) {
            return failure();
        }
        auto ret = dyn_cast<func::ReturnOp>(function.getBody().front().getTerminator());
        if (!ret || !llvm::equal(ret.getOperandTypes(), function.getResultTypes()) ||
            llvm::any_of(ret.getOperands(), [&](Value value) { return !physical.contains(value); })) {
            return failure();
        }
        return graph.getCost();
    }

    FailureOr<PhysicalStateStorage> append(const VMILayoutOpRelation& relation)
    {
        if (failed(buildOp(relation.op))) {
            return failure();
        }
        for (const VMILayoutPortAssignment& port : relation.ports) {
            if (port.kind == VMILayoutPortKind::Result) {
                layouts[relation.op->getResult(port.index)] = port.layout;
            }
        }
        return PhysicalStateStorage{std::move(graph),    std::move(values),
                                    std::move(layouts),  std::move(selectedRelations),
                                    std::move(builtOps), std::move(sharedMaterializations)};
    }

private:
    FailureOr<SmallVector<PhysicalValue, mlir::pto::kValue4>> buildInputValue(Value value)
    {
        auto type = dyn_cast<VMIVRegType>(value.getType());
        auto planned = plan.valueLayouts.find(value);
        VMILayoutAttr layout =
            planned == plan.valueLayouts.end() ? (type ? type.getLayoutAttr() : VMILayoutAttr{}) : planned->second;
        if (auto mask = dyn_cast<VMIMaskType>(value.getType())) {
            if (planned == plan.valueLayouts.end()) {
                layout = mask.getLayoutAttr();
            }
            if (!layout) {
                return failure();
            }
            auto arity = getMaskArity(mask, layout);
            bool invalidArity = failed(arity) || *arity <= 0;
            if (invalidArity) {
                return failure();
            }
            values[value] = graph.createInputs(static_cast<unsigned>(*arity));
            layouts[value] = layout;
            return values.lookup(value);
        }
        auto arity = getArity(type, layout);
        if (!type || !layout || failed(arity) || *arity <= 0 ||
            static_cast<uint64_t>(*arity) > std::numeric_limits<unsigned>::max()) {
            return failure();
        }
        values[value] = graph.createInputs(static_cast<unsigned>(*arity));
        layouts[value] = layout;
        return values.lookup(value);
    }

    FailureOr<SmallVector<PhysicalValue, mlir::pto::kValue4>> buildValue(Value value)
    {
        auto cached = values.find(value);
        if (cached != values.end()) {
            return cached->second;
        }
        Operation* definingOp = value.getDefiningOp();
        if (!definingOp) {
            return buildInputValue(value);
        }
        if (!selectedRelations.count(definingOp)) {
            auto type = dyn_cast<VMIVRegType>(value.getType());
            VMILayoutAttr layout = plan.valueLayouts.lookup(value);
            if (!layout) {
                layout = layouts.lookup(value);
            }
            if (type && layout) {
                auto arity = getArity(type, layout);
                if (succeeded(arity) && *arity > 0) {
                    values[value] = graph.createInputs(static_cast<unsigned>(*arity));
                    layouts[value] = layout;
                    return values.lookup(value);
                }
            }
            if (auto mask = dyn_cast<VMIMaskType>(value.getType()); mask && layout) {
                auto arity = getMaskArity(mask, layout);
                bool invalidArity = failed(arity) || *arity <= 0;
                if (invalidArity) {
                    return failure();
                }
                values[value] = graph.createInputs(static_cast<unsigned>(*arity));
                layouts[value] = layout;
                return values.lookup(value);
            }
        }
        if (failed(buildOp(definingOp))) {
            return failure();
        }
        cached = values.find(value);
        return cached == values.end() ? FailureOr<SmallVector<PhysicalValue, mlir::pto::kValue4>>(failure()) :
                                        FailureOr<SmallVector<PhysicalValue, mlir::pto::kValue4>>(cached->second);
    }

    // Preserve mainline data-conversion pricing: reuse identical same-block
    // (source value, source layout, target layout) physical results. This cache
    // does not control insertion of ensure ops and is not used for masks.
    const SmallVector<PhysicalValue, mlir::pto::kValue4>* findSharedMaterialization(
        Value source, VMILayoutAttr sourceLayout, VMILayoutAttr targetLayout, Block* block) const
    {
        for (const PhysicalStateStorage::SharedMaterialization& shared : sharedMaterializations) {
            bool sameMaterialization = shared.source == source && shared.sourceLayout == sourceLayout &&
                                       shared.resultLayout == targetLayout && shared.block == block;
            if (sameMaterialization) {
                return &shared.result;
            }
        }
        return nullptr;
    }

    SmallVector<PhysicalValue, mlir::pto::kValue4> rememberSharedMaterialization(
        Value source, VMILayoutAttr sourceLayout, VMILayoutAttr targetLayout, Block* block,
        SmallVector<PhysicalValue, mlir::pto::kValue4> result)
    {
        sharedMaterializations.push_back({source, sourceLayout, targetLayout, block, std::move(result)});
        return sharedMaterializations.back().result;
    }

    LogicalResult seedStructuralOperand(OpOperand& operand, VMILayoutAttr targetLayout)
    {
        Operation* definingOp = operand.get().getDefiningOp();
        bool isStructuralValue =
            isa<BlockArgument>(operand.get()) || (definingOp && !selectedRelations.count(definingOp));
        if (isStructuralValue && !plan.valueLayouts.contains(operand.get()) && !layouts.lookup(operand.get())) {
            auto type = dyn_cast<VMIVRegType>(operand.get().getType());
            if (type) {
                auto arity = getArity(type, targetLayout);
                if (succeeded(arity) && *arity > 0) {
                    values[operand.get()] = graph.createInputs(static_cast<unsigned>(*arity));
                    layouts[operand.get()] = targetLayout;
                }
            } else if (isa<VMIMaskType>(operand.get().getType())) {
                auto mask = cast<VMIMaskType>(operand.get().getType());
                auto arity = getMaskArity(mask, targetLayout);
                bool invalidArity = failed(arity) || *arity <= 0;
                if (invalidArity) {
                    return failure();
                }
                values[operand.get()] = graph.createInputs(static_cast<unsigned>(*arity));
                layouts[operand.get()] = targetLayout;
            }
        }
        return success();
    }

    FailureOr<SmallVector<PhysicalValue, mlir::pto::kValue4>> buildMaskOperand(
        OpOperand& operand, const SmallVector<PhysicalValue, mlir::pto::kValue4>& source, VMILayoutAttr layout,
        VMILayoutAttr targetLayout)
    {
        if (layout != targetLayout) {
            VMILayoutSupport support;
            auto mask = cast<VMIMaskType>(operand.get().getType());
            auto sourceType =
                VMIMaskType::get(mask.getContext(), mask.getElementCount(), mask.getGranularity(), layout);
            auto targetType =
                VMIMaskType::get(mask.getContext(), mask.getElementCount(), mask.getGranularity(), targetLayout);
            auto ensureFact = support.getEnsureMaskLayoutFact(sourceType, targetType);
            if (failed(ensureFact)) {
                return failure();
            }
            if (ensureFact->forwardsPhysicalParts) {
                return source;
            }
            // Mainline prices each mask conversion at its consumer. Only data
            // conversions use the shared physical-state cache below.
            return materializeMaskLayout(source, sourceType, layout, targetLayout, operand.getOwner());
        }
        return source;
    }

    FailureOr<SmallVector<PhysicalValue, mlir::pto::kValue4>> buildOperand(
        OpOperand& operand, VMILayoutAttr targetLayout)
    {
        if (independentInputs) {
            // Different uses of the same SSA value may request different layouts.
            auto arity = getPatternPortArity(operand.get().getType(), targetLayout);
            if (failed(arity) || *arity <= 0 || static_cast<uint64_t>(*arity) > std::numeric_limits<unsigned>::max()) {
                return failure();
            }
            return graph.createInputs(static_cast<unsigned>(*arity));
        }
        if (failed(seedStructuralOperand(operand, targetLayout))) {
            return failure();
        }
        auto source = buildValue(operand.get());
        auto sourceLayout = plan.valueLayouts.find(operand.get());
        VMILayoutAttr layout =
            sourceLayout == plan.valueLayouts.end() ? layouts.lookup(operand.get()) : sourceLayout->second;
        if (!layout && isa<VMIVRegType, VMIMaskType>(operand.get().getType())) {
            // Structural transport (block arguments and function boundaries) is
            // constrained by the assignment propagator rather than a VMI relation.
            // For an unassigned internal transport value, the consuming relation's
            // required layout is the only legal physical realization available to
            // the cost graph.
            layout = targetLayout;
        }
        if (failed(source) || !layout) {
            return failure();
        }
        if (isa<VMIMaskType>(operand.get().getType())) {
            return buildMaskOperand(operand, *source, layout, targetLayout);
        }
        if (layout != targetLayout) {
            // A relation boundary becomes an ensure_layout in the assigned IR.
            // Cost only plans conversions that the support table can materialize;
            // store-local physical rearrangement is accounted for separately.
            auto type = dyn_cast<VMIVRegType>(operand.get().getType());
            if (!type) {
                return failure();
            }
            auto sourceType =
                VMIVRegType::get(type.getContext(), type.getElementCount(), type.getElementType(), layout);
            auto targetType =
                VMIVRegType::get(type.getContext(), type.getElementCount(), type.getElementType(), targetLayout);
            if (failed(VMILayoutSupport().getEnsureLayoutFact(sourceType, targetType))) {
                return failure();
            }
            Block* block = operand.getOwner()->getBlock();
            if (const auto* shared = findSharedMaterialization(operand.get(), layout, targetLayout, block)) {
                return *shared;
            }
            auto result = materialize(operand.get(), *source, layout, targetLayout, operand.getOwner());
            if (failed(result)) {
                return failure();
            }
            return rememberSharedMaterialization(operand.get(), layout, targetLayout, block, std::move(*result));
        }
        // An unchanged layout is the same physical SSA value. It needs no
        // conversion candidate, including at function-result boundaries.
        return *source;
    }

    LogicalResult buildRelationEndpoints(Operation* op, const VMILayoutOpRelation& relation)
    {
        for (const VMILayoutRelationEndpoint& endpoint : relation.endpoints) {
            if (!endpoint.value || !endpoint.layout) {
                return failure();
            }
            if (endpoint.use) {
                if (endpoint.use->getOwner() != op || failed(buildOperand(*endpoint.use, endpoint.layout))) {
                    return failure();
                }
                continue;
            }
            layouts[endpoint.value] = endpoint.layout;
            if (endpoint.value.getDefiningOp() != op || values.contains(endpoint.value)) {
                continue;
            }
            if (auto type = dyn_cast<VMIVRegType>(endpoint.value.getType())) {
                auto arity = getArity(type, endpoint.layout);
                bool invalidArity = failed(arity) || *arity <= 0;
                if (invalidArity) {
                    return failure();
                }
                values[endpoint.value] = graph.createInputs(static_cast<unsigned>(*arity));
                continue;
            }
            if (isa<VMIMaskType>(endpoint.value.getType())) {
                auto mask = cast<VMIMaskType>(endpoint.value.getType());
                auto arity = getMaskArity(mask, endpoint.layout);
                bool invalidArity = failed(arity) || *arity <= 0;
                if (invalidArity) {
                    return failure();
                }
                values[endpoint.value] = graph.createInputs(static_cast<unsigned>(*arity));
            }
        }
        return success();
    }

    LogicalResult buildOp(Operation* op)
    {
        if (builtOps.contains(op)) {
            return success();
        }
        if (!buildingOps.insert(op).second) {
            return failure();
        }
        auto relationIt = selectedRelations.find(op);
        if (relationIt == selectedRelations.end()) {
            return failure();
        }
        const VMILayoutOpRelation& relation = relationIt->second;
        if (relation.ports.empty() && !relation.endpoints.empty()) {
            if (failed(buildRelationEndpoints(op, relation))) {
                return failure();
            }
            buildingOps.erase(op);
            builtOps.insert(op);
            return success();
        }
        LogicalResult result = buildRelation(relation);
        buildingOps.erase(op);
        if (succeeded(result)) {
            if (failed(graph.addRearrangementCost(relation.rearrangementCost, getDynamicScope(op)))) {
                return failure();
            }
            builtOps.insert(op);
        }
        return result;
    }

    static FailureOr<SmallVector<StringRef>> getFragmentRoles(func::FuncOp function, const VMIPATPattern& pattern)
    {
        SmallVector<StringRef> roles;
        auto fragmentOps = function.getBody().front().without_terminator();
        if (!function->hasAttr("pto.vmipat.specialized")) {
            return failure();
        }
        {
            roles.clear();
            for (Operation& node : fragmentOps) {
                auto role = node.getAttrOfType<StringAttr>("pto.vmipat.cost_role");
                if (!role) {
                    return failure();
                }
                roles.push_back(role.getValue());
            }
        }
        bool roleCountMismatch =
            roles.size() != static_cast<size_t>(std::distance(fragmentOps.begin(), fragmentOps.end()));
        if (roleCountMismatch) {
            return failure();
        }
        bool memoryRolesMismatch = pattern.memoryReads < 0 || pattern.memoryWrites < 0 || pattern.memorySetups < 0 ||
                                   llvm::count(roles, StringRef("memoryRead")) != pattern.memoryReads ||
                                   llvm::count(roles, StringRef("memoryWrite")) != pattern.memoryWrites ||
                                   llvm::count(roles, StringRef("memorySetup")) != pattern.memorySetups;
        if (memoryRolesMismatch) {
            return failure();
        }
        return roles;
    }

    LogicalResult appendFragmentAction(
        Operation& fragmentOp, StringRef role, Operation* root, const VMIPATPattern& pattern,
        DenseMap<Value, PhysicalValue>& physical)
    {
        if (role == "scalar") {
            for (Value operand : fragmentOp.getOperands()) {
                if (!physical.contains(operand)) {
                    return failure();
                }
            }
            auto outputs = graph.createInputs(fragmentOp.getNumResults());
            for (auto [result, output] : llvm::zip_equal(fragmentOp.getResults(), outputs)) {
                physical[result] = output;
            }
            return success();
        }
        FailureOr<PhysicalActionKind> kind = physicalKindForRole(role);
        if (failed(kind)) {
            return failure();
        }
        if (*kind == PhysicalActionKind::View && !isa<VbitcastOp, PbitcastOp>(&fragmentOp)) {
            return failure();
        }
        if (*kind != PhysicalActionKind::View && isa<VbitcastOp, PbitcastOp>(&fragmentOp)) {
            return failure();
        }
        SmallVector<PhysicalValue> inputs;
        for (Value operand : fragmentOp.getOperands()) {
            auto found = physical.find(operand);
            if (found == physical.end()) {
                return failure();
            }
            inputs.push_back(found->second);
        }
        auto outputs = graph.addAction(*kind, getDynamicScope(root), inputs, pattern.id, fragmentOp.getNumResults());
        for (auto [result, output] : llvm::zip_equal(fragmentOp.getResults(), outputs)) {
            physical[result] = output;
        }
        return success();
    }

    LogicalResult appendPTODSLActions(
        func::FuncOp function, ArrayRef<PhysicalValue> source, const VMIPATPattern& pattern, Operation* root,
        DenseMap<Value, PhysicalValue>& physical)
    {
        auto resolvedRoles = getFragmentRoles(function, pattern);
        if (failed(resolvedRoles)) {
            return failure();
        }
        const auto& roles = *resolvedRoles;
        auto fragmentOps = function.getBody().front().without_terminator();
        for (auto [argument, input] : llvm::zip_equal(function.getArguments(), source)) {
            physical[argument] = input;
        }
        unsigned roleIndex = 0;
        for (Operation& fragmentOp : fragmentOps) {
            if (roleIndex >= roles.size()) {
                return failure();
            }
            StringRef role = roles[roleIndex++];
            if (failed(appendFragmentAction(fragmentOp, role, root, pattern, physical))) {
                return failure();
            }
        }
        return roleIndex == roles.size() ? success() : failure();
    }

    // The generator projects exactly the same SSA edges and roles as the MLIR
    // fragment. No MLIR types or operation attributes are needed by PhysicalGraph.
    // Dynamic attribute-dependent graphs retain the binding path below.
    FailureOr<SmallVector<PhysicalValue, mlir::pto::kValue4>> appendCostGraph(
        const VMIPATPattern& pattern, ArrayRef<PhysicalValue> source, Operation* root, bool standalone = false)
    {
        auto row = pattern.id;
        if (row >= std::size(nativeCostRows)) {
            return failure();
        }
        auto recipe = nativeCostRows[row];
        if (recipe == 65535) {
            return failure();
        }
        NativeCostState state{
            graph, pattern, root, standalone ? nullptr : getDynamicScope(root), SmallVector<PhysicalValue>(source), {}};
        if (failed(emitNativeCost(recipe, state))) {
            return failure();
        }
        return state.outputs;
    }

    // Project a generated fragment independently of root-result binding so
    // implicit conversions can reuse its SSA edges and returned values.
    FailureOr<SmallVector<PhysicalValue, mlir::pto::kValue4>> appendVMIPATFragment(
        const VMIPATPattern& pattern, ArrayRef<PhysicalValue> source, Operation* root)
    {
        if (pattern.id >= std::size(nativeCostRows)) {
            return failure();
        }
        if (nativeCostRows[pattern.id] != 65535) {
            return appendCostGraph(pattern, source, root);
        }
        // A fragment is detached from its destination region. Ancestor-dependent
        // checks (for example vecscope control operations) apply after insertion.
        auto fragment = makeNativeCostFunc(pattern, root->getContext(), root);
        if (!fragment) {
            return failure();
        }
        auto functions = fragment->getOps<func::FuncOp>();
        auto functionIt = functions.begin();
        if (functionIt == functions.end()) {
            return failure();
        }
        func::FuncOp function = *functionIt++;
        bool invalidFragment = functionIt != functions.end() || !function.getBody().hasOneBlock() ||
                               function.getNumArguments() != source.size();
        if (invalidFragment) {
            return failure();
        }
        auto ret = dyn_cast<func::ReturnOp>(function.getBody().front().getTerminator());
        if (!ret) {
            return failure();
        }
        DenseMap<Value, PhysicalValue> physical;
        if (failed(appendPTODSLActions(function, source, pattern, root, physical))) {
            return failure();
        }
        SmallVector<PhysicalValue, mlir::pto::kValue4> results;
        for (Value returned : ret.getOperands()) {
            auto found = physical.find(returned);
            if (found == physical.end()) {
                return failure();
            }
            results.push_back(found->second);
        }
        return results;
    }

    LogicalResult bindPTODSLResults(const VMILayoutOpRelation& relation, ArrayRef<PhysicalValue> outputs)
    {
        Operation* root = relation.op;
        unsigned offset = 0;
        for (unsigned index = 0; index < root->getNumResults(); ++index) {
            // A result without a VMI layout (for example the pointer write
            // position of pto.vmi.compress_store) has no Result port and no
            // layout to bind. Its generated physical value still occupies one
            // fragment output, so consume that slot without recording a layout.
            if (!isa<VMIVRegType, VMIMaskType>(root->getResult(index).getType())) {
                if (offset < outputs.size()) {
                    ++offset;
                }
                continue;
            }
            auto portIt = llvm::find_if(relation.ports, [index](const VMILayoutPortAssignment& port) {
                return port.kind == VMILayoutPortKind::Result && port.index == index;
            });
            if (portIt == relation.ports.end()) {
                return failure();
            }
            auto arity = getPatternPortArity(root->getResult(index).getType(), portIt->layout);
            if (failed(arity)) {
                return failure();
            }
            bool invalidArity =
                *arity <= 0 || offset > outputs.size() || static_cast<uint64_t>(*arity) > outputs.size() - offset;
            if (invalidArity) {
                return failure();
            }
            SmallVector<PhysicalValue, mlir::pto::kValue4> result;
            for (int64_t part = 0; part < *arity; ++part) {
                result.push_back(outputs[offset++]);
            }
            values[root->getResult(index)] = std::move(result);
            layouts[root->getResult(index)] = portIt->layout;
        }
        return offset == outputs.size() ? success() : failure();
    }

    static FailureOr<SmallVector<const VMILayoutPortAssignment*>> getRelationOperandPorts(
        const VMILayoutOpRelation& relation, ArrayRef<uint32_t> sourceTypeNames, ArrayRef<uint32_t> resultTypeNames)
    {
        Operation* root = relation.op;
        llvm::SmallVector<const VMILayoutPortAssignment*> operandPorts;
        llvm::SmallVector<const VMILayoutPortAssignment*> resultPorts;
        for (const VMILayoutPortAssignment& port : relation.ports) {
            if (port.kind == VMILayoutPortKind::Operand) {
                bool invalidOperand = port.index >= root->getNumOperands() ||
                                      !isa<VMIVRegType, VMIMaskType>(root->getOperand(port.index).getType());
                if (invalidOperand) {
                    return failure();
                }
                operandPorts.push_back(&port);
            } else {
                if (port.index >= root->getNumResults()) {
                    return failure();
                }
                resultPorts.push_back(&port);
            }
        }
        unsigned layoutOperandCount =
            llvm::count_if(root->getOperandTypes(), [](Type type) { return isa<VMIVRegType, VMIMaskType>(type); });
        // Only vector and mask values carry a VMI layout. A pointer result (for
        // example the write position of pto.vmi.compress_store) has no layout
        // port, so it must not be required to have one.
        unsigned layoutResultCount =
            llvm::count_if(root->getResultTypes(), [](Type type) { return isa<VMIVRegType, VMIMaskType>(type); });
        bool missingPorts = operandPorts.size() != layoutOperandCount || resultPorts.size() != layoutResultCount;
        if (missingPorts) {
            return failure();
        }
        llvm::sort(operandPorts, [](const auto* lhs, const auto* rhs) { return lhs->index < rhs->index; });
        llvm::sort(resultPorts, [](const auto* lhs, const auto* rhs) { return lhs->index < rhs->index; });
        for (unsigned i = 0; i < operandPorts.size(); ++i) {
            if (i && operandPorts[i - 1]->index == operandPorts[i]->index) {
                return failure();
            }
            Type expected = getVMIPATPortType(sourceTypeNames[operandPorts[i]->index], root->getContext());
            if (operandPorts[i]->layout != getVMIPatternPortLayout(expected)) {
                return failure();
            }
        }
        for (unsigned i = 0; i < resultPorts.size(); ++i) {
            if (resultPorts[i]->index != i) {
                return failure();
            }
            Type expected = getVMIPATPortType(resultTypeNames[i], root->getContext());
            if (resultPorts[i]->layout != getVMIPatternPortLayout(expected)) {
                return failure();
            }
        }
        return operandPorts;
    }

    FailureOr<SmallVector<PhysicalValue>> buildRelationOperands(
        Operation* root, ArrayRef<const VMILayoutPortAssignment*> operandPorts)
    {
        SmallVector<PhysicalValue> sourceValues;
        for (unsigned index = 0; index < root->getNumOperands(); ++index) {
            auto port =
                llvm::find_if(operandPorts, [index](const auto* candidate) { return candidate->index == index; });
            if (port == operandPorts.end()) {
                if (isa<VMIVRegType, VMIMaskType>(root->getOperand(index).getType())) {
                    return failure();
                }
                sourceValues.push_back(graph.createInputs(1).front());
                continue;
            }
            auto source = buildOperand(root->getOpOperand(index), (*port)->layout);
            if (failed(source)) {
                return failure();
            }
            llvm::append_range(sourceValues, *source);
        }
        return sourceValues;
    }

    LogicalResult buildPTODSLRelation(const VMILayoutOpRelation& relation)
    {
        Operation* root = relation.op;
        const VMIPATPattern* pattern = findVMIPATPattern(relation.patternId);
        if (!pattern) {
            return failure();
        }
        bool invalidShape = root->getNumResults() != pattern->resultCount || pattern->instructionTotal < 0;
        if (invalidShape) {
            return failure();
        }
        SmallVector<uint32_t> sourceTypeNames;
        SmallVector<uint32_t> resultTypeNames;
        if (!getVMIPATPortTypes(root, *pattern, sourceTypeNames, resultTypeNames)) {
            return failure();
        }
        // The pattern id was selected for this root and its relation ports mirror
        // the pattern's layouts.  For a representation-only producer, or for the
        // operand boundary of a generated memory row, the SSA type may still spell
        // the original representation, so compare shape/type only; the relation
        // ports are the layouts this plan actually builds and buildOperand() prices
        // any ensure_layout / ensure_mask_layout at that boundary.  This relaxation
        // never rewrites an explicitly spelled memory result layout:
        // relationRespectsExplicitResults rejected such a relation before it
        // reached the plan, while an unannotated result is free to take the
        // selected row's layout.  `knownAllActive` stays null so a fast row's
        // all-active mask condition is proved from the IR; unknown or partial masks
        // fall back to exact rows.
        const bool boundaryComposable =
            isVMILayoutRepresentationOp(root) || isVMIPATMemoryBoundaryComposition(root, *pattern);
        if (!matchesVMIPATPattern(root, *pattern, nullptr, !boundaryComposable)) {
            return failure();
        }
        // The relation provider emits ports for vector and mask operands and all
        // results. Scalar operands bind directly to one physical fragment input.
        auto ports = getRelationOperandPorts(relation, sourceTypeNames, resultTypeNames);
        if (failed(ports)) {
            return failure();
        }
        auto sourceValues = buildRelationOperands(root, *ports);
        if (failed(sourceValues)) {
            return failure();
        }
        auto results = appendVMIPATFragment(*pattern, *sourceValues, root);
        if (failed(results)) {
            return failure();
        }
        return bindPTODSLResults(relation, *results);
    }

    LogicalResult buildRelation(const VMILayoutOpRelation& relation)
    {
        // A relation without a generated implementation identity has no VMIPAT
        // physical graph to price.  The canonical legacy roots are catalog-owned;
        // a patternId-less relation is either an ABI transport (handled by
        // buildOp's endpoint branch) or an unnormalized unified spelling that the
        // planner must reject before it reaches the solver.
        if ((relation.patternId == UINT32_MAX)) {
            return failure();
        }
        return buildPTODSLRelation(relation);
    }

    FailureOr<SmallVector<PhysicalValue, mlir::pto::kValue4>> materializeMaskGraph(
        ArrayRef<PhysicalValue> source, StringRef root, VMIMaskType sourceType, VMIMaskType resultType,
        Operation* placement)
    {
        if (!placement || !sourceType || !resultType) {
            return failure();
        }
        auto selected = findVMIPATMaskConversionPattern(root, sourceType, resultType);
        const bool missingPattern = failed(selected) || !*selected;
        if (missingPattern) {
            return failure();
        }
        const VMIPATPattern* pattern = *selected;
        if (pattern->instructionTotal < 0) {
            return failure();
        }
        auto sourceArity = getVMIPhysicalArity(sourceType);
        auto resultArity = getVMIPhysicalArity(resultType);
        if (failed(sourceArity) || failed(resultArity) || *sourceArity <= 0 || *resultArity <= 0 ||
            static_cast<uint64_t>(*sourceArity) > std::numeric_limits<unsigned>::max() ||
            static_cast<uint64_t>(*resultArity) > std::numeric_limits<unsigned>::max() ||
            source.size() != static_cast<size_t>(*sourceArity)) {
            return failure();
        }
        auto results = appendVMIPATFragment(*pattern, source, placement);
        if (failed(results) || results->size() != static_cast<size_t>(*resultArity)) {
            return failure();
        }
        return results;
    }

    FailureOr<SmallVector<PhysicalValue, mlir::pto::kValue4>> materializeMaskLayout(
        ArrayRef<PhysicalValue> source, VMIMaskType type, VMILayoutAttr sourceLayout, VMILayoutAttr resultLayout,
        Operation* placement)
    {
        return materializeMaskGranularityLayout(
            source, type, type, sourceLayout, resultLayout, placement, "pto.vmi.ensure_mask_layout");
    }

    FailureOr<SmallVector<PhysicalValue, mlir::pto::kValue4>> materializeMaskGranularityLayout(
        ArrayRef<PhysicalValue> source, VMIMaskType sourceType, VMIMaskType resultType, VMILayoutAttr sourceLayout,
        VMILayoutAttr resultLayout, Operation* placement, StringRef root = "pto.vmi.ensure_mask_granularity")
    {
        if (!sourceType || !resultType || !sourceLayout || !resultLayout ||
            sourceType.getContext() != resultType.getContext()) {
            return failure();
        }
        auto assignedSource = VMIMaskType::get(
            sourceType.getContext(), sourceType.getElementCount(), sourceType.getGranularity(), sourceLayout);
        auto assignedResult = VMIMaskType::get(
            resultType.getContext(), resultType.getElementCount(), resultType.getGranularity(), resultLayout);
        return materializeMaskGraph(source, root, assignedSource, assignedResult, placement);
    }

    FailureOr<SmallVector<PhysicalValue, mlir::pto::kValue4>> materialize(
        Value sourceValue, ArrayRef<PhysicalValue> source, VMILayoutAttr sourceLayout, VMILayoutAttr resultLayout,
        Operation* placement)
    {
        auto type = dyn_cast<VMIVRegType>(sourceValue.getType());
        if (!type || !sourceLayout || !resultLayout) {
            return failure();
        }
        auto sourceArity = getArity(type, sourceLayout);
        auto resultArity = getArity(type, resultLayout);
        if (failed(sourceArity) || failed(resultArity) || *sourceArity <= 0 || *resultArity <= 0 ||
            source.size() != static_cast<size_t>(*sourceArity)) {
            return failure();
        }
        VMILayoutSupport supports;
        auto sourceType =
            VMIVRegType::get(type.getContext(), type.getElementCount(), type.getElementType(), sourceLayout);
        auto resultType =
            VMIVRegType::get(type.getContext(), type.getElementCount(), type.getElementType(), resultLayout);
        auto ensureFact = supports.getEnsureLayoutFact(sourceType, resultType);
        if (failed(ensureFact)) {
            return failure();
        }
        if (!ensureFact->pattern) {
            return failure();
        }
        auto results = appendVMIPATFragment(*ensureFact->pattern, source, placement);
        if (failed(results) || results->size() != static_cast<size_t>(*resultArity)) {
            return failure();
        }
        return results;
    }

    bool independentInputs = false;
    const VMILayoutPlan& plan;
    DenseMap<Operation*, VMILayoutOpRelation> selectedRelations;
    DenseMap<Value, SmallVector<PhysicalValue, mlir::pto::kValue4>> values;
    DenseMap<Value, VMILayoutAttr> layouts;
    DenseSet<Operation*> builtOps;
    DenseSet<Operation*> buildingOps;
    SmallVector<PhysicalStateStorage::SharedMaterialization, mlir::pto::kValue4> sharedMaterializations;
    PhysicalGraph graph;
};

static void rememberCanonicalId(DenseMap<unsigned, unsigned>& canonicalIds, unsigned physicalId)
{
    if (!canonicalIds.contains(physicalId)) {
        canonicalIds[physicalId] = canonicalIds.size();
    }
}

struct ObservableCacheEntry {
    const PhysicalStateStorage::SharedMaterialization* shared = nullptr;
    std::string layoutKey;
};
struct ObservableCacheGroup {
    unsigned sourceId = 0;
    unsigned blockId = 0;
    SmallVector<ObservableCacheEntry, mlir::pto::kValue4> entries;
};

struct ContinuationKeyState {
    ContinuationKeyState(
        const PhysicalStateStorage& storage, ArrayRef<Operation*> remainingOps,
        std::optional<ArrayRef<VMILayoutFutureOperandRequest>> requests)
        : storage(storage), remainingOps(remainingOps), requests(requests)
    {}

    const PhysicalStateStorage& storage;
    ArrayRef<Operation*> remainingOps;
    std::optional<ArrayRef<VMILayoutFutureOperandRequest>> requests;
    SmallVector<Value, mlir::pto::kValue16> liveValues;
    DenseMap<Value, unsigned> sourceIds;
    DenseMap<Block*, unsigned> blockIds;
    SmallVector<ObservableCacheGroup, mlir::pto::kValue4> cacheGroups;
    DenseMap<unsigned, unsigned> canonicalIds;

    bool requested(const PhysicalStateStorage::SharedMaterialization& shared) const
    {
        if (!requests) {
            return true;
        }
        return llvm::any_of(*requests, [&](const VMILayoutFutureOperandRequest& request) {
            return request.use && request.use->get() == shared.source &&
                   request.use->getOwner()->getBlock() == shared.block && request.targetLayout == shared.resultLayout;
        });
    }
    void collectLiveValues()
    {
        DenseSet<Value> seenValues;
        for (Operation* op : remainingOps) {
            blockIds.try_emplace(op->getBlock(), static_cast<unsigned>(blockIds.size()));
            for (Value operand : op->getOperands()) {
                sourceIds.try_emplace(operand, static_cast<unsigned>(sourceIds.size()));
                if (storage.values.contains(operand) && seenValues.insert(operand).second) {
                    liveValues.push_back(operand);
                }
            }
        }
    }

    LogicalResult collectCacheGroups()
    {
        for (Operation* op : remainingOps) {
            Block* block = op->getBlock();
            unsigned blockId = blockIds.lookup(block);
            for (Value operand : op->getOperands()) {
                bool hasCache = llvm::any_of(
                    storage.sharedMaterializations, [&](const PhysicalStateStorage::SharedMaterialization& shared) {
                        return shared.source == operand && shared.block == block && requested(shared);
                    });
                if (!hasCache) {
                    continue;
                }
                // A cache for a value that is not represented in the live physical
                // state cannot be encoded faithfully; fail closed rather than merge.
                bool missingLiveState = !storage.values.contains(operand) || !storage.layouts.contains(operand);
                if (missingLiveState) {
                    return failure();
                }
                unsigned sourceId = sourceIds.lookup(operand);
                bool duplicate = llvm::any_of(cacheGroups, [&](const ObservableCacheGroup& group) {
                    return group.sourceId == sourceId && group.blockId == blockId;
                });
                if (duplicate) {
                    continue;
                }
                ObservableCacheGroup group;
                group.sourceId = sourceId;
                group.blockId = blockId;
                for (const PhysicalStateStorage::SharedMaterialization& shared : storage.sharedMaterializations) {
                    if (shared.source != operand || shared.block != block || !requested(shared)) {
                        continue;
                    }
                    std::string layoutKey;
                    llvm::raw_string_ostream layoutStream(layoutKey);
                    layoutStream << shared.sourceLayout << ':' << shared.resultLayout;
                    layoutStream.flush();
                    group.entries.push_back({&shared, std::move(layoutKey)});
                }
                llvm::sort(group.entries, [](const ObservableCacheEntry& lhs, const ObservableCacheEntry& rhs) {
                    return lhs.layoutKey < rhs.layoutKey;
                });
                cacheGroups.push_back(std::move(group));
            }
        }

        return success();
    }

    LogicalResult assignCanonicalIds()
    {
        constexpr unsigned maxObservableValues = 256;
        for (Value value : liveValues) {
            for (PhysicalValue part : storage.values.lookup(value)) {
                rememberCanonicalId(canonicalIds, part.id);
            }
        }
        if (canonicalIds.size() > maxObservableValues) {
            return failure();
        }
        // The cached result parts are future-visible aliases as well: a later
        // consumer reuses these exact physical values, and they may alias a live
        // value.  Canonicalize them after the live values in deterministic group
        // order so aliases compare equal while distinct results stay distinct.
        for (const ObservableCacheGroup& group : cacheGroups) {
            for (const ObservableCacheEntry& entry : group.entries) {
                for (PhysicalValue part : entry.shared->result) {
                    rememberCanonicalId(canonicalIds, part.id);
                    if (canonicalIds.size() > maxObservableValues) {
                        return failure();
                    }
                }
            }
        }

        return success();
    }

    FailureOr<std::string> render() const
    {
        std::string key;
        llvm::raw_string_ostream os(key);
        for (Value value : liveValues) {
            VMILayoutAttr layout = storage.layouts.lookup(value);
            if (!layout) {
                return failure();
            }
            os << "V{" << layout << ':';
            for (PhysicalValue part : storage.values.lookup(value)) {
                os << canonicalIds.lookup(part.id) << ',';
            }
            os << '}';
        }
        for (const ObservableCacheGroup& group : cacheGroups) {
            for (const ObservableCacheEntry& entry : group.entries) {
                os << "M{" << group.sourceId << '@' << group.blockId << ':' << entry.shared->sourceLayout << ':'
                   << entry.shared->resultLayout << ':';
                for (PhysicalValue part : entry.shared->result) {
                    os << canonicalIds.lookup(part.id) << ',';
                }
                os << '}';
            }
        }
        return os.str();
    }
};

static FailureOr<std::string> buildContinuationKey(
    const PhysicalStateStorage& storage, ArrayRef<Operation*> remainingOps,
    std::optional<ArrayRef<VMILayoutFutureOperandRequest>> requests = std::nullopt)
{
    ContinuationKeyState state{storage, remainingOps, requests};
    state.collectLiveValues();
    if (failed(state.collectCacheGroups()) || failed(state.assignCanonicalIds())) {
        return failure();
    }
    return state.render();
}

} // namespace

struct VMILayoutPhysicalState::Impl {
    PhysicalStateStorage storage;
};

VMILayoutPhysicalState::VMILayoutPhysicalState() : impl(std::make_shared<Impl>()) {}

VMILayoutPhysicalState::VMILayoutPhysicalState(const VMILayoutPhysicalState&) = default;
VMILayoutPhysicalState::VMILayoutPhysicalState(VMILayoutPhysicalState&&) noexcept = default;
VMILayoutPhysicalState& VMILayoutPhysicalState::operator=(const VMILayoutPhysicalState&) = default;
VMILayoutPhysicalState& VMILayoutPhysicalState::operator=(VMILayoutPhysicalState&&) noexcept = default;
VMILayoutPhysicalState::~VMILayoutPhysicalState() = default;

FailureOr<VMILayoutPhysicalState> appendVMILayoutPhysicalRelation(
    const VMILayoutPhysicalState& state, const VMILayoutOpRelation& relation, const VMILayoutPlan& partialPlan)
{
    if (!state.impl || !relation.op) {
        return failure();
    }
    PlanGraphBuilder builder(state.impl->storage, relation, partialPlan);
    auto storage = builder.append(relation);
    if (failed(storage)) {
        return failure();
    }
    VMILayoutPhysicalState result;
    result.impl->storage = std::move(*storage);
    return result;
}

FailureOr<std::string> getVMILayoutContinuationKey(
    const VMILayoutPhysicalState& state, ArrayRef<Operation*> remainingOps)
{
    if (!state.impl) {
        return failure();
    }
    return buildContinuationKey(state.impl->storage, remainingOps);
}

FailureOr<std::string> getVMILayoutContinuationKey(
    const VMILayoutPhysicalState& state, ArrayRef<Operation*> remainingOps,
    ArrayRef<VMILayoutFutureOperandRequest> requests)
{
    if (!state.impl) {
        return failure();
    }
    for (const auto& request : requests) {
        if (!request.use || !request.targetLayout || !llvm::is_contained(remainingOps, request.use->getOwner())) {
            return failure();
        }
    }
    return buildContinuationKey(state.impl->storage, remainingOps, requests);
}

VMILayoutScopeCost getVMILayoutPhysicalCost(const VMILayoutPhysicalState& state)
{
    if (state.impl) {
        return state.impl->storage.graph.getCost();
    }
    VMILayoutScopeCost empty;
    return empty;
}

FailureOr<VMILayoutScopeCost> evaluateVMILayoutPlanCost(
    ArrayRef<VMILayoutOpRelation> selectedRelations, const VMILayoutPlan& plan)
{
    return PlanGraphBuilder(selectedRelations, plan).build();
}

FailureOr<VMILayoutScopeCost> getVMILayoutRelationCost(const VMILayoutOpRelation& relation)
{
    VMILayoutPlan plan;
    return PlanGraphBuilder(relation, plan).priceRelation();
}

FailureOr<VMILayoutScopeCost> getVMILayoutConversionCost(
    OpOperand& operand, VMILayoutAttr source, VMILayoutAttr target)
{
    VMILayoutPlan plan;
    plan.valueLayouts[operand.get()] = source;
    return PlanGraphBuilder({}, plan).priceConversion(operand, target);
}

FailureOr<VMILayoutScopeCost> getVMIPATFragmentCost(
    const VMIPATPattern& pattern, MLIRContext* context, Operation* root)
{
    VMILayoutPlan plan;
    return PlanGraphBuilder({}, plan).priceFragment(pattern, context, root);
}

} // namespace mlir::pto
