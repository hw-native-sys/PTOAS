// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

//===- VMILayoutAssignment.cpp - Assign VMI layouts ----------------------===//
//===----------------------------------------------------------------------===//

#include "PTO/IR/PTO.h"
#include "PTO/IR/IntegerVcvtContract.h"
#include "PTO/IR/PTOTypeUtils.h"
#include "PTO/IR/VMIUtils.h"
#include "PTO/Support/CodeConstants.h"
#include "PTO/Transforms/Passes.h"
#include "PTO/Transforms/VMIControlFlowSupport.h"
#include "PTO/Transforms/VMILayoutPropagation.h"
#include "PTO/Transforms/VMILayoutPlanner.h"
#include "PTO/Transforms/VMILoadSafety.h"
#include "PTO/Transforms/VMILayoutSupport.h"

#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"

#include <optional>
#include <type_traits>

namespace mlir {
namespace pto {
#define GEN_PASS_DEF_VMILAYOUTASSIGNMENT
#include "PTO/Transforms/Passes.h.inc"
} // namespace pto
} // namespace mlir

using namespace mlir;
using namespace mlir::pto;

namespace {

struct DataNode {
    Value value;
    VMIVRegType type;
    unsigned parent = 0;
    VMILayoutAttr explicitLayout;
};

struct MaskNode {
    Value value;
    VMIMaskType type;
    unsigned parent = 0;
    VMILayoutAttr requestedLayout;
};

struct LayoutSolver {
    LayoutSolver(ModuleOp module, VMILayoutPlannerOptions options)
        : module(module), ctx(module.getContext()), loadSafety(options.loadSafetyPolicy), plannerOptions(options)
    {}

    unsigned addDataValue(Value value)
    {
        auto type = dyn_cast<VMIVRegType>(value.getType());
        if (!type) {
            return ~0U;
        }
        auto [it, inserted] = dataIds.try_emplace(value, dataNodes.size());
        if (inserted) {
            dataNodes.push_back(DataNode{value, type, it->second, type.getLayoutAttr()});
        }
        return it->second;
    }

    unsigned addMaskValue(Value value)
    {
        auto type = dyn_cast<VMIMaskType>(value.getType());
        if (!type) {
            return ~0U;
        }
        auto [it, inserted] = maskIds.try_emplace(value, maskNodes.size());
        if (inserted) {
            maskNodes.push_back(MaskNode{value, type, it->second, type.getLayoutAttr()});
        }
        return it->second;
    }

    unsigned find(unsigned id)
    {
        if (dataNodes[id].parent == id) {
            return id;
        }
        dataNodes[id].parent = find(dataNodes[id].parent);
        return dataNodes[id].parent;
    }

    unsigned findMask(unsigned id)
    {
        if (maskNodes[id].parent == id) {
            return id;
        }
        maskNodes[id].parent = findMask(maskNodes[id].parent);
        return maskNodes[id].parent;
    }

    LogicalResult uniteDataEquivalent(Value lhs, Value rhs, Operation* op)
    {
        unsigned lhsId = addDataValue(lhs);
        unsigned rhsId = addDataValue(rhs);
        if (lhsId == ~0U || rhsId == ~0U) {
            return success();
        }
        unsigned lhsRoot = find(lhsId);
        unsigned rhsRoot = find(rhsId);
        if (lhsRoot == rhsRoot) {
            return success();
        }

        DataNode& lhsNode = dataNodes[lhsRoot];
        DataNode& rhsNode = dataNodes[rhsRoot];
        if (lhsNode.explicitLayout && rhsNode.explicitLayout && lhsNode.explicitLayout != rhsNode.explicitLayout) {
            return op->emitError() << kVMIDiagLayoutContractPrefix << "conflicting explicit layouts "
                                   << lhsNode.explicitLayout << " and " << rhsNode.explicitLayout;
        }
        rhsNode.parent = lhsRoot;
        if (!lhsNode.explicitLayout) {
            lhsNode.explicitLayout = rhsNode.explicitLayout;
        }
        return success();
    }

    LogicalResult uniteMask(Value lhs, Value rhs, Operation* op)
    {
        unsigned lhsId = addMaskValue(lhs);
        unsigned rhsId = addMaskValue(rhs);
        if (lhsId == ~0U || rhsId == ~0U) {
            return success();
        }
        unsigned lhsRoot = findMask(lhsId);
        unsigned rhsRoot = findMask(rhsId);
        if (lhsRoot == rhsRoot) {
            return success();
        }

        MaskNode& lhsNode = maskNodes[lhsRoot];
        MaskNode& rhsNode = maskNodes[rhsRoot];
        if (lhsNode.requestedLayout && rhsNode.requestedLayout && lhsNode.requestedLayout != rhsNode.requestedLayout) {
            return op->emitError() << kVMIDiagLayoutContractPrefix << "conflicting mask layouts "
                                   << lhsNode.requestedLayout << " and " << rhsNode.requestedLayout;
        }
        rhsNode.parent = lhsRoot;
        if (!lhsNode.requestedLayout) {
            lhsNode.requestedLayout = rhsNode.requestedLayout;
        }
        return success();
    }

    VMILayoutAttr getContiguousLayout() const { return VMILayoutAttr::getContiguous(ctx); }

    LogicalResult collect()
    {
        module.walk([this](Operation* op) {
            for (Value result : op->getResults()) {
                addDataValue(result);
                addMaskValue(result);
            }
            for (Region& region : op->getRegions()) {
                for (Block& block : region) {
                    for (BlockArgument arg : block.getArguments()) {
                        addDataValue(arg);
                        addMaskValue(arg);
                    }
                }
            }
        });
        return success();
    }

    static std::optional<WalkResult> constraintResult(LogicalResult result)
    {
        return failed(result) ? WalkResult::interrupt() : WalkResult::advance();
    }

    LogicalResult addSwitchConstraints(cf::SwitchOp switchOp)
    {
        if (failed(addBranchConstraints(switchOp.getDefaultDestination(), switchOp.getDefaultOperands(), switchOp))) {
            return failure();
        }
        for (auto [destination, operands] : llvm::zip(switchOp.getCaseDestinations(), switchOp.getCaseOperands())) {
            if (failed(addBranchConstraints(destination, operands, switchOp))) {
                return failure();
            }
        }
        return success();
    }

    std::optional<WalkResult> addControlFlowConstraint(Operation* op)
    {
        return llvm::TypeSwitch<Operation*, std::optional<WalkResult>>(op)
            .Case<scf::IfOp>([this](auto controlOp) { return constraintResult(addIfConstraints(controlOp)); })
            .Case<scf::ExecuteRegionOp>(
                [this](auto controlOp) { return constraintResult(addExecuteRegionConstraints(controlOp)); })
            .Case<scf::IndexSwitchOp>(
                [this](auto controlOp) { return constraintResult(addIndexSwitchConstraints(controlOp)); })
            .Case<scf::WhileOp>([this](auto controlOp) { return constraintResult(addWhileConstraints(controlOp)); })
            .Case<scf::ForOp>([this](auto controlOp) { return constraintResult(addForConstraints(controlOp)); })
            .Case<cf::BranchOp>([this, op](cf::BranchOp branch) {
                return constraintResult(addBranchConstraints(branch.getDest(), branch.getDestOperands(), op));
            })
            .Case<cf::CondBranchOp>([this, op](cf::CondBranchOp branch) {
                bool failedToConstrain =
                    failed(addBranchConstraints(branch.getTrueDest(), branch.getTrueDestOperands(), op)) ||
                    failed(addBranchConstraints(branch.getFalseDest(), branch.getFalseDestOperands(), op));
                return constraintResult(failure(failedToConstrain));
            })
            .Case<cf::SwitchOp>([this](auto switchOp) { return constraintResult(addSwitchConstraints(switchOp)); })
            .Case<func::ReturnOp>([this](auto returnOp) { return constraintResult(addReturnConstraints(returnOp)); })
            .Case<func::CallOp>([this](auto callOp) { return constraintResult(addCallConstraints(callOp)); })
            .Default([](Operation*) { return std::nullopt; });
    }

    std::optional<WalkResult> addMemoryAndControlConstraint(Operation* op)
    {
        if (auto result = addControlFlowConstraint(op)) {
            return result;
        }
        return std::nullopt;
    }

    WalkResult validateUnconstrainedOperation(Operation* op) const
    {
        bool isIndirectCall = op->getName().getStringRef() == "func.call_indirect";
        if (isIndirectCall) {
            if (hasVMIValueTypes(op)) {
                op->emitError() << kVMIDiagLayoutContractPrefix
                                << "VMI typed call requires a direct internal callee with a body";
                return WalkResult::interrupt();
            }
            return WalkResult::advance();
        }
        if (auto funcOp = dyn_cast<func::FuncOp>(op)) {
            bool invalidDeclaration = funcOp.empty() && hasVMIFunctionType(funcOp);
            if (invalidDeclaration) {
                funcOp.emitError() << kVMIDiagLayoutContractPrefix
                                   << "VMI typed function declaration requires an explicit "
                                      "external ABI materialization plan";
                return WalkResult::interrupt();
            }
        }
        return WalkResult::advance();
    }

    WalkResult addConstraint(Operation* op)
    {
        if (auto result = addMemoryAndControlConstraint(op)) {
            return *result;
        }
        return validateUnconstrainedOperation(op);
    }

    LogicalResult addConstraints()
    {
        WalkResult result = module.walk([this](Operation* op) { return addConstraint(op); });
        return failure(result.wasInterrupted());
    }

    LogicalResult uniteEquivalentValues(Value lhs, Value rhs, Operation* op)
    {
        if (failed(uniteDataEquivalent(lhs, rhs, op))) {
            return failure();
        }
        return uniteMask(lhs, rhs, op);
    }

    LogicalResult addIfConstraints(scf::IfOp ifOp)
    {
        for (OpResult result : ifOp->getResults()) {
            unsigned resultNo = result.getResultNumber();
            for (Region* region : {&ifOp.getThenRegion(), &ifOp.getElseRegion()}) {
                if (region->empty()) {
                    continue;
                }
                auto yieldOp = dyn_cast<scf::YieldOp>(region->front().getTerminator());
                if (!yieldOp || resultNo >= yieldOp.getNumOperands()) {
                    continue;
                }
                if (failed(uniteEquivalentValues(result, yieldOp.getOperand(resultNo), ifOp))) {
                    return failure();
                }
            }
        }
        return success();
    }

    LogicalResult addYieldConstraints(ResultRange results, scf::YieldOp yieldOp, Operation* op)
    {
        for (auto [index, result] : llvm::enumerate(results)) {
            if (index >= yieldOp.getNumOperands()) {
                break;
            }
            if (failed(uniteEquivalentValues(result, yieldOp.getOperand(index), op))) {
                return failure();
            }
        }
        return success();
    }

    LogicalResult addExecuteRegionConstraints(scf::ExecuteRegionOp executeOp)
    {
        WalkResult result = executeOp.getRegion().walk([this, executeOp](scf::YieldOp yieldOp) mutable {
            const bool belongsToExecuteRegion = yieldOp->getParentOp() == executeOp.getOperation();
            if (!belongsToExecuteRegion) {
                return WalkResult::advance();
            }
            if (failed(addYieldConstraints(executeOp->getResults(), yieldOp, executeOp))) {
                return WalkResult::interrupt();
            }
            return WalkResult::advance();
        });
        return failure(result.wasInterrupted());
    }

    LogicalResult addIndexSwitchConstraints(scf::IndexSwitchOp indexSwitchOp)
    {
        auto addBlockTerminator = [this, indexSwitchOp](Block& block) mutable -> LogicalResult {
            auto yieldOp = dyn_cast<scf::YieldOp>(block.getTerminator());
            if (!yieldOp) {
                return success();
            }
            return addYieldConstraints(indexSwitchOp->getResults(), yieldOp, indexSwitchOp);
        };
        if (failed(addBlockTerminator(indexSwitchOp.getDefaultBlock()))) {
            return failure();
        }
        for (unsigned idx = 0, e = indexSwitchOp.getNumCases(); idx < e; ++idx) {
            if (failed(addBlockTerminator(indexSwitchOp.getCaseBlock(idx)))) {
                return failure();
            }
        }
        return success();
    }

    LogicalResult addWhileConstraints(scf::WhileOp whileOp)
    {
        return VMIControlFlowSupport::addWhileConstraints(
            whileOp, [this](Value lhs, Value rhs, Operation* op) { return uniteEquivalentValues(lhs, rhs, op); });
    }

    LogicalResult addForConstraints(scf::ForOp forOp)
    {
        return VMIControlFlowSupport::addForConstraints(
            forOp, [this](Value lhs, Value rhs, Operation* op) { return uniteEquivalentValues(lhs, rhs, op); });
    }

    LogicalResult addBranchConstraints(Block* dest, OperandRange operands, Operation* op)
    {
        if (!dest) {
            return success();
        }
        for (auto [index, operand] : llvm::enumerate(operands)) {
            if (index >= dest->getNumArguments()) {
                break;
            }
            if (failed(uniteEquivalentValues(operand, dest->getArgument(index), op))) {
                return failure();
            }
        }
        return success();
    }

    LogicalResult addReturnConstraints(func::ReturnOp returnOp)
    {
        auto func = returnOp->getParentOfType<func::FuncOp>();
        if (!func) {
            return success();
        }

        auto it = firstReturnOperandsByFunc.find(func);
        if (it == firstReturnOperandsByFunc.end()) {
            SmallVector<Value> operands(returnOp.getOperands());
            firstReturnOperandsByFunc.try_emplace(func, std::move(operands));
            return success();
        }

        ArrayRef<Value> firstOperands = it->second;
        for (auto [index, operand] : llvm::enumerate(returnOp.getOperands())) {
            if (index >= firstOperands.size()) {
                break;
            }
            if (failed(uniteEquivalentValues(firstOperands[index], operand, returnOp))) {
                return failure();
            }
        }
        return success();
    }

    bool hasVMIValueTypes(Operation* op) const
    {
        return llvm::any_of(op->getOperandTypes(), containsNestedVMIType) ||
               llvm::any_of(op->getResultTypes(), containsNestedVMIType);
    }

    bool hasVMIFunctionType(func::FuncOp func) const
    {
        FunctionType type = func.getFunctionType();
        return llvm::any_of(type.getInputs(), containsNestedVMIType) ||
               llvm::any_of(type.getResults(), containsNestedVMIType);
    }

    LogicalResult addCallConstraints(func::CallOp callOp)
    {
        if (!hasVMIValueTypes(callOp)) {
            return success();
        }

        auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(callOp, callOp.getCalleeAttr());
        if (!callee || callee.empty()) {
            return callOp.emitError() << kVMIDiagLayoutContractPrefix
                                      << "VMI typed call requires a direct internal callee with a body";
        }

        for (auto [operand, argument] : llvm::zip(callOp.getOperands(), callee.getArguments())) {
            if (failed(uniteEquivalentValues(operand, argument, callOp))) {
                return failure();
            }
        }

        SmallVector<func::ReturnOp> returns;
        callee.walk([&returns](func::ReturnOp returnOp) { returns.push_back(returnOp); });
        for (func::ReturnOp returnOp : returns) {
            for (auto [index, result] : llvm::enumerate(callOp.getResults())) {
                if (index >= returnOp.getNumOperands()) {
                    break;
                }
                if (failed(uniteEquivalentValues(result, returnOp.getOperand(index), callOp))) {
                    return failure();
                }
            }
        }
        return success();
    }

    FailureOr<Value> materializeLayoutValue(Value value, Type targetType, Location loc, OpBuilder& builder) const
    {
        if (value.getType() == targetType) {
            return value;
        }

        if (auto sourceType = dyn_cast<VMIVRegType>(value.getType())) {
            auto targetVRegType = dyn_cast<VMIVRegType>(targetType);
            if (!targetVRegType || sourceType.getElementCount() != targetVRegType.getElementCount() ||
                sourceType.getElementType() != targetVRegType.getElementType()) {
                return failure();
            }
            return builder.create<VMIEnsureLayoutOp>(loc, targetVRegType, value).getResult();
        }

        if (auto sourceType = dyn_cast<VMIMaskType>(value.getType())) {
            auto targetMaskType = dyn_cast<VMIMaskType>(targetType);
            if (!targetMaskType || sourceType.getElementCount() != targetMaskType.getElementCount() ||
                sourceType.getGranularity() != targetMaskType.getGranularity()) {
                return failure();
            }
            return builder.create<VMIEnsureMaskLayoutOp>(loc, targetMaskType, value).getResult();
        }

        return failure();
    }

    LogicalResult materializeCallOperands(IRRewriter& rewriter)
    {
        WalkResult result = module.walk([this, &rewriter](func::CallOp call) {
            auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(call, call.getCalleeAttr());
            if (!callee || callee.empty()) {
                return WalkResult::advance();
            }

            rewriter.setInsertionPoint(call);
            for (auto [index, operand] : llvm::enumerate(call.getOperands())) {
                if (index >= callee.getNumArguments()) {
                    break;
                }
                Type targetType = callee.getArgument(index).getType();
                if (!isa<VMIVRegType, VMIMaskType>(targetType)) {
                    continue;
                }
                FailureOr<Value> materialized = materializeLayoutValue(operand, targetType, call.getLoc(), rewriter);
                if (failed(materialized)) {
                    return WalkResult::interrupt();
                }
                call->setOperand(index, *materialized);
            }
            return WalkResult::advance();
        });
        return failure(result.wasInterrupted());
    }

    WalkResult materializeReturnOperands(func::ReturnOp ret, ArrayRef<Type> resultTypes, IRRewriter& rewriter) const
    {
        rewriter.setInsertionPoint(ret);
        for (auto [index, operand] : llvm::enumerate(ret.getOperands())) {
            if (index >= resultTypes.size()) {
                break;
            }
            Type targetType = resultTypes[index];
            if (!targetType || !isa<VMIVRegType, VMIMaskType>(targetType)) {
                continue;
            }
            FailureOr<Value> materialized = materializeLayoutValue(operand, targetType, ret.getLoc(), rewriter);
            if (failed(materialized)) {
                return WalkResult::interrupt();
            }
            ret->setOperand(index, *materialized);
        }
        return WalkResult::advance();
    }

    SmallVector<Type> getBoundaryResultTypes(func::FuncOp func)
    {
        SmallVector<Type> resultTypes = getConsistentCallResultTypes(module, func);
        FunctionType declared = func.getFunctionType();
        if (resultTypes.empty()) {
            // Match rewriteFunctionType: an explicit ABI wins; otherwise the
            // first return determines the unannotated function result type.
            // Every other return must materialize that same representation.
            auto first = firstReturnOperandsByFunc.find(func);
            resultTypes.reserve(declared.getNumResults());
            for (auto [index, type] : llvm::enumerate(declared.getResults())) {
                if (getVMIExplicitLayout(type)) {
                    resultTypes.push_back(type);
                } else if (first != firstReturnOperandsByFunc.end() && index < first->second.size()) {
                    resultTypes.push_back(first->second[index].getType());
                } else {
                    resultTypes.push_back(Type{});
                }
            }
        } else {
            // A call site unifies its result with the callee's return operand, so
            // the consistent call type can already spell the producer's natural
            // layout.  The declared explicit result is the stronger ABI contract;
            // materialize it on this path too, or rewriteFunctionType would keep
            // the annotated signature while the return kept the natural layout.
            for (auto [index, type] : llvm::enumerate(resultTypes)) {
                bool hasDeclaredResult = index < declared.getNumResults();
                bool declaredExplicit =
                    hasDeclaredResult && static_cast<bool>(getVMIExplicitLayout(declared.getResult(index)));
                if (declaredExplicit) {
                    resultTypes[index] = declared.getResult(index);
                }
            }
        }
        return resultTypes;
    }

    LogicalResult materializeFunctionReturns(IRRewriter& rewriter)
    {
        WalkResult result = module.walk([this, &rewriter](func::FuncOp func) {
            SmallVector<Type> resultTypes = getBoundaryResultTypes(func);
            bool hasBoundaryResult = llvm::any_of(resultTypes, [](Type type) { return static_cast<bool>(type); });
            if (!hasBoundaryResult) {
                return WalkResult::advance();
            }
            WalkResult nested = func.walk([this, &resultTypes, &rewriter](func::ReturnOp ret) {
                return materializeReturnOperands(ret, resultTypes, rewriter);
            });
            return nested.wasInterrupted() ? WalkResult::interrupt() : WalkResult::advance();
        });
        return failure(result.wasInterrupted());
    }

    LogicalResult materializeCallBoundaries()
    {
        IRRewriter rewriter(ctx);
        if (failed(materializeCallOperands(rewriter))) {
            return failure();
        }
        return materializeFunctionReturns(rewriter);
    }

    std::unique_ptr<VMILayoutPropagator> createPropagator() { return std::make_unique<VMILayoutPropagator>(module); }

    static LogicalResult mergePlan(const VMILayoutPlan& source, VMILayoutPlan& result)
    {
        if (source.loadSafetyPolicy != result.loadSafetyPolicy) {
            return failure();
        }
        for (const auto& assignment : source.valueLayouts) {
            auto [it, inserted] = result.valueLayouts.try_emplace(assignment.first, assignment.second);
            if (!inserted && it->second != assignment.second) {
                return failure();
            }
        }
        for (const auto& assignment : source.useLayouts) {
            auto [it, inserted] = result.useLayouts.try_emplace(assignment.first, assignment.second);
            if (!inserted && it->second != assignment.second) {
                return failure();
            }
        }
        for (const auto& selection : source.selectedRelations) {
            auto [it, inserted] = result.selectedRelations.try_emplace(selection.first, selection.second);
            if (!inserted && it->second != selection.second) {
                return failure();
            }
        }
        for (const auto& selection : source.selectedPatterns) {
            auto [it, inserted] = result.selectedPatterns.try_emplace(selection.first, selection.second);
            if (!inserted && it->second != selection.second) {
                return failure();
            }
        }
        return success();
    }

    FailureOr<VMILayoutPlan> selectLayoutPlan()
    {
        VMILayoutPlannerOptions options = plannerOptions;
        auto selected = selectCostedVMILayoutPlans(module, options);
        if (failed(selected)) {
            return failure();
        }
        VMILayoutPlan merged;
        merged.loadSafetyPolicy = options.loadSafetyPolicy;
        for (const VMILayoutPlan& plan : selected->plans) {
            if (failed(mergePlan(plan, merged))) {
                return failure();
            }
        }
        return merged;
    }
    LogicalResult seedStructuralValues(VMILayoutPropagator& propagator)
    {
        // Structural operations are intentionally absent from the relation graph.
        // Seed only their still-unassigned transport values here; an existing
        // solver assignment always wins and is never replaced by this ABI
        // fallback.  This must precede structural edge matching so components
        // made entirely of ABI transport have a concrete source layout.
        LogicalResult structuralValues = success();
        // Transport results without a solver choice inherit an assigned yield
        // source before ABI fallback. Otherwise a return use would arbitrarily
        // seed contiguous and introduce a conversion at every region exit.
        module.walk([&](scf::YieldOp yield) {
            Operation* parent = yield->getParentOp();
            bool isRegionResult = isa<scf::IfOp, scf::ExecuteRegionOp, scf::IndexSwitchOp>(parent);
            if (failed(structuralValues)) {
                return;
            }
            if (!isRegionResult) {
                return;
            }
            for (auto [index, result] : llvm::enumerate(parent->getResults())) {
                bool hasOperand = index < yield.getNumOperands();
                if (!hasOperand || propagator.getRequestedOrCurrentLayout(result)) {
                    continue;
                }
                VMILayoutAttr layout = propagator.getRequestedOrCurrentLayout(yield.getOperand(index));
                if (layout) {
                    structuralValues = propagator.installPlanned(result, layout);
                    if (failed(structuralValues)) {
                        return;
                    }
                }
            }
        });
        return structuralValues;
    }

    LogicalResult seedStructuralDefaults(VMILayoutPropagator& propagator)
    {
        LogicalResult structuralValues = success();
        module.walk([&](Operation* op) {
            const bool isStructural =
                isa<scf::IfOp, scf::ForOp, scf::WhileOp, scf::YieldOp, scf::ConditionOp, cf::BranchOp, cf::CondBranchOp,
                    cf::SwitchOp, func::CallOp, func::ReturnOp>(op);
            if (failed(structuralValues) || !isStructural) {
                return;
            }
            auto seed = [&](Value value) {
                if (!value || !isa<VMIVRegType, VMIMaskType>(value.getType()) ||
                    propagator.getRequestedOrCurrentLayout(value)) {
                    return;
                }
                structuralValues = propagator.installPlanned(value, VMILayoutAttr::getContiguous(value.getContext()));
            };
            for (Value operand : op->getOperands()) {
                seed(operand);
            }
            if (isa<scf::WhileOp>(op)) {
                for (Value result : op->getResults()) {
                    seed(result);
                }
            }
        });
        return structuralValues;
    }

    using EdgeVisitor = llvm::function_ref<void(OpOperand&, Value)>;

    static void visitBranchOperands(Operation* branch, unsigned offset, unsigned count, Block* dest, EdgeVisitor visit)
    {
        for (unsigned i = 0; i < std::min(count, dest->getNumArguments()); ++i) {
            visit(branch->getOpOperand(offset + i), dest->getArgument(i));
        }
    }

    static void visitYieldResults(Block& block, ResultRange results, bool layoutValuesOnly, EdgeVisitor visit)
    {
        auto yield = dyn_cast<scf::YieldOp>(block.getTerminator());
        if (!yield) {
            return;
        }
        for (auto [index, result] : llvm::enumerate(results)) {
            if (index >= yield.getNumOperands()) {
                break;
            }
            if (!layoutValuesOnly || isa<VMIVRegType, VMIMaskType>(result.getType())) {
                visit(yield->getOpOperand(index), result);
            }
        }
    }

    static void visitStructuralEdges(Operation* op, EdgeVisitor visit)
    {
        if (auto branch = dyn_cast<cf::BranchOp>(op)) {
            visitBranchOperands(op, 0, branch.getDestOperands().size(), branch.getDest(), visit);
        } else if (auto branch = dyn_cast<cf::CondBranchOp>(op)) {
            unsigned trueCount = branch.getTrueDestOperands().size();
            visitBranchOperands(op, 1, trueCount, branch.getTrueDest(), visit);
            visitBranchOperands(op, 1 + trueCount, branch.getFalseDestOperands().size(), branch.getFalseDest(), visit);
        } else if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
            for (Region* region : {&ifOp.getThenRegion(), &ifOp.getElseRegion()}) {
                if (!region->empty()) {
                    visitYieldResults(region->front(), op->getResults(), true, visit);
                }
            }
        } else if (auto execute = dyn_cast<scf::ExecuteRegionOp>(op)) {
            for (Block& block : execute.getRegion()) {
                visitYieldResults(block, op->getResults(), false, visit);
            }
        } else if (auto switchOp = dyn_cast<scf::IndexSwitchOp>(op)) {
            visitYieldResults(switchOp.getDefaultBlock(), op->getResults(), false, visit);
            for (unsigned i = 0; i < switchOp.getNumCases(); ++i) {
                visitYieldResults(switchOp.getCaseBlock(i), op->getResults(), false, visit);
            }
        }
    }

    LogicalResult matchStructuralEdges(VMILayoutPropagator& propagator)
    {
        // Structural edges do not have operation relations, but their operand
        // uses must still match the layout of the destination value.  Record the
        // edge requirement as a use assignment; this preserves the producer's
        // primary layout and lets the propagator materialize one conversion at the
        // edge when necessary.
        LogicalResult structuralEdges = success();
        auto matchEdge = [&](OpOperand& edge, Value destination) {
            if (!isa<VMIVRegType, VMIMaskType>(destination.getType()) &&
                !isa<VMIVRegType, VMIMaskType>(edge.get().getType())) {
                return;
            }
            VMILayoutAttr layout = propagator.getRequestedOrCurrentLayout(destination);
            // Structural transport results/arguments can be untyped before this
            // pass.  In that case the edge source is the validated layout seed;
            // install it on the destination first, then constrain the edge use.
            if (!layout) {
                layout = propagator.getRequestedOrCurrentLayout(edge.get());
            }
            if (!layout || failed(propagator.installPlanned(destination, layout)) ||
                failed(propagator.installPlanned(edge, layout))) {
                structuralEdges = failure();
            }
        };
        module.walk([&](Operation* op) {
            if (failed(structuralEdges)) {
                return;
            }
            visitStructuralEdges(op, matchEdge);
        });
        return structuralEdges;
    }

    LogicalResult matchWhileLayouts(VMILayoutPropagator& propagator)
    {
        LogicalResult structuralLoops = success();
        module.walk([&](scf::WhileOp whileOp) {
            if (failed(structuralLoops)) {
                return;
            }
            structuralLoops =
                VMIControlFlowSupport::addWhileConstraints(whileOp, [&](Value lhs, Value rhs, Operation*) {
                    VMILayoutAttr lhsLayout = propagator.getRequestedOrCurrentLayout(lhs);
                    VMILayoutAttr rhsLayout = propagator.getRequestedOrCurrentLayout(rhs);
                    VMILayoutAttr layout = lhsLayout ? lhsLayout : rhsLayout;
                    if (!layout) {
                        return success();
                    }
                    if (failed(propagator.installPlanned(lhs, layout)) ||
                        failed(propagator.installPlanned(rhs, layout))) {
                        return failure();
                    }
                    return success();
                });
        });
        return structuralLoops;
    }

    LogicalResult seedBlockArguments(Block& block, VMILayoutPropagator& propagator)
    {
        for (BlockArgument arg : block.getArguments()) {
            if (!isa<VMIVRegType, VMIMaskType>(arg.getType()) || getVMIExplicitLayout(arg.getType())) {
                continue;
            }
            if (propagator.getRequestedOrCurrentLayout(arg)) {
                continue;
            }
            if (failed(propagator.installPlanned(arg, VMILayoutAttr::getContiguous(arg.getContext())))) {
                return failure();
            }
        }
        return success();
    }

    LogicalResult seedTransportArguments(VMILayoutPropagator& propagator)
    {
        // CFG block arguments are structural transport values and are not
        // selected operation relations. Give an untyped transport argument the
        // stable dense primary layout; branch operands remain hard-equal to the
        // destination argument and are not independently re-selected here.
        LogicalResult transportArgs = success();
        module.walk([&](Operation* op) {
            if (failed(transportArgs)) {
                return;
            }
            for (Region& region : op->getRegions()) {
                for (Block& block : region) {
                    transportArgs = seedBlockArguments(block, propagator);
                    if (failed(transportArgs)) {
                        return;
                    }
                }
            }
        });
        return transportArgs;
    }

    LogicalResult seedUnplannedResults(VMILayoutPropagator& propagator)
    {
        // The plan states a relation for every op whose layout it decides.  The
        // unified spellings that -vmi-lower-unified-to-legacy replaces after layout
        // assignment state none - upstream's own constraint walk constrains only
        // their legacy forms, and the lowering decides their layout from the value
        // it is handed - so an op result the plan did not cover takes the same
        // stable dense primary layout this pass already gives an untyped transport
        // argument.  The pass invariant requires the whole result type tree to be
        // layout-assigned, so leaving such a result bare is not an option.
        LogicalResult unplannedResults = success();
        module.walk([&](Operation* op) {
            if (failed(unplannedResults)) {
                return;
            }
            for (OpResult result : op->getResults()) {
                if (!isa<VMIVRegType, VMIMaskType>(result.getType()) || getVMIExplicitLayout(result.getType())) {
                    continue;
                }
                if (propagator.getRequestedOrCurrentLayout(result)) {
                    continue;
                }
                if (failed(propagator.installPlanned(result, VMILayoutAttr::getContiguous(result.getContext())))) {
                    unplannedResults = failure();
                    return;
                }
            }
        });
        return unplannedResults;
    }

    LogicalResult applyLayouts()
    {
        std::unique_ptr<VMILayoutPropagator> propagator = createPropagator();
        FailureOr<VMILayoutPlan> plan = selectLayoutPlan();
        if (failed(plan)) {
            return failure();
        }
        if (failed(commitVMILayoutPlan(*plan, *propagator))) {
            return failure();
        }
        if (failed(seedStructuralValues(*propagator)) || failed(seedStructuralDefaults(*propagator)) ||
            failed(matchStructuralEdges(*propagator)) || failed(matchWhileLayouts(*propagator)) ||
            failed(seedTransportArguments(*propagator)) || failed(seedUnplannedResults(*propagator))) {
            return failure();
        }
        // The cost plan is the sole layout decision.  The propagator has already
        // performed the read-only constraint propagation required by the plan in
        // commitVMILayoutPlan; submitting the legacy priority seeds here would
        // select a second, potentially different layout after the plan was
        // committed.
        IRRewriter rewriter(ctx);
        return propagator->apply(rewriter);
    }

    void rewriteFunctionType()
    {
        module.walk([this](func::FuncOp func) {
            if (func.empty()) {
                return;
            }

            SmallVector<Type> inputs = getFunctionInputTypes(func);
            SmallVector<Type> results;
            FunctionType declaredType = func.getFunctionType();
            auto it = firstReturnOperandsByFunc.find(func);
            SmallVector<Type> callResultTypes = getConsistentCallResultTypes(module, func);
            if (!callResultTypes.empty()) {
                for (auto [index, type] : llvm::enumerate(callResultTypes)) {
                    Type declared;
                    if (index < declaredType.getNumResults()) {
                        declared = declaredType.getResults()[index];
                    }
                    // The call-site types normally carry the callee ABI, but a declared
                    // explicit result layout is the stronger public contract.  Keep it
                    // on this path too so a rewritten call result cannot drop it.
                    results.push_back(declared && getVMIExplicitLayout(declared) ? declared : type);
                }
            } else if (it != firstReturnOperandsByFunc.end()) {
                for (auto [index, operand] : llvm::enumerate(it->second)) {
                    Type declared;
                    if (index < declaredType.getNumResults()) {
                        declared = declaredType.getResults()[index];
                    }
                    // An explicit function result layout is the ABI contract.  The
                    // solver may have given the returned SSA value its natural layout
                    // and materialized an ensure at the return; the natural layout must
                    // never leak into the signature.  An unannotated result keeps the
                    // existing behavior and adopts the value's type.
                    results.push_back(declared && getVMIExplicitLayout(declared) ? declared : operand.getType());
                }
            } else {
                FunctionType functionType = func.getFunctionType();
                for (Type type : functionType.getResults()) {
                    if (auto vregType = dyn_cast<VMIVRegType>(type)) {
                        results.push_back(VMIVRegType::get(
                            ctx, vregType.getElementCount(), vregType.getElementType(), getContiguousLayout()));
                    } else if (auto maskType = dyn_cast<VMIMaskType>(type)) {
                        results.push_back(
                            VMIMaskType::get(ctx, maskType.getElementCount(), "b32", getContiguousLayout()));
                    } else {
                        results.push_back(type);
                    }
                }
            }

            func.setFunctionType(FunctionType::get(ctx, inputs, results));
        });
    }

    LogicalResult run()
    {
        if (failed(collect())) {
            return failure();
        }
        if (failed(addConstraints())) {
            return failure();
        }
        if (failed(applyLayouts())) {
            return failure();
        }
        if (failed(materializeCallBoundaries())) {
            return failure();
        }
        rewriteFunctionType();
        return validateVMILayoutAssignedIR(
            module, nullptr, // diagOS = nullptr
            false); // verifyHelperSupport = false
    }

    ModuleOp module;
    MLIRContext* ctx;
    VMILoadSafetyPolicy loadSafety;
    VMILayoutPlannerOptions plannerOptions;
    DenseMap<Value, unsigned> dataIds;
    DenseMap<Value, unsigned> maskIds;
    DenseMap<func::FuncOp, SmallVector<Value>> firstReturnOperandsByFunc;
    SmallVector<DataNode> dataNodes;
    SmallVector<MaskNode> maskNodes;
};

struct VMILayoutAssignmentPass : public mlir::pto::impl::VMILayoutAssignmentBase<VMILayoutAssignmentPass> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VMILayoutAssignmentPass)

    VMILayoutAssignmentPass() : mlir::pto::impl::VMILayoutAssignmentBase<VMILayoutAssignmentPass>() {}

    explicit VMILayoutAssignmentPass(const VMILayoutAssignmentOptions& options)
        : mlir::pto::impl::VMILayoutAssignmentBase<VMILayoutAssignmentPass>(options)
    {}

    void runOnOperation() override
    {
        std::optional<VMILoadSafetyPolicy> loadSafetyPolicy = parseVMILoadSafetyPolicy(loadSafety);
        if (!loadSafetyPolicy) {
            getOperation().emitError() << "invalid load-safety value \"" << loadSafety
                                       << "\"; expected \"policy\", \"warn\" or "
                                          "\"error\"";
            signalPassFailure();
            return;
        }
        if (maxFrontierEntries == 0 || maxTransitions == 0) {
            getOperation().emitError("VMI layout search budgets must be positive");
            signalPassFailure();
            return;
        }
        VMILayoutPlannerOptions options;
        options.loadSafetyPolicy = *loadSafetyPolicy;
        options.maxFrontierEntriesPerComponent = maxFrontierEntries;
        options.maxTransitionsPerComponent = maxTransitions;
        LayoutSolver solver(getOperation(), options);
        if (failed(solver.run())) {
            signalPassFailure();
            return;
        }
        // A repeated assignment after lowering has no VMI values to assign.
        // Do not introduce handoff metadata into an already lowered module.
        if (solver.dataNodes.empty() && solver.maskNodes.empty()) {
            return;
        }
        auto recordedPolicy = StringAttr::get(&getContext(), stringifyVMILoadSafetyPolicy(*loadSafetyPolicy));
        getOperation().walk([&](ModuleOp module) { module->setAttr(kVMILayoutLoadSafetyAttr, recordedPolicy); });
    }
};

} // namespace

std::unique_ptr<Pass> mlir::pto::createVMILayoutAssignmentPass() { return std::make_unique<VMILayoutAssignmentPass>(); }

std::unique_ptr<Pass> mlir::pto::createVMILayoutAssignmentPass(const VMILayoutAssignmentOptions& options)
{
    return std::make_unique<VMILayoutAssignmentPass>(options);
}
