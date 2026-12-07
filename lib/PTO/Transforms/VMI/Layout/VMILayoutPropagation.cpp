// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

//===- VMILayoutPropagation.cpp - VMI layout plan commit/materialization
//---===//
//===----------------------------------------------------------------------===//
//
// This file owns the plan-commit state and the materialization half of VMI
// layout assignment.  The costed planner selects a complete layout plan,
// commits it through installPlanned(), and apply() materializes the primary
// assignments and per-consumer use-conflict conversions, matching mainline.  Layout
// decisions belong to the VMIPAT relation catalog and the cost solver; this
// file must not grow a second transfer/propagation decision path.

#include "PTO/Transforms/VMILayoutPropagation.h"

#include "PTO/IR/VMIUtils.h"
#include "PTO/Support/CodeConstants.h"

using namespace mlir;
using namespace mlir::pto;

VMILayoutPropagator::VMILayoutPropagator(Operation *scope)
    : scope(scope), ctx(scope ? scope->getContext() : nullptr) {}

bool VMILayoutPropagator::isLayoutValue(Value value) const {
  return isa<VMIVRegType, VMIMaskType>(value.getType());
}

VMILayoutAttr VMILayoutPropagator::getCurrentLayout(Value value) const {
  if (auto type = dyn_cast<VMIVRegType>(value.getType())) {
    return type.getLayoutAttr();
  }
  if (auto type = dyn_cast<VMIMaskType>(value.getType())) {
    return type.getLayoutAttr();
  }
  return {};
}

Type VMILayoutPropagator::getTypeWithLayout(Value value,
                                            VMILayoutAttr layout) const {
  if (auto type = dyn_cast<VMIVRegType>(value.getType())) {
      return VMIVRegType::get(ctx, type.getElementCount(), type.getElementType(), layout);
  }
  if (auto type = dyn_cast<VMIMaskType>(value.getType())) {
    return VMIMaskType::get(ctx, type.getElementCount(), type.getGranularity(),
                            layout);
  }
  return {};
}

VMILayoutAttr VMILayoutPropagator::getRequestedLayout(Value value) const {
  auto it = assignments.find(value);
  if (it == assignments.end()) {
    return {};
  }
  return it->second.layout;
}

VMILayoutAttr VMILayoutPropagator::getRequestedLayout(OpOperand& operand) const
{
    const VMIValueLayoutAssignment* assignment = lookup(operand.get());
    if (!assignment) {
        return {};
    }
    for (const VMILayoutConflict& conflict : assignment->conflicts) {
        if (conflict.operand == &operand) {
            return conflict.layout;
        }
    }
    return assignment->layout;
}

LogicalResult VMILayoutPropagator::installPlanned(Value value, VMILayoutAttr layout)
{
    if (!layout || !isLayoutValue(value)) {
        return failure();
    }
    auto [it, inserted] = assignments.try_emplace(value);
    if (inserted) {
        orderedValues.push_back(value);
    }
    VMIValueLayoutAssignment& assignment = it->second;
    if (assignment.layout && assignment.layout != layout) {
        return failure();
    }
    assignment.layout = layout;
    return success();
}

LogicalResult VMILayoutPropagator::installPlanned(OpOperand& operand, VMILayoutAttr layout)
{
    if (!layout || !isLayoutValue(operand.get())) {
        return failure();
    }
    auto [it, inserted] = assignments.try_emplace(operand.get());
    if (inserted) {
        orderedValues.push_back(operand.get());
    }
    VMIValueLayoutAssignment& assignment = it->second;
    if (!assignment.layout) {
        VMILayoutAttr current = getCurrentLayout(operand.get());
        // Structural transport values (for example SCF region results) may be
        // intentionally untyped before the solver commits its canonical layout.
        // The validated use relation is the only available primary seed in that
        // case; ordinary producer values still keep their explicit type layout.
        assignment.layout = current ? current : layout;
    }
    if (assignment.layout == layout) {
        return success();
    }
    return addUseConflict(operand, assignment, layout);
}

void VMILayoutPropagator::endExactRequests() {}

VMILayoutAttr VMILayoutPropagator::getRequestedOrCurrentLayout(Value value) const
{
    if (VMILayoutAttr layout = getRequestedLayout(value)) {
        return layout;
    }
    return getCurrentLayout(value);
}

const VMIValueLayoutAssignment* VMILayoutPropagator::lookup(Value value) const
{
    auto it = assignments.find(value);
    if (it == assignments.end()) {
        return nullptr;
    }
    return &it->second;
}

LogicalResult VMILayoutPropagator::addUseConflict(
    OpOperand& operand, VMIValueLayoutAssignment& assignment, VMILayoutAttr layout) const
{
    for (VMILayoutConflict& conflict : assignment.conflicts) {
        if (conflict.operand != &operand) {
            continue;
        }
        if (conflict.layout == layout) {
            return success();
        }
        return success();
    }
    assignment.conflicts.push_back(VMILayoutConflict{&operand, layout});
    return success();
}

bool VMILayoutPropagator::isTypeRewriteable(Value value) const {
  auto result = dyn_cast<OpResult>(value);
  if (result) {
    Operation *definingOp = result.getDefiningOp();
    if (!definingOp || !scope) {
      return false;
    }
    return definingOp == scope || scope->isAncestor(definingOp);
  }

  auto arg = dyn_cast<BlockArgument>(value);
  if (!arg || !scope) {
    return false;
  }
  Operation *parentOp = arg.getOwner()->getParentOp();
  return parentOp && (parentOp == scope || scope->isAncestor(parentOp));
}

FailureOr<Value> VMILayoutPropagator::materializeAt(Value source,
                                                    VMILayoutAttr layout,
                                                    RewriterBase &rewriter,
                                                    Location loc) const {
  VMILayoutAttr sourceLayout = getCurrentLayout(source);
  if (!sourceLayout) {
      // Use-conflict relayout of a value that the plan never assigned a
      // layout to.  No EnsureLayout op can be built for it because there are no
      // two existing layouts to relate, but a block argument -- or anything
      // defined inside this scope -- can take the requested layout in place,
      // which is exactly what materializePrimary does for rewriteable values.
      Type rewriteType = getTypeWithLayout(source, layout);
      if (!rewriteType || !isTypeRewriteable(source)) {
          return failure();
    }
    source.setType(rewriteType);
    return source;
  }
  if (sourceLayout == layout) {
    return source;
  }

  Type resultType = getTypeWithLayout(source, layout);
  if (!resultType) {
    return failure();
  }
  if (isa<VMIVRegType>(source.getType())) {
    return rewriter.create<VMIEnsureLayoutOp>(loc, resultType, source)
        .getResult();
  }
  if (isa<VMIMaskType>(source.getType())) {
    return rewriter.create<VMIEnsureMaskLayoutOp>(loc, resultType, source)
        .getResult();
  }
  return failure();
}

static Operation *getBoundaryOwner(Value value, Operation *fallback) {
  if (auto result = dyn_cast<OpResult>(value)) {
    return result.getDefiningOp();
  }
  if (auto argument = dyn_cast<BlockArgument>(value)) {
    return argument.getOwner()->getParentOp();
  }
  return fallback;
}

static LogicalResult setMaterializationInsertionPoint(Value value,
                                                      RewriterBase &rewriter) {
  if (auto result = dyn_cast<OpResult>(value)) {
    rewriter.setInsertionPointAfter(result.getDefiningOp());
    return success();
  }
  if (auto argument = dyn_cast<BlockArgument>(value)) {
    rewriter.setInsertionPointToStart(argument.getOwner());
    return success();
  }
  return failure();
}

LogicalResult VMILayoutPropagator::materializePrimary(
    Value value, const VMIValueLayoutAssignment& assignment, RewriterBase& rewriter,
    DenseMap<Value, Value>& assignedValues) const
{
    auto sourceType = dyn_cast<VMIVRegType>(value.getType());
    auto sourceMaskType = dyn_cast<VMIMaskType>(value.getType());
    if (!sourceType && !sourceMaskType) {
        return success();
    }

    Type assignedType = getTypeWithLayout(value, assignment.layout);
    if (!assignedType) {
        return failure();
    }
    if (getCurrentLayout(value) == assignment.layout) {
        assignedValues[value] = value;
        return success();
    }

    if (isTypeRewriteable(value)) {
        value.setType(assignedType);
        assignedValues[value] = value;
        return success();
    }

    if (!getCurrentLayout(value)) {
        Operation* owner = getBoundaryOwner(value, scope);
        if (!owner) {
            return failure();
        }
        return owner->emitError() << kVMIDiagLayoutContractPrefix
                                  << "cannot materialize a primary VMI layout from an unassigned "
                                     "boundary value";
    }

    OpBuilder::InsertionGuard guard(rewriter);
    if (failed(setMaterializationInsertionPoint(value, rewriter))) {
        return failure();
    }

    FailureOr<Value> materialized = materializeAt(value, assignment.layout, rewriter, value.getLoc());
    if (failed(materialized)) {
        return failure();
    }

    if (*materialized != value) {
        value.replaceAllUsesExcept(*materialized, (*materialized).getDefiningOp());
    }
    assignedValues[value] = *materialized;
    return success();
}

LogicalResult VMILayoutPropagator::materializeUseConflict(
    Value assignedValue, VMILayoutConflict conflict,
    RewriterBase &rewriter) const {
  if (!conflict.operand) {
    return success();
  }
  if (getCurrentLayout(assignedValue) == conflict.layout) {
    conflict.operand->set(assignedValue);
    return success();
  }

  OpBuilder::InsertionGuard guard(rewriter);
  Operation *owner = conflict.operand->getOwner();
  rewriter.setInsertionPoint(owner);
  FailureOr<Value> materialized =
      materializeAt(assignedValue, conflict.layout, rewriter, owner->getLoc());
  if (failed(materialized)) {
    return owner->emitError()
           << kVMIDiagLayoutContractPrefix
           << "cannot materialize requested VMI operand layout "
           << conflict.layout;
  }
  conflict.operand->set(*materialized);
  return success();
}

LogicalResult VMILayoutPropagator::apply(RewriterBase &rewriter) {
  DenseMap<Value, Value> assignedValues;
  for (Value value : orderedValues) {
    auto it = assignments.find(value);
    if (it == assignments.end()) {
      continue;
    }
    if (failed(materializePrimary(value, it->second, rewriter, assignedValues))) {
        return failure();
    }
  }

  for (Value value : orderedValues) {
    auto it = assignments.find(value);
    if (it == assignments.end()) {
      continue;
    }
    Value assignedValue = assignedValues.lookup(value);
    if (!assignedValue) {
      assignedValue = value;
    }
    for (VMILayoutConflict conflict : it->second.conflicts) {
      if (failed(materializeUseConflict(assignedValue, conflict, rewriter))) {
        return failure();
      }
    }
  }
  return success();
}
