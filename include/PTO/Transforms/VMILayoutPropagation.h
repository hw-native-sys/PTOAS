// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under
// the terms and conditions of CANN Open Software License Agreement Version 2.0
// (the "License"). Please refer to the License for details. You may not use
// this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
// AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
// FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
// for the full text of the License.

//===- VMILayoutPropagation.h - VMI layout plan commit/materialization ---===//
//===----------------------------------------------------------------------===//
//
// The propagator is the receiving half of the costed layout planner: the
// planner installs a complete value/use plan and the propagator materializes
// it.  It does not select layouts; layout decisions come from the VMIPAT
// relation catalog and the cost solver.

#ifndef PTO_TRANSFORMS_VMILAYOUTPROPAGATION_H
#define PTO_TRANSFORMS_VMILAYOUTPROPAGATION_H

#include "PTO/IR/PTO.h"
#include "PTO/Support/CodeConstants.h"

#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::pto {

struct VMILayoutConflict {
  OpOperand *operand = nullptr;
  VMILayoutAttr layout;
};

struct VMIValueLayoutAssignment {
  VMILayoutAttr layout;
  SmallVector<VMILayoutConflict, mlir::pto::kValue2> conflicts;
};

class VMILayoutPropagator {
public:
  explicit VMILayoutPropagator(Operation *scope);

  LogicalResult apply(RewriterBase &rewriter);

  VMILayoutAttr getRequestedLayout(Value value) const;
  // Layout the planner asked for on one specific operand: a use conflict
  // recorded against that operand answers ahead of the value's assignment.
  VMILayoutAttr getRequestedLayout(OpOperand &operand) const;

  // Install a single planned assignment.  The costed planner decides every
  // layout up front and commits the complete plan through these entry points;
  // no second decision path runs behind the planner's back.
  LogicalResult installPlanned(Value value, VMILayoutAttr layout);
  LogicalResult installPlanned(OpOperand &operand, VMILayoutAttr layout);

  // The planner calls this once after committing a plan.  This port has no
  // exact-request phase, so it is deliberately a no-op that keeps the
  // planner's commit sequence unchanged.
  void endExactRequests();
  VMILayoutAttr getRequestedOrCurrentLayout(Value value) const;
  const VMIValueLayoutAssignment *lookup(Value value) const;

private:
  bool isLayoutValue(Value value) const;
  VMILayoutAttr getCurrentLayout(Value value) const;
  Type getTypeWithLayout(Value value, VMILayoutAttr layout) const;
  bool isTypeRewriteable(Value value) const;

  LogicalResult addUseConflict(OpOperand &operand,
                               VMIValueLayoutAssignment &assignment,
                               VMILayoutAttr layout) const;

  LogicalResult
  materializePrimary(Value value, const VMIValueLayoutAssignment &assignment,
                     RewriterBase &rewriter,
                     DenseMap<Value, Value> &assignedValues) const;
  FailureOr<Value> materializeAt(Value source, VMILayoutAttr layout,
                                 RewriterBase &rewriter, Location loc) const;
  LogicalResult materializeUseConflict(
      Value assignedValue, VMILayoutConflict conflict, RewriterBase &rewriter) const;

  // Borrowed; owned by the caller (the layout-assignment solver).
  Operation *scope = nullptr;
  MLIRContext *ctx = nullptr;
  DenseMap<Value, VMIValueLayoutAssignment> assignments;
  SmallVector<Value, mlir::pto::kValue16> orderedValues;
};

} // namespace mlir::pto

#endif // PTO_TRANSFORMS_VMILAYOUTPROPAGATION_H
