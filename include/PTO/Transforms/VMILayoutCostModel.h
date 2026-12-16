// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under
// the terms and conditions of CANN Open Software License Agreement Version 2.0
// (the "License"). Please refer to the License for details. You may not use
// this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
// AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
// FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
// for the full text of the License.

//===- VMILayoutCostModel.h - VMI physical layout cost model -*- C++ -*-===//
//===----------------------------------------------------------------------===//

#ifndef PTO_TRANSFORMS_VMILAYOUTCOSTMODEL_H
#define PTO_TRANSFORMS_VMILAYOUTCOSTMODEL_H

#include "PTO/Transforms/VMILayoutPhysicalState.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include <memory>
#include <string>

namespace mlir::pto {

struct VMILayoutScopeCost {
    // Loop-weighted charged compute/rearrangements and physical reads/writes.
    int64_t total = 0;
    int64_t memoryTotal = 0;
    int64_t instructionTotal = 0;
    // Semantic rearrangement work, from graph roles or legacy relation metadata.
    int64_t rearrangements = 0;
    // Number of Merge actions in the plan.  These are the "vor"/"por" merges
    // that join two rearranged halves.
    int64_t merges = 0;
    // Per-kind action counts, kept for diagnostics and for the tie-break layers.
    int64_t memoryReads = 0;
    int64_t memoryWrites = 0;
    int64_t memorySetups = 0;
    int64_t semantics = 0;
    // Vector instructions used to construct/select layout coordinates.  The
    // generated fragment declares this role explicitly; the planner does not
    // infer it from the pattern root or operation name.
    int64_t layoutRearrangements = 0;
    int64_t predicateSetups = 0;
    int64_t deinterleaves = 0;
    int64_t unpacks = 0;
    int64_t packs = 0;
    // Number of Interleave actions in the plan.  An interleave ("vintlv") also
    // rejoins data that a layout spread over separate registers, so the solver
    // counts it together with a merge.
    int64_t interleaves = 0;
};

struct VMIPATPattern;

/// Price the actual generated SSA fragment with the same role/context rules
/// used when that fragment is appended to an explicit or implicit conversion.
/// Supply root when pricing a semantic operation with attribute bindings.
/// Type-only layout conversions have no root attribute payload.
FailureOr<VMILayoutScopeCost> getVMIPATFragmentCost(
    const VMIPATPattern& pattern, MLIRContext* context, Operation* root = nullptr);

/// Price a relation in its dynamic scope with each operand already in the
/// requested layout. The search accounts for shared conversions separately.
FailureOr<VMILayoutScopeCost> getVMILayoutRelationCost(const VMILayoutOpRelation& relation);

/// Price one implicit conversion at its consumer using the same physical
/// fragment and loop weighting as full-plan evaluation.
FailureOr<VMILayoutScopeCost> getVMILayoutConversionCost(
    OpOperand& operand, VMILayoutAttr source, VMILayoutAttr target);

FailureOr<VMILayoutPhysicalState> appendVMILayoutPhysicalRelation(
    const VMILayoutPhysicalState& state, const VMILayoutOpRelation& relation, const VMILayoutPlan& partialPlan);

FailureOr<std::string> getVMILayoutContinuationKey(
    const VMILayoutPhysicalState& state, ArrayRef<Operation*> remainingOps);

/// Explicit requests must cover every possible future operand conversion.
/// An empty list means no future requests; the two-argument API is unrestricted.
FailureOr<std::string> getVMILayoutContinuationKey(
    const VMILayoutPhysicalState& state, ArrayRef<Operation*> remainingOps,
    ArrayRef<VMILayoutFutureOperandRequest> requests);

VMILayoutScopeCost getVMILayoutPhysicalCost(const VMILayoutPhysicalState& state);

FailureOr<VMILayoutScopeCost> evaluateVMILayoutPlanCost(
    ArrayRef<VMILayoutOpRelation> selectedRelations, const VMILayoutPlan& plan);

} // namespace mlir::pto

#endif // PTO_TRANSFORMS_VMILAYOUTCOSTMODEL_H
