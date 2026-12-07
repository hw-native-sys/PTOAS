// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under
// the terms and conditions of CANN Open Software License Agreement Version 2.0
// (the "License"). Please refer to the License for details. You may not use
// this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
// AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
// FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
// for the full text of the License.

//===- VMILayoutPlanner.h - VMI layout planning model --------*- C++ -*-===//
//===----------------------------------------------------------------------===//

#ifndef PTO_TRANSFORMS_VMILAYOUTPLANNER_H
#define PTO_TRANSFORMS_VMILAYOUTPLANNER_H

#include "PTO/IR/PTO.h"
#include "PTO/Support/CodeConstants.h"
#include "PTO/Transforms/VMILoadSafety.h"

#include "mlir/IR/Operation.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include <string>
#include <cstdint>

namespace mlir::pto {

class VMILayoutPropagator;

enum class VMILayoutPortKind {
    Operand,
    Result,
};

struct VMILayoutPortAssignment {
    VMILayoutPortKind kind = VMILayoutPortKind::Operand;
    unsigned index = 0;
    VMILayoutAttr layout;
};

struct VMILayoutRelationEndpoint {
    Value value;
    OpOperand* use = nullptr;
    VMILayoutAttr layout;
};

inline Value getVMILayoutEndpointValue(const VMILayoutRelationEndpoint& endpoint)
{
    return endpoint.use ? endpoint.use->get() : endpoint.value;
}

// A hard equality between two value layouts.  Relations and analyses may
// contribute these independently of the search algorithm.
struct VMILayoutEqualityConstraint {
    Value source;
    Value destination;
    bool abiBoundary = false;
};

// A hard assignment of one SSA value to a concrete layout.  Boundary
// analyses provide these when no defining operation can carry the constraint.
struct VMILayoutFixedAssignment {
    Value value;
    VMILayoutAttr layout;
};

struct VMILayoutOpRelation {
    Operation* op = nullptr;
    SmallVector<VMILayoutPortAssignment, mlir::pto::kValue4> ports;
    bool directProducer = false;
    int64_t rearrangementCost = 0;
    SmallVector<VMILayoutRelationEndpoint, mlir::pto::kValue4> endpoints;
    SmallVector<VMILayoutEqualityConstraint, mlir::pto::kValue4> equalities;
    uint32_t patternId = UINT32_MAX;
};

struct VMILayoutPlan {
    // Re-enumeration at commit must use the same eligibility policy as planning.
    VMILoadSafetyPolicy loadSafetyPolicy = VMILoadSafetyPolicy::Policy;
    DenseMap<Value, VMILayoutAttr> valueLayouts;
    DenseMap<OpOperand*, VMILayoutAttr> useLayouts;
    DenseMap<Operation*, unsigned> selectedRelations;
    // Compilation-local candidate identity survives relation re-enumeration.
    DenseMap<Operation*, uint32_t> selectedPatterns;
};

// Algorithm-independent incremental layout constraints.  A solver keeps a
// copy of this state per candidate; the state itself has no knowledge of the
// search algorithm or of structural operations.
class VMILayoutRelationConstraintState {
public:
    VMILayoutRelationConstraintState() = default;
    VMILayoutRelationConstraintState(
        ArrayRef<VMILayoutEqualityConstraint> equalities, ArrayRef<VMILayoutFixedAssignment> fixedAssignments = {});
    bool isValid() const { return valid; }
    LogicalResult accept(const VMILayoutOpRelation& relation, const VMILayoutPlan& plan);
    LogicalResult materialize(VMILayoutPlan& plan) const;
    FailureOr<std::string> fingerprint() const;

private:
    Value find(Value value);
    LogicalResult unite(Value lhs, Value rhs);
    LogicalResult assign(Value value, VMILayoutAttr layout);

    DenseMap<Value, Value> parent;
    DenseMap<Value, VMILayoutAttr> assignedLayouts;
    bool valid = true;
};

struct VMILayoutPlannerOptions {
    unsigned maxFrontierEntriesPerComponent = 288;
    unsigned maxTransitionsPerComponent = 16384;
    // Read-safety policy used while enumerating VMIPAT relations.  It must match
    // vmi-to-vpto's load-safety option so an Unknown-envelope graph is not
    // selected before an Error-mode lowering rejects it.  The default keeps the
    // historical policy: Unknown is eligible, Disproven is not.
    VMILoadSafetyPolicy loadSafetyPolicy = VMILoadSafetyPolicy::Policy;
};

struct VMILayoutPlannerResult {
    SmallVector<VMILayoutPlan, mlir::pto::kValue4> plans;
};

/// Whether \p op's concrete layout is a pure representation of an
/// already-computed logical value.  For these operations an explicit result
/// layout is a boundary contract rather than a producer pin: the solver may
/// keep the semantic relation's natural layout and materialize an independent
/// ensure_layout back to the annotated form at the uses that observe it.
/// An operation that declares the ODS representation-boundary marker is
/// classified by generated VMIPAT metadata.  The Python generator reads the ODS
/// marker and emits a sorted root-name table; `VMIPATRepresentationMetadata.h`
/// exposes the generic lookup.  This is how a logical operation such as
/// `pto.vmi.vselr` participates even though all 3381 of its generated rows use
/// the single contiguous normalized layout and cannot witness the property by
/// layout multiplicity alone. All eligible normalized roots use this generated
/// table; aliases must pass through normalization before assignment.
/// Memory, structural-transfer and explicit-materialization operations are
/// deliberately excluded.  Their layout selects which addresses, lanes or
/// physical parts are accessed (or *is* the conversion), so relaxing it would
/// change the operation's physical contract rather than only its
/// representation.  A non-plain mask layout is likewise a predicate physical
/// contract and keeps the operation out of this class.
bool isVMILayoutRepresentationOp(Operation* op);

class VMILayoutRelationProvider {
public:
    explicit VMILayoutRelationProvider(VMILoadSafetyPolicy loadSafetyPolicy = VMILoadSafetyPolicy::Policy)
        : loadSafetyPolicy(loadSafetyPolicy)
    {}

    /// Enumerates the legal layout relations of one op.  When enumeration fails,
    /// p reason receives the support model's explanation of why no relation
    /// applies, so callers can report that instead of a generic sentence.
    FailureOr<SmallVector<VMILayoutOpRelation, mlir::pto::kValue4>> enumerateRelations(
        Operation* op, std::string* reason = nullptr) const;

private:
    VMILoadSafetyPolicy loadSafetyPolicy;
};

class VMILayoutStructuralEdgeProvider {
public:
    // Extracts hard layout equalities from MLIR control-flow interfaces.  This
    // analysis layer handles structural transport; the solver only consumes the
    // resulting equalities and never models structural operations physically.
    SmallVector<VMILayoutEqualityConstraint, mlir::pto::kValue8> enumerateEdges(Operation* op) const;
};

LogicalResult commitVMILayoutPlan(const VMILayoutPlan& plan, VMILayoutPropagator& propagator);

FailureOr<VMILayoutPlannerResult> selectCostedVMILayoutPlans(
    Operation* scope, const VMILayoutPlannerOptions& options = {});

} // namespace mlir::pto

#endif // PTO_TRANSFORMS_VMILAYOUTPLANNER_H
