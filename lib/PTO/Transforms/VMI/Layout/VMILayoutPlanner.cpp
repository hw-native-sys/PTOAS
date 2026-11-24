// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under
// the terms and conditions of CANN Open Software License Agreement Version 2.0
// (the "License"). Please refer to the License for details. You may not use
// this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
// AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
// FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
// for the full text of the License.

//===- VMILayoutPlanner.cpp - VMI layout planning model ------------------===//
//===----------------------------------------------------------------------===//

#include "PTO/Transforms/VMILayoutPlanner.h"

#include "PTO/IR/PTOTypeUtils.h"
#include "PTO/IR/VMIUtils.h"
#include "PTO/Transforms/VMILayoutConflictSolver.h"
#include "PTO/Transforms/VMILayoutPropagation.h"
#include "PTO/Transforms/VMILayoutSupport.h"
#include "PTO/Transforms/VMIPATPatterns.h"
#include "mlir/AsmParser/AsmParser.h"

#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/Debug.h"

#include <optional>
#include <string>

using namespace mlir;
using namespace mlir::pto;

#define DEBUG_TYPE "vmi-layout-planner"

namespace {

static VMILayoutPortAssignment operandPort(unsigned index,
                                           VMILayoutAttr layout) {
  return VMILayoutPortAssignment{VMILayoutPortKind::Operand, index, layout};
}

static VMILayoutPortAssignment resultPort(unsigned index,
                                          VMILayoutAttr layout) {
  return VMILayoutPortAssignment{VMILayoutPortKind::Result, index, layout};
}

static std::string getDecisionLayoutKey(VMILayoutAttr layout) {
  if (!layout) {
    return "<none>";
  }
  std::string text;
  llvm::raw_string_ostream stream(text);
  stream << layout;
  return stream.str();
}

static std::string getRelationPortsKey(const VMILayoutOpRelation &relation) {
  std::string text;
  llvm::raw_string_ostream stream(text);
  for (const VMILayoutPortAssignment &port : relation.ports) {
    stream << (port.kind == VMILayoutPortKind::Operand ? 'o' : 'r')
           << port.index << ':';
    if (port.kind == VMILayoutPortKind::Operand &&
        port.index < relation.op->getNumOperands()) {
      stream << relation.op->getOperand(port.index).getType();
    } else if (port.kind == VMILayoutPortKind::Result &&
               port.index < relation.op->getNumResults()) {
      stream << relation.op->getResult(port.index).getType();
    } else {
      stream << "<invalid>";
    }
    stream << '=' << getDecisionLayoutKey(port.layout) << ';';
  }
  return stream.str();
}

static std::string getDecisionRelationKey(const VMILayoutOpRelation &relation) {
  std::string text = getRelationPortsKey(relation);
  llvm::raw_string_ostream stream(text);
  stream << "direct=" << relation.directProducer
         << ";rearrange=" << relation.rearrangementCost;
  return stream.str();
}

static SmallVector<VMILayoutDecisionGroup, mlir::pto::kValue4>
buildDecisionGroups(ArrayRef<VMILayoutSolverOp> plannerOps) {
  SmallVector<SmallVector<unsigned, mlir::pto::kValue4>, mlir::pto::kValue8>
      adjacency(plannerOps.size());
  DenseMap<Operation *, unsigned> indices;
  for (auto [index, solverOp] : llvm::enumerate(plannerOps)) {
    indices[solverOp.op] = index;
  }
  for (auto [consumerIndex, solverOp] : llvm::enumerate(plannerOps)) {
    for (Value operand : solverOp.op->getOperands()) {
      auto producerIt = indices.find(operand.getDefiningOp());
      if (producerIt == indices.end()) {
        continue;
      }
      adjacency[consumerIndex].push_back(producerIt->second);
      adjacency[producerIt->second].push_back(consumerIndex);
    }
  }
  SmallVector<unsigned, mlir::pto::kValue8> components(plannerOps.size(),
                                                        0);
  unsigned nextComponent = 0;
  llvm::SmallBitVector visited(plannerOps.size());
  for (unsigned root = 0; root < plannerOps.size(); ++root) {
    if (visited.test(root)) {
      continue;
    }
    SmallVector<unsigned, mlir::pto::kValue4> worklist{root};
    visited.set(root);
    while (!worklist.empty()) {
      unsigned current = worklist.pop_back_val();
      components[current] = nextComponent;
      for (unsigned neighbor : adjacency[current]) {
        if (!visited.test(neighbor)) {
          visited.set(neighbor);
          worklist.push_back(neighbor);
        }
      }
    }
    ++nextComponent;
  }

  llvm::StringMap<unsigned> classIndices;
  SmallVector<VMILayoutDecisionGroup, mlir::pto::kValue4> groups;
  for (auto [opIndex, solverOp] : llvm::enumerate(plannerOps)) {
    if (solverOp.relations.size() < 2) {
      continue;
    }
    SmallVector<std::string, mlir::pto::kValue4> relations;
    for (const VMILayoutOpRelation &relation : solverOp.relations) {
      relations.push_back(getDecisionRelationKey(relation));
    }
    llvm::sort(relations);
    std::string key;
    llvm::raw_string_ostream stream(key);
    stream << components[opIndex] << '|';
    for (const std::string &relation : relations) {
      stream << '[' << relation << ']';
    }
    auto classIt = classIndices.find(key);
    unsigned groupIndex = 0;
    if (classIt == classIndices.end()) {
      groupIndex = groups.size();
      classIndices.try_emplace(key, groupIndex);
      groups.emplace_back();
    } else {
      groupIndex = classIt->second;
    }
    VMILayoutDecisionGroup &group = groups[groupIndex];
    group.opIndices.push_back(opIndex);
    SmallVector<unsigned, mlir::pto::kValue4> mapping;
    for (const std::string &representative : relations) {
      auto relationIt = llvm::find_if(solverOp.relations,
                                      [&](const VMILayoutOpRelation &relation) {
                                        return getDecisionRelationKey(relation) ==
                                               representative;
                                      });
      if (relationIt == solverOp.relations.end()) {
        mapping.clear();
        break;
      }
      mapping.push_back(relationIt - solverOp.relations.begin());
    }
    if (mapping.size() != relations.size()) {
      group.opIndices.pop_back();
      continue;
    }
    group.memberRelationIndices.push_back(std::move(mapping));
  }
  llvm::erase_if(groups, [](const VMILayoutDecisionGroup &group) {
    return group.opIndices.size() < 2;
  });
  return groups;
}

static bool isLayoutType(Type type) {
  return isa<VMIVRegType, VMIMaskType>(type);
}

static bool isVMILayoutStructuralOp(Operation *op) {
  return isa<cf::BranchOp, cf::CondBranchOp, cf::SwitchOp, func::CallOp,
             func::ReturnOp, scf::ConditionOp, scf::ExecuteRegionOp, scf::ForOp,
             scf::IfOp, scf::IndexSwitchOp, scf::YieldOp, scf::WhileOp>(op);
}

/// Compatibility allowance for pipelines that assign layouts before unified
/// normalization. The default driver normalizes these spellings first. This
/// helper provides no generated relation or physical lowering for them.
static bool isPreLoweringUnifiedOp(Operation *op) {
  return isa<VMICvtOp, VMIvLoadOp, VMIvStoreOp, VMIVsstbOp>(op);
}

static VMILayoutAttr getExplicitLayout(Type type) {
  if (auto vreg = dyn_cast<VMIVRegType>(type)) {
    return vreg.getLayoutAttr();
  }
  if (auto mask = dyn_cast<VMIMaskType>(type)) {
    return mask.getLayoutAttr();
  }
  return {};
}

static bool isReachableFromExplicitOperands(const VMILayoutOpRelation &relation,
                                            const VMILayoutSupport &supports) {
  for (const VMILayoutPortAssignment &port : relation.ports) {
    if (port.kind != VMILayoutPortKind::Operand ||
        port.index >= relation.op->getNumOperands()) {
      continue;
    }
    Type sourceType = relation.op->getOperand(port.index).getType();
    VMILayoutAttr sourceLayout = getExplicitLayout(sourceType);
    if (!sourceLayout || sourceLayout == port.layout) {
      continue;
    }
    if (auto vreg = dyn_cast<VMIVRegType>(sourceType)) {
      auto target = VMIVRegType::get(vreg.getContext(), vreg.getElementCount(),
                                     vreg.getElementType(), port.layout);
      if (failed(supports.getEnsureLayoutFact(vreg, target))) {
        return false;
      }
      continue;
    }
    if (auto mask = dyn_cast<VMIMaskType>(sourceType)) {
      auto target = VMIMaskType::get(mask.getContext(), mask.getElementCount(),
                                     mask.getGranularity(), port.layout);
      if (failed(supports.getEnsureMaskLayoutFact(mask, target))) {
        return false;
      }
    }
  }
  return true;
}


static bool
relationRespectsExplicitResults(const VMILayoutOpRelation &relation) {
  if (!relation.op) {
    return false;
  }
  for (const VMILayoutPortAssignment &port : relation.ports) {
    if (port.kind != VMILayoutPortKind::Result ||
        port.index >= relation.op->getNumResults()) {
      continue;
    }
    // Match the mainline relation contract: an explicitly annotated result
    // pins the producer's layout. Operand ensures may reconcile inputs, but
    // a result ensure must not expand the producer's candidate domain.
    VMILayoutAttr explicitLayout =
        getExplicitLayout(relation.op->getResult(port.index).getType());
    if (explicitLayout && explicitLayout != port.layout) {
      return false;
    }
  }
  return true;
}

static bool isStructuralTransportValue(Value value) {
  if (!value) {
    return false;
  }
  Operation *owner = value.getDefiningOp();
  if (isa<BlockArgument>(value)) {
    owner = value.getParentBlock()->getParentOp();
  }
  for (Operation *parent = owner; parent; parent = parent->getParentOp()) {
    if (isVMILayoutStructuralOp(parent)) {
      return true;
    }
  }
  return false;
}

static bool isVMILayoutABIBoundaryOp(Operation *op) {
  return isa<func::CallOp, func::ReturnOp>(op);
}

static VMILayoutAttr getABIBoundaryLayout(Type type) {
  if (!isLayoutType(type)) {
    return {};
  }
  if (VMILayoutAttr explicitLayout = getExplicitLayout(type)) {
    return explicitLayout;
  }
  return VMILayoutAttr::getContiguous(type.getContext());
}

static VMILayoutAttr getFunctionArgumentBoundaryLayout(Value value) {
  auto argument = dyn_cast<BlockArgument>(value);
  if (!argument) {
    return {};
  }
  auto function = dyn_cast<func::FuncOp>(argument.getOwner()->getParentOp());
  if (!function || argument.getOwner() != &function.getBody().front() ||
      argument.getArgNumber() >= function.getNumArguments()) {
    return {};
  }
  return getABIBoundaryLayout(
      function.getArgumentTypes()[argument.getArgNumber()]);
}

static SmallVector<VMILayoutFixedAssignment, mlir::pto::kValue4>
collectFixedAssignments(ArrayRef<Operation *> component) {
  SmallVector<VMILayoutFixedAssignment, mlir::pto::kValue4> assignments;
  DenseSet<Value> seen;
  for (Operation *op : component) {
    for (Value operand : op->getOperands()) {
      VMILayoutAttr layout = getFunctionArgumentBoundaryLayout(operand);
      if (layout && seen.insert(operand).second) {
        assignments.push_back({operand, layout});
      }
    }
  }
  return assignments;
}

} // namespace

namespace mlir::pto {

SmallVector<VMILayoutEqualityConstraint, mlir::pto::kValue8>
VMILayoutStructuralEdgeProvider::enumerateEdges(Operation *op) const {
  SmallVector<VMILayoutEqualityConstraint, mlir::pto::kValue8> edges;
  if (!op) {
    return edges;
  }
  auto add = [&](Value source, Value destination, bool abi = false) {
    if (source && destination && isLayoutType(source.getType()) &&
        isLayoutType(destination.getType())) {
      edges.push_back({source, destination, abi});
    }
  };
  if (auto branch = dyn_cast<BranchOpInterface>(op)) {
    for (auto [successorIndex, successor] :
         llvm::enumerate(op->getSuccessors())) {
      SuccessorOperands operands = branch.getSuccessorOperands(successorIndex);
      Block *destination = successor;
      unsigned produced = operands.getProducedOperandCount();
      for (auto [index, value] :
           llvm::enumerate(operands.getForwardedOperands())) {
        unsigned argumentIndex = produced + index;
        if (argumentIndex < destination->getNumArguments()) {
          add(value, destination->getArgument(argumentIndex));
        }
      }
    }
  }
  if (auto regionBranch = dyn_cast<RegionBranchOpInterface>(op)) {
    SmallVector<RegionSuccessor, mlir::pto::kValue4> successors;
    regionBranch.getSuccessorRegions(RegionBranchPoint::parent(), successors);
    for (const RegionSuccessor &successor : successors) {
      if (successor.isParent()) {
        continue;
      }
      ValueRange destinations = successor.getSuccessorInputs();
      OperandRange sources = regionBranch.getEntrySuccessorOperands(
          RegionBranchPoint(successor));
      for (auto [index, source] : llvm::enumerate(sources)) {
        if (index < destinations.size()) {
          add(source, destinations[index]);
        }
      }
    }
    for (Region &region : op->getRegions()) {
      SmallVector<RegionSuccessor, mlir::pto::kValue4> regionSuccessors;
      regionBranch.getSuccessorRegions(region, regionSuccessors);
      for (const RegionSuccessor &successor : regionSuccessors) {
        ValueRange destinations = successor.getSuccessorInputs();
        if (destinations.empty()) {
          continue;
        }
        for (Block &block : region) {
          auto terminator = dyn_cast<RegionBranchTerminatorOpInterface>(
              block.getTerminator());
          if (!terminator) {
            continue;
          }
          OperandRange sources = terminator.getSuccessorOperands(
              RegionBranchPoint(successor));
          for (auto [index, source] : llvm::enumerate(sources)) {
            if (index < destinations.size()) {
              add(source, destinations[index]);
            }
          }
        }
      }
    }
  }
  return edges;
}

} // namespace mlir::pto

namespace {

static bool relationMatchesPlan(const VMILayoutOpRelation &relation,
                                const VMILayoutPlan &plan) {
  Operation *op = relation.op;
  if (!op) {
    return false;
  }
  if (relation.ports.empty() && !relation.endpoints.empty()) {
    return llvm::all_of(relation.endpoints, [&](const VMILayoutRelationEndpoint &endpoint) {
      if (!endpoint.value || !endpoint.layout)
        return false;
      if (endpoint.use) {
        auto it = plan.useLayouts.find(endpoint.use);
        return it != plan.useLayouts.end() && it->second == endpoint.layout;
      }
      auto it = plan.valueLayouts.find(endpoint.value);
      return it != plan.valueLayouts.end() && it->second == endpoint.layout;
    });
  }
  SmallVector<bool, mlir::pto::kValue4> operandCovered(op->getNumOperands(),
                                                       false);
  SmallVector<bool, mlir::pto::kValue4> resultCovered(op->getNumResults(),
                                                      false);
  for (const VMILayoutPortAssignment &port : relation.ports) {
    if (port.kind == VMILayoutPortKind::Operand) {
      if (port.index >= op->getNumOperands()) {
        return false;
      }
      if (!isLayoutType(op->getOperand(port.index).getType()) ||
          operandCovered[port.index]) {
        return false;
      }
      operandCovered[port.index] = true;
      auto it = plan.useLayouts.find(&op->getOpOperand(port.index));
      if (it == plan.useLayouts.end() || it->second != port.layout) {
        return false;
      }
      continue;
    }
    if (port.index >= op->getNumResults()) {
      return false;
    }
    if (!isLayoutType(op->getResult(port.index).getType()) ||
        resultCovered[port.index]) {
      return false;
    }
    resultCovered[port.index] = true;
    auto it = plan.valueLayouts.find(op->getResult(port.index));
    if (it == plan.valueLayouts.end() || it->second != port.layout) {
      return false;
    }
  }
  for (unsigned index = 0; index < op->getNumOperands(); ++index) {
    if (isLayoutType(op->getOperand(index).getType()) &&
        !operandCovered[index]) {
      return false;
    }
  }
  for (unsigned index = 0; index < op->getNumResults(); ++index) {
    if (isLayoutType(op->getResult(index).getType()) && !resultCovered[index]) {
      return false;
    }
  }
  return true;
}

static LogicalResult verifySelectedRelations(const VMILayoutPlan &plan) {
  VMILayoutRelationProvider provider(plan.loadSafetyPolicy);
  for (const auto &selectedRelation : plan.selectedRelations) {
    Operation *op = selectedRelation.first;
    if (!op) {
      return failure();
    }
    FailureOr<SmallVector<VMILayoutOpRelation, mlir::pto::kValue4>> relations =
        provider.enumerateRelations(op);
    if (failed(relations)) {
      return failure();
    }
    // Verify the selected implementation and port tuple against the generated
    // relations rather than relying on an enumeration index.
    if (llvm::none_of(*relations, [&](const VMILayoutOpRelation &relation) {
          auto selected = plan.selectedPatterns.find(op);
          bool sameImplementation = selected == plan.selectedPatterns.end()
                                        ? relation.patternId.empty()
                                        : relation.patternId == selected->second;
          return sameImplementation && relationMatchesPlan(relation, plan);
        })) {
      return failure();
    }
  }
  return success();
}

static LogicalResult requestPlan(const VMILayoutPlan &plan,
                                 VMILayoutPropagator &propagator) {
  SmallVector<Operation *, mlir::pto::kValue16> orderedOps;
  for (const auto &[op, relation] : plan.selectedRelations) {
    (void)relation;
    if (op) {
      orderedOps.push_back(op);
    }
  }
  llvm::sort(orderedOps, [](Operation *lhs, Operation *rhs) {
    if (lhs == rhs) {
      return false;
    }
    if (lhs->getBlock() == rhs->getBlock()) {
      return lhs->isBeforeInBlock(rhs);
    }
    return lhs->getBlock() < rhs->getBlock();
  });

  DenseSet<Value> installedValues;
  DenseSet<OpOperand *> installedUses;
  for (Operation *op : orderedOps) {
    for (OpOperand &operand : op->getOpOperands()) {
      auto it = plan.useLayouts.find(&operand);
      if (it == plan.useLayouts.end()) {
        continue;
      }
      Value source = operand.get();
      auto valueIt = plan.valueLayouts.find(source);
      VMILayoutAttr sourceLayout = valueIt != plan.valueLayouts.end()
                                       ? valueIt->second
                                       : getExplicitLayout(source.getType());
      if (!sourceLayout && isStructuralTransportValue(source)) {
        // Structural transport values (block arguments, call results, and
        // SCF region results) have no producer-owned physical layout before
        // assignment.  Seed their primary layout from the validated use
        // relation; conversions at other uses remain explicit conflicts.
        sourceLayout = isa<BlockArgument>(source)
                           ? VMILayoutAttr::getContiguous(source.getContext())
                           : it->second;
      }
      if (sourceLayout && installedValues.insert(source).second &&
          failed(propagator.installPlanned(source, sourceLayout))) {
        op->emitError() << kVMIDiagLayoutContractPrefix
                        << "failed to install source layout for operand #"
                        << operand.getOperandNumber();
        return failure();
      }
      if (failed(propagator.installPlanned(operand, it->second))) {
        op->emitError() << kVMIDiagLayoutContractPrefix
                        << "failed to install operand layout for operand #"
                        << operand.getOperandNumber();
        return failure();
      }
      installedUses.insert(&operand);
    }
    for (OpResult result : op->getResults()) {
      auto it = plan.valueLayouts.find(result);
      if (it == plan.valueLayouts.end()) {
        continue;
      }
      if (installedValues.insert(result).second &&
          failed(propagator.installPlanned(result, it->second))) {
        op->emitError() << kVMIDiagLayoutContractPrefix
                        << "failed to install result layout #"
                        << result.getResultNumber();
        return failure();
      }
    }
  }
  for (const auto &[value, layout] : plan.valueLayouts) {
    if (installedValues.insert(value).second &&
        failed(propagator.installPlanned(value, layout))) {
      return failure();
    }
  }
  for (const auto &[operand, layout] : plan.useLayouts) {
    if (operand && installedUses.insert(operand).second &&
        failed(propagator.installPlanned(*operand, layout))) {
      return failure();
    }
  }
  // The plan has already been validated against the immutable relation graph.
  // Running the legacy propagator here would perform a second layout choice
  // from transfer-specific preferences and could overwrite the selected
  // relation.  Only record the plan's value/use assignments; propagation is
  // intentionally owned by the cost solver.
  return success();
}

static bool planWasCommitted(const VMILayoutPlan &plan,
                             const VMILayoutPropagator &propagator) {
  for (const auto &[value, layout] : plan.valueLayouts) {
    if (isStructuralTransportValue(value)) {
      continue;
    }
    if (propagator.getRequestedOrCurrentLayout(value) != layout) {
      return false;
    }
  }
  for (const auto &[operand, layout] : plan.useLayouts) {
    if (operand && isStructuralTransportValue(operand->get())) {
      continue;
    }
    if (!operand || propagator.getRequestedLayout(*operand) != layout) {
      return false;
    }
  }
  return true;
}

static bool isLayoutValue(Value value) {
  return value && isLayoutType(value.getType());
}

static void appendLayoutValues(Operation *op, SmallVectorImpl<Value> &values) {
  for (Value operand : op->getOperands()) {
    if (isLayoutValue(operand)) {
      values.push_back(operand);
    }
  }
  for (Value result : op->getResults()) {
    if (isLayoutValue(result)) {
      values.push_back(result);
    }
  }
}

static bool collectComponent(Value seed, SmallVectorImpl<Operation *> &ops,
                             llvm::SmallPtrSetImpl<Operation *> &seenOps,
                             DenseSet<Value> &globallySeenValues,
                             const DenseMap<Value, SmallVector<Value>> &neighbors) {
  SmallVector<Value, mlir::pto::kValue16> worklist{seed};
  VMILayoutStructuralEdgeProvider structuralEdges;
  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    if (!isLayoutValue(value) || !globallySeenValues.insert(value).second) {
      continue;
    }
    auto neighborsIt = neighbors.find(value);
    if (neighborsIt != neighbors.end()) {
      worklist.append(neighborsIt->second);
    }
    auto visitOp = [&](Operation *op) {
      if (!op || !seenOps.insert(op).second) {
        return;
      }
      SmallVector<Value, mlir::pto::kValue4> connected;
      appendLayoutValues(op, connected);
      if (connected.empty()) {
        return;
      }
      ops.push_back(op);
      worklist.append(connected);
      for (const VMILayoutEqualityConstraint &edge :
           structuralEdges.enumerateEdges(op)) {
        worklist.push_back(edge.source);
        worklist.push_back(edge.destination);
      }
      if (isVMILayoutStructuralOp(op)) {
        op->walk([&](Operation *nested) {
          if (nested == op || !seenOps.insert(nested).second) {
            return;
          }
          SmallVector<Value, mlir::pto::kValue4> nestedValues;
          appendLayoutValues(nested, nestedValues);
          if (nestedValues.empty()) {
            return;
          }
          ops.push_back(nested);
          worklist.append(nestedValues);
        });
      }
    };
    visitOp(value.getDefiningOp());
    for (Operation *user : value.getUsers()) {
      visitOp(user);
    }
  }
  return !ops.empty();
}

/// Reports an op for which no legal layout relation could be enumerated.  The
/// support model usually knows exactly why (a shape table row, an alignment
/// rule, or a lowering capability), so surface that reason when there is one
/// instead of a generic sentence that hides it.
static void reportMissingRelation(Operation *op, const std::string &reason) {
  if (!reason.empty()) {
    op->emitError() << kVMIDiagUnsupportedPrefix << reason;
    return;
  }
  op->emitError() << kVMIDiagUnsupportedPrefix
                  << "no legal VMI layout relation is registered for "
                  << op->getName();
}

static FailureOr<SmallVector<VMILayoutSolverOp, mlir::pto::kValue8>>
buildPlannerOps(ArrayRef<Operation *> ops,
                const VMILayoutPlannerOptions &options) {
  VMILayoutRelationProvider provider(options.loadSafetyPolicy);
  SmallVector<VMILayoutSolverOp, mlir::pto::kValue8> plannerOps;
  plannerOps.reserve(ops.size());

  // A component whose every op is either a structural transport or a unified
  // spelling that -vmi-lower-unified-to-legacy replaces after layout assignment
  // carries no layout decision at all: upstream's own flow never constrained
  // those spellings, so the lowering owns them and no plan is emitted.
  bool needsRelations = false;
  for (Operation *op : ops) {
    if (isPreLoweringUnifiedOp(op)) {
      continue;
    }
    if (auto returnOp = dyn_cast<func::ReturnOp>(op)) {
      // A function boundary contributes a relation only for the results whose
      // type spells a layout out; every other result is decided by the value
      // the function returns.
      auto function = returnOp->getParentOfType<func::FuncOp>();
      needsRelations |= !function ||
                        returnOp.getNumOperands() != function.getNumResults();
      if (!needsRelations) {
        needsRelations = llvm::any_of(
            llvm::zip_equal(function.getResultTypes(), returnOp.getOperands()),
            [](auto pair) {
              return static_cast<bool>(getExplicitLayout(std::get<0>(pair)));
            });
      }
      continue;
    }
    if (isVMILayoutABIBoundaryOp(op) || !isVMILayoutStructuralOp(op)) {
      needsRelations = true;
      break;
    }
  }
  if (!needsRelations) {
    return plannerOps;
  }

  for (Operation *op : ops) {
    if (isVMILayoutStructuralOp(op) && !isVMILayoutABIBoundaryOp(op)) {
      continue;
    }
    std::string relationReason;
    auto relations = provider.enumerateRelations(op, &relationReason);
    if (succeeded(relations) && relations->empty() &&
        isVMILayoutABIBoundaryOp(op)) {
      // A function boundary whose result types spell out no layout pins no
      // layout either, so it contributes no relation to the component: the
      // value it transports is decided by its producer.
      continue;
    }
    if (failed(relations) && isPreLoweringUnifiedOp(op)) {
      continue;
    }
    if (failed(relations) || relations->empty()) {
      reportMissingRelation(op, relationReason);
      return failure();
    }
    llvm::erase_if(*relations, [&](const VMILayoutOpRelation &relation) {
      return !relationRespectsExplicitResults(relation);
    });
    if (relations->empty()) {
      op->emitError() << kVMIDiagUnsupportedPrefix
                      << "all registered VMI layout relations conflict with "
                         "explicit result layouts";
      return failure();
    }
    plannerOps.push_back(VMILayoutSolverOp{op, std::move(*relations)});
  }
  return plannerOps;
}

static FailureOr<VMILayoutPlan>
solveComponent(ArrayRef<Operation *> component,
               const VMILayoutPlannerOptions &options) {
  auto ops = buildPlannerOps(component, options);
  if (failed(ops)) {
    LLVM_DEBUG(llvm::dbgs() << "layout planner: unsupported component\n");
    return failure();
  }
  if (ops->empty()) {
    // No op in the component states a relation, so the component has no layout
    // decision to make and no plan to commit.
    VMILayoutPlan empty;
    empty.loadSafetyPolicy = options.loadSafetyPolicy;
    return empty;
  }
  LLVM_DEBUG({
    llvm::dbgs() << "layout planner: component with " << ops->size()
                 << " ops\n";
    for (const VMILayoutSolverOp &op : *ops) {
      llvm::dbgs() << "  " << op.op->getName() << ": " << op.relations.size()
                   << " relations\n";
    }
  });
  VMILayoutConflictSolverOptions solverOptions;
  solverOptions.maxFrontierEntries = options.maxFrontierEntriesPerComponent;
  solverOptions.maxTransitions = options.maxTransitionsPerComponent;
  SmallVector<VMILayoutFixedAssignment, mlir::pto::kValue4> fixedAssignments =
      collectFixedAssignments(component);
  solverOptions.fixedAssignments = fixedAssignments;
  SmallVector<VMILayoutDecisionGroup, mlir::pto::kValue4> decisionGroups =
      buildDecisionGroups(*ops);
  solverOptions.decisionGroups = decisionGroups;
  VMILayoutStructuralEdgeProvider edgeProvider;
  SmallVector<VMILayoutEqualityConstraint, mlir::pto::kValue16> equalities;
  for (Operation *op : component) {
    auto opEqualities = edgeProvider.enumerateEdges(op);
    equalities.append(opEqualities.begin(), opEqualities.end());
  }
  solverOptions.equalityConstraints = equalities;
  std::string solverReason;
  auto plan = solveVMILayoutConflictComponent(*ops, solverOptions, &solverReason);
  if (failed(plan)) {
    LLVM_DEBUG(llvm::dbgs() << "layout planner: solver failed component ops="
                            << ops->size() << "\n");
    // Preserve the solver distinction between an exhausted budget and a
    // component with no legal plan.
    if (!component.empty()) {
      component.front()->emitError()
          << kVMIDiagLayoutContractPrefix
          << (solverReason.empty()
                  ? "no complete legal VMI layout plan exists for this component"
                  : solverReason);
    }
    return failure();
  }
  LLVM_DEBUG(llvm::dbgs() << "layout planner: solved component ops="
                          << ops->size() << "\n");
  plan->loadSafetyPolicy = options.loadSafetyPolicy;
  return plan;
}

} // namespace

// Diagnose generated operand predicates only after the normal search failed.
// Removing predicates from a local copy establishes that the candidate's
// types and attributes match; it never makes that candidate selectable.
static std::string describeRejectedVMIPATOperands(Operation *op,
                                                 bool matchLayouts) {
  for (const VMIPATPattern *pattern :
       getVMIPATPatternsForRoot(getVMIPATSemanticRoot(op))) {
    if (pattern->operandConditions.empty()) {
      continue;
    }
    if (!pattern->assignmentEligible) {
      continue;
    }
    VMIPATPattern signature = *pattern;
    signature.operandConditions = {};
    if (!matchesVMIPATPattern(op, signature, nullptr, matchLayouts)) {
      continue;
    }
    SmallVector<StringRef> conditions;
    pattern->operandConditions.split(conditions, ';', -1, false);
    for (StringRef condition : conditions) {
      if (!matchesVMIPATOperandConditions(op, condition)) {
        return "generated operand constraint is not satisfied: " +
               condition.str() + " (candidate " + pattern->id.str() + ")";
      }
    }
  }
  return {};
}

// Whether a generated row's explicit layouts equal this op's own layouts.  Such
// a row is the direct physical contract; if it exists but fails an operand
// predicate, that predicate is the actionable diagnosis.  A shape-compatible
// row with a different layout is only the composition path, so its result pin
// must not mask the direct row's alignment/stride failure.  This helper is
// diagnostic-only and never changes candidate enumeration.
static bool hasExactLayoutVMIPATCandidate(Operation *op) {
  for (const VMIPATPattern *pattern :
       getVMIPATPatternsForRoot(getVMIPATSemanticRoot(op))) {
    if (!pattern->assignmentEligible) {
      continue;
    }
    VMIPATPattern signature = *pattern;
    signature.operandConditions = {};
    if (matchesVMIPATPattern(op, signature, nullptr,
                             /*matchLayouts=*/true)) {
      return true;
    }
  }
  return false;
}

FailureOr<SmallVector<VMILayoutOpRelation, mlir::pto::kValue4>>
VMILayoutRelationProvider::enumerateRelations(
    Operation *op, std::string *reason) const {
  if (!op) {
    return failure();
  }

  VMILayoutSupport supports;
  SmallVector<VMILayoutOpRelation, mlir::pto::kValue4> relations;
  bool generatedOnly = isVMIPATOwnedRoot(getVMIPATSemanticRoot(op));
  std::string rejectedReadReason;
  std::string rejectedBoundaryReason;
  if (generatedOnly) {
    // A representation-only root may keep its natural semantic layout even
    // when a port spells out a different layout, provided the independent
    // ensure tables can bridge the two.  A generated memory row is different:
    // its port layouts are the physical access contract, but an explicit
    // value/mask *operand* layout is only the producer's representation.
    // Enumerate every semantically legal direct row and every shape-compatible
    // row whose operand boundary the independent ensure tables can materialize,
    // then let the cost solver choose between them.  The cost model prices the
    // ensure_layout / ensure_mask_layout actions, so a composed candidate never
    // enters the frontier as a free alternative to a direct one.
    //
    // Only a result whose type explicitly spells a layout is a hard pin
    // (relationRespectsExplicitResults below).  An unannotated result is not
    // pinned: a load may choose the result layout of whatever row wins, so this
    // relaxation must not be described as pinning "all results". Mask operand
    // conversions must have a generated ensure_mask_layout row, just as value
    // conversions must have a generated ensure_layout row.
    //
    // `knownAllActive` stays null: a fast row that requires an all-active mask
    // must prove that fact from the IR itself.  Unknown or partial masks fall
    // back to the exact gather rows instead of inheriting a solver-side guess.
    llvm::StringMap<StringRef> implementations;
    const bool representationBoundary = isVMILayoutRepresentationOp(op);
    const bool memoryRoot = hasVMIPATReadOrWriteMemoryEffect(op);
    for (const VMIPATPattern *candidate :
         getVMIPATPatternsForRoot(getVMIPATSemanticRoot(op))) {
      const VMIPATPattern &pattern = *candidate;
      if (!pattern.assignmentEligible) {
        continue;
      }
      const bool boundaryComposable =
          representationBoundary ||
          (memoryRoot && isVMIPATMemoryBoundaryComposition(op, pattern));
      if (!matchesVMIPATPattern(op, pattern, /*knownAllActive=*/nullptr,
                               /*matchLayouts=*/!boundaryComposable)) {
        continue;
      }
      // Enumerate exactly the graphs the lowering pass is allowed to emit
      // under the same policy.  Disproven is never a legal candidate.  Under
      // Error an Unknown envelope is not a candidate either, so the solver can
      // choose an exact same-signature alternative instead of recording an ID
      // that lowering must reject.
      auto readSafety = getVMIPATReadSafety(op, pattern.operandConditions,
                                           loadSafetyPolicy);
      if (!isVMIPATReadEligible(readSafety.status, loadSafetyPolicy)) {
        rejectedReadReason = readSafety.reason;
        continue;
      }
      SmallVector<StringRef> sourceTypeNames;
      StringRef(pattern.sourceTypes).split(sourceTypeNames, ';', -1,
                                           /*KeepEmpty=*/false);
      SmallVector<StringRef> resultTypeNames;
      StringRef(pattern.resultTypes).split(resultTypeNames, ';', -1,
                                           /*KeepEmpty=*/false);
      bool invalidPortCount = sourceTypeNames.size() != op->getNumOperands() ||
                              resultTypeNames.size() != op->getNumResults();
      if (invalidPortCount) {
        continue;
      }
      VMILayoutOpRelation relation;
      relation.op = op;
      for (unsigned operandIndex = 0; operandIndex < op->getNumOperands();
           ++operandIndex) {
        if (!isa<VMIVRegType, VMIMaskType>(
                op->getOperand(operandIndex).getType())) {
          continue;
        }
        Type operandType =
            parseType(sourceTypeNames[operandIndex], op->getContext());
        VMILayoutAttr operandLayout = getVMIPatternPortLayout(operandType);
        if (!operandLayout) {
          relation.ports.clear();
          break;
        }
        relation.ports.push_back(operandPort(operandIndex, operandLayout));
      }
      unsigned layoutOperandCount = llvm::count_if(
          op->getOperandTypes(), [](Type type) {
            return isa<VMIVRegType, VMIMaskType>(type);
          });
      bool missingOperandPort = relation.ports.size() != layoutOperandCount;
      if (missingOperandPort) {
        continue;
      }
      for (unsigned index = 0; index < op->getNumResults(); ++index) {
        if (!isa<VMIVRegType, VMIMaskType>(op->getResult(index).getType())) {
          continue;
        }
        Type resultType = parseType(resultTypeNames[index], op->getContext());
        VMILayoutAttr resultLayout = getVMIPatternPortLayout(resultType);
        if (!resultLayout) {
          relation.ports.clear();
          break;
        }
        relation.ports.push_back(resultPort(index, resultLayout));
      }
      if (relation.ports.empty()) {
        continue;
      }
      relation.patternId = pattern.id;
      bool operandsBridgeable =
          isReachableFromExplicitOperands(relation, supports);
      bool resultsRespect =
          operandsBridgeable &&
          relationRespectsExplicitResults(relation);
      // Keep the boundary rejection reason precise.  A shape-compatible row
      // that has no operand ensure row and a row that would rewrite an
      // explicitly spelled memory result are different real gates; neither is
      // an operand-predicate failure.
      if (memoryRoot && !representationBoundary &&
          rejectedBoundaryReason.empty()) {
        if (!operandsBridgeable) {
          rejectedBoundaryReason =
              ("candidate " + StringRef(pattern.id) +
               " requires an operand layout conversion with no generated "
               "ensure_layout / ensure_mask_layout row")
                  .str();
        } else if (!resultsRespect) {
          rejectedBoundaryReason =
              ("candidate " + StringRef(pattern.id) +
               " would rewrite a hard-pinned memory result layout")
                  .str();
        }
      }
      if (resultsRespect) {
        // Attributes and predicates have already matched this concrete op.
        // Only its port layouts distinguish solver alternatives here.
        auto key = getRelationPortsKey(relation);
        auto [it, inserted] = implementations.try_emplace(key, pattern.id);
        if (!inserted) {
          op->emitError("ambiguous VMIPAT lowering for ") << key << ": "
              << it->second << " and " << pattern.id;
          return failure();
        }
        relations.push_back(std::move(relation));
      }
    }
    if (relations.empty() && !rejectedReadReason.empty()) {
      if (reason) {
        *reason = "VMI generated physical read is not proven safe: " +
                  rejectedReadReason;
      }
      return failure();
    }
    if (relations.empty()) {
      if (reason) {
        // When a direct row exists, diagnose that row's own predicate
        // failure.  Otherwise diagnose the composition gate; a
        // shape-compatible row's unrelated operand predicate is not the
        // reason the component failed.
        const bool diagnosticMatchLayouts =
            (memoryRoot && !representationBoundary)
                ? hasExactLayoutVMIPATCandidate(op)
                : !representationBoundary;
        std::string operandReason = describeRejectedVMIPATOperands(
            op, diagnosticMatchLayouts);
        if (diagnosticMatchLayouts && !operandReason.empty()) {
          *reason = std::move(operandReason);
        } else if (!rejectedBoundaryReason.empty()) {
          *reason = rejectedBoundaryReason;
        } else {
          *reason = std::move(operandReason);
        }
        if (reason->empty()) {
          *reason = "VMIPAT-only root has no generated layout relation";
        }
      }
      return failure();
    }
    return relations;
  }
  if (auto returnOp = dyn_cast<func::ReturnOp>(op)) {
    auto function = returnOp->getParentOfType<func::FuncOp>();
    if (!function || returnOp.getNumOperands() != function.getNumResults()) {
      return failure();
    }
    VMILayoutOpRelation relation;
    relation.op = op;
    for (auto [index, operand] : llvm::enumerate(returnOp.getOperands())) {
      // Only a result whose type spells out a layout is an ABI contract the
      // plan has to materialize.  An unannotated result takes the layout of the
      // value it returns: rewriteFunctionType adopts that operand type, and a
      // call site pins the result through getConsistentCallResultTypes.  Pinning
      // it to the contiguous boundary here instead demands a conversion the
      // layout tables do not offer - a compact group result has no ensure_layout
      // row from its group-slots layout to the dense form - which turns a
      // satisfiable component into "no complete legal VMI layout plan".
      VMILayoutAttr layout = getExplicitLayout(function.getResultTypes()[index]);
      if (layout) {
        relation.endpoints.push_back(
            {operand, &returnOp->getOpOperand(index), layout});
      }
    }
    if (relation.endpoints.empty()) {
      // Nothing is pinned, so the returned value keeps whatever layout its
      // producer selected.
      return SmallVector<VMILayoutOpRelation, mlir::pto::kValue4>{};
    }
    relations.push_back(std::move(relation));
    return relations;
  }
  if (auto call = dyn_cast<func::CallOp>(op)) {
    VMILayoutOpRelation relation;
    relation.op = op;
    for (auto [index, operand] : llvm::enumerate(call.getOperands())) {
      if (VMILayoutAttr layout = getABIBoundaryLayout(operand.getType())) {
        relation.endpoints.push_back(
            {operand, &call->getOpOperand(index), layout});
      }
    }
    for (Value result : call.getResults()) {
      if (VMILayoutAttr layout = getABIBoundaryLayout(result.getType())) {
        relation.endpoints.push_back({result, nullptr, layout});
      }
    }
    if (relation.endpoints.empty()) {
      return failure();
    }
    relations.push_back(std::move(relation));
    return relations;
  }
  // ABI transport is the only relation family that is not supplied by the
  // generated catalog.  Everything else that used to reach a per-op relation
  // below (explicit materialization, mask producers, vci/vbrc, bitcast view and
  // same-layout transfer) is either an owned VMIPAT root or a unified spelling
  // that -vmi-lower-unified-to-legacy must normalize first.  Never invent a
  // legacy relation for a spelling that skipped that normalization.
  if (reason) {
    *reason = "no generated layout relation for " +
              op->getName().getStringRef().str() +
              "; unified VMI spellings must first be normalized with "
              "-vmi-lower-unified-to-legacy";
  }
  return failure();
}

LogicalResult mlir::pto::commitVMILayoutPlan(const VMILayoutPlan &plan,
                                             VMILayoutPropagator &propagator) {
  Operation *anchor = plan.selectedRelations.empty()
                          ? nullptr
                          : plan.selectedRelations.begin()->first;
  auto failCommit = [&](StringRef message) {
    if (anchor) {
      anchor->emitError() << kVMIDiagLayoutContractPrefix << message;
    }
    return failure();
  };
  // Commit primary layouts before use layouts so an intentional use-edge
  // conversion is represented as a conflict, rather than as a producer seed.
  if (failed(verifySelectedRelations(plan))) {
    return failCommit("selected cost plan no longer matches registered layout "
                      "relations");
  }
  if (failed(requestPlan(plan, propagator))) {
    return failCommit("failed to install validated cost-plan recipe");
  }
  if (!planWasCommitted(plan, propagator)) {
    return failCommit("installed cost-plan recipe does not match the selected "
                      "value/use layouts");
  }
  // Commit implementation identity with the validated plan, not a reconstructed
  // relation index. Lowering revalidates it against the final concrete ports.
  for (const auto &entry : plan.selectedRelations) {
    auto selected = plan.selectedPatterns.find(entry.first);
    if (selected == plan.selectedPatterns.end()) {
      entry.first->removeAttr(kVMIPATSelectionAttr);
    } else {
      entry.first->setAttr(kVMIPATSelectionAttr,
                          StringAttr::get(entry.first->getContext(), selected->second));
    }
  }
  return success();
}

FailureOr<VMILayoutPlannerResult>
mlir::pto::selectCostedVMILayoutPlans(Operation *scope,
                                      const VMILayoutPlannerOptions &options) {
  if (!scope || options.maxFrontierEntriesPerComponent == 0 ||
      options.maxTransitionsPerComponent == 0) {
    return failure();
  }
  VMILayoutPlannerResult result;
  // Equality edges are undirected connectivity, including incoming CFG edges
  // and region exits whose interface is implemented by the parent operation.
  DenseMap<Value, SmallVector<Value>> neighbors;
  VMILayoutStructuralEdgeProvider structuralEdges;
  scope->walk([&](Operation *op) {
    for (const VMILayoutEqualityConstraint &edge :
         structuralEdges.enumerateEdges(op)) {
      neighbors[edge.source].push_back(edge.destination);
      neighbors[edge.destination].push_back(edge.source);
    }
  });
  DenseSet<Value> seenValues;
  SmallVector<Value, mlir::pto::kValue16> seeds;
  scope->walk([&](Operation *op) {
    for (Value operand : op->getOperands()) {
      if (isLayoutValue(operand) && !llvm::is_contained(seeds, operand)) {
        seeds.push_back(operand);
      }
    }
    for (Value resultValue : op->getResults()) {
      if (isLayoutValue(resultValue)) {
        seeds.push_back(resultValue);
      }
    }
  });
  for (Value seed : seeds) {
    if (seenValues.contains(seed)) {
      continue;
    }
    SmallVector<Operation *, mlir::pto::kValue16> component;
    SmallPtrSet<Operation *, mlir::pto::kValue16> seenOps;
    if (!collectComponent(seed, component, seenOps, seenValues, neighbors)) {
      continue;
    }
    if (llvm::none_of(component, [](Operation *op) {
          return !isVMILayoutStructuralOp(op);
        })) {
      continue;
    }
    auto plan = solveComponent(component, options);
    if (failed(plan)) {
      LLVM_DEBUG(llvm::dbgs()
                 << "layout planner: component has no complete legal plan\n");
      return failure();
    }
    result.plans.push_back(std::move(*plan));
  }
  return result;
}
