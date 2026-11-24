// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "PTO/Transforms/VMILayoutConflictSolver.h"
#include "PTO/Transforms/VMILayoutSupport.h"
#include "PTO/Transforms/VMIPATPatterns.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/CommandLine.h"

#include <string>

using namespace mlir;
using namespace mlir::pto;

static llvm::cl::opt<bool> runSolverBudgetTests(
    "vmi-solver-budget-tests",
    llvm::cl::desc("Run only the solver budget/fallback regression tests"),
    llvm::cl::init(false));

namespace {
bool check(bool condition, StringRef message) {
  if (!condition) {
    llvm::errs() << "FAIL: " << message << '\n';
  }
  return condition;
}

bool equalDelta(const VMILayoutScopeCost &before,
                const VMILayoutScopeCost &after,
                const VMILayoutScopeCost &expected) {
  const int64_t VMILayoutScopeCost::*fields[] = {
      &VMILayoutScopeCost::total, &VMILayoutScopeCost::memoryTotal,
      &VMILayoutScopeCost::instructionTotal,
      &VMILayoutScopeCost::rearrangements, &VMILayoutScopeCost::merges,
      &VMILayoutScopeCost::memoryReads, &VMILayoutScopeCost::memoryWrites,
      &VMILayoutScopeCost::memorySetups, &VMILayoutScopeCost::semantics,
      &VMILayoutScopeCost::layoutRearrangements, &VMILayoutScopeCost::predicateSetups,
      &VMILayoutScopeCost::interleaves, &VMILayoutScopeCost::deinterleaves,
      &VMILayoutScopeCost::packs, &VMILayoutScopeCost::unpacks};
  for (auto field : fields) {
    if (!check(after.*field - before.*field == expected.*field,
               "all physical cost dimensions agree")) {
      return false;
    }
  }
  return true;
}

bool sameScopeCost(const VMILayoutScopeCost &lhs,
                   const VMILayoutScopeCost &rhs) {
  return lhs.total == rhs.total && lhs.memoryTotal == rhs.memoryTotal &&
         lhs.instructionTotal == rhs.instructionTotal &&
         lhs.rearrangements == rhs.rearrangements &&
         lhs.merges == rhs.merges && lhs.memoryReads == rhs.memoryReads &&
         lhs.memoryWrites == rhs.memoryWrites &&
         lhs.memorySetups == rhs.memorySetups &&
         lhs.semantics == rhs.semantics &&
         lhs.layoutRearrangements == rhs.layoutRearrangements &&
         lhs.predicateSetups == rhs.predicateSetups &&
         lhs.interleaves == rhs.interleaves &&
         lhs.deinterleaves == rhs.deinterleaves &&
         lhs.unpacks == rhs.unpacks && lhs.packs == rhs.packs;
}

bool testExplicit(VMIVRegType source, VMIVRegType target,
                   const VMIPATPattern &pattern,
                   const VMILayoutScopeCost &expected) {
  OpBuilder builder(source.getContext());
  auto loc = builder.getUnknownLoc();
  OwningOpRef<ModuleOp> module(ModuleOp::create(loc));
  auto function = func::FuncOp::create(
      loc, "explicit_data", builder.getFunctionType({source}, {source, target}));
  module->push_back(function);
  Block *block = function.addEntryBlock();
  builder.setInsertionPointToStart(block);
  auto ensure = builder.create<VMIEnsureLayoutOp>(loc, target, block->getArgument(0));
  auto ret = builder.create<func::ReturnOp>(
      loc, ValueRange{block->getArgument(0), ensure.getResult()});
  if (!check(succeeded(verify(*module)), "explicit conversion IR verifies")) {
    return false;
  }
  VMILayoutOpRelation relation;
  relation.op = ensure;
  relation.patternId = pattern.id;
  relation.ports = {{VMILayoutPortKind::Operand, 0, source.getLayoutAttr()},
                    {VMILayoutPortKind::Result, 0, target.getLayoutAttr()}};
  VMILayoutPlan plan;
  plan.valueLayouts[block->getArgument(0)] = source.getLayoutAttr();
  VMILayoutPhysicalState empty;
  auto converted = appendVMILayoutPhysicalRelation(empty, relation, plan);
  if (!check(succeeded(converted), "explicit selected graph plan")) {
    return false;
  }
  if (!equalDelta({}, getVMILayoutPhysicalCost(*converted), expected)) {
    return false;
  }
  SmallVector<Operation *> remaining{ret.getOperation()};
  SmallVector<VMILayoutFutureOperandRequest> requests;
  for (OpOperand &operand : ret->getOpOperands()) {
    requests.push_back({&operand, target.getLayoutAttr()});
  }
  auto key = getVMILayoutContinuationKey(*converted, remaining, requests);
  if (!check(succeeded(key), "explicit continuation aliases")) {
    return false;
  }
  if (source == target) {
    SmallVector<StringRef> values;
    StringRef(*key).split(values, '}', -1, false);
    bool alias = values.size() == 2 &&
                 values[0].rsplit(':').second == values[1].rsplit(':').second;
    return check(alias, "identity returns original physical SSA aliases");
  }
  return true;
}

bool checkIndependentCost(StringRef label, const VMILayoutScopeCost &cost,
                          unsigned alternatives) {
  // These are counted independently from the concrete SSA fixtures, not
  // obtained from getVMIPATFragmentCost or catalog aggregate role counts.
  VMILayoutScopeCost expected;
  unsigned expectedAlternatives = 1;
  if (label == "interleave") {
    // Four zero-cost storage views and one VDINTLV.
    expected.instructionTotal = expected.total = expected.deinterleaves = 1;
    expectedAlternatives = 2;
  } else if (label == "gather") {
    // 1 VCI, 3 VDUP, 4 AND, 4 SHR, 4 SHL, 3 coordinate OR,
    // 4 VSELR, 2 VCMPS, 2 payload VSEL, and 1 PSET.
    expected.instructionTotal = 28;
    expected.total = 27;
    expected.layoutRearrangements = 25;
    expected.merges = 2;
    expected.predicateSetups = 1;
  } else if (label == "pack") {
    // Two VPACKs, one packed-half OR and one PSET.
    expected.instructionTotal = 4;
    expected.total = 3;
    expected.packs = 2;
    expected.merges = expected.predicateSetups = 1;
    expectedAlternatives = 2;
  } else if (label != "identity") {
    return false;
  }
  return check(alternatives == expectedAlternatives, "parallel cheap candidates retained") &&
         equalDelta({}, cost, expected);
}

bool testConversion(MLIRContext &context, VMIVRegType source,
                    VMIVRegType target, StringRef label) {
  auto selected = findVMIPATDataConversionPattern(source, target);
  const bool hasConversion = succeeded(selected) && *selected;
  if (!check(hasConversion, "conversion selected")) {
    return false;
  }
  const VMIPATPattern *conversion = *selected;
  auto cost = getVMIPATFragmentCost(*conversion, &context);
  if (!check(succeeded(cost), "selected fragment projected")) {
    return false;
  }
  if (!testExplicit(source, target, *conversion, *cost)) {
    return false;
  }
  unsigned alternatives = 0;
  for (const auto *candidate : getVMIPATPatternsForRoot("pto.vmi.ensure_layout")) {
    if (candidate->sourceTypes != conversion->sourceTypes ||
        candidate->resultTypes != conversion->resultTypes) {
      continue;
    }
    auto candidateCost = getVMIPATFragmentCost(*candidate, &context);
    bool cheapest = succeeded(candidateCost) &&
                    compareVMILayoutScopeCosts(*cost, *candidateCost) <= 0;
    if (!check(cheapest, "selector uses solver comparison for every alternative")) {
      return false;
    }
    if (candidate->id.contains("gather")) {
      if (!check(candidateCost->layoutRearrangements > 0 && candidateCost->total > 0,
                 "gather is charged as layout work")) {
        return false;
      }
    }
    ++alternatives;
  }
  if (!checkIndependentCost(label, *cost, alternatives)) {
    return false;
  }
  OpBuilder builder(&context);
  auto loc = builder.getUnknownLoc();
  auto unassigned = VMIVRegType::get(&context, source.getElementCount(),
                                    source.getElementType(), {});
  OwningOpRef<ModuleOp> module(ModuleOp::create(loc));
  auto function = func::FuncOp::create(
      loc, "implicit_data", builder.getFunctionType({unassigned}, {unassigned}));
  module->push_back(function);
  Block *block = function.addEntryBlock();
  builder.setInsertionPointToStart(block);
  OperationState state(loc, "pto.vmi.vabs");
  state.addOperands(block->getArguments());
  state.addTypes(unassigned);
  Operation *consumer = builder.create(state);
  builder.create<func::ReturnOp>(loc, consumer->getResults());
  if (!check(succeeded(verify(*module)), "unassigned consumer IR verifies")) {
    return false;
  }
  const VMIPATPattern *compute = nullptr;
  for (const auto *candidate : getVMIPATPatternsForRoot("pto.vmi.vabs")) {
    if (candidate->sourceTypes == conversion->resultTypes &&
        candidate->resultTypes == conversion->resultTypes) {
      compute = candidate;
      break;
    }
  }
  if (!check(compute != nullptr, "generated compute fixture")) {
    return false;
  }
  VMILayoutOpRelation relation;
  relation.op = consumer;
  relation.patternId = compute->id;
  relation.ports = {{VMILayoutPortKind::Operand, 0, target.getLayoutAttr()},
                    {VMILayoutPortKind::Result, 0, target.getLayoutAttr()}};
  VMILayoutPlan plan;
  plan.valueLayouts[block->getArgument(0)] = target.getLayoutAttr();
  VMILayoutPhysicalState empty;
  auto baseline = appendVMILayoutPhysicalRelation(empty, relation, plan);
  plan.valueLayouts[block->getArgument(0)] = source.getLayoutAttr();
  auto converted = appendVMILayoutPhysicalRelation(empty, relation, plan);
  bool plansBuilt = succeeded(baseline) && succeeded(converted);
  if (!check(plansBuilt, "implicit conversion plan")) {
    return false;
  }
  bool deltaMatches = equalDelta(getVMILayoutPhysicalCost(*baseline),
                                 getVMILayoutPhysicalCost(*converted), *cost);
  if (!deltaMatches) {
    return false;
  }
  llvm::outs() << label << ": alternatives=" << alternatives
               << " instructions=" << cost->instructionTotal
               << " rearrangements=" << cost->layoutRearrangements
               << " implicit=pass\n";
  return true;
}

// The continuation-cache scenario has two prior consumers of one producer: T
// caches the conversion the future store can reuse, U caches an unrelated
// conversion.  Build it once so the key and solver regressions below share one
// fixture instead of copying the whole test per case.
struct ContinuationCacheFixture {
  OwningOpRef<ModuleOp> module;
  Value source;
  Value intermediate;
  Operation *producer = nullptr;
  Operation *ext = nullptr;
  Operation *store = nullptr;
  const VMIPATPattern *storePattern = nullptr;
  VMILayoutAttr deinterleaved4;
  VMILayoutPlan plan;
  VMILayoutOpRelation producerRelation;
  VMILayoutOpRelation extT;
  VMILayoutOpRelation extU;
  VMILayoutOpRelation storeT;
  VMILayoutPhysicalState stateT;
  VMILayoutPhysicalState stateU;
  SmallVector<Operation *> remaining;
  SmallVector<VMILayoutFutureOperandRequest> storeRequests;
};

bool buildContinuationCacheIr(MLIRContext &context,
                              ContinuationCacheFixture &fixture) {
  OpBuilder builder(&context);
  auto loc = builder.getUnknownLoc();
  fixture.module = OwningOpRef<ModuleOp>(ModuleOp::create(loc));
  auto f16Type = Float16Type::get(&context);
  auto sourceType = VMIVRegType::get(&context, 256, f16Type, {});
  auto resultType = VMIVRegType::get(
      &context, 256, Float32Type::get(&context), {});
  auto pointer = PtrType::get(
      &context, f16Type, AddressSpaceAttr::get(&context, AddressSpace::VEC));
  auto function = func::FuncOp::create(
      loc, "continuation_cache",
      builder.getFunctionType({sourceType, pointer, builder.getIndexType()}, {}));
  fixture.module->push_back(function);
  Block *block = function.addEntryBlock();
  builder.setInsertionPointToStart(block);
  fixture.source = block->getArgument(0);
  OperationState producerState(loc, "pto.vmi.vabs");
  producerState.addOperands(fixture.source);
  producerState.addTypes(sourceType);
  fixture.producer = builder.create(producerState);
  fixture.intermediate = fixture.producer->getResult(0);
  OperationState extState(loc, VMIExtFOp::getOperationName());
  extState.addOperands(fixture.intermediate);
  extState.addTypes(resultType);
  fixture.ext = builder.create(extState);
  OperationState storeState(loc, VMIStoreOp::getOperationName());
  storeState.addOperands(
      {fixture.intermediate, block->getArgument(1), block->getArgument(2)});
  fixture.store = builder.create(storeState);
  builder.create<func::ReturnOp>(loc, ValueRange{});
  return check(succeeded(verify(*fixture.module)),
               "continuation cache IR verifies");
}

bool buildContinuationCacheRelations(MLIRContext &context,
                                     ContinuationCacheFixture &fixture) {
  auto contiguous = VMILayoutAttr::getContiguous(&context);
  auto deinterleaved2 = VMILayoutAttr::getDeinterleaved(&context, 2);
  fixture.deinterleaved4 = VMILayoutAttr::getDeinterleaved(&context, 2);
  auto deinterleaved2LaneStride2 =
      VMILayoutAttr::getContiguous(&context);
  const VMIPATPattern *producerFromD4 = findVMIPATPattern("vabs_f16_d2_256");
  const VMIPATPattern *extFromT =
      findVMIPATPattern("extf_f16_to_f32_c_d2_256");
  const VMIPATPattern *extFromU =
      findVMIPATPattern("extf_f16_to_f32_ls2_c_256");
  fixture.storePattern =
      findVMIPATPattern("memory_stream_store_f16_ptr_256");
  bool patternsFound =
      producerFromD4 && extFromT && extFromU && fixture.storePattern;
  if (!check(patternsFound, "continuation cache generated patterns")) {
    return false;
  }
  fixture.producerRelation.op = fixture.producer;
  fixture.producerRelation.patternId = producerFromD4->id;
  fixture.producerRelation.ports = {{VMILayoutPortKind::Operand, 0,
                                     fixture.deinterleaved4},
                                    {VMILayoutPortKind::Result, 0,
                                     fixture.deinterleaved4}};
  fixture.extT.op = fixture.ext;
  fixture.extT.patternId = extFromT->id;
  fixture.extT.ports = {{VMILayoutPortKind::Operand, 0,
                         deinterleaved2LaneStride2},
                        {VMILayoutPortKind::Result, 0, deinterleaved2}};
  fixture.extU.op = fixture.ext;
  fixture.extU.patternId = extFromU->id;
  fixture.extU.ports = {{VMILayoutPortKind::Operand, 0,
                           VMILayoutAttr::getContiguous(&context, 2)},
                        {VMILayoutPortKind::Result, 0, contiguous}};
  fixture.storeT.op = fixture.store;
  fixture.storeT.patternId = fixture.storePattern->id;
  fixture.storeT.ports = {{VMILayoutPortKind::Operand, 0,
                           deinterleaved2LaneStride2}};
  VMILayoutRelationProvider provider;
  auto hasRelation = [&](Operation *op, StringRef patternId) {
    auto relations = provider.enumerateRelations(op);
    return succeeded(relations) &&
           llvm::any_of(*relations,
                        [&](const VMILayoutOpRelation &relation) {
                          return relation.patternId == patternId;
                        });
  };
  return check(hasRelation(fixture.producer, producerFromD4->id) &&
                   hasRelation(fixture.ext, extFromT->id) &&
                   hasRelation(fixture.ext, extFromU->id) &&
                   hasRelation(fixture.store, fixture.storePattern->id),
               "continuation cache relations are planner-enumerated");
}

bool buildContinuationCacheStates(MLIRContext &context,
                                  ContinuationCacheFixture &fixture) {
  fixture.plan.valueLayouts[fixture.source] =
      VMILayoutAttr::getContiguous(&context);
  VMILayoutPhysicalState empty;
  auto base = appendVMILayoutPhysicalRelation(
      empty, fixture.producerRelation, fixture.plan);
  if (!check(succeeded(base), "continuation cache producer state builds")) {
    return false;
  }
  auto stateT = appendVMILayoutPhysicalRelation(
      *base, fixture.extT, fixture.plan);
  auto stateU = appendVMILayoutPhysicalRelation(
      *base, fixture.extU, fixture.plan);
  bool statesBuilt = succeeded(stateT) && succeeded(stateU);
  if (!check(statesBuilt, "continuation cache states build")) {
    return false;
  }
  fixture.stateT = *stateT;
  fixture.stateU = *stateU;
  fixture.remaining.push_back(fixture.store);
  for (const auto &port : fixture.storeT.ports) {
    if (port.kind == VMILayoutPortKind::Operand) {
      fixture.storeRequests.push_back(
          {&fixture.store->getOpOperand(port.index), port.layout});
    }
  }
  return true;
}

bool buildContinuationCacheFixture(MLIRContext &context,
                                   ContinuationCacheFixture &fixture) {
  return buildContinuationCacheIr(context, fixture) &&
         buildContinuationCacheRelations(context, fixture) &&
         buildContinuationCacheStates(context, fixture);
}

bool checkContinuationKeys(const VMILayoutPhysicalState &lhs,
                           const VMILayoutPhysicalState &rhs,
                           ArrayRef<Operation *> remaining,
                           ArrayRef<VMILayoutFutureOperandRequest> requests,
                           bool distinct, StringRef message) {
  auto lhsKey = getVMILayoutContinuationKey(lhs, remaining, requests);
  auto rhsKey = getVMILayoutContinuationKey(rhs, remaining, requests);
  bool keysBuilt = succeeded(lhsKey) && succeeded(rhsKey);
  if (!check(keysBuilt, "continuation cache keys build")) {
    return false;
  }
  return check((*lhsKey != *rhsKey) == distinct, message);
}

bool checkContinuationCacheKeys(const ContinuationCacheFixture &fixture) {
  auto keyT = getVMILayoutContinuationKey(fixture.stateT, fixture.remaining);
  auto keyU = getVMILayoutContinuationKey(fixture.stateU, fixture.remaining);
  bool keysBuilt = succeeded(keyT) && succeeded(keyU);
  if (!check(keysBuilt, "continuation cache keys build")) {
    return false;
  }
  if (!check(*keyT != *keyU, "cached target layouts are future-observable")) {
    return false;
  }
  ArrayRef<VMILayoutFutureOperandRequest> noRequests;
  if (!checkContinuationKeys(
          fixture.stateT, fixture.stateU, fixture.remaining, noRequests, false,
          "explicit empty request set removes unobservable cache")) {
    return false;
  }
  if (!checkContinuationKeys(
          fixture.stateT, fixture.stateU, fixture.remaining,
          fixture.storeRequests, true,
          "future target request preserves cache distinction")) {
    return false;
  }
  SmallVector<VMILayoutFutureOperandRequest> absentRequests{
      {&fixture.store->getOpOperand(0), fixture.deinterleaved4}};
  return checkContinuationKeys(
      fixture.stateT, fixture.stateU, fixture.remaining, absentRequests, false,
      "unrequested cached targets do not split the continuation");
}

bool checkCoexistingCache(MLIRContext &context,
                          const ContinuationCacheFixture &fixture) {
  OpBuilder builder(&context);
  builder.setInsertionPoint(fixture.store);
  Operation *secondExt = builder.clone(*fixture.ext);
  VMILayoutOpRelation secondU = fixture.extU;
  secondU.op = secondExt;
  auto stateTU =
      appendVMILayoutPhysicalRelation(fixture.stateT, secondU, fixture.plan);
  if (!check(succeeded(stateTU), "coexisting target caches build")) {
    return false;
  }
  auto projectedTU = getVMILayoutContinuationKey(
      *stateTU, fixture.remaining, fixture.storeRequests);
  auto unrestrictedTU =
      getVMILayoutContinuationKey(*stateTU, fixture.remaining);
  auto filteredT = getVMILayoutContinuationKey(
      fixture.stateT, fixture.remaining, fixture.storeRequests);
  auto unrestrictedT =
      getVMILayoutContinuationKey(fixture.stateT, fixture.remaining);
  bool keysBuilt = succeeded(projectedTU) && succeeded(unrestrictedTU) &&
                   succeeded(filteredT) && succeeded(unrestrictedT);
  if (!check(keysBuilt, "coexisting target cache keys build")) {
    return false;
  }
  bool keepsRelevantCache = *projectedTU == *filteredT;
  if (!check(keepsRelevantCache, "irrelevant cache is removed while relevant cache stays")) {
    return false;
  }
  return check(*unrestrictedTU != *unrestrictedT,
               "coexisting cache changes the unrestricted key");
}

bool checkContinuationSolver(const ContinuationCacheFixture &fixture) {
  VMILayoutSolverOp solverProducer{
      fixture.producer, {fixture.producerRelation}};
  VMILayoutSolverOp solverExt{fixture.ext, {fixture.extT, fixture.extU}};
  VMILayoutSolverOp solverStore{fixture.store, {fixture.storeT}};
  SmallVector<VMILayoutSolverOp, 3> ops{solverProducer, solverExt, solverStore};
  VMILayoutConflictSolverOptions options;
  auto selected = solveVMILayoutConflictComponent(ops, options);
  if (!check(succeeded(selected), "continuation cache solver plan")) {
    return false;
  }
  auto selectedExt = selected->selectedRelations.find(fixture.ext);
  bool keepsReusingCandidate =
      selectedExt != selected->selectedRelations.end() &&
      selectedExt->second == 0;
  if (!check(keepsReusingCandidate, "solver keeps the cache-reusing candidate")) {
    return false;
  }
  auto extendedT = appendVMILayoutPhysicalRelation(
      fixture.stateT, fixture.storeT, fixture.plan);
  auto extendedU = appendVMILayoutPhysicalRelation(
      fixture.stateU, fixture.storeT, fixture.plan);
  bool extensionsBuilt = succeeded(extendedT) && succeeded(extendedU);
  if (!check(extensionsBuilt, "continuation cache extensions build")) {
    return false;
  }
  VMILayoutScopeCost totalT = getVMILayoutPhysicalCost(*extendedT);
  VMILayoutScopeCost totalU = getVMILayoutPhysicalCost(*extendedU);
  // This fixture checks observable cache reuse on supported conversions.
  // Their current costs need not have the old combined-layout ordering.
  bool totalPrefersT = compareVMILayoutScopeCosts(totalT, totalU) < 0;
  if (!check(totalPrefersT, "cached branch is cheaper after the future consumer")) {
    return false;
  }
  SmallVector<VMILayoutOpRelation, 3> chosen{
      fixture.producerRelation, fixture.extT, fixture.storeT};
  auto chosenCost = evaluateVMILayoutPlanCost(chosen, *selected);
  return check(succeeded(chosenCost) &&
                   compareVMILayoutScopeCosts(*chosenCost, totalT) == 0,
               "solver plan matches the cached continuation total");
}

bool checkEndpointOnlyContinuation(const ContinuationCacheFixture &fixture) {
  bool chargedRootPattern =
      fixture.storePattern && !fixture.storePattern->id.empty() &&
      fixture.storePattern->instructionTotal > 0;
  if (!check(chargedRootPattern, "endpoint fixture has a named, charged root fragment")) {
    return false;
  }
  VMILayoutOpRelation endpointStore = fixture.storeT;
  endpointStore.ports.clear();
  endpointStore.endpoints = {{fixture.intermediate,
                              &fixture.store->getOpOperand(0),
                              fixture.storeT.ports[0].layout}};
  bool retainsPatternId = !endpointStore.patternId.empty();
  if (!check(retainsPatternId, "endpoint-only relation retains its pattern id")) {
    return false;
  }
  auto endpointState = appendVMILayoutPhysicalRelation(
      fixture.stateT, endpointStore, fixture.plan);
  bool endpointBuilds = succeeded(endpointState);
  if (!check(endpointBuilds, "endpoint-only continuation builds")) {
    return false;
  }
  if (!equalDelta(getVMILayoutPhysicalCost(fixture.stateT),
                  getVMILayoutPhysicalCost(*endpointState), {})) {
    return false;
  }
  SmallVector<VMILayoutFutureOperandRequest> endpointRequests{
      {endpointStore.endpoints[0].use, endpointStore.endpoints[0].layout}};
  auto filteredT = getVMILayoutContinuationKey(
      fixture.stateT, fixture.remaining, fixture.storeRequests);
  auto endpointKey = getVMILayoutContinuationKey(
      fixture.stateT, fixture.remaining, endpointRequests);
  bool keysAgree = succeeded(filteredT) && succeeded(endpointKey) &&
                   *endpointKey == *filteredT;
  if (!check(keysAgree, "endpoint request and operand port use the same cache key")) {
    return false;
  }
  // Endpoint transport emits no named fragment.  Its nonempty patternId must
  // not contribute a root lower bound to solver pruning.
  VMILayoutSolverOp solverProducer{
      fixture.producer, {fixture.producerRelation}};
  VMILayoutSolverOp solverExt{fixture.ext, {fixture.extT, fixture.extU}};
  VMILayoutSolverOp solverStore{fixture.store, {endpointStore}};
  SmallVector<VMILayoutSolverOp, 3> ops{solverProducer, solverExt, solverStore};
  VMILayoutConflictSolverOptions options;
  auto endpointPlan = solveVMILayoutConflictComponent(ops, options);
  bool endpointFeasible = succeeded(endpointPlan);
  if (!check(endpointFeasible, "endpoint-only relation remains feasible")) {
    return false;
  }
  auto selected = endpointPlan->selectedRelations.find(fixture.ext);
  return check(selected != endpointPlan->selectedRelations.end() &&
                   selected->second == 0,
               "endpoint-only continuation preserves the cache-reusing winner");
}

bool testContinuationCacheObservability(MLIRContext &context) {
  ContinuationCacheFixture fixture;
  if (!buildContinuationCacheFixture(context, fixture)) {
    return false;
  }
  bool passed = checkContinuationCacheKeys(fixture) &&
                checkCoexistingCache(context, fixture) &&
                checkContinuationSolver(fixture) &&
                checkEndpointOnlyContinuation(fixture);
  if (passed) {
    llvm::outs() << "continuation-cache: keys/coexisting/solver/endpoint=pass\n";
  }
  return passed;
}

// Focused solver budget regression.  At N=1 one vabs has three legal
// relations (contiguous, contiguous with lane_stride=2, group slots=1) that
// all occupy one physical carrier and therefore tie on cost.  A return op
// keeps the vabs result live so the three layouts produce distinct frontier
// continuation keys instead of collapsing into one Pareto group.
struct SolverBudgetFixture {
  OwningOpRef<ModuleOp> module;
  Operation *op = nullptr;
  Operation *ret = nullptr;
  VMILayoutAttr contiguous;
  VMILayoutAttr contiguousLaneStride2;
  VMILayoutAttr alternateLayout;
  SmallVector<VMILayoutOpRelation, 4> relations;
  VMILayoutOpRelation returnRelation;
};

bool buildSolverBudgetFixture(MLIRContext &context,
                              SolverBudgetFixture &fixture, unsigned count) {
  fixture.contiguous = VMILayoutAttr::getContiguous(&context);
  fixture.contiguousLaneStride2 = VMILayoutAttr::getContiguous(&context, 2);
  // N=1 C-to-D4 is not a legal conversion. The compact group alias
  // supplies a third real, free boundary for the budget test. Larger fixtures
  // retain D4 for the independent compute-loop cost tests.
  fixture.alternateLayout = count == 1
                                ? VMILayoutAttr::getGroupSlots(&context, 1, 1)
                                : VMILayoutAttr::getDeinterleaved(&context, 4);
  const VMIPATPattern *contiguousPattern =
      findVMIPATPattern(("vabs_f16_c_" + std::to_string(count)).c_str());
  const VMIPATPattern *laneStridePattern =
      findVMIPATPattern(("vabs_f16_ls2_" + std::to_string(count)).c_str());
  const VMIPATPattern *alternatePattern =
      findVMIPATPattern((std::string(count == 1 ? "vabs_f16_g1s1_" : "vabs_f16_d4_") +
                         std::to_string(count)).c_str());
  if (!check(contiguousPattern && laneStridePattern && alternatePattern,
             "solver budget generated patterns exist")) {
    return false;
  }
  OpBuilder builder(&context);
  auto loc = builder.getUnknownLoc();
  fixture.module = OwningOpRef<ModuleOp>(ModuleOp::create(loc));
  auto f16 = Float16Type::get(&context);
  auto sourceType = VMIVRegType::get(&context, count, f16, {});
  auto function = func::FuncOp::create(
      loc, "solver_budget",
      builder.getFunctionType({sourceType}, {sourceType}));
  fixture.module->push_back(function);
  Block *block = function.addEntryBlock();
  builder.setInsertionPointToStart(block);
  OperationState opState(loc, "pto.vmi.vabs");
  opState.addOperands(block->getArgument(0));
  opState.addTypes(sourceType);
  fixture.op = builder.create(opState);
  fixture.ret =
      builder.create<func::ReturnOp>(loc, fixture.op->getResult(0));
  if (!check(succeeded(verify(*fixture.module)),
             "solver budget fixture IR verifies")) {
    return false;
  }
  auto relationFor = [&](const VMIPATPattern *pattern, VMILayoutAttr layout) {
    VMILayoutOpRelation relation;
    relation.op = fixture.op;
    relation.patternId = pattern->id;
    relation.ports = {{VMILayoutPortKind::Operand, 0, layout},
                      {VMILayoutPortKind::Result, 0, layout}};
    return relation;
  };
  fixture.relations.push_back(
      relationFor(contiguousPattern, fixture.contiguous));
  fixture.relations.push_back(
      relationFor(laneStridePattern, fixture.contiguousLaneStride2));
  fixture.relations.push_back(
      relationFor(alternatePattern, fixture.alternateLayout));
  fixture.returnRelation.op = fixture.ret;
  fixture.returnRelation.endpoints.push_back(
      {fixture.op->getResult(0), &fixture.ret->getOpOperand(0),
       fixture.contiguous});
  return true;
}

FailureOr<VMILayoutScopeCost>
priceSolverBudgetRelation(const SolverBudgetFixture &fixture,
                          const VMILayoutOpRelation &relation) {
  VMILayoutPlan plan;
  plan.valueLayouts[fixture.op->getOperand(0)] = fixture.contiguous;
  VMILayoutPhysicalState state;
  auto next = appendVMILayoutPhysicalRelation(state, relation, plan);
  if (failed(next)) {
    return failure();
  }
  return getVMILayoutPhysicalCost(*next);
}

bool checkSolverBudgetPlan(const SolverBudgetFixture &fixture,
                           const VMILayoutPlan &plan,
                           const VMILayoutScopeCost &minimumCost) {
  auto selected = plan.selectedRelations.find(fixture.op);
  if (!check(selected != plan.selectedRelations.end() &&
                 selected->second < fixture.relations.size(),
             "solver budget plan selects a vabs relation")) {
    return false;
  }
  auto selectedCost =
      priceSolverBudgetRelation(fixture, fixture.relations[selected->second]);
  if (!check(succeeded(selectedCost) &&
                 sameScopeCost(*selectedCost, minimumCost),
             "solver budget plan relation is cost-minimal")) {
    return false;
  }
  SmallVector<VMILayoutOpRelation, 2> relations{
      fixture.relations[selected->second], fixture.returnRelation};
  auto fullCost = evaluateVMILayoutPlanCost(relations, plan);
  VMILayoutPhysicalState first;
  auto firstState = appendVMILayoutPhysicalRelation(
      first, relations[0], plan);
  auto secondState =
      succeeded(firstState)
          ? appendVMILayoutPhysicalRelation(*firstState, relations[1], plan)
          : FailureOr<VMILayoutPhysicalState>(failure());
  bool priced = succeeded(fullCost) && succeeded(secondState);
  return check(priced, "solver budget plan prices end to end") &&
         check(sameScopeCost(*fullCost,
                             getVMILayoutPhysicalCost(*secondState)),
               "solver budget plan full cost matches its physical state");
}

// A legal successor followed by rejected candidates must not spend the whole
// pilot budget at one stage. Use real return operations with endpoint-only
// relations; the fixed assignment rejects the first stage's 200 alternatives.
bool testSolverInvalidSuffix(MLIRContext &context) {
  constexpr unsigned stageCount = 5;
  SolverBudgetFixture fixtures[stageCount];
  SmallVector<VMILayoutSolverOp, stageCount> ops;
  for (unsigned index = 0; index < stageCount; ++index) {
    auto &fixture = fixtures[index];
    if (!buildSolverBudgetFixture(context, fixture, 1)) {
      return false;
    }
    VMILayoutOpRelation valid;
    valid.op = fixture.ret;
    valid.endpoints.push_back(
        {fixture.op->getResult(0), nullptr, fixture.contiguous});
    SmallVector<VMILayoutOpRelation, 8> relations{valid};
    if (index == 0) {
      VMILayoutOpRelation rejected = valid;
      rejected.endpoints.front().layout = fixture.alternateLayout;
      for (unsigned suffix = 0; suffix < 200; ++suffix) {
        relations.push_back(rejected);
      }
    }
    ops.push_back({fixture.ret, std::move(relations)});
  }
  SmallVector<VMILayoutFixedAssignment, 1> pins{
      {fixtures[0].op->getResult(0), fixtures[0].contiguous}};
  VMILayoutConflictSolverOptions options;
  options.maxFrontierEntries = 8;
  options.maxTransitions = 64;
  options.fixedAssignments = pins;
  return check(succeeded(solveVMILayoutConflictComponent(ops, options)),
               "pilot stage stops before its long rejected suffix exhausts the budget");
}

bool testSolverBudgetFallback(MLIRContext &context) {
  // N=1 keeps contiguous, lane_stride=2 and group slots=1 at one physical
  // carrier each, so the three relations are genuinely cost-tied but produce
  // distinct continuation keys.
  SolverBudgetFixture fixture;
  if (!buildSolverBudgetFixture(context, fixture, 1)) {
    return false;
  }
  auto contiguousCost = priceSolverBudgetRelation(fixture, fixture.relations[0]);
  auto laneStrideCost = priceSolverBudgetRelation(fixture, fixture.relations[1]);
  auto deinterleavedCost =
      priceSolverBudgetRelation(fixture, fixture.relations[2]);
  if (!check(succeeded(contiguousCost) && succeeded(laneStrideCost) &&
                 succeeded(deinterleavedCost),
             "solver budget relations are priceable")) {
    return false;
  }
  if (!check(compareVMILayoutScopeCosts(*contiguousCost, *laneStrideCost) == 0,
             "equal-cost layouts keep two distinct frontier decisions") ||
      !check(compareVMILayoutScopeCosts(*contiguousCost, *deinterleavedCost) == 0,
             "all three N=1 relations are cost-tied")) {
    llvm::errs() << "costs: contiguous instructions="
                 << contiguousCost->instructionTotal
                 << " total=" << contiguousCost->total
                 << "; lane_stride2 instructions="
                 << laneStrideCost->instructionTotal
                 << " total=" << laneStrideCost->total
                 << "; alternateLayout instructions="
                 << deinterleavedCost->instructionTotal
                 << " total=" << deinterleavedCost->total << '\n';
    return false;
  }

  VMILayoutSolverOp solverOp{fixture.op, fixture.relations};
  VMILayoutSolverOp solverRet{fixture.ret, {fixture.returnRelation}};
  SmallVector<VMILayoutSolverOp, 2> ops{solverOp, solverRet};

  // Ordinary exact success: both passes fit, the exact pass returns the
  // stable cheapest relation.
  VMILayoutConflictSolverOptions exactOptions;
  auto exact = solveVMILayoutConflictComponent(ops, exactOptions);
  if (!check(succeeded(exact), "solver exact search succeeds in budget") ||
      !checkSolverBudgetPlan(fixture, *exact, *contiguousCost)) {
    return false;
  }

  // Frontier exhaustion: the pilot prunes to one entry and succeeds, the
  // exact pass exceeds maxFrontierEntries=1.  The corrected fallback returns
  // the pilot, revalidating full cost and constraints.  The focused baseline
  // run of this same test fails here, which proves the exact pass really did
  // exhaust the frontier rather than silently succeeding.
  VMILayoutConflictSolverOptions budgetOptions;
  budgetOptions.maxFrontierEntries = 1;
  auto fallback = solveVMILayoutConflictComponent(ops, budgetOptions);
  if (!check(succeeded(fallback),
             "frontier budget exhaustion keeps the legal pilot") ||
      !checkSolverBudgetPlan(fixture, *fallback, *contiguousCost)) {
    return false;
  }

  // Exact-only invariant failure: the pilot is restricted by a decision
  // ordinal to the valid relation, so it succeeds and supplies an upper bound.
  // The exact pass enumerates every relation and reaches a malformed endpoint
  // relation whose plan materialization fails (the contract path that also
  // covers final full-cost and constraint materialization).  The corrected
  // solver must propagate that failure; the retired catch-all fallback would
  // have returned the pilot and hidden it.
  VMILayoutDecisionGroup pilotGroup;
  pilotGroup.opIndices = {0};
  pilotGroup.memberRelationIndices.push_back({0});
  SmallVector<VMILayoutDecisionGroup, 1> pilotGroups{pilotGroup};
  VMILayoutOpRelation malformedRelation;
  malformedRelation.op = fixture.op;
  malformedRelation.endpoints.push_back(
      {fixture.op->getResult(0), nullptr, {}});
  VMILayoutSolverOp malformedOp{
      fixture.op, {fixture.relations[0], malformedRelation}};
  SmallVector<VMILayoutSolverOp, 2> malformedOps{malformedOp, solverRet};
  VMILayoutConflictSolverOptions invariantOptions;
  invariantOptions.decisionGroups = pilotGroups;
  auto invariantFailure =
      solveVMILayoutConflictComponent(malformedOps, invariantOptions);
  if (!check(failed(invariantFailure),
             "exact invariant failure is not swallowed")) {
    return false;
  }

  // Conflicting hard assignments must not be ignored or downgraded to a
  // successful plan.
  SmallVector<VMILayoutFixedAssignment, 2> conflictingAssignments{
      {fixture.op->getResult(0), fixture.contiguous},
      {fixture.op->getResult(0), fixture.alternateLayout}};
  VMILayoutConflictSolverOptions constraintOptions;
  constraintOptions.fixedAssignments = conflictingAssignments;
  auto constraintFailure =
      solveVMILayoutConflictComponent(ops, constraintOptions);
  if (!check(failed(constraintFailure),
             "conflicting fixed assignments are not swallowed")) {
    return false;
  }

  if (!testSolverInvalidSuffix(context)) {
    return false;
  }
  llvm::outs() << "solver-invalid-suffix: pass\n";
  llvm::outs() << "solver-budget: exact=pass fallback=pass "
                  "invariant=fail-not-swallowed "
                  "constraint=fail-not-swallowed\n";
  return true;
}

// Exercise the real 256 physical-value key limit with legal N=64 values.
bool testContinuationKeyBoundary(MLIRContext &context, unsigned count) {
  OpBuilder builder(&context);
  auto loc = builder.getUnknownLoc();
  auto layout = VMILayoutAttr::getContiguous(&context);
  auto type = VMIVRegType::get(&context, 64, builder.getF32Type(), layout);
  SmallVector<Type> types(count, type);
  OwningOpRef<ModuleOp> module(ModuleOp::create(loc));
  auto function = func::FuncOp::create(
      loc, "key_boundary", builder.getFunctionType(types, types));
  module->push_back(function);
  Block *block = function.addEntryBlock();
  builder.setInsertionPointToStart(block);
  SmallVector<Value> results;
  SmallVector<VMILayoutOpRelation, 0> relations;
  VMILayoutPlan plan;
  for (Value argument : block->getArguments()) {
    auto ensure = builder.create<VMIEnsureLayoutOp>(loc, type, argument);
    VMILayoutOpRelation relation;
    relation.op = ensure;
    relation.endpoints.push_back({ensure.getResult(), nullptr, layout});
    relations.push_back(relation);
    results.push_back(ensure.getResult());
  }
  auto ret = builder.create<func::ReturnOp>(loc, results);
  if (!check(succeeded(verify(*module)), "boundary IR verifies")) {
    return false;
  }
  VMILayoutPhysicalState state;
  for (const auto &relation : relations) {
    auto next = appendVMILayoutPhysicalRelation(state, relation, plan);
    if (!check(succeeded(next), "boundary state builds")) {
      return false;
    }
    state = *next;
  }
  SmallVector<Operation *> remaining{ret.getOperation()};
  SmallVector<VMILayoutFutureOperandRequest> requests;
  for (OpOperand &operand : ret->getOpOperands()) {
    requests.push_back({&operand, layout});
  }
  auto key = getVMILayoutContinuationKey(state, remaining, requests);
  bool passed = check(succeeded(key) == (count <= 256U), "natural key boundary");
  if (passed) {
    llvm::outs() << "key-boundary: values=" << count
                 << (count <= 256U ? " accepted\n" : " rejected\n");
  }
  SmallVector<VMILayoutSolverOp, 0> solverOps;
  for (const auto &relation : relations) {
    solverOps.push_back({relation.op, {relation}});
  }
  VMILayoutOpRelation returnRelation;
  returnRelation.op = ret;
  for (OpOperand &operand : ret->getOpOperands()) {
    returnRelation.endpoints.push_back({operand.get(), &operand, layout});
  }
  solverOps.push_back({ret, {returnRelation}});
  VMILayoutConflictSolverOptions options;
  auto solved = solveVMILayoutConflictComponent(solverOps, options);
  bool solverPassed = check(succeeded(solved), "key limit must not reject a legal solver branch");
  if (solverPassed) {
    llvm::outs() << "key-limit-solver: values=" << count << " feasible\n";
  }
  return passed && solverPassed;
}

// Regression: shared materialization caches are block-scoped.  A cache built
// by a consumer in a predecessor block must not be visible to a future
// consumer in a successor block; a cache built in the successor block must be
// visible and reused.  The fixture is real two-block IR with a cf.br edge.
bool testMultiblockCacheObservability(MLIRContext &context) {
  auto d4 = VMILayoutAttr::getDeinterleaved(&context, 2);
  auto d2ls2 = VMILayoutAttr::getContiguous(&context);
  auto d2 = VMILayoutAttr::getDeinterleaved(&context, 2);
  const VMIPATPattern *producerPattern = findVMIPATPattern("vabs_f16_d2_256");
  const VMIPATPattern *extPattern =
      findVMIPATPattern("extf_f16_to_f32_c_d2_256");
  const VMIPATPattern *storePattern =
      findVMIPATPattern("memory_stream_store_f16_ptr_256");
  if (!check(producerPattern && extPattern && storePattern,
             "multiblock generated patterns exist")) {
    return false;
  }

  OpBuilder builder(&context);
  auto loc = builder.getUnknownLoc();
  OwningOpRef<ModuleOp> module(ModuleOp::create(loc));
  auto f16 = Float16Type::get(&context);
  auto f32 = Float32Type::get(&context);
  auto sourceType = VMIVRegType::get(&context, 256, f16, {});
  auto extType = VMIVRegType::get(&context, 256, f32, {});
  auto pointer = PtrType::get(
      &context, f16, AddressSpaceAttr::get(&context, AddressSpace::VEC));
  auto function = func::FuncOp::create(
      loc, "multiblock_fixture",
      builder.getFunctionType({sourceType, pointer, builder.getIndexType()},
                              {}));
  module->push_back(function);
  Block *entry = function.addEntryBlock();
  builder.setInsertionPointToStart(entry);
  Value source = entry->getArgument(0);
  OperationState producerState(loc, "pto.vmi.vabs");
  producerState.addOperands(source);
  producerState.addTypes(sourceType);
  Operation *producer = builder.create(producerState);
  Value intermediate = producer->getResult(0);
  OperationState entryExtState(loc, VMIExtFOp::getOperationName());
  entryExtState.addOperands(intermediate);
  entryExtState.addTypes(extType);
  Operation *entryExt = builder.create(entryExtState);
  Block *successor = new Block();
  function.getBody().push_back(successor);
  builder.create<cf::BranchOp>(loc, successor);
  builder.setInsertionPointToStart(successor);
  OperationState successorExtState(loc, VMIExtFOp::getOperationName());
  successorExtState.addOperands(intermediate);
  successorExtState.addTypes(extType);
  Operation *successorExt = builder.create(successorExtState);
  OperationState storeState(loc, VMIStoreOp::getOperationName());
  storeState.addOperands(
      {intermediate, entry->getArgument(1), entry->getArgument(2)});
  Operation *store = builder.create(storeState);
  builder.create<func::ReturnOp>(loc, ValueRange{});
  if (!check(succeeded(verify(*module)), "multiblock fixture IR verifies")) {
    return false;
  }

  VMILayoutPlan plan;
  plan.valueLayouts[source] = d4;
  VMILayoutOpRelation producerRelation;
  producerRelation.op = producer;
  producerRelation.patternId = producerPattern->id;
  producerRelation.ports = {{VMILayoutPortKind::Operand, 0, d4},
                            {VMILayoutPortKind::Result, 0, d4}};
  VMILayoutOpRelation extRelation;
  extRelation.op = entryExt;
  extRelation.patternId = extPattern->id;
  extRelation.ports = {{VMILayoutPortKind::Operand, 0, d2ls2},
                       {VMILayoutPortKind::Result, 0, d2}};
  VMILayoutOpRelation successorExtRelation = extRelation;
  successorExtRelation.op = successorExt;
  VMILayoutOpRelation storeRelation;
  storeRelation.op = store;
  storeRelation.patternId = storePattern->id;
  storeRelation.ports = {{VMILayoutPortKind::Operand, 0, d2ls2}};

  VMILayoutPhysicalState empty;
  auto base = appendVMILayoutPhysicalRelation(empty, producerRelation, plan);
  auto entryCached = succeeded(base)
                         ? appendVMILayoutPhysicalRelation(*base, extRelation,
                                                           plan)
                         : FailureOr<VMILayoutPhysicalState>(failure());
  auto successorCached =
      succeeded(base)
          ? appendVMILayoutPhysicalRelation(*base, successorExtRelation, plan)
          : FailureOr<VMILayoutPhysicalState>(failure());
  bool cacheStatesBuilt =
      check(succeeded(base) && succeeded(entryCached) &&
                succeeded(successorCached),
            "multiblock cache states build");
  if (!cacheStatesBuilt) {
    return false;
  }

  SmallVector<Operation *> remaining{store};
  SmallVector<VMILayoutFutureOperandRequest> requests{
      {&store->getOpOperand(0), d2ls2}};
  auto baseKey = getVMILayoutContinuationKey(*base, remaining, requests);
  auto entryKey = getVMILayoutContinuationKey(*entryCached, remaining,
                                               requests);
  auto successorKey =
      getVMILayoutContinuationKey(*successorCached, remaining, requests);
  bool blockKeysBuilt = check(succeeded(baseKey) && succeeded(entryKey) &&
                                  succeeded(successorKey),
                              "multiblock continuation keys build");
  if (!blockKeysBuilt) {
    return false;
  }
  bool predecessorInvisible = *entryKey == *baseKey;
  bool successorVisible = *successorKey != *baseKey;

  auto baseStore =
      appendVMILayoutPhysicalRelation(*base, storeRelation, plan);
  auto entryStore =
      appendVMILayoutPhysicalRelation(*entryCached, storeRelation, plan);
  auto successorStore =
      appendVMILayoutPhysicalRelation(*successorCached, storeRelation, plan);
  bool blockStoresBuilt =
      check(succeeded(baseStore) && succeeded(entryStore) &&
                succeeded(successorStore),
            "multiblock future stores build");
  if (!blockStoresBuilt) {
    return false;
  }
  auto delta = [](const VMILayoutPhysicalState &before,
                  const VMILayoutPhysicalState &after) {
    VMILayoutScopeCost result;
    const VMILayoutScopeCost &afterCost = getVMILayoutPhysicalCost(after);
    const VMILayoutScopeCost &beforeCost = getVMILayoutPhysicalCost(before);
    result.total = afterCost.total - beforeCost.total;
    result.instructionTotal = afterCost.instructionTotal - beforeCost.instructionTotal;
    result.rearrangements = afterCost.rearrangements - beforeCost.rearrangements;
    result.merges = afterCost.merges - beforeCost.merges;
    result.memoryTotal = afterCost.memoryTotal - beforeCost.memoryTotal;
    result.memoryReads = afterCost.memoryReads - beforeCost.memoryReads;
    result.memoryWrites = afterCost.memoryWrites - beforeCost.memoryWrites;
    result.memorySetups = afterCost.memorySetups - beforeCost.memorySetups;
    result.semantics = afterCost.semantics - beforeCost.semantics;
    result.layoutRearrangements = afterCost.layoutRearrangements - beforeCost.layoutRearrangements;
    result.predicateSetups = afterCost.predicateSetups - beforeCost.predicateSetups;
    result.deinterleaves = afterCost.deinterleaves - beforeCost.deinterleaves;
    result.unpacks = afterCost.unpacks - beforeCost.unpacks;
    result.packs = afterCost.packs - beforeCost.packs;
    result.interleaves = afterCost.interleaves - beforeCost.interleaves;
    return result;
  };
  VMILayoutScopeCost baseDelta = delta(*base, *baseStore);
  VMILayoutScopeCost entryDelta = delta(*entryCached, *entryStore);
  VMILayoutScopeCost successorDelta = delta(*successorCached, *successorStore);
  bool predecessorPays = sameScopeCost(entryDelta, baseDelta);
  bool successorReuses =
      successorDelta.instructionTotal < baseDelta.instructionTotal;
  llvm::outs() << "multiblock: predecessor-cache-invisible="
               << predecessorInvisible
               << " successor-cache-visible=" << successorVisible
               << " predecessor-pays=" << predecessorPays
               << " successor-cheaper=" << successorReuses
               << " base-delta=" << baseDelta.instructionTotal
               << " successor-delta=" << successorDelta.instructionTotal
               << '\n';
  return check(predecessorInvisible,
               "predecessor-block cache is not part of the key") &&
         check(successorVisible,
               "successor-block cache is part of the key") &&
         check(predecessorPays,
               "predecessor cache cannot be reused in a successor") &&
         check(successorReuses,
               "successor cache is reused by the future consumer");
}

constexpr llvm::StringLiteral kCostOrderingFragment = R"VMI_PATTERN(module {
  func.func @fragment_cost_test(%arg0: i32) -> i32 {
    %0 = arith.addi %arg0, %arg0 : i32
    %1 = arith.addi %0, %arg0 : i32
    %2 = arith.addi %1, %arg0 : i32
    %3 = arith.addi %2, %arg0 : i32
    %4 = arith.addi %3, %arg0 : i32
    %5 = arith.addi %4, %arg0 : i32
    %6 = arith.addi %5, %arg0 : i32
    %7 = arith.addi %6, %arg0 : i32
    return %7 : i32
  }
}
)VMI_PATTERN";

VMIPATPattern makeCostOrderingPattern(llvm::StringLiteral id,
                                      llvm::StringLiteral roles,
                                      int64_t semantic, int64_t unpack) {
  VMIPATPattern pattern{
      "pto.vmi.test_cost", id, "", "", 1, "", "", "",
      8, semantic, 0, 0, 0, unpack, 0, 0,
      roles, kCostOrderingFragment, ""};
  return pattern;
}

bool checkFragmentCostCounterexample(MLIRContext &context) {
  // Two synthetic fragments have the same physical instruction count but
  // different rearrangement cost.  The retired descriptor ordering compared
  // semantic before unpack/pack, so it preferred `high`; the shared solver
  // prefix compares `total` first and must prefer `low`.
  VMIPATPattern low = makeCostOrderingPattern(
      "cost_test_low_rearrangement_1",
      "semantic,semantic,semantic,semantic,semantic,semantic,semantic,unpack",
      7, 1);
  VMIPATPattern high = makeCostOrderingPattern(
      "cost_test_high_rearrangement_1",
      "semantic,semantic,unpack,unpack,unpack,unpack,unpack,unpack", 2, 6);
  auto lowCost = getVMIPATFragmentCost(low, &context);
  auto highCost = getVMIPATFragmentCost(high, &context);
  bool priced = succeeded(lowCost) && succeeded(highCost);
  if (!check(priced, "synthetic fragments are priced")) {
    return false;
  }
  bool sameInstructions = lowCost->instructionTotal == highCost->instructionTotal;
  if (!check(sameInstructions,
             "counterexample has the same instruction count")) {
    return false;
  }
  bool differentRearrangement = lowCost->total < highCost->total;
  if (!check(differentRearrangement,
             "counterexample has different rearrangement cost")) {
    return false;
  }
  bool legacyMisselects = low.semantic > high.semantic;
  if (!check(legacyMisselects,
             "retired descriptor order would prefer the expensive fragment")) {
    return false;
  }
  SmallVector<const VMIPATPattern *, 2> candidates{&high, &low};
  auto selected = selectCheapestVMIPATFragment(candidates, &context);
  return check(succeeded(selected) && *selected == &low,
               "shared cost selection prefers lower rearrangement cost");
}

bool checkFragmentCostSelection(MLIRContext &context) {
  VMIPATPattern alpha = makeCostOrderingPattern(
      "cost_test_alpha_1",
      "semantic,semantic,semantic,semantic,semantic,semantic,semantic,unpack",
      7, 1);
  VMIPATPattern beta = alpha;
  beta.id = "cost_test_beta_1";
  SmallVector<const VMIPATPattern *, 2> tied{&beta, &alpha};
  auto tiedSelected = selectCheapestVMIPATFragment(tied, &context);
  bool stableTie = succeeded(tiedSelected) && *tiedSelected == &alpha;
  if (!check(stableTie, "equal costs use the stable catalog id")) {
    return false;
  }
  VMIPATPattern unpriced = alpha;
  unpriced.id = "cost_test_unpriced_1";
  unpriced.fragment = "module {}";
  SmallVector<const VMIPATPattern *, 2> unpriceable{&alpha, &unpriced};
  return check(failed(selectCheapestVMIPATFragment(unpriceable, &context)),
               "unpriceable candidate fails explicitly");
}

bool testComputeLoopWeights(MLIRContext &context) {
  for (int64_t bound : {int64_t(0), int64_t(3), int64_t(-1)}) {
    SolverBudgetFixture fixture;
    if (!buildSolverBudgetFixture(context, fixture, 256)) {
      return false;
    }
    // Contiguous f16 needs two carriers; LS2 needs four. Only the two
    // additional carriers are Compute, charged once per enclosing iteration.
    OpBuilder builder(fixture.op);
    auto loc = fixture.op->getLoc();
    Value zero = builder.create<arith::ConstantIndexOp>(loc, 0);
    Value one = builder.create<arith::ConstantIndexOp>(loc, 1);
    Value upper = bound < 0
                      ? builder.create<arith::AddIOp>(loc, one, one).getResult()
                      : builder.create<arith::ConstantIndexOp>(loc, bound).getResult();
    auto outer = builder.create<scf::ForOp>(loc, zero, upper, one);
    builder.setInsertionPoint(outer.getBody()->getTerminator());
    Value innerUpper = builder.create<arith::ConstantIndexOp>(loc, 2);
    auto inner = builder.create<scf::ForOp>(loc, zero, innerUpper, one);
    fixture.ret->erase();
    fixture.op->moveBefore(inner.getBody()->getTerminator());
    VMILayoutPlan plan;
    plan.valueLayouts[fixture.op->getOperand(0)] = fixture.contiguousLaneStride2;
    VMILayoutPhysicalState state;
    auto next = appendVMILayoutPhysicalRelation(state, fixture.relations[1], plan);
    if (!check(succeeded(next), "nested-loop compute relation is priced")) {
      return false;
    }
    int64_t iterations = bound < 0 ? 2 : bound;
    if (!check(getVMILayoutPhysicalCost(*next).total == 4 * iterations,
               "Compute uses constant, empty and unknown nested loop weights")) {
      return false;
    }
  }
  return true;
}

bool testMainlineRoleOrdering(MLIRContext &context) {
  VMIPATPattern pattern = makeCostOrderingPattern(
      "cost_mainline_roles_1",
      "compute,rearrange,memoryRead,memoryWrite,memorySetup,semantic,predicateSetup,unpack",
      2, 1);
  pattern.memoryReads = pattern.memoryWrites = pattern.memorySetups = 1;
  auto cost = getVMIPATFragmentCost(pattern, &context);
  if (!check(succeeded(cost), "mainline roles are priced")) {
    return false;
  }
  if (!check(cost->total == 3 && cost->memoryTotal == 2 &&
                 cost->rearrangements == 1,
             "only Compute, rearrange and unpack contribute to primary cost")) {
    return false;
  }
  auto setup = *cost;
  setup.memorySetups += 100;
  setup.instructionTotal += 100;
  bool setupIsFree = compareVMILayoutScopeCosts(*cost, setup) == 0;
  if (!check(setupIsFree, "memory setup and instruction count are not solver objectives")) {
    return false;
  }
  auto memory = *cost;
  ++memory.memoryTotal;
  auto coupling = *cost;
  ++coupling.rearrangements;
  return check(compareVMILayoutScopeCosts(*cost, memory) < 0 &&
                   compareVMILayoutScopeCosts(*cost, coupling) < 0,
               "weighted memory and rearrange coupling break ties");
}

bool testFragmentAttributeBinding(MLIRContext &context) {
  const char *fragment = R"mlir(
    module {
      func.func @binding() -> i32 {
        %c = arith.constant {pto.vmipat.attr_elements = [
          {target = "value", source = "payload", index = 1 : i64, type = i32}
        ]} 0 : i32
        return %c : i32
      }
    })mlir";
  auto module = parseSourceString<ModuleOp>(fragment, &context);
  if (!check(bool(module), "attribute binding test parses")) {
    return false;
  }
  auto function = *module->getOps<func::FuncOp>().begin();
  Block &block = function.getBody().front();
  if (!check(failed(bindVMIPATAttributes(nullptr, block)),
             "root-dependent fragment rejects missing root")) {
    return false;
  }
  module->getOperation()->setAttr("payload", DenseI64ArrayAttr::get(&context, {3, 7}));
  // Dense i64 arrays require a carrier wide enough for their source values.
  if (!check(failed(bindVMIPATAttributes(module->getOperation(), block)),
             "attribute binding rejects narrowing")) {
    return false;
  }
  auto type = RankedTensorType::get({2}, IntegerType::get(&context, 32));
  module->getOperation()->setAttr("payload", DenseIntElementsAttr::get(type, {3, 7}));
  if (!check(succeeded(bindVMIPATAttributes(module->getOperation(), block)),
             "root attribute binds before pricing")) {
    return false;
  }
  VMIPATPattern pattern{};
  pattern.id = "attribute_binding_cost_test";
  pattern.fragment = fragment;
  pattern.costRoles = "scalar";
  if (!check(failed(getVMIPATFragmentCost(pattern, &context)),
             "cost query rejects an unresolved root attribute")) {
    return false;
  }
  auto cost = getVMIPATFragmentCost(pattern, &context, module->getOperation());
  if (!check(succeeded(cost) && cost->total == 0 && cost->instructionTotal == 0,
             "bound scalar graph uses unchanged cost rules")) {
    return false;
  }
  SmallVector<const VMIPATPattern *> candidates{&pattern};
  auto selected = selectCheapestVMIPATFragment(
      candidates, &context, module->getOperation());
  if (!check(succeeded(selected) && *selected == &pattern,
             "candidate selection forwards root attribute context")) {
    return false;
  }
  auto constant = cast<arith::ConstantOp>(block.front());
  return check(cast<IntegerAttr>(constant.getValue()).getInt() == 7 &&
                   !constant->hasAttr("pto.vmipat.attr_elements") &&
                   succeeded(bindVMIPATAttributes(nullptr, block)),
               "resolved fragment contains the requested value and no binding");
}

bool testFragmentCostOrdering(MLIRContext &context) {
  return testFragmentAttributeBinding(context) &&
         testMainlineRoleOrdering(context) && testComputeLoopWeights(context) &&
         checkFragmentCostCounterexample(context) &&
         checkFragmentCostSelection(context);
}

} // namespace

int main(int argc, char **argv) {
  llvm::cl::ParseCommandLineOptions(argc, argv);
  MLIRContext context;
  context.loadDialect<PTODialect, func::FuncDialect, arith::ArithDialect,
                      cf::ControlFlowDialect, scf::SCFDialect>();
  auto c = VMILayoutAttr::getContiguous(&context);
  auto d2 = VMILayoutAttr::getDeinterleaved(&context, 2);
  auto bd2 = VMILayoutAttr::getBlockDeinterleaved(&context, 2);
  auto c2 = VMILayoutAttr::getContiguous(&context, 2);
  auto f32 = Float32Type::get(&context);
  auto i16 = IntegerType::get(&context, 16, IntegerType::Signed);
  auto vector = [&](Type element, VMILayoutAttr layout) {
    return VMIVRegType::get(&context, 128, element, layout);
  };
  if (runSolverBudgetTests) {
    return testSolverBudgetFallback(context) ? 0 : 1;
  }
  auto removedConversion = findVMIPATDataConversionPattern(
      vector(f32, c), vector(f32, bd2));
  bool removedPairRejected = check(
      failed(removedConversion) || !*removedConversion,
      "expanded contiguous-to-block conversion stays unsupported");
  bool ordering = testFragmentCostOrdering(context);
  return ordering && removedPairRejected &&
                 testContinuationCacheObservability(context) &&
                 testContinuationKeyBoundary(context, 256) &&
                 testMultiblockCacheObservability(context) &&
                 testContinuationKeyBoundary(context, 257) &&
                 testConversion(context, vector(f32, c), vector(f32, d2), "interleave") &&
                 testConversion(context, vector(i16, c2), vector(i16, c), "pack") &&
                 testConversion(context, vector(f32, c), vector(f32, c), "identity")
             ? 0 : 1;
}
