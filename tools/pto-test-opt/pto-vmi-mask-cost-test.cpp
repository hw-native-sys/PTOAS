// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Native coverage of implicit mask conversion costs and identity aliases.
// The source plan and generated consumer port disagree without an ensure op.
// Continuation keys check observable aliases, not instruction dependency edges.
#include "PTO/Transforms/VMILayoutCostModel.h"
#include "PTO/Transforms/VMILayoutPlanner.h"
#include "PTO/Transforms/VMILayoutSupport.h"
#include "PTO/Transforms/VMIPATPatterns.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"

namespace {
using namespace mlir;
using namespace mlir::pto;

bool check(bool value, StringRef message) {
  if (!value) {
    llvm::errs() << "FAIL: " << message << '\n';
  }
  return value;
}

// Query the generated mask conversion catalog.  The current API reports three
// distinct outcomes: a priced pattern, a successful "no graph" answer that
// leaves `selected` null, and a hard failure when a candidate graph cannot be
// priced.  Tests must not fold the last two together: absence is a valid
// identity/rejection result, while failure is a broken catalog entry.
bool queryMaskConversion(StringRef root, VMIMaskType sourceType,
                         VMIMaskType resultType,
                         const VMIPATPattern *&selected) {
  auto result = findVMIPATMaskConversionPattern(root, sourceType, resultType);
  if (failed(result)) {
    llvm::errs() << "FAIL: generated mask conversion graph cannot be priced: "
                 << root << '\n';
    return false;
  }
  selected = *result;
  return true;
}

bool findRequiredMaskConversion(StringRef root, VMIMaskType sourceType,
                                VMIMaskType resultType,
                                const VMIPATPattern *&selected,
                                StringRef message) {
  if (!queryMaskConversion(root, sourceType, resultType, selected)) {
    return false;
  }
  return check(selected != nullptr, message);
}

// A mismatched signature is a successful query with no graph.  A pricing
// failure must still fail the test rather than masquerade as a rejection.
bool checkMaskConversionRejected(StringRef root, VMIMaskType sourceType,
                                 VMIMaskType resultType) {
  const VMIPATPattern *selected = nullptr;
  return queryMaskConversion(root, sourceType, resultType, selected) &&
         check(selected == nullptr, "mismatched mask signature has no graph");
}

struct ConsumerSignature {
  const VMIPATPattern *pattern = nullptr;
  SmallVector<Type> types;
  SmallVector<VMILayoutAttr> layouts;
  Type result;
  unsigned maskIndex = 0;
};

FailureOr<ConsumerSignature> getConsumerSignature(
    const VMIPATPattern &pattern, VMIMaskType maskType) {
  if (pattern.resultCount != 1 || pattern.semantic <= 0 ||
      !pattern.operandConditions.empty() ||
      !pattern.attributeConstraints.empty() || pattern.numGroups >= 0 ||
      pattern.group >= 0) {
    return failure();
  }
  SmallVector<StringRef> names;
  pattern.sourceTypes.split(names, ';', -1, false);
  if (names.size() != 3) {
    return failure();
  }
  ConsumerSignature signature;
  signature.pattern = &pattern;
  unsigned masks = 0;
  for (auto [index, name] : llvm::enumerate(names)) {
    Type type = parseType(name, maskType.getContext());
    auto layout = getVMIPatternPortLayout(type);
    if (!layout || !isa<VMIVRegType, VMIMaskType>(type)) {
      return failure();
    }
    signature.layouts.push_back(layout);
    if (auto mask = dyn_cast<VMIMaskType>(type)) {
      if (mask != maskType) {
        return failure();
      }
      ++masks;
      signature.maskIndex = static_cast<unsigned>(index);
      type = VMIMaskType::get(maskType.getContext(), 128, "b32", {});
    }
    if (auto vector = dyn_cast<VMIVRegType>(type)) {
      type = VMIVRegType::get(vector.getContext(), vector.getElementCount(),
                             vector.getElementType(), {});
    }
    signature.types.push_back(type);
  }
  signature.result = parseType(pattern.resultTypes, maskType.getContext());
  if (masks != 1 || !signature.result ||
      !getVMIPatternPortLayout(signature.result)) {
    return failure();
  }
  return signature;
}

void addPatternAttributes(OperationState &state, OpBuilder &builder,
                          const VMIPATPattern &pattern) {
  for (auto pair : {
           std::make_pair(StringRef("rounding"), StringRef(pattern.rounding)),
           std::make_pair(StringRef("saturate"), StringRef(pattern.saturate)),
           std::make_pair(StringRef("pmode"), StringRef(pattern.pmode)),
           std::make_pair(StringRef("predicate"), pattern.predicate),
           std::make_pair(StringRef("order"), pattern.order)}) {
    if (!pair.second.empty()) {
      state.addAttribute(pair.first, builder.getStringAttr(pair.second));
    }
  }
}

bool checkCostDelta(const VMILayoutScopeCost &before,
                    const VMILayoutScopeCost &after,
                    const VMIPATPattern &pattern) {
  // The catalog's legacy semantic counter includes charged compute and
  // rearrange nodes. Mainline prices block-mask permutation as Compute too.
  SmallVector<StringRef> tags;
  pattern.costRoles.split(tags, ',', -1, false);
  int64_t chargedCompute = 0;
  int64_t layoutActions = 0;
  for (StringRef tag : tags) {
    if (tag == "compute" || tag == "rearrange") {
      ++chargedCompute;
    }
    if (tag == "layoutRearrangement") {
      ++layoutActions;
    }
  }
  struct Role {
    StringRef name;
    int64_t actual;
    int64_t expected;
  };
  const Role roles[] = {
      {"instructions", after.instructionTotal - before.instructionTotal,
       pattern.instructionTotal},
      {"interleave", after.interleaves - before.interleaves, pattern.interleave},
      {"deinterleave", after.deinterleaves - before.deinterleaves, pattern.deinterleave},
      {"pack", after.packs - before.packs, pattern.pack},
      {"unpack", after.unpacks - before.unpacks, pattern.unpack},
      {"merge", after.merges - before.merges, pattern.merge},
      {"predicate", after.predicateSetups - before.predicateSetups, pattern.predicateSetup},
      {"layout", after.layoutRearrangements - before.layoutRearrangements,
       layoutActions},
      {"total", after.total - before.total,
       pattern.interleave + pattern.deinterleave + pattern.pack + pattern.unpack +
           pattern.merge + chargedCompute + layoutActions}};
  for (const Role &role : roles) {
    llvm::outs() << "delta " << role.name << " actual=" << role.actual
                 << " expected=" << role.expected << '\n';
    if (!check(role.actual == role.expected, role.name)) {
      return false;
    }
  }
  return true;
}

bool testImplicitConsumer(const ConsumerSignature &signature,
                          const VMIPATPattern &conversion,
                          VMILayoutAttr sourceLayout) {
  OpBuilder builder(signature.result.getContext());
  auto loc = builder.getUnknownLoc();
  OwningOpRef<ModuleOp> module(ModuleOp::create(loc));
  Type logicalResult = signature.result;
  if (auto vector = dyn_cast<VMIVRegType>(logicalResult)) {
    logicalResult = VMIVRegType::get(vector.getContext(), vector.getElementCount(),
                                    vector.getElementType(), {});
  } else if (auto mask = dyn_cast<VMIMaskType>(logicalResult)) {
    logicalResult = VMIMaskType::get(mask.getContext(), mask.getElementCount(),
                                    mask.getGranularity(), {});
  }
  auto function = func::FuncOp::create(
      loc, "implicit_mask",
      builder.getFunctionType(signature.types, {logicalResult}));
  module->push_back(function);
  Block *block = function.addEntryBlock();
  builder.setInsertionPointToStart(block);
  OperationState state(loc, signature.pattern->opName);
  state.addOperands(block->getArguments());
  state.addTypes(logicalResult);
  addPatternAttributes(state, builder, *signature.pattern);
  Operation *consumer = builder.create(state);
  auto ret = builder.create<func::ReturnOp>(loc, consumer->getResults());
  if (!check(succeeded(verify(*module)), "consumer IR verification") ||
      !check(matchesVMIPATPattern(consumer, *signature.pattern), "consumer signature")) {
    return false;
  }
  VMILayoutOpRelation relation;
  relation.op = consumer;
  relation.patternId = signature.pattern->id;
  VMILayoutPlan plan;
  for (auto [index, layout] : llvm::enumerate(signature.layouts)) {
    relation.ports.push_back({VMILayoutPortKind::Operand,
                              static_cast<unsigned>(index), layout});
    plan.valueLayouts[block->getArgument(index)] = layout;
  }
  relation.ports.push_back({VMILayoutPortKind::Result, 0,
                            getVMIPatternPortLayout(signature.result)});
  VMILayoutPhysicalState empty;
  auto baseline = appendVMILayoutPhysicalRelation(empty, relation, plan);
  plan.valueLayouts[block->getArgument(signature.maskIndex)] = sourceLayout;
  auto converted = appendVMILayoutPhysicalRelation(empty, relation, plan);
  if (!check(succeeded(baseline) && succeeded(converted), "implicit plan builds")) {
    return false;
  }
  SmallVector<Operation *> remaining{ret.getOperation()};
  auto key = getVMILayoutContinuationKey(*converted, remaining);
  if (!check(succeeded(key) && !key->empty(), "result continuation") ||
      !checkCostDelta(getVMILayoutPhysicalCost(*baseline),
                      getVMILayoutPhysicalCost(*converted), conversion)) {
    return false;
  }
  llvm::outs() << "implicit mask conversion: pass\n";
  return true;
}

bool testIdentityAliases(MLIRContext &context, VMIMaskType mask,
                         const VMIPATPattern &identity) {
  auto text = getVMIPATFragmentText(identity);
  if (!text) {
    llvm::errs() << llvm::toString(text.takeError()) << '\n';
    return false;
  }
  auto fragment = parseSourceString<ModuleOp>(*text, &context);
  if (!check(static_cast<bool>(fragment), "identity fragment parse")) {
    return false;
  }
  auto functions = fragment->getOps<func::FuncOp>();
  auto it = functions.begin();
  if (!check(it != functions.end(), "identity function")) {
    return false;
  }
  func::FuncOp function = *it++;
  if (!check(it == functions.end() && function.getBody().hasOneBlock(),
             "identity fragment shape")) {
    return false;
  }
  auto ret = dyn_cast<func::ReturnOp>(function.getBody().front().getTerminator());
  if (!check(ret && ret.getNumOperands() == 2 && function.getNumArguments() == 2 &&
                 identity.instructionTotal == 0,
             "two-carrier zero-instruction identity")) {
    return false;
  }
  for (unsigned index = 0; index < 2; ++index) {
    if (!check(ret.getOperand(index) == function.getArgument(index),
               "identity returns original carrier alias")) {
      return false;
    }
  }
  auto layout = mask.getLayoutAttr();
  auto wrongCount = VMIMaskType::get(&context, 64, "b32", layout);
  auto wrongGranularity = VMIMaskType::get(&context, 128, "b16", layout);
  if (!check(checkMaskConversionRejected(
                     "pto.vmi.ensure_mask_layout", mask, wrongCount) &&
                 checkMaskConversionRejected(
                     "pto.vmi.ensure_mask_granularity", mask, wrongCount) &&
                 checkMaskConversionRejected(
                     "pto.vmi.ensure_mask_layout", mask, wrongGranularity),
             "same-layout mismatches rejected")) {
    return false;
  }
  llvm::outs() << "identity aliases and invalid signatures: pass\n";
  return true;
}

// Both input and result remain observable so canonical continuation IDs expose
// whether a zero-node conversion forwards the original physical carriers.
bool checkForwardedAliases(const VMILayoutPhysicalState &state,
                            Operation *observer) {
  SmallVector<Operation *> remaining{observer};
  auto key = getVMILayoutContinuationKey(state, remaining);
  if (!check(succeeded(key), "granularity continuation")) {
    return false;
  }
  SmallVector<StringRef> values;
  StringRef(*key).split(values, '}', -1, false);
  return check(values.size() == 2 &&
                   values[0].rsplit(':').second == values[1].rsplit(':').second,
               "zero-node conversion forwards physical aliases");
}

bool testGranularityRelation(VMIMaskType sourceType, VMIMaskType resultType,
                             StringRef label, bool expectAliases) {
  const VMIPATPattern *pattern = nullptr;
  if (!findRequiredMaskConversion("pto.vmi.ensure_mask_granularity", sourceType,
                                  resultType, pattern,
                                  "granularity descriptor")) {
    return false;
  }
  OpBuilder builder(sourceType.getContext());
  auto loc = builder.getUnknownLoc();
  OwningOpRef<ModuleOp> module(ModuleOp::create(loc));
  auto function = func::FuncOp::create(
      loc, "granularity_cost",
      builder.getFunctionType({sourceType}, {sourceType, resultType}));
  module->push_back(function);
  Block *block = function.addEntryBlock();
  builder.setInsertionPointToStart(block);
  OperationState operation(loc, VMIEnsureMaskGranularityOp::getOperationName());
  operation.addOperands(block->getArgument(0));
  operation.addTypes(resultType);
  Operation *ensure = builder.create(operation);
  SmallVector<Value> observable{block->getArgument(0), ensure->getResult(0)};
  auto ret = builder.create<func::ReturnOp>(loc, observable);
  if (!check(succeeded(verify(*module)), "granularity IR verification")) {
    return false;
  }
  VMILayoutOpRelation relation;
  relation.op = ensure;
  relation.ports = {{VMILayoutPortKind::Operand, 0, sourceType.getLayoutAttr()},
                    {VMILayoutPortKind::Result, 0, resultType.getLayoutAttr()}};
  // A physical relation must carry the selected generated identity; a
  // patternId-less relation is only an ABI transport and is rejected by the
  // cost model.  The selected descriptor still drives the granularity graph
  // projection and its zero-node alias behavior.
  relation.patternId = pattern->id;
  VMILayoutPlan plan;
  plan.valueLayouts[block->getArgument(0)] = sourceType.getLayoutAttr();
  VMILayoutPhysicalState empty;
  auto state = appendVMILayoutPhysicalRelation(empty, relation, plan);
  if (!check(succeeded(state), "granularity physical relation")) {
    return false;
  }
  llvm::outs() << "granularity " << label << '\n';
  if (!checkCostDelta(getVMILayoutPhysicalCost(empty),
                      getVMILayoutPhysicalCost(*state), *pattern)) {
    return false;
  }
  if (expectAliases &&
      (!check(pattern->instructionTotal == 0, "zero-node physical identity") ||
       !checkForwardedAliases(*state, ret.getOperation()))) {
    return false;
  }
  llvm::outs() << "granularity " << label << ": pass\n";
  return true;
}

bool testGranularityPaths(MLIRContext &context) {
  auto c = VMILayoutAttr::getContiguous(&context);
  auto c2 = VMILayoutAttr::getContiguous(&context, 2);
  auto b32 = VMIMaskType::get(&context, 128, "b32", c);
  auto b16 = VMIMaskType::get(&context, 128, "b16", c);
  auto b8Stride2 = VMIMaskType::get(&context, 128, "b8", c2);
  return testGranularityRelation(b32, b16, "b32-to-b16", false) &&
         testGranularityRelation(b8Stride2, b16, "stride-normalization", true) &&
         testGranularityRelation(b32, b32, "identity", true);
}
} // namespace

int main() {
  MLIRContext context;
  context.loadDialect<PTODialect, func::FuncDialect, arith::ArithDialect>();
  auto c = VMILayoutAttr::getContiguous(&context);
  auto bd = VMILayoutAttr::getBlockDeinterleaved(&context, 2);
  auto maskC = VMIMaskType::get(&context, 128, "b32", c);
  auto maskBD = VMIMaskType::get(&context, 128, "b32", bd);
  const VMIPATPattern *conversion = nullptr;
  const VMIPATPattern *identity = nullptr;
  if (!findRequiredMaskConversion("pto.vmi.ensure_mask_layout", maskC, maskBD,
                                  conversion,
                                  "required generated conversion") ||
      !findRequiredMaskConversion("pto.vmi.ensure_mask_layout", maskC, maskC,
                                  identity, "required generated identity") ||
      !testIdentityAliases(context, maskC, *identity)) {
    return 1;
  }
  for (const VMIPATPattern &pattern : getVMIPATPatterns()) {
    auto signature = getConsumerSignature(pattern, maskBD);
    if (succeeded(signature)) {
      return testImplicitConsumer(*signature, *conversion, c) &&
                     testGranularityPaths(context)
                 ? 0
                 : 1;
    }
  }
  llvm::errs() << "FAIL: no generated compute fixture with 128xb32 BD2 mask\n";
  return 1;
}
