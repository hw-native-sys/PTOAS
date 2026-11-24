// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under
// the terms and conditions of CANN Open Software License Agreement Version 2.0
// (the "License"). Please refer to the License for details. You may not use
// this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
// AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
// FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
// for the full text of the License.

// Compile-time dense-i1 specialization of Python-generated fragment templates.
// Python owns physical lane placement, op graphs and roles. This consumer only
// finds true runs and clones the declared templates; it never builds PTO ops.
#include "PTO/Transforms/VMIPATPatterns.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir::pto {
namespace {

FailureOr<Value> cloneTemplate(ModuleOp templates, StringRef name,
                               ValueRange inputs, OpBuilder &builder) {
  auto function = templates.lookupSymbol<func::FuncOp>(name);
  if (!function || !function.getBody().hasOneBlock() ||
      function.getNumResults() != 1 ||
      !llvm::equal(function.getArgumentTypes(), inputs.getTypes())) {
    return failure();
  }
  auto ret = dyn_cast<func::ReturnOp>(function.getBody().front().getTerminator());
  if (!ret || ret.getNumOperands() != 1) {
    return failure();
  }
  IRMapping mapping;
  for (auto [argument, input] : llvm::zip_equal(function.getArguments(), inputs)) {
    mapping.map(argument, input);
  }
  for (Operation &node : function.getBody().front().without_terminator()) {
    auto role = node.getAttrOfType<StringAttr>("pto.vmipat.cost_role");
    if (!role || (role != "scalar" && role != "predicateSetup")) {
      return failure();
    }
    builder.clone(node, mapping);
  }
  return mapping.lookupOrNull(ret.getOperand(0));
}

FailureOr<SmallVector<std::pair<int64_t, int64_t>>>
findRuns(Operation *root, DictionaryAttr binding) {
  auto source = binding.getAs<StringAttr>("source");
  auto lanes = binding.getAs<DenseI64ArrayAttr>("lanes");
  if (!root || !source || !lanes || lanes.empty() || lanes.size() > 256) {
    return failure();
  }
  auto dense = root->getAttrOfType<DenseIntElementsAttr>(source.getValue());
  if (!dense || !dense.getElementType().isInteger(1)) {
    return failure();
  }
  auto values = dense.getValues<bool>();
  SmallVector<std::pair<int64_t, int64_t>> runs;
  for (auto [lane, logical] : llvm::enumerate(lanes.asArrayRef())) {
    if (logical < -1 || logical >= dense.getNumElements()) {
      return failure();
    }
    if (logical == -1 || !values[logical]) {
      continue;
    }
    if (!runs.empty() && runs.back().second == static_cast<int64_t>(lane)) {
      runs.back().second = lane + 1;
    } else {
      runs.emplace_back(lane, lane + 1);
    }
  }
  return runs;
}

FailureOr<Value> expandRuns(Operation *root, Operation &node,
                            DictionaryAttr binding) {
  auto text = binding.getAs<StringAttr>("templates");
  auto lanes = binding.getAs<DenseI64ArrayAttr>("lanes");
  auto runs = findRuns(root, binding);
  if (!text || failed(runs) || node.getNumResults() != 1) {
    return failure();
  }
  auto templates = parseSourceString<ModuleOp>(text.getValue(), node.getContext());
  if (!templates) {
    return failure();
  }
  OpBuilder builder(&node);
  auto prefix = [&](int64_t count) {
    return cloneTemplate(*templates, "fragment_prefix" + std::to_string(count),
                         {}, builder);
  };
  if (runs->empty() || (runs->size() == 1 && runs->front().first == 0)) {
    return prefix(runs->empty() ? 0 : runs->front().second);
  }
  auto active = prefix(lanes.size());
  if (failed(active)) {
    return failure();
  }
  Value result;
  for (auto [begin, end] : *runs) {
    auto part = prefix(end);
    if (failed(part)) {
      return failure();
    }
    if (begin != 0) {
      auto start = prefix(begin);
      if (failed(start)) {
        return failure();
      }
      part = cloneTemplate(*templates, "fragment_interval",
                           {*part, *start, *active}, builder);
      if (failed(part)) {
        return failure();
      }
    }
    if (result) {
      part = cloneTemplate(*templates, "fragment_union",
                           {result, *part, *active}, builder);
      if (failed(part)) {
        return failure();
      }
    }
    result = *part;
  }
  return result;
}
} // namespace

LogicalResult specializeVMIPATDenseRuns(Operation *root, Block &block) {
  for (Operation &node : llvm::make_early_inc_range(block.without_terminator())) {
    auto binding = node.getAttrOfType<DictionaryAttr>("pto.vmipat.dense_runs");
    if (!binding) {
      if (node.hasAttr("pto.vmipat.dense_runs")) {
        return failure();
      }
      continue;
    }
    auto output = expandRuns(root, node, binding);
    if (failed(output) || !*output || output->getType() != node.getResult(0).getType()) {
      return failure();
    }
    node.getResult(0).replaceAllUsesWith(*output);
    node.erase();
    block.getParentOp()->setAttr("pto.vmipat.specialized", UnitAttr::get(block.getParentOp()->getContext()));
  }
  return success();
}
} // namespace mlir::pto
