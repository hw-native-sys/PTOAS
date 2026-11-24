// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under
// the terms and conditions of CANN Open Software License Agreement Version 2.0
// (the "License"). Please refer to the License for details. You may not use
// this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
// AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
// FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
// for the full text of the License.

//===- VMILayoutRematerialize.cpp - Rematerialize VMI producers ----------===//
//===----------------------------------------------------------------------===//

#include "PTO/IR/PTO.h"
#include "PTO/IR/PTOTypeUtils.h"
#include "PTO/IR/VMIUtils.h"
#include "PTO/Support/CodeConstants.h"
#include "PTO/Transforms/Passes.h"
#include "PTO/Transforms/VMILayoutConflictSolver.h"
#include "PTO/Transforms/VMILayoutCostModel.h"
#include "PTO/Transforms/VMILayoutSupport.h"
#include "PTO/Transforms/VMIPATPatterns.h"
#include "../VMIMaskRematerialization.h"

#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir {
namespace pto {
#define GEN_PASS_DEF_VMILAYOUTREMATERIALIZE
#include "PTO/Transforms/Passes.h.inc"
} // namespace pto
} // namespace mlir

using namespace mlir;
using namespace mlir::pto;

namespace {

static bool hasConcreteLayout(VMIVRegType type) {
  return type && static_cast<bool>(type.getLayoutAttr());
}

static bool hasConcreteLayout(VMIMaskType type) {
  return type && static_cast<bool>(type.getLayoutAttr());
}

static Value materializeDataLayout(Value value, VMIVRegType resultType,
                                   Location loc, OpBuilder &builder) {
  auto sourceType = dyn_cast<VMIVRegType>(value.getType());
  if (!sourceType || sourceType == resultType) {
    return value;
  }

  return builder.create<VMIEnsureLayoutOp>(loc, resultType, value).getResult();
}

template <typename ExtOp>
static std::optional<Value>
rematerializeWidenExt(ExtOp op, VMIVRegType resultType, Location loc,
                      OpBuilder &builder) {
  auto sourceType = dyn_cast<VMIVRegType>(op.getSource().getType());
  if (!sourceType || !hasConcreteLayout(resultType)) {
    return std::nullopt;
  }
  // A masked conversion cannot be rebuilt here: the copy below would drop its
  // predicate, silently turning a partially predicated widening into a full
  // one.  Keep it where it was produced and let the caller materialize the
  // layout instead.
  if (op.getMask()) {
    return std::nullopt;
  }

  VMILayoutSupport supports;
  FailureOr<SmallVector<VMICastLayoutFact, mlir::pto::kValue4>> facts =
      supports.getGeneratedCastLayoutFacts(
          op.getOperation(), sourceType, resultType, VMICastLayoutPort::Result,
          resultType.getLayoutAttr());
  // The query deduplicates implementations with the same layout pair.  Only
  // a unique source relation is safe to choose here; competing relations are
  // the layout planner's decision, not a catalog-order rematerialization.
  if (failed(facts) || facts->size() != 1) {
    return std::nullopt;
  }
  auto rematSourceType =
      VMIVRegType::get(sourceType.getContext(), sourceType.getElementCount(),
                       sourceType.getElementType(), facts->front().sourceLayout);
  if (sourceType != rematSourceType) {
    if (failed(supports.getEnsureLayoutFact(sourceType, rematSourceType))) {
      return std::nullopt;
    }
    auto sourceArity = getVMIPhysicalArity(sourceType);
    auto rematSourceArity = getVMIPhysicalArity(rematSourceType);
    bool increasesArity = failed(sourceArity) || failed(rematSourceArity) ||
                          *rematSourceArity > *sourceArity;
    if (increasesArity) {
      return std::nullopt;
    }
  }
  Value rematSource =
      materializeDataLayout(op.getSource(), rematSourceType, loc, builder);
  return builder.create<ExtOp>(loc, resultType, rematSource).getResult();
}

static bool isRematerializableElementwiseOp(Operation *op) {
  return isa<VMIVaddOp, VMIVsubOp, VMIVmulOp, VMIVdivOp, VMIVminOp, VMIVmaxOp,
             VMIVandOp, VMIVorOp, VMIVxorOp, VMIVshlOp, VMIVshrOp, VMIVnegOp,
             VMIVabsOp, VMIVsqrtOp, VMIVexpOp, VMIVlnOp, VMIVreluOp, VMIVnotOp,
             VMIAndIOp, VMIOrIOp, VMIXOrIOp, VMINotOp, VMIVmulaOp>(op);
}

static std::optional<Value> rematerializeElementwiseOp(Operation *op,
                                                       VMIVRegType resultType,
                                                       Location loc,
                                                       OpBuilder &builder) {
  if (!isRematerializableElementwiseOp(op)) {
    return std::nullopt;
  }

  SmallVector<Value> operands;
  operands.reserve(op->getNumOperands());
  for (Value operand : op->getOperands()) {
    if (auto dataType = dyn_cast<VMIVRegType>(operand.getType())) {
      auto targetType = VMIVRegType::get(
          dataType.getContext(), dataType.getElementCount(),
          dataType.getElementType(), resultType.getLayoutAttr());
      operands.push_back(
          materializeDataLayout(operand, targetType, loc, builder));
      continue;
    }
    if (auto maskType = dyn_cast<VMIMaskType>(operand.getType())) {
      auto targetType = VMIMaskType::get(
          maskType.getContext(), maskType.getElementCount(),
          maskType.getGranularity(), resultType.getLayoutAttr());
      if (maskType != targetType) {
        operand =
            builder.create<VMIEnsureMaskLayoutOp>(loc, targetType, operand)
                .getResult();
      }
    }
    operands.push_back(operand);
  }

  OperationState state(loc, op->getName());
  state.addOperands(operands);
  state.addTypes(resultType);
  state.addAttributes(op->getAttrs());
  // The clone has a new concrete layout signature. A selection recorded for
  // the original signature must not constrain its lowering; the generated
  // matcher will select a valid implementation for the clone's new ports.
  state.attributes.erase(kVMIPATSelectionAttr);
  return builder.create(state)->getResult(0);
}

static std::optional<Value> rematerializeDataProducer(Value value,
                                                      VMIVRegType resultType,
                                                      Location loc,
                                                      OpBuilder &builder) {
  if (!hasConcreteLayout(resultType)) {
    return std::nullopt;
  }

  if (auto extf = value.getDefiningOp<VMIExtFOp>()) {
    return rematerializeWidenExt(extf, resultType, loc, builder);
  }
  if (auto extsi = value.getDefiningOp<VMIExtSIOp>()) {
    return rematerializeWidenExt(extsi, resultType, loc, builder);
  }
  if (auto extui = value.getDefiningOp<VMIExtUIOp>()) {
    return rematerializeWidenExt(extui, resultType, loc, builder);
  }

  if (Operation *op = value.getDefiningOp()) {
    if (auto result =
            rematerializeElementwiseOp(op, resultType, loc, builder)) {
      return result;
    }
  }

  if (isVMIUnspecifiedValue(value.getDefiningOp())) {
    return builder.create<PTOUnspecifiedValueOp>(loc, resultType).getResult();
  }

  if (auto constant = value.getDefiningOp<VMIConstantOp>()) {
    auto denseAttr = dyn_cast<DenseElementsAttr>(constant.getValue());
    if (denseAttr && denseAttr.isSplat()) {
      return builder.create<VMIConstantOp>(loc, resultType, constant.getValue())
          .getResult();
    }
  }

  if (auto broadcast = value.getDefiningOp<VMIBroadcastOp>()) {
    return builder.create<VMIBroadcastOp>(loc, resultType, broadcast.getValue())
        .getResult();
  }

  if (auto iota = value.getDefiningOp<VMIIotaOp>()) {
    return builder
        .create<VMIIotaOp>(loc, resultType, iota.getBase(), iota.getOrderAttr())
        .getResult();
  }

  if (auto groupIota = value.getDefiningOp<VMIGroupIotaOp>()) {
    VMILayoutAttr resultLayout = resultType.getLayoutAttr();
    if (!resultLayout || !resultLayout.isContiguous()) {
      return std::nullopt;
    }
    return builder
        .create<VMIGroupIotaOp>(loc, resultType, groupIota.getBase(),
                                groupIota.getOrderAttr(),
                                groupIota.getGroupAttr())
        .getResult();
  }

  return std::nullopt;
}

static std::optional<Value> rematerializeMaskProducer(Value value,
                                                      VMIMaskType resultType,
                                                      Location loc,
                                                      OpBuilder &builder) {
  if (!hasConcreteLayout(resultType)) {
    return std::nullopt;
  }
  return mask_rematerialization::rematerializeMaskProducer(value, resultType,
                                                           loc, builder);
}

static bool tryReplaceDataEnsure(VMIEnsureLayoutOp ensure) {
  auto resultType = dyn_cast<VMIVRegType>(ensure.getResult().getType());
  if (!resultType) {
    return false;
  }

  OpBuilder builder(ensure);
  auto result = rematerializeDataProducer(ensure.getSource(), resultType,
                                          ensure->getLoc(), builder);
  if (!result) {
    return false;
  }

  ensure.getResult().replaceAllUsesWith(*result);
  ensure.erase();
  return true;
}

// Keep this field list in sync with VMILayoutScopeCost.
static VMILayoutScopeCost addLayoutScopeCosts(const VMILayoutScopeCost &lhs,
                                              const VMILayoutScopeCost &rhs) {
  VMILayoutScopeCost sum;
  sum.total = lhs.total + rhs.total;
  sum.instructionTotal = lhs.instructionTotal + rhs.instructionTotal;
  sum.rearrangements = lhs.rearrangements + rhs.rearrangements;
  sum.merges = lhs.merges + rhs.merges;
  sum.memoryReads = lhs.memoryReads + rhs.memoryReads;
  sum.memoryWrites = lhs.memoryWrites + rhs.memoryWrites;
  sum.memorySetups = lhs.memorySetups + rhs.memorySetups;
  sum.semantics = lhs.semantics + rhs.semantics;
  sum.layoutRearrangements =
      lhs.layoutRearrangements + rhs.layoutRearrangements;
  sum.predicateSetups = lhs.predicateSetups + rhs.predicateSetups;
  sum.deinterleaves = lhs.deinterleaves + rhs.deinterleaves;
  sum.unpacks = lhs.unpacks + rhs.unpacks;
  sum.packs = lhs.packs + rhs.packs;
  sum.interleaves = lhs.interleaves + rhs.interleaves;
  return sum;
}

static std::optional<VMILayoutScopeCost>
priceGeneratedPattern(const VMIPATPattern *pattern, Operation *root) {
  if (!pattern) {
    return std::nullopt;
  }
  FailureOr<VMILayoutScopeCost> cost = getVMIPATFragmentCost(*pattern, root->getContext(), root);
  if (failed(cost)) {
    return std::nullopt;
  }
  return *cost;
}

// Resolve the graph the lowering will actually emit for \p op.  Layout
// assignment records the selected implementation on the operation, so the
// rematerialization cost gate must price that graph instead of assuming the
// cheapest relation.  A stale or disabled selection has no usable lowering:
// return null so the rewrite declines rather than pricing a different graph.
static const VMIPATPattern *
resolveEmittedPattern(Operation *op, const VMIPATPattern *fallback) {
  if (!op) {
    return fallback;
  }
  if (!op->hasAttr(kVMIPATSelectionAttr)) {
    return fallback;
  }
  auto selected = op->getAttrOfType<StringAttr>(kVMIPATSelectionAttr);
  if (!selected) {
    return nullptr;
  }
  const VMIPATPattern *pattern = findVMIPATPattern(selected.getValue());
  if (!pattern || !matchesVMIPATPattern(op, *pattern)) {
    return nullptr;
  }
  return pattern;
}

static std::optional<VMILayoutScopeCost>
priceEnsureLayout(VMILayoutSupport &supports, Operation *ensureOp,
                  VMIVRegType sourceType, VMIVRegType resultType) {
  FailureOr<VMIEnsureLayoutFact> fact =
      supports.getEnsureLayoutFact(sourceType, resultType);
  if (failed(fact)) {
    return std::nullopt;
  }
  const VMIPATPattern *pattern = resolveEmittedPattern(ensureOp, fact->pattern);
  if (!pattern) {
    return std::nullopt;
  }
  return priceGeneratedPattern(pattern, ensureOp);
}

static bool tryRematerializeTruncIThroughSourceEnsure(VMITruncIOp trunc) {
  // A masked narrowing can only be rebuilt if the predicate can be re-typed to
  // the original source layout; skip the rematerialization instead of emitting
  // an op whose mask layout no longer matches its data (issue #1671).
  if (trunc.getMask()) {
    return false;
  }
  auto resultType = dyn_cast<VMIVRegType>(trunc.getResult().getType());
  if (!resultType || !hasConcreteLayout(resultType)) {
    return false;
  }

  auto ensure = trunc.getSource().getDefiningOp<VMIEnsureLayoutOp>();
  if (!ensure) {
    return false;
  }

  auto originalSourceType = dyn_cast<VMIVRegType>(ensure.getSource().getType());
  if (!originalSourceType || !hasConcreteLayout(originalSourceType)) {
    return false;
  }
  VMILayoutAttr originalSourceLayout = originalSourceType.getLayoutAttr();

  VMILayoutSupport supports;
  FailureOr<SmallVector<VMICastLayoutFact, mlir::pto::kValue4>> generated =
      supports.getGeneratedCastLayoutFacts(
          trunc, originalSourceType, resultType, VMICastLayoutPort::Source,
          originalSourceLayout);

  VMILayoutAttr rematResultLayout;
  bool rematNeedsEnsure = false;
  const VMIPATPattern *rematPattern = nullptr;
  bool generatedFact = succeeded(generated) && !generated->empty();
  if (generatedFact) {
    // The generated relation domain is authoritative: no source kind or result
    // signedness is filtered here.  Price the current relation first, then
    // every legal alternative, including a candidate that keeps the current
    // result layout and therefore needs no second ensure.
    auto oldSourceType = dyn_cast<VMIVRegType>(ensure.getResult().getType());
    if (!oldSourceType || !hasConcreteLayout(oldSourceType)) {
      return false;
    }
    FailureOr<SmallVector<VMICastLayoutFact, mlir::pto::kValue4>> oldFacts =
        supports.getGeneratedCastLayoutFacts(trunc, oldSourceType, resultType,
                                             /*port=*/std::nullopt,
                                             /*layout=*/{});
    bool oldFactsMissing = failed(oldFacts) || oldFacts->empty();
    if (oldFactsMissing) {
      return false;
    }
    const VMIPATPattern *oldPattern =
        resolveEmittedPattern(trunc, oldFacts->front().pattern);
    if (!oldPattern) {
      return false;
    }
    std::optional<VMILayoutScopeCost> oldCastCost =
        priceGeneratedPattern(oldPattern, trunc);
    if (!oldCastCost) {
      return false;
    }
    VMILayoutScopeCost oldCost = *oldCastCost;
    // A shared source ensure stays in the IR for its other uses, so its cost
    // cancels from the incremental old/new comparison.  A single-use source
    // ensure is removed and its cost belongs on the old side only.
    bool removesSourceEnsure = ensure->hasOneUse();
    if (removesSourceEnsure) {
      std::optional<VMILayoutScopeCost> sourceEnsureCost = priceEnsureLayout(
          supports, ensure, originalSourceType, oldSourceType);
      if (!sourceEnsureCost) {
        return false;
      }
      oldCost = addLayoutScopeCosts(oldCost, *sourceEnsureCost);
    }

    std::optional<VMILayoutScopeCost> bestCost;
    bool found = false;
    for (const VMICastLayoutFact &fact : *generated) {
      std::optional<VMILayoutScopeCost> castCost =
          priceGeneratedPattern(fact.pattern, trunc);
      if (!castCost) {
        continue;
      }
      bool needsEnsure = fact.resultLayout != resultType.getLayoutAttr();
      VMILayoutScopeCost candidateCost = *castCost;
      if (needsEnsure) {
        auto rematType = VMIVRegType::get(
            resultType.getContext(), resultType.getElementCount(),
            resultType.getElementType(), fact.resultLayout);
        std::optional<VMILayoutScopeCost> ensureCost = priceEnsureLayout(
            supports, /*ensureOp=*/nullptr, rematType, resultType);
        if (!ensureCost) {
          continue;
        }
        candidateCost = addLayoutScopeCosts(candidateCost, *ensureCost);
      }
      bool exceedsOldCost =
          compareVMILayoutScopeCosts(candidateCost, oldCost) > 0;
      if (exceedsOldCost) {
        continue;
      }
      bool better = !found;
      if (!better) {
        int order = compareVMILayoutScopeCosts(candidateCost, *bestCost);
        better = order < 0 || (order == 0 && rematNeedsEnsure && !needsEnsure);
      }
      if (!better) {
        continue;
      }
      found = true;
      bestCost = candidateCost;
      rematResultLayout = fact.resultLayout;
      rematNeedsEnsure = needsEnsure;
      rematPattern = fact.pattern;
    }
    if (!found || !rematPattern) {
      return false;
    }
  } else {
    // The generated relation domain is authoritative; a missing generated
    // relation is not rematerialized from a retired table.
    return false;
  }

  auto rematResultType =
      VMIVRegType::get(resultType.getContext(), resultType.getElementCount(),
                       resultType.getElementType(), rematResultLayout);
  OpBuilder builder(trunc);
  auto rematOp =
      builder.create<VMITruncIOp>(trunc->getLoc(), rematResultType,
                                  ensure.getSource(), trunc.getMask(), trunc.getSaturateAttr());
  // Pin the priced implementation so a later selection cannot realize a
  // different (possibly costlier) graph for the same concrete relation.
  if (rematPattern) {
    rematOp->setAttr(
        kVMIPATSelectionAttr,
        StringAttr::get(resultType.getContext(), rematPattern->id));
    bool emittedPatternMatches =
        matchesVMIPATPattern(rematOp.getOperation(), *rematPattern);
    if (!emittedPatternMatches) {
      rematOp.erase();
      return false;
    }
  }
  Value remat = rematOp.getResult();
  Value replacement =
      rematNeedsEnsure
          ? materializeDataLayout(remat, resultType, trunc->getLoc(), builder)
          : remat;
  trunc.getResult().replaceAllUsesWith(replacement);
  trunc.erase();
  return true;
}

template <typename EnsureOp> static bool tryReplaceMaskEnsure(EnsureOp ensure) {
  auto resultType = dyn_cast<VMIMaskType>(ensure.getResult().getType());
  if (!resultType) {
    return false;
  }

  OpBuilder builder(ensure);
  auto result = rematerializeMaskProducer(ensure.getSource(), resultType,
                                          ensure->getLoc(), builder);
  if (!result) {
    return false;
  }

  ensure.getResult().replaceAllUsesWith(*result);
  ensure.erase();
  return true;
}

struct VMILayoutRematerializePass
    : public mlir::pto::impl::VMILayoutRematerializeBase<
          VMILayoutRematerializePass> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VMILayoutRematerializePass)

  void runOnOperation() override {
    ModuleOp module = getOperation();
    bool changed = true;
    while (changed) {
      changed = false;
      SmallVector<Operation *> helpers;
      module.walk([&](Operation *op) {
        if (isa<VMIEnsureLayoutOp, VMIEnsureMaskLayoutOp,
                VMIEnsureMaskGranularityOp, VMITruncIOp>(op)) {
          helpers.push_back(op);
        }
      });

      for (Operation *op : helpers) {
        if (op->getBlock() == nullptr) {
          continue;
        }

        if (auto ensure = dyn_cast<VMIEnsureLayoutOp>(op)) {
          if (tryReplaceDataEnsure(ensure)) {
            changed = true;
          }
          continue;
        }

        if (auto ensure = dyn_cast<VMIEnsureMaskLayoutOp>(op)) {
          if (tryReplaceMaskEnsure(ensure)) {
            changed = true;
          }
          continue;
        }

        if (auto ensure = dyn_cast<VMIEnsureMaskGranularityOp>(op)) {
          if (tryReplaceMaskEnsure(ensure)) {
            changed = true;
          }
          continue;
        }

        if (auto trunc = dyn_cast<VMITruncIOp>(op)) {
          if (tryRematerializeTruncIThroughSourceEnsure(trunc)) {
            changed = true;
          }
        }
      }
    }
  }
};

} // namespace

std::unique_ptr<Pass> mlir::pto::createVMILayoutRematerializePass() {
  return std::make_unique<VMILayoutRematerializePass>();
}
