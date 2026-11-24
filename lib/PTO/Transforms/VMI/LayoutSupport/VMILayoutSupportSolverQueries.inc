// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#ifndef VMILAYOUTSUPPORTSOLVERQUERIES_INC
#define VMILAYOUTSUPPORTSOLVERQUERIES_INC

//===- VMILayoutSupportSolverQueries.inc - solver-driven queries -*- C++ -*-===//
// Textual include unit of VMILayoutSupport.cpp, included at the end of the
// translation unit so the definitions below can use the file-local table
// helpers.
//
// It holds the candidate-enumerating query the costed layout planner drives.
//
// The generated cast fact query is consumed by layout assignment seeding, cast
// propagation, rematerialization and the planner.  For an owned cast root it is
// the single source of cast relations; there is no legacy table fallback.
//===----------------------------------------------------------------------===//

FailureOr<SmallVector<VMICastLayoutFact, mlir::pto::kValue4>>
VMILayoutSupport::getGeneratedCastLayoutFacts(
    Operation *op, VMIVRegType sourceType, VMIVRegType resultType,
    std::optional<VMICastLayoutPort> port, VMILayoutAttr layout,
    std::string *reason) const {
  auto fail = [reason](const Twine &message)
      -> FailureOr<SmallVector<VMICastLayoutFact, 4>> {
    if (reason) {
      *reason = message.str();
    }
    return failure();
  };
  if (!op || !sourceType || !resultType) {
    return fail("requires an operation with source and result vreg types");
  }
  if (port && !layout) {
    return fail("requires the queried port layout");
  }

  // A named port fixes only that side of the relation; the other side is the
  // one propagation and rematerialization ask the generated catalog to choose.
  // Without a named port every explicit query layout constrains the relation.
  VMILayoutAttr sourceConstraint;
  VMILayoutAttr resultConstraint;
  if (port == VMICastLayoutPort::Source) {
    sourceConstraint = layout;
  } else if (port == VMICastLayoutPort::Result) {
    resultConstraint = layout;
  } else {
    sourceConstraint = sourceType.getLayoutAttr();
    resultConstraint = resultType.getLayoutAttr();
  }

  struct Candidate {
    VMICastLayoutFact fact;
    VMILayoutScopeCost cost;
    StringRef patternId;
  };
  SmallVector<Candidate, mlir::pto::kValue8> candidates;
  auto [sourceBits, resultBits] = getCastElementBits(sourceType, resultType);
  StringRef root = op->getName().getStringRef();
  for (const VMIPATPattern *candidate : getVMIPATPatternsForRoot(root)) {
    const VMIPATPattern &pattern = *candidate;
    if (!matchesVMIPATPattern(op, pattern, /*knownAllActive=*/nullptr,
                             /*matchLayouts=*/false)) {
      continue;
    }
    SmallVector<StringRef> sourceNames;
    SmallVector<StringRef> resultNames;
    StringRef(pattern.sourceTypes).split(sourceNames, ';', -1,
                                         /*KeepEmpty=*/false);
    StringRef(pattern.resultTypes).split(resultNames, ';', -1,
                                         /*KeepEmpty=*/false);
    bool invalidPortCount = sourceNames.size() != 1 || resultNames.size() != 1;
    if (invalidPortCount) {
      continue;
    }
    auto patternSource = dyn_cast_or_null<VMIVRegType>(
        parseType(sourceNames.front(), op->getContext()));
    auto patternResult = dyn_cast_or_null<VMIVRegType>(
        parseType(resultNames.front(), op->getContext()));
    if (!patternSource || !patternResult) {
      continue;
    }
    // The explicit query types are the logical signature even when a named
    // port frees the other side's layout.  Element count and element type must
    // match on both sides; only the layout of the named port is fixed.
    bool sourceTypeMismatch = !matchesVMIPATType(
        patternSource, sourceType, /*matchLayouts=*/false);
    bool resultTypeMismatch = !matchesVMIPATType(
        patternResult, resultType, /*matchLayouts=*/false);
    if (sourceTypeMismatch || resultTypeMismatch) {
      continue;
    }
    VMILayoutAttr sourceLayout = patternSource.getLayoutAttr();
    VMILayoutAttr resultLayout = patternResult.getLayoutAttr();
    if (!sourceLayout || !resultLayout) {
      continue;
    }
    if (sourceConstraint && sourceLayout != sourceConstraint) {
      continue;
    }
    if (resultConstraint && resultLayout != resultConstraint) {
      continue;
    }
    FailureOr<VMILayoutScopeCost> cost =
        getVMIPATFragmentCost(pattern, op->getContext(), op);
    if (failed(cost)) {
      // A generated relation that cannot be priced is a malformed catalog,
      // not an unsupported shape.  Failing the whole query keeps the caller
      // from silently dropping the relation and selecting a different one.
      op->emitError() << "failed to price generated cast fragment "
                      << pattern.id;
      return fail("failed to price generated cast fragment");
    }
    auto found = llvm::find_if(candidates, [&](const Candidate &existing) {
      return existing.fact.sourceLayout == sourceLayout &&
             existing.fact.resultLayout == resultLayout;
    });
    if (found != candidates.end()) {
      int order = compareVMILayoutScopeCosts(*cost, found->cost);
      if (order < 0 || (order == 0 && pattern.id < found->patternId)) {
        found->cost = *cost;
        found->patternId = pattern.id;
        found->fact.pattern = &pattern;
      }
      continue;
    }
    VMICastLayoutFact fact;
    fact.sourceBits = sourceBits;
    fact.resultBits = resultBits;
    fact.sourceLayout = sourceLayout;
    fact.resultLayout = resultLayout;
    fact.pattern = &pattern;
    // The generated graph carries every physical action, so there is no
    // lowering-side rearrangement left to charge separately.
    fact.rearrangementCost = 0;
    candidates.push_back(Candidate{fact, *cost, pattern.id});
  }

  if (candidates.empty()) {
    return fail("generated catalog has no cast relation for the signature");
  }
  llvm::sort(candidates, [](const Candidate &lhs, const Candidate &rhs) {
    int order = compareVMILayoutScopeCosts(lhs.cost, rhs.cost);
    if (order != 0) {
      return order < 0;
    }
    return lhs.patternId < rhs.patternId;
  });
  SmallVector<VMICastLayoutFact, mlir::pto::kValue4> facts;
  facts.reserve(candidates.size());
  for (const Candidate &candidate : candidates) {
    facts.push_back(candidate.fact);
  }
  return facts;
}

#endif // VMILAYOUTSUPPORTSOLVERQUERIES_INC
