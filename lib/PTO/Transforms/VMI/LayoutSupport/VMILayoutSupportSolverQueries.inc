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
// It holds the candidate-enumerating query the costed layout planner drives.
// The generated cast fact query is consumed by layout assignment seeding, cast
// propagation, rematerialization and the planner.  For an owned cast root it is
// the single source of cast relations; there is no legacy table fallback.
//===----------------------------------------------------------------------===//

namespace {

struct GeneratedCastQuery {
    VMIVRegType sourceType;
    VMIVRegType resultType;
    VMILayoutAttr sourceConstraint;
    VMILayoutAttr resultConstraint;
};

struct GeneratedCastCandidate {
    VMICastLayoutFact fact;
    VMILayoutScopeCost cost;
    uint32_t patternId;
};

static std::optional<VMICastLayoutFact> matchGeneratedCastFact(
    Operation* op, const VMIPATPattern& pattern, const GeneratedCastQuery& query)
{
    if (!matchesVMIPATPattern(op, pattern, nullptr, false)) { // matchLayouts = false
        return std::nullopt;
    }
    auto sourceNames = pattern.sourceTypes;
    auto resultNames = pattern.resultTypes;
    if (sourceNames.size() != 1 || resultNames.size() != 1) {
        return std::nullopt;
    }
    auto source = dyn_cast_or_null<VMIVRegType>(getVMIPATPortType(sourceNames.front(), op->getContext()));
    auto result = dyn_cast_or_null<VMIVRegType>(getVMIPATPortType(resultNames.front(), op->getContext()));
    if (!source || !result) {
        return std::nullopt;
    }
    // A named port frees only the other layout, never its logical type or count.
    if (!matchesVMIPATType(source, query.sourceType, false) || !matchesVMIPATType(result, query.resultType, false)) {
        return std::nullopt;
    }
    VMILayoutAttr sourceLayout = source.getLayoutAttr();
    VMILayoutAttr resultLayout = result.getLayoutAttr();
    if (!sourceLayout || !resultLayout || (query.sourceConstraint && sourceLayout != query.sourceConstraint) ||
        (query.resultConstraint && resultLayout != query.resultConstraint)) {
        return std::nullopt;
    }
    auto [sourceBits, resultBits] = getCastElementBits(query.sourceType, query.resultType);
    VMICastLayoutFact fact;
    fact.sourceBits = sourceBits;
    fact.resultBits = resultBits;
    fact.sourceLayout = sourceLayout;
    fact.resultLayout = resultLayout;
    fact.pattern = &pattern;
    // Every physical action is already charged by the generated graph.
    fact.rearrangementCost = 0;
    return fact;
}

static void mergeGeneratedCastCandidate(
    SmallVectorImpl<GeneratedCastCandidate>& candidates, const VMICastLayoutFact& fact, const VMILayoutScopeCost& cost,
    uint32_t patternId)
{
    auto found = llvm::find_if(candidates, [&](const GeneratedCastCandidate& existing) {
        return existing.fact.sourceLayout == fact.sourceLayout && existing.fact.resultLayout == fact.resultLayout;
    });
    if (found == candidates.end()) {
        candidates.push_back({fact, cost, patternId});
        return;
    }
    int order = compareVMILayoutScopeCosts(cost, found->cost);
    if (order < 0 || (order == 0 && getVMIPATPatternOrder(patternId) < getVMIPATPatternOrder(found->patternId))) {
        found->cost = cost;
        found->patternId = patternId;
        found->fact.pattern = fact.pattern;
    }
}

static SmallVector<VMICastLayoutFact, mlir::pto::kValue4> sortedGeneratedCastFacts(
    SmallVectorImpl<GeneratedCastCandidate>& candidates)
{
    llvm::sort(candidates, [](const GeneratedCastCandidate& lhs, const GeneratedCastCandidate& rhs) {
        int order = compareVMILayoutScopeCosts(lhs.cost, rhs.cost);
        return order != 0 ? order < 0 : getVMIPATPatternOrder(lhs.patternId) < getVMIPATPatternOrder(rhs.patternId);
    });
    SmallVector<VMICastLayoutFact, mlir::pto::kValue4> facts;
    facts.reserve(candidates.size());
    for (const GeneratedCastCandidate& candidate : candidates) {
        facts.push_back(candidate.fact);
    }
    return facts;
}

} // namespace

FailureOr<SmallVector<VMICastLayoutFact, mlir::pto::kValue4>> VMILayoutSupport::getGeneratedCastLayoutFacts(
    Operation* op, VMIVRegType sourceType, VMIVRegType resultType, std::optional<VMICastLayoutPort> port,
    VMILayoutAttr layout, std::string* reason) const
{
    using Result = FailureOr<SmallVector<VMICastLayoutFact, mlir::pto::kValue4>>;
    if (!op || !sourceType || !resultType) {
        return failWithReason<Result>(reason, "requires an operation with source and result vreg types");
    }
    if (port && !layout) {
        return failWithReason<Result>(reason, "requires the queried port layout");
    }
    // A named port fixes only its side; otherwise both explicit layouts constrain the query.
    GeneratedCastQuery query{sourceType, resultType, {}, {}};
    if (port == VMICastLayoutPort::Source) {
        query.sourceConstraint = layout;
    } else if (port == VMICastLayoutPort::Result) {
        query.resultConstraint = layout;
    } else {
        query.sourceConstraint = sourceType.getLayoutAttr();
        query.resultConstraint = resultType.getLayoutAttr();
    }
    SmallVector<GeneratedCastCandidate, mlir::pto::kValue8> candidates;
    for (const VMIPATPattern* pattern : getVMIPATCandidates(op, op->getName().getStringRef())) {
        auto fact = matchGeneratedCastFact(op, *pattern, query);
        if (!fact) {
            continue;
        }
        auto cost = getVMIPATFragmentCost(*pattern, op->getContext(), op);
        if (failed(cost)) {
            // A pricing failure is a malformed catalog, not an unsupported candidate.
            op->emitError() << "failed to price generated cast fragment " << pattern->id;
            return failWithReason<Result>(reason, "failed to price generated cast fragment");
        }
        mergeGeneratedCastCandidate(candidates, *fact, *cost, pattern->id);
    }
    if (candidates.empty()) {
        return failWithReason<Result>(reason, "generated catalog has no cast relation for the signature");
    }
    return sortedGeneratedCastFacts(candidates);
}

#endif // VMILAYOUTSUPPORTSOLVERQUERIES_INC
