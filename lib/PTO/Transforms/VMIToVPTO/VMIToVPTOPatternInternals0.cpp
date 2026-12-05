// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
#pragma once
//===- VMIToVPTOPatternInternals0.inc - VMIToVPTO internals -*- C++ -*-===//
//===----------------------------------------------------------------------===//
constexpr unsigned kVmiPatternInlineCapacity = 4;
constexpr int64_t kDeintFactor2 = 2;
constexpr int64_t kDeintFactor4 = 4;
constexpr int64_t kIotaLaneStridePair = 2;
constexpr int64_t kIotaLaneStrideQuad = 4;
static FailureOr<SmallVector<Value, kVmiPatternInlineCapacity>> materializeDeintToContiguousMaskGroup(
    Operation *op, ValueRange sourceParts, TypeRange resultTypes, int64_t factor,
    int64_t groups, int64_t groupIndex, size_t resultOffset,
    PatternRewriter &rewriter) {
  SmallVector<Value, kVmiPatternInlineCapacity> sources;
  sources.reserve(factor);
  for (int64_t part = 0; part < factor; ++part) {
    sources.push_back(sourceParts[part * groups + groupIndex]);
  }
  SmallVector<Value, kVmiPatternInlineCapacity> results;
  if (factor == kDeintFactor2) {
    FailureOr<std::array<Value, kDeintFactor2>> materialized =
        materializeFactor2DeintToContiguousGroup(
            op, sources, resultTypes, resultOffset, rewriter);
    if (failed(materialized)) {
      return failure();
    }
    results.append(materialized->begin(), materialized->end());
    return results;
  }
    FailureOr<std::array<Value, kDeintFactor4>> materialized =
        materializeFactor4DeintToContiguousGroup(
            op, sources, resultTypes, resultOffset, rewriter);
  if (failed(materialized)) {
    return failure();
  }
  results.append(materialized->begin(), materialized->end());
  return results;
}
FailureOr<SmallVector<Value>> materializeStagingDeintToContiguousMaskLayout(
    Operation *op, ValueRange sourceParts, TypeRange resultTypes,
    int64_t factor, PatternRewriter &rewriter) {
  auto fail = [&op, &rewriter](const Twine &message) -> FailureOr<SmallVector<Value>> {
    (void)rewriter.notifyMatchFailure(op, message);
    return failure();
  };
  if (factor <= 0 || (factor != kDeintFactor2 && factor != kDeintFactor4) ||
      sourceParts.empty() || sourceParts.size() % factor != 0) {
    return fail("staging deinterleaved mask layout requires grouped source "
                "parts");
  }
  int64_t groups = sourceParts.size() / factor;
  SmallVector<Value> results;
  results.reserve(resultTypes.size());
  for (int64_t i = 0; i < groups && results.size() < resultTypes.size(); ++i) {
    FailureOr<SmallVector<Value, kVmiPatternInlineCapacity>> materialized =
        materializeDeintToContiguousMaskGroup(
            op, sourceParts, resultTypes, factor, groups, i, results.size(),
            rewriter);
    if (failed(materialized)) {
      return failure();
    }
    for (Value value : *materialized) {
      bool resultCapacityReached = results.size() >= resultTypes.size();
      if (resultCapacityReached) {
        break;
      }
      results.push_back(value);
    }
  }
  bool resultArityMismatch = results.size() != resultTypes.size();
  if (resultArityMismatch) {
    return fail("staging deinterleaved mask layout result arity mismatch");
  }
  return results;
}
FailureOr<std::array<Value, kDeintFactor4>> materializeFactor4ContiguousToDeintGroup(
    Operation *op, ArrayRef<Value> sources, TypeRange resultTypes,
    int64_t groups, int64_t groupIndex, PatternRewriter &rewriter) {
  auto fail = [&op, &rewriter](const Twine &message)
      -> FailureOr<std::array<Value, kDeintFactor4>> {
    (void)rewriter.notifyMatchFailure(op, message);
    return failure();
  };
  bool invalidSources = sources.size() != kDeintFactor4;
  bool insufficientResults =
      resultTypes.size() < static_cast<size_t>(4 * groups);
  if (invalidSources || insufficientResults) {
    return fail("factor-4 staging mask conversion requires four grouped results");
  }
  FailureOr<std::pair<Value, Value>> low = createPredicateDintlv(
      op->getLoc(), resultTypes[groupIndex], resultTypes[groups + groupIndex],
      sources[0], sources[1], rewriter);
  FailureOr<std::pair<Value, Value>> high = createPredicateDintlv(
      op->getLoc(), resultTypes[2 * groups + groupIndex],
      resultTypes[3 * groups + groupIndex], sources[2], sources[3], rewriter);
  if (failed(low)) {
    return fail("unsupported predicate dintlv staging mask type");
  }
  if (failed(high)) {
    return fail("unsupported predicate dintlv staging mask type");
  }
  FailureOr<std::pair<Value, Value>> even = createPredicateDintlv(
      op->getLoc(), resultTypes[groupIndex], resultTypes[2 * groups + groupIndex],
      low->first, high->first, rewriter);
  FailureOr<std::pair<Value, Value>> odd = createPredicateDintlv(
      op->getLoc(), resultTypes[groups + groupIndex],
      resultTypes[3 * groups + groupIndex], low->second, high->second, rewriter);
  if (failed(even)) {
    return fail("unsupported predicate dintlv staging mask type");
  }
  if (failed(odd)) {
    return fail("unsupported predicate dintlv staging mask type");
  }
  return std::array<Value, kDeintFactor4>{even->first, odd->first, even->second,
                              odd->second};
}
static FailureOr<std::array<Value, kDeintFactor2>> materializeFactor2ContiguousToDeintGroup(
    Operation *op, ArrayRef<Value> sources, TypeRange resultTypes,
    int64_t groups, int64_t groupIndex, PatternRewriter &rewriter) {
  auto fail = [&op, &rewriter](const Twine &message)
      -> FailureOr<std::array<Value, kDeintFactor2>> {
    (void)rewriter.notifyMatchFailure(op, message);
    return failure();
  };
  bool invalidGroup =
      sources.size() != kDeintFactor2 ||
      resultTypes.size() < static_cast<size_t>(2 * groups);
  if (invalidGroup) {
    return fail("factor-2 staging mask conversion requires two grouped results");
  }
  FailureOr<std::pair<Value, Value>> materialized = createPredicateDintlv(
      op->getLoc(), resultTypes[groupIndex], resultTypes[groups + groupIndex],
      sources[0], sources[1], rewriter);
  if (failed(materialized)) {
    return fail("unsupported predicate dintlv staging mask type");
  }
  return std::array<Value, kDeintFactor2>{materialized->first, materialized->second};
}
static FailureOr<SmallVector<Value, kVmiPatternInlineCapacity>> materializeContiguousToDeintMaskGroup(
    Operation *op, ValueRange sourceParts, TypeRange resultTypes, int64_t factor,
    int64_t groups, int64_t groupIndex, PatternRewriter &rewriter) {
  SmallVector<Value, kVmiPatternInlineCapacity> sources;
  size_t sourceBase = static_cast<size_t>(groupIndex * factor);
  if (sourceBase >= sourceParts.size()) {
    (void)rewriter.notifyMatchFailure(
        op, "staging contiguous mask layout ran out of source parts");
    return failure();
  }
  sources.reserve(factor);
  for (int64_t lane = 0; lane < factor; ++lane) {
    size_t index = sourceBase + lane;
    if (index < sourceParts.size()) {
      sources.push_back(sourceParts[index]);
      continue;
    }
    FailureOr<Value> zero = createAllFalseMaskLike(
        op->getLoc(), sourceParts[sourceBase], rewriter);
    if (failed(zero)) {
      (void)rewriter.notifyMatchFailure(
          op, "failed to create all-false staging mask");
      return failure();
    }
    sources.push_back(*zero);
  }
  SmallVector<Value, kVmiPatternInlineCapacity> results;
  if (factor == kDeintFactor2) {
    FailureOr<std::array<Value, kDeintFactor2>> materialized =
        materializeFactor2ContiguousToDeintGroup(
            op, sources, resultTypes, groups, groupIndex, rewriter);
    if (failed(materialized)) {
      return failure();
    }
    results.append(materialized->begin(), materialized->end());
    return results;
  }
  FailureOr<std::array<Value, kDeintFactor4>> materialized =
      materializeFactor4ContiguousToDeintGroup(
          op, sources, resultTypes, groups, groupIndex, rewriter);
  if (failed(materialized)) {
    return failure();
  }
  results.append(materialized->begin(), materialized->end());
  return results;
}
struct StagingMaskPartAccumulator {
  SmallVector<SmallVector<Value, kVmiPatternInlineCapacity>, kDeintFactor4> parts;
  int64_t factor;
  int64_t groups;
  StagingMaskPartAccumulator(int64_t factor, int64_t groups)
      : parts(factor), factor(factor), groups(groups) {
    for (SmallVector<Value, kVmiPatternInlineCapacity> &part : parts) {
      part.reserve(static_cast<size_t>(groups));
    }
  }
  LogicalResult append(Operation *op, ArrayRef<Value> values,
                       PatternRewriter &rewriter) {
    bool invalidArity = values.size() != static_cast<size_t>(factor);
    if (invalidArity) {
      (void)rewriter.notifyMatchFailure(
          op, "staging contiguous mask layout result arity mismatch");
      return failure();
    }
    for (int64_t part = 0; part < factor; ++part) {
      parts[part].push_back(values[part]);
    }
    return success();
  }
  FailureOr<SmallVector<Value>> flatten(Operation *op,
                                        TypeRange resultTypes,
                                        PatternRewriter &rewriter) {
    SmallVector<Value> results;
    results.reserve(resultTypes.size());
    for (int64_t part = 0; part < factor; ++part) {
      bool invalidPartArity =
          parts[part].size() != static_cast<size_t>(groups);
      if (invalidPartArity) {
        (void)rewriter.notifyMatchFailure(
            op, "staging contiguous mask layout result arity mismatch");
        return failure();
      }
      results.append(parts[part]);
    }
    return results;
  }
};
FailureOr<SmallVector<Value>> materializeStagingContiguousToDeintMaskLayout(
    Operation *op, ValueRange sourceParts, TypeRange resultTypes,
    int64_t factor, PatternRewriter &rewriter) {
  auto fail = [&op, &rewriter](const Twine &message) -> FailureOr<SmallVector<Value>> {
    (void)rewriter.notifyMatchFailure(op, message);
    return failure();
  };
  if (factor <= 0 || (factor != kDeintFactor2 && factor != kDeintFactor4) ||
      sourceParts.empty() || resultTypes.size() % factor != 0) {
    return fail("staging contiguous mask layout requires grouped result parts");
  }
  int64_t groups = resultTypes.size() / factor;
  bool tooManySourceParts =
      sourceParts.size() > static_cast<size_t>(groups * factor);
  if (tooManySourceParts) {
    return fail("staging contiguous mask layout has too many source parts");
  }
  StagingMaskPartAccumulator accumulator(factor, groups);
  for (int64_t i = 0; i < groups; ++i) {
    FailureOr<SmallVector<Value, kVmiPatternInlineCapacity>> materialized =
        materializeContiguousToDeintMaskGroup(
            op, sourceParts, resultTypes, factor, groups, i, rewriter);
    if (failed(materialized)) {
      return failure();
    }
    if (failed(accumulator.append(op, *materialized, rewriter))) {
      return failure();
    }
  }
  return accumulator.flatten(op, resultTypes, rewriter);
}
FailureOr<SmallVector<Value>> materializeMaskGranularityCastLayoutConversion(
    Operation *op, VMIMaskType sourceType, VMIMaskType resultType,
    ValueRange sourceParts, TypeRange resultTypes, PatternRewriter &rewriter);
FailureOr<SmallVector<Value>>
materializeMaskGranularityCastLayoutConversionViaContiguous(
    Operation *op, VMIMaskType sourceType, VMIMaskType resultType,
    ValueRange sourceParts, TypeRange resultTypes, PatternRewriter &rewriter);
FailureOr<std::optional<SmallVector<Value>>>
materializeMaskGranularityCastStagingLayout(
    Operation *op, VMIMaskType sourceType, VMIMaskType resultType,
    ValueRange sourceParts, TypeRange resultTypes, PatternRewriter &rewriter);
static FailureOr<SmallVector<Value>> forwardIdentityMaskParts(
    Operation *op, ValueRange sourceParts, TypeRange resultTypes,
    PatternRewriter &rewriter) {
  if (failed(verifyIdentityPartForwarding(op, sourceParts, resultTypes,
                                          rewriter))) {
    return failure();
  }
  return SmallVector<Value>(sourceParts.begin(), sourceParts.end());
}
static bool requiresMaskDenseSplitFallback(VMILayoutAttr sourceLayout,
                                           VMILayoutAttr resultLayout) {
  return sourceLayout.isDenseSplit() || resultLayout.isDenseSplit();
}
FailureOr<std::optional<SmallVector<Value>>>
materializeMaskGranularityCastLayoutFallback(
    Operation *op, VMIMaskType sourceType, VMIMaskType resultType,
    ValueRange sourceParts, TypeRange resultTypes, VMILayoutAttr sourceLayout,
    VMILayoutAttr resultLayout, PatternRewriter &rewriter) {
  FailureOr<SmallVector<Value>> layoutParts = materializeMaskLayoutConversion(
      op, sourceParts, resultTypes, sourceLayout, resultLayout, rewriter);
  if (succeeded(layoutParts)) {
    return std::optional<SmallVector<Value>>(std::move(*layoutParts));
  }
  FailureOr<std::optional<SmallVector<Value>>> staging =
      materializeMaskGranularityCastStagingLayout(
          op, sourceType, resultType, sourceParts, resultTypes, rewriter);
  if (failed(staging)) {
    return failure();
  }
  if (staging->has_value()) {
    return std::move(*staging);
  }
  if (!requiresMaskDenseSplitFallback(sourceLayout, resultLayout)) {
    return std::optional<SmallVector<Value>>{};
  }
  FailureOr<SmallVector<Value>> contiguous =
      materializeMaskGranularityCastLayoutConversionViaContiguous(
          op, sourceType, resultType, sourceParts, resultTypes, rewriter);
  if (failed(contiguous)) {
    return failure();
  }
  return std::optional<SmallVector<Value>>(std::move(*contiguous));
}
FailureOr<SmallVector<Value>>
materializeMaskGranularityCastLayoutConversionViaContiguous(
    Operation *op, VMIMaskType sourceType, VMIMaskType resultType,
    ValueRange sourceParts, TypeRange resultTypes, PatternRewriter &rewriter) {
  VMILayoutAttr contiguous = VMILayoutAttr::getContiguous(op->getContext());
  VMIMaskType contiguousType =
      VMIMaskType::get(op->getContext(), sourceType.getElementCount(),
                       sourceType.getGranularity(), contiguous);
  FailureOr<SmallVector<Type>> contiguousTypes =
      getConvertedMaskPartTypes(contiguousType);
  if (failed(contiguousTypes)) {
    return failure();
  }
  FailureOr<SmallVector<Value>> contiguousParts =
      materializeMaskGranularityCastLayoutConversion(
          op, sourceType, contiguousType, sourceParts, *contiguousTypes,
          rewriter);
  if (failed(contiguousParts)) {
    return failure();
  }
  return materializeMaskGranularityCastLayoutConversion(
      op, contiguousType, resultType, *contiguousParts, resultTypes, rewriter);
}
static std::optional<bool> getMaskStagingDirection(
    VMILayoutAttr sourceLayout, VMILayoutAttr resultLayout, int64_t factor) {
  bool sourceContiguous = sourceLayout && sourceLayout.isContiguous() &&
                          sourceLayout.getLaneStride() == 1;
  bool resultContiguous = resultLayout && resultLayout.isContiguous() &&
                          resultLayout.getLaneStride() == 1;
  bool sourceDeinterleaved =
      isElementDeinterleavedLayout(sourceLayout, factor) && resultContiguous;
  bool resultDeinterleaved =
      sourceContiguous && isElementDeinterleavedLayout(resultLayout, factor);
  if (!sourceDeinterleaved && !resultDeinterleaved) {
    return std::nullopt;
  }
  return sourceDeinterleaved;
}
FailureOr<std::optional<SmallVector<Value>>>
materializeMaskGranularityCastStagingLayout(
    Operation *op, VMIMaskType sourceType, VMIMaskType resultType,
    ValueRange sourceParts, TypeRange resultTypes, PatternRewriter &rewriter) {
  VMILayoutAttr sourceLayout = sourceType.getLayoutAttr();
  VMILayoutAttr resultLayout = resultType.getLayoutAttr();
  for (int64_t factor : {2L, 4L}) {
    std::optional<bool> sourceIsDeinterleaved =
        getMaskStagingDirection(sourceLayout, resultLayout, factor);
    if (!sourceIsDeinterleaved) {
      continue;
    }
    FailureOr<SmallVector<Value>> materialized =
        *sourceIsDeinterleaved
            ? materializeStagingDeintToContiguousMaskLayout(
                  op, sourceParts, resultTypes, factor, rewriter)
            : materializeStagingContiguousToDeintMaskLayout(
                  op, sourceParts, resultTypes, factor, rewriter);
    if (failed(materialized)) {
      return failure();
    }
    return std::optional<SmallVector<Value>>(std::move(*materialized));
  }
  return std::optional<SmallVector<Value>>{};
}
FailureOr<SmallVector<Value>> materializeMaskGranularityCastLayoutConversion(
    Operation *op, VMIMaskType sourceType, VMIMaskType resultType,
    ValueRange sourceParts, TypeRange resultTypes, PatternRewriter &rewriter) {
  auto fail = [&op, &rewriter](const Twine &message) -> FailureOr<SmallVector<Value>> {
    (void)rewriter.notifyMatchFailure(op, message);
    return failure();
  };
  VMILayoutAttr sourceLayout = sourceType.getLayoutAttr();
  VMILayoutAttr resultLayout = resultType.getLayoutAttr();
  bool hasLayouts = sourceLayout && resultLayout;
  if (!hasLayouts) {
    return fail("mask granularity cast layout conversion requires layouts");
  }
  bool identityLayout = sourceLayout == resultLayout;
  if (identityLayout) {
    return forwardIdentityMaskParts(op, sourceParts, resultTypes, rewriter);
  }
  FailureOr<std::optional<SmallVector<Value>>> fallback =
      materializeMaskGranularityCastLayoutFallback(
          op, sourceType, resultType, sourceParts, resultTypes, sourceLayout,
          resultLayout, rewriter);
  if (failed(fallback)) {
    return failure();
  }
  if (fallback->has_value()) {
    return std::move(**fallback);
  }
  return fail("unsupported mask granularity cast layout conversion");
}
struct MaskGranularityCastPlan {
  VMIMaskType physicalSourceType;
  VMIMaskType physicalResultType;
};
static FailureOr<SmallVector<Value>> materializeMaskGranularityCastThroughLayout(
    Operation *op, VMIMaskType sourceType,
    ValueRange sourceParts, TypeRange resultTypes,
    const MaskGranularityCastPlan &plan, PatternRewriter &rewriter) {
  VMIMaskType granularityType = VMIMaskType::get(
      op->getContext(), sourceType.getElementCount(),
      plan.physicalResultType.getGranularity(),
      plan.physicalSourceType.getLayoutAttr());
  FailureOr<SmallVector<Value>> granularityParts =
      materializeMaskGranularityConversion(
          op, plan.physicalSourceType, granularityType, sourceParts, rewriter);
  if (failed(granularityParts)) {
    return failure();
  }
  return materializeMaskGranularityCastLayoutConversion(
      op, granularityType, plan.physicalResultType, *granularityParts,
      resultTypes, rewriter);
}
static FailureOr<SmallVector<Value>> materializeMaskGranularityCastParts(
    Operation *op, VMIMaskType sourceType, [[maybe_unused]] VMIMaskType resultType,
    ValueRange sourceParts, TypeRange resultTypes,
    const MaskGranularityCastPlan &plan, PatternRewriter &rewriter) {
  bool samePhysicalLayout =
      plan.physicalSourceType.getLayoutAttr() ==
      plan.physicalResultType.getLayoutAttr();
  if (samePhysicalLayout) {
    return materializeMaskGranularityConversion(
        op, plan.physicalSourceType, plan.physicalResultType, sourceParts,
        rewriter);
  }
  return materializeMaskGranularityCastThroughLayout(
      op, sourceType, sourceParts, resultTypes, plan, rewriter);
}
static FailureOr<MaskGranularityCastPlan> buildMaskGranularityCastPlan(
    Operation *op, VMIMaskType sourceType, VMIMaskType resultType,
    PatternRewriter &rewriter) {
  auto fail = [&op, &rewriter](const Twine &message)
      -> FailureOr<MaskGranularityCastPlan> {
    (void)rewriter.notifyMatchFailure(op, message);
    return failure();
  };
  bool laneCountMismatch =
      sourceType.getElementCount() != resultType.getElementCount();
  if (laneCountMismatch) {
    return fail("requires source and result mask lane counts to match");
  }
  FailureOr<VMIMaskType> physicalSourceType =
      getVMIMaskPhysicalCarrierType(sourceType);
  FailureOr<VMIMaskType> physicalResultType =
      getVMIMaskPhysicalCarrierType(resultType);
  bool missingCarrierType =
      failed(physicalSourceType) || failed(physicalResultType);
  if (missingCarrierType) {
    return fail("requires source/result mask physical carrier types");
  }
  return MaskGranularityCastPlan{*physicalSourceType, *physicalResultType};
}
FailureOr<SmallVector<Value>> materializeMaskGranularityCastConversion(
    Operation *op, VMIMaskType sourceType, VMIMaskType resultType,
    ValueRange sourceParts, TypeRange resultTypes, PatternRewriter &rewriter) {
  FailureOr<MaskGranularityCastPlan> plan =
      buildMaskGranularityCastPlan(op, sourceType, resultType, rewriter);
  if (failed(plan)) {
    return failure();
  }
  if (plan->physicalSourceType == plan->physicalResultType) {
    FailureOr<SmallVector<Value>> identity =
        forwardIdentityMaskParts(op, sourceParts, resultTypes, rewriter);
    if (failed(identity)) {
      return failure();
    }
    return std::move(*identity);
  }
  return materializeMaskGranularityCastParts(
      op, sourceType, resultType, sourceParts, resultTypes, *plan, rewriter);
}
struct OneToNVMIEnsureLayoutOpPattern
    : OneToNOpConversionPattern<VMIEnsureLayoutOp> {
  using OneToNOpConversionPattern<VMIEnsureLayoutOp>::OneToNOpConversionPattern;
  LogicalResult
  matchAndRewrite(VMIEnsureLayoutOp op, OpAdaptor adaptor,
                  OneToNPatternRewriter &rewriter) const override {
    auto sourceType = cast<VMIVRegType>(op.getSource().getType());
    auto resultType = cast<VMIVRegType>(op.getResult().getType());
    return lowerMaterializedResults(
        op, *this->getTypeConverter(), rewriter,
        [&]() -> FailureOr<SmallVector<Value>> {
          return materializeEnsureLayoutConversion(
              op, adaptor.getSource(), sourceType, resultType,
              *this->getTypeConverter(), rewriter);
        });
  }
};
struct OneToNVMIEnsureMaskLayoutOpPattern
    : OneToNOpConversionPattern<VMIEnsureMaskLayoutOp> {
  using OneToNOpConversionPattern<
      VMIEnsureMaskLayoutOp>::OneToNOpConversionPattern;
  LogicalResult
  matchAndRewrite(VMIEnsureMaskLayoutOp op, OpAdaptor adaptor,
                  OneToNPatternRewriter &rewriter) const override {
    auto sourceType = cast<VMIMaskType>(op.getSource().getType());
    auto resultType = cast<VMIMaskType>(op.getResult().getType());
    VMILayoutSupport supports;
    std::string supportReason;
    FailureOr<VMIEnsureMaskLayoutFact> ensureFact =
        supports.getEnsureMaskLayoutFact(sourceType, resultType, &supportReason);
    if (failed(ensureFact)) {
        return rewriter.notifyMatchFailure(
            op, Twine("ensure_mask_layout has no registered materialization "
                      "support: ") +
                    supportReason);
    }
    bool granularityMismatch =
        sourceType.getGranularity() != resultType.getGranularity();
    if (granularityMismatch) {
      return rewriter.notifyMatchFailure(
          op, "mask layout helper cannot also change granularity");
    }
    VMILayoutAttr sourceLayout = sourceType.getLayoutAttr();
    VMILayoutAttr resultLayout = resultType.getLayoutAttr();
    ValueRange sourceParts = adaptor.getSource();
    FailureOr<SmallVector<Type>> maybe_resultTypes =
        getConvertedResultTypesOrFailure(op, *this->getTypeConverter());
    if (failed(maybe_resultTypes)) {
      return failure();
    }
    SmallVector<Type> resultTypes = std::move(*maybe_resultTypes);
    // The support fact already reports when the predicate register is forwarded
    // unchanged, which is what the cost model charges for it.
    if (ensureFact->forwardsPhysicalParts) {
        if (failed(verifyIdentityPartForwarding(op, sourceParts, resultTypes, rewriter))) {
            return failure();
        }
        SmallVector<Value> forwarded(sourceParts.begin(), sourceParts.end());
        return replacePhysicalResults(rewriter, op, forwarded, *this->getTypeConverter());
    }
    FailureOr<SmallVector<Value>> results = materializeMaskLayoutConversion(
        op, sourceParts, resultTypes, sourceLayout, resultLayout, rewriter);
    if (failed(results)) {
      return failure();
    }
    return replacePhysicalResults(rewriter, op, *results,
                                  *this->getTypeConverter());
  }
};
struct OneToNVMIEnsureMaskGranularityOpPattern
    : OneToNOpConversionPattern<VMIEnsureMaskGranularityOp> {
  using OneToNOpConversionPattern<
      VMIEnsureMaskGranularityOp>::OneToNOpConversionPattern;
private:
  LogicalResult replaceCheckedResults(
      VMIEnsureMaskGranularityOp op, OneToNPatternRewriter &rewriter,
      FailureOr<SmallVector<Value>> results, ArrayRef<Type> resultTypes) const {
    if (failed(results)) {
      return failure();
    }
    bool resultArityMismatch = results->size() != resultTypes.size();
    if (resultArityMismatch) {
      return rewriter.notifyMatchFailure(
          op, "mask granularity cast result arity mismatch");
    }
    for (auto [result, type] : llvm::zip_equal(*results, resultTypes)) {
      bool resultTypeMismatch = result.getType() != type;
      if (resultTypeMismatch) {
        return rewriter.notifyMatchFailure(
            op, "mask granularity cast result type mismatch");
      }
    }
    replaceOpWithFlatConvertedValues(rewriter, op, *results,
                                     *this->getTypeConverter());
    return success();
  }
public:
  LogicalResult
  matchAndRewrite(VMIEnsureMaskGranularityOp op, OpAdaptor adaptor,
                  OneToNPatternRewriter &rewriter) const override {
    auto sourceType = cast<VMIMaskType>(op.getSource().getType());
    auto resultType = cast<VMIMaskType>(op.getResult().getType());
    VMILayoutSupport supports;
    bool identity = sourceType.getGranularity() == resultType.getGranularity() &&
                    sourceType.getLayoutAttr() == resultType.getLayoutAttr();
    if (!identity) {
      std::string reason;
      if (failed(supports.getMaskGranularityCastLayoutFactForLayouts(
              sourceType, resultType, sourceType.getLayoutAttr(),
              resultType.getLayoutAttr(), &reason))) {
        return rewriter.notifyMatchFailure(
            op, "unsupported mask granularity cast layout relation: " + reason);
      }
    }
    ValueRange sourceParts = adaptor.getSource();
    FailureOr<SmallVector<Type>> maybe_resultTypes =
        getConvertedResultTypesOrFailure(op, *this->getTypeConverter());
    if (failed(maybe_resultTypes)) {
      return failure();
    }
    SmallVector<Type> resultTypes = std::move(*maybe_resultTypes);
    FailureOr<SmallVector<Value>> results =
        materializeMaskGranularityCastConversion(
            op, sourceType, resultType, sourceParts, resultTypes, rewriter);
    return replaceCheckedResults(op, rewriter, std::move(results), resultTypes);
  }
};
struct OneToNVMIBroadcastOpPattern : OneToNOpConversionPattern<VMIBroadcastOp> {
  using OneToNOpConversionPattern<VMIBroadcastOp>::OneToNOpConversionPattern;
  LogicalResult
  matchAndRewrite(VMIBroadcastOp op, OpAdaptor adaptor,
                  OneToNPatternRewriter &rewriter) const override {
    ValueRange inputParts = adaptor.getValue();
    bool invalidInputArity = inputParts.size() != 1;
    if (invalidInputArity) {
      return rewriter.notifyMatchFailure(
          op, "broadcast input must convert to one value");
    }
    bool inputIsVReg = isa<VMIVRegType>(op.getValue().getType());
    FailureOr<SmallVector<Type>> maybe_resultTypes =
        getConvertedResultTypesOrFailure(op, *this->getTypeConverter());
    if (failed(maybe_resultTypes)) {
      return failure();
    }
    SmallVector<Type> resultTypes = std::move(*maybe_resultTypes);
    SmallVector<Value> results;
    results.reserve(resultTypes.size());
    for (Type resultType : resultTypes) {
      auto vregType = dyn_cast<VRegType>(resultType);
      if (!vregType) {
        return rewriter.notifyMatchFailure(op, "broadcast result must be vreg");
      }
      FailureOr<Value> mask =
          createAllTrueMaskForVReg(op.getLoc(), vregType, rewriter);
      if (failed(mask)) {
        return rewriter.notifyMatchFailure(
            op, "unsupported element type for broadcast mask");
      }
      StringAttr position =
          inputIsVReg ? rewriter.getStringAttr("LOWEST") : StringAttr{};
      results.push_back(rewriter
                            .create<VdupOp>(op.getLoc(), resultType,
                                            inputParts.front(), *mask, position)
                            .getResult());
    }
    return replacePhysicalResults(rewriter, op, results,
                                  *this->getTypeConverter());
  }
};
FailureOr<Value> createScalarOffsetConstant(Location loc, Type type,
                                            int64_t value,
                                            PatternRewriter &rewriter) {
  if (auto intType = dyn_cast<IntegerType>(type)) {
    // arith.constant only accepts signless integer result types.  VCI bases
    // may retain signed/unsigned semantics, so materialize the offset in a
    // signless type and cast it back before using it in the arithmetic op.
    Type signlessType = rewriter.getIntegerType(intType.getWidth());
    Value constant = rewriter
                         .create<arith::ConstantOp>(
                             loc, IntegerAttr::get(signlessType, value))
                         .getResult();
    if (intType.isSignless()) {
      return constant;
    }
    return rewriter
        .create<UnrealizedConversionCastOp>(loc, TypeRange{intType}, constant)
        .getResult(0);
  }
  if (auto floatType = dyn_cast<FloatType>(type)) {
    return rewriter
        .create<arith::ConstantOp>(
            loc, rewriter.getFloatAttr(floatType, static_cast<double>(value)))
        .getResult();
  }
  return failure();
}
FailureOr<Value> createIotaChunkBase(Location loc, Value base,
                                     int64_t laneOffset, StringRef order,
                                     PatternRewriter &rewriter) {
  if (laneOffset == 0) {
    return base;
  }
  FailureOr<Value> offset =
      createScalarOffsetConstant(loc, base.getType(), laneOffset, rewriter);
  if (failed(offset)) {
    return failure();
  }
  if (isa<IntegerType>(base.getType())) {
    auto intType = cast<IntegerType>(base.getType());
    Type signlessType = rewriter.getIntegerType(intType.getWidth());
    Value signlessBase = base;
    Value signlessOffset = *offset;
    if (!intType.isSignless()) {
      signlessBase = rewriter
                         .create<UnrealizedConversionCastOp>(
                             loc, TypeRange{signlessType}, base)
                         .getResult(0);
      signlessOffset = rewriter
                           .create<UnrealizedConversionCastOp>(
                               loc, TypeRange{signlessType}, *offset)
                           .getResult(0);
    }
    Value result;
    if (order == "DESC") {
      result = rewriter
                   .create<arith::SubIOp>(loc, signlessBase, signlessOffset)
                   .getResult();
    } else {
      result = rewriter
                   .create<arith::AddIOp>(loc, signlessBase, signlessOffset)
                   .getResult();
    }
    if (intType.isSignless()) {
      return result;
    }
    return rewriter
        .create<UnrealizedConversionCastOp>(loc, TypeRange{intType}, result)
        .getResult(0);
  }
  if (isa<FloatType>(base.getType())) {
    if (order == "DESC") {
      return rewriter.create<arith::SubFOp>(loc, base, *offset).getResult();
    }
    return rewriter.create<arith::AddFOp>(loc, base, *offset).getResult();
  }
  return failure();
}
struct IotaMaterializationContext {
  Location loc;
  Value base;
  StringAttr orderAttr;
  PatternRewriter &rewriter;
};
static StringRef getIotaOrder(const IotaMaterializationContext &context) {
  return context.orderAttr ? context.orderAttr.getValue() : StringRef("ASC");
}
FailureOr<Value> createIotaRampChunk(
    const IotaMaterializationContext &context, Type resultType,
    int64_t laneStride, int64_t laneOffset);
FailureOr<Value> createIotaContiguousChunk(
    const IotaMaterializationContext &context, Type resultType,
    int64_t laneOffset) {
  // Contiguous ASC iota is a direct VCI of the absolute chunk base (ASC
  // `vci(offset_sreg)`). Group-periodic VL128 {group=2} shares one such VL64
  // result across both physical parts (see sharedChunks below).
  // DESC must not take that route: the hardware VCI DESC ramp is anchored on
  // the scalar's upper end, `(base + VL - 1) - i`, not on the iota contract
  // `base - i` (#1482).  Measured on the A5 camodel: f16 VL=128 with base=7
  // produces 134..7 instead of 7..-120.  (The `base - 1 - i` form reported for
  // S8 in #1482 is the same expression, because VL-1 ≡ -1 mod 2^8 there.)
  // DESC therefore builds the ramp from `vci(0, ASC)` instead, which is the
  // laneStride=1 case of createIotaRampChunk (vneg / vmuls(-1), then vadds).
  StringRef order = getIotaOrder(context);
  if (order == "DESC") {
    return createIotaRampChunk(context, resultType, /*laneStride=*/1,
                               laneOffset);
  }
  FailureOr<Value> chunkBase =
      createIotaChunkBase(context.loc, context.base, laneOffset, order,
                          context.rewriter);
  if (failed(chunkBase)) {
    return failure();
  }
  return context.rewriter
      .create<VciOp>(context.loc, resultType, *chunkBase, context.orderAttr)
      .getResult();
}
/// Float lane-strided ramp: vci(0) × (±1/laneStride) + base  [3 instructions]
/// DESC uses a negative scale so a single vadds suffices (saves vdup+vsub).
/// ASC laneStride = 1 needs no scaling at all (scale 1.0), so the vmuls is
/// elided; this is the ASC entry of the compact group_slots carrier.
Value createIotaLaneStrideFloatRamp(Location loc, Type resultType, Value indices,
                                    Value chunkBase, FloatType floatType,
                                    int64_t laneStride, StringRef order,
                                    Value mask, PatternRewriter &rewriter) {
  // ASC with lane_stride 1 is the identity ramp.  The decision is taken on the
  // integer shape rather than on `scale == 1.0`, which would be a floating-point
  // equality test (G.TYP.02).
  const bool identityScale = order != "DESC" && laneStride == 1;
  Value ramp = indices;
  if (!identityScale) {
    double scale = (order == "DESC") ? -1.0 / laneStride : 1.0 / laneStride;
    Value factor = rewriter
                       .create<arith::ConstantOp>(
                           loc, rewriter.getFloatAttr(floatType, scale))
                       .getResult();
    ramp = rewriter.create<VmulsOp>(loc, resultType, indices, factor, mask)
               .getResult();
  }
  return rewriter.create<VaddsOp>(loc, resultType, ramp, chunkBase, mask)
      .getResult();
}

/// Integer lane-strided ramp: vci(0) >> log2(laneStride) [+ vneg] + base
/// ASC: 3 instructions; DESC: 4 instructions (extra vneg).
/// laneStride=1 (contiguous DESC, see createIotaContiguousChunk) skips the
/// shift entirely: vci(0) [+ vneg] + base.
Value createIotaLaneStrideIntRamp(Location loc, Type resultType, Value indices,
                                  Value chunkBase, int64_t laneStride,
                                  StringRef order, Value mask,
                                  PatternRewriter &rewriter) {
  int64_t shift = static_cast<int64_t>(llvm::Log2_64(static_cast<uint64_t>(laneStride)));
  Value shifted = indices;
  if (shift != 0) {
    Type i16Type = rewriter.getIntegerType(16);
    Value shiftConst =
        rewriter.create<arith::ConstantOp>(loc, rewriter.getIntegerAttr(i16Type, shift))
            .getResult();

    // vshrs is arithmetic (sign-extending) for signed/signless integer types.
    // vci(0) produces lane indices [0, VL-1]; for narrow types (e.g. i8 with
    // VL=256) indices ≥ 128 wrap to negative in the signed representation,
    // making arithmetic right shift fill sampled lanes with wrong values.
    // Reinterpret as unsigned so vshrs performs a logical (zero-filling)
    // shift.
    auto vregType = cast<VRegType>(resultType);
    auto intElemType = cast<IntegerType>(vregType.getElementType());
    Type unsignedVregType = resultType;
    bool needsCast = !intElemType.isUnsigned();
    if (needsCast) {
      Type unsignedElem = IntegerType::get(rewriter.getContext(),
                                           intElemType.getWidth(),
                                           IntegerType::Unsigned);
      unsignedVregType =
          VRegType::get(rewriter.getContext(), vregType.getElementCount(),
                        unsignedElem);
    }
    Value shiftInput = needsCast
        ? rewriter.create<VbitcastOp>(loc, unsignedVregType, indices).getResult()
        : indices;
    Value shiftedUnsigned =
        rewriter.create<VshrsOp>(loc, unsignedVregType, shiftInput, shiftConst, mask)
            .getResult();
    shifted = needsCast
        ? rewriter.create<VbitcastOp>(loc, resultType, shiftedUnsigned).getResult()
        : shiftedUnsigned;
  }

  if (order == "DESC") {
    // DESC: base − shifted = base + (−shifted)
    Value negShifted =
        rewriter.create<VnegOp>(loc, resultType, shifted, mask).getResult();
    return rewriter.create<VaddsOp>(loc, resultType, negShifted, chunkBase, mask)
        .getResult();
  }
  return rewriter.create<VaddsOp>(loc, resultType, shifted, chunkBase, mask)
      .getResult();
}

/// Materialize an iota ramp in a physical chunk.
/// Physical lane i*laneStride observes value base+i (ASC) or base-i (DESC).
/// Supports laneStride ∈ {1,2,4} for f16/f32 and i8/i16/i32 (the hardware VCI
/// element types; the iota-like VMI verifiers reject anything else).
/// laneStride=1 is the entry for the canonical DESC ramp from
/// createIotaContiguousChunk; ASC laneStride=1 stays a bare vci there.
/// CONTRACT – odd/non-sampled lanes contain undefined fill (laneStride ≥ 2
/// only).
///   Float vmuls rounds (base + i + 0.5) in odd lanes for laneStride=2; these
///   physical lanes must not be consumed.  The only valid consumers are ops
///   that sample every laneStride-th lane (e.g. PK_B32 stores), as guaranteed
///   by the lane-strided layout contract.  Any pass (e.g. vmi-layout-fold)
///   that would make these lanes visible to a contiguous consumer would
///   silently introduce wrong values and must be guarded with an assertion.
FailureOr<Value> createIotaRampChunk(
    const IotaMaterializationContext &context, Type resultType,
    int64_t laneStride, int64_t laneOffset) {
  auto vregType = dyn_cast<VRegType>(resultType);
  Type elemType = context.base.getType();
  auto floatType = dyn_cast<FloatType>(elemType);
  auto intType = dyn_cast<IntegerType>(elemType);
  if (!vregType || (!floatType && !intType) ||
      (laneStride != 1 && laneStride != kIotaLaneStridePair &&
       laneStride != kIotaLaneStrideQuad)) {
    return failure();
  }
  FailureOr<Value> mask =
      createAllTrueMaskForVReg(context.loc, vregType, context.rewriter);
  FailureOr<Value> zero =
      createScalarOffsetConstant(context.loc, elemType, 0, context.rewriter);
  if (failed(mask) || failed(zero)) {
    return failure();
  }
  StringRef order = getIotaOrder(context);
  Value indices = context.rewriter
                      .create<VciOp>(context.loc, resultType, *zero, StringAttr{})
                      .getResult();
  FailureOr<Value> chunkBase = createIotaChunkBase(
      context.loc, context.base, laneOffset, order, context.rewriter);
  if (failed(chunkBase)) {
    return failure();
  }
  if (floatType) {
    return createIotaLaneStrideFloatRamp(context.loc, resultType, indices,
                                         *chunkBase, floatType, laneStride,
                                         order, *mask, context.rewriter);
  }
  return createIotaLaneStrideIntRamp(context.loc, resultType, indices,
                                     *chunkBase, laneStride, order, *mask,
                                     context.rewriter);
}

FailureOr<std::optional<Value>> createPowerOfTwoSubVLChunk(
    Location loc, Type resultType, Value base, int64_t groupSize,
    StringRef order, Value allMask, PatternRewriter &rewriter) {
  bool unsupportedShape =
      !llvm::isPowerOf2_64(static_cast<uint64_t>(groupSize)) ||
      !isa<IntegerType>(base.getType());
  if (unsupportedShape) {
    return std::optional<Value>{};
  }
  FailureOr<Value> zeroScalar =
      createScalarOffsetConstant(loc, base.getType(), 0, rewriter);
  FailureOr<Value> maskScalar = createScalarOffsetConstant(
      loc, base.getType(), groupSize - 1, rewriter);
  bool failedScalars = failed(zeroScalar) || failed(maskScalar);
  if (failedScalars) {
    return failure();
  }
  Value laneIds =
      rewriter.create<VciOp>(loc, resultType, *zeroScalar, StringAttr{})
          .getResult();
  Value maskVec =
      rewriter
          .create<VdupOp>(loc, resultType, *maskScalar, allMask,
                          /*position=*/nullptr)
          .getResult();
  Value rem = rewriter
                  .create<VandOp>(loc, resultType, laneIds, maskVec, allMask)
                  .getResult();
  if (order == "DESC") {
    Value baseVec =
        rewriter
            .create<VdupOp>(loc, resultType, base, allMask,
                            /*position=*/nullptr)
            .getResult();
    return std::optional<Value>(
        rewriter.create<VsubOp>(loc, resultType, baseVec, rem, allMask)
            .getResult());
  }
  return std::optional<Value>(
      rewriter.create<VaddsOp>(loc, resultType, rem, base, allMask).getResult());
}
static Value negateResidualOffset(Location loc, Value zeroScalar,
                                  Value offsetScalar,
                                  PatternRewriter &rewriter) {
  Type type = offsetScalar.getType();
  if (isa<FloatType>(type)) {
    return rewriter.create<arith::NegFOp>(loc, offsetScalar).getResult();
  }
  auto intType = cast<IntegerType>(type);
  Type signlessType = rewriter.getIntegerType(intType.getWidth());
  Value signlessZero = zeroScalar;
  Value signlessOffset = offsetScalar;
  if (!intType.isSignless()) {
    signlessZero = rewriter
                       .create<UnrealizedConversionCastOp>(
                           loc, TypeRange{signlessType}, zeroScalar)
                       .getResult(0);
    signlessOffset = rewriter
                         .create<UnrealizedConversionCastOp>(
                             loc, TypeRange{signlessType}, offsetScalar)
                         .getResult(0);
  }
  Value negOffset =
      rewriter.create<arith::SubIOp>(loc, signlessZero, signlessOffset)
          .getResult();
  if (intType.isSignless()) {
    return negOffset;
  }
  return rewriter
      .create<UnrealizedConversionCastOp>(loc, TypeRange{intType}, negOffset)
      .getResult(0);
}

/// Pack group-periodic ramps inside one physical VL when S < physVL and
/// physVL % S == 0 (e.g. i32 L=64,group=2 → [base..base+31 | base..base+31]).
/// Preferred recipes (O(1), independent of G = physVL/S):
///   * S == 1 → vdup(base)
///   * S power-of-2 integer (all legal sub-VL S on this ISA) →
///       ASC:  vadds(vand(vci(0), S-1), base)
///       DESC: vsub(vdup(base), vand(vci(0), S-1))
/// Residual fallback (non-integer base): per-group vci(base) ∓ g*S +
/// lane-range vsel. Index iota is integer-only in practice.
/// When S == physVL this is just `vci(base)` (single group fills the VL).
static FailureOr<Value> materializeResidualSubVLGroup(
    Location loc, Type resultType, Value base, StringRef order, Value full,
    MaskType maskType, Value zeroScalar, Value allMask, Value previousResult,
    int64_t groupSize, int64_t localGroup, PatternRewriter &rewriter) {
  Value adjusted = full;
  if (localGroup != 0) {
    int64_t delta = localGroup * groupSize;
    FailureOr<Value> offsetScalar =
        createScalarOffsetConstant(loc, base.getType(), delta, rewriter);
    if (failed(offsetScalar)) {
      return failure();
    }
    if (order == "DESC") {
      adjusted = rewriter
                     .create<VaddsOp>(loc, resultType, full, *offsetScalar,
                                      allMask)
                     .getResult();
    } else {
      Value negOffset =
          negateResidualOffset(loc, zeroScalar, *offsetScalar, rewriter);
      adjusted =
          rewriter.create<VaddsOp>(loc, resultType, full, negOffset, allMask)
              .getResult();
    }
  }
  FailureOr<Value> laneMask = createLaneRangeMask(
      loc, maskType, localGroup * groupSize, (localGroup + 1) * groupSize,
      rewriter);
  if (failed(laneMask)) {
    return failure();
  }
  return rewriter
      .create<VselOp>(loc, resultType, adjusted, previousResult, *laneMask)
      .getResult();
}
FailureOr<Value> createResidualSubVLGroupPeriodicChunk(
    Location loc, Type resultType, Value base, StringRef order,
    Value full, MaskType maskType, Value zeroScalar, Value allMask,
    int64_t groupSize,
    int64_t groupsPerChunk, PatternRewriter &rewriter) {
  Value result =
      rewriter
          .create<VdupOp>(loc, resultType, zeroScalar,
                          allMask,
                          /*position=*/nullptr)
          .getResult();
  for (int64_t localGroup = 0; localGroup < groupsPerChunk; ++localGroup) {
    FailureOr<Value> nextResult = materializeResidualSubVLGroup(
        loc, resultType, base, order, full, maskType, zeroScalar, allMask,
        result, groupSize, localGroup, rewriter);
    if (failed(nextResult)) {
      return failure();
    }
    result = *nextResult;
  }
  return result;
}
static FailureOr<std::optional<Value>> createSubVLPeriodicFastPath(
    const IotaMaterializationContext &context, Type resultType,
    int64_t groupSize, StringRef order, Value allMask) {
  Location loc = context.loc;
  Value base = context.base;
  PatternRewriter &rewriter = context.rewriter;
  if (groupSize == 1) {
    return std::optional<Value>(
        rewriter
            .create<VdupOp>(loc, resultType, base, allMask,
                            /*position=*/nullptr)
            .getResult());
  }
  auto vregType = dyn_cast<VRegType>(resultType);
  if (!vregType) {
    return failure();
  }
  int64_t groupsPerChunk = vregType.getElementCount() / groupSize;
  if (groupsPerChunk == 1) {
    FailureOr<Value> result =
        createIotaContiguousChunk(context, resultType, /*laneOffset=*/0);
    if (failed(result)) {
      return failure();
    }
    return std::optional<Value>(*result);
  }
  FailureOr<std::optional<Value>> powerOfTwo = createPowerOfTwoSubVLChunk(
      loc, resultType, base, groupSize, order, allMask, rewriter);
  if (failed(powerOfTwo)) {
    return failure();
  }
  return *powerOfTwo;
}
FailureOr<Value> createSubVLGroupPeriodicChunk(
    const IotaMaterializationContext &context, Type resultType,
    int64_t groupSize) {
  Location loc = context.loc;
  Value base = context.base;
  PatternRewriter &rewriter = context.rewriter;
  auto vregType = dyn_cast<VRegType>(resultType);
  if (!vregType) {
    return failure();
  }
  if (groupSize <= 0) {
    return failure();
  }
  int64_t lanesPerPart = vregType.getElementCount();
  if (lanesPerPart % groupSize != 0) {
    return failure();
  }
  FailureOr<Value> allMask =
      createAllTrueMaskForVReg(loc, vregType, rewriter);
  if (failed(allMask)) {
    return failure();
  }
  StringRef order = getIotaOrder(context);
  FailureOr<std::optional<Value>> fastPath = createSubVLPeriodicFastPath(
      context, resultType, groupSize, order, *allMask);
  if (failed(fastPath)) {
    return failure();
  }
  if (fastPath->has_value()) {
    return **fastPath;
  }
  int64_t groupsPerChunk = lanesPerPart / groupSize;
  FailureOr<Value> full =
      createIotaContiguousChunk(context, resultType, /*laneOffset=*/0);
  FailureOr<MaskType> maskType =
      getMaskTypeForVReg(vregType, rewriter.getContext());
  FailureOr<Value> zeroScalar =
      createScalarOffsetConstant(loc, base.getType(), 0, rewriter);
  bool failedResidualInputs =
      failed(full) || failed(maskType) || failed(zeroScalar);
  if (failedResidualInputs) {
    return failure();
  }
  return createResidualSubVLGroupPeriodicChunk(
      loc, resultType, base, order, *full, *maskType, *zeroScalar, *allMask,
      groupSize, groupsPerChunk, rewriter);
}
FailureOr<Value> createIotaDeinterleavedChunk(
    const IotaMaterializationContext &context, Type resultType, int64_t factor,
    int64_t part, int64_t chunk, int64_t lanesPerPart) {
  Location loc = context.loc;
  Value base = context.base;
  StringAttr orderAttr = context.orderAttr;
  PatternRewriter &rewriter = context.rewriter;
  auto vregType = dyn_cast<VRegType>(resultType);
  if (!vregType) {
    return failure();
  }
  FailureOr<Value> mask = createAllTrueMaskForVReg(loc, vregType, rewriter);
  FailureOr<Value> zero =
      createScalarOffsetConstant(loc, base.getType(), 0, rewriter);
  FailureOr<Value> factorScalar =
      createScalarOffsetConstant(loc, base.getType(), factor, rewriter);
  bool failedIotaInputs = failed(mask) || failed(zero) || failed(factorScalar);
  if (failedIotaInputs) {
    return failure();
  }
  Value local =
      rewriter.create<VciOp>(loc, resultType, *zero, StringAttr{}).getResult();
  Value scaled =
      rewriter.create<VmulsOp>(loc, resultType, local, *factorScalar, *mask)
          .getResult();
  StringRef order = orderAttr ? orderAttr.getValue() : StringRef("ASC");
  int64_t partOffset = part + factor * chunk * lanesPerPart;
  FailureOr<Value> biasedBase =
      createIotaChunkBase(loc, base, partOffset, order, rewriter);
  if (failed(biasedBase)) {
    return failure();
  }
  if (order == "DESC") {
    Value baseVector = rewriter
                           .create<VdupOp>(loc, resultType, *biasedBase, *mask,
                                           /*position=*/nullptr)
                           .getResult();
    return rewriter.create<VsubOp>(loc, resultType, baseVector, scaled, *mask)
        .getResult();
  }
  return rewriter.create<VaddsOp>(loc, resultType, scaled, *biasedBase, *mask)
      .getResult();
}
template <typename IotaOp>
struct OneToNVMIIotaOpPattern : OneToNOpConversionPattern<IotaOp> {
  using OneToNOpConversionPattern<IotaOp>::OneToNOpConversionPattern;
  using OpAdaptor =
      typename OneToNOpConversionPattern<IotaOp>::OpAdaptor;
private:
  struct IotaLoweringInput {
    VMIVRegType resultVMIType;
    VMILayoutAttr layout;
    Value base;
    SmallVector<Type> resultTypes;
    int64_t lanesPerPart;
  };
  FailureOr<IotaLoweringInput> getIotaLoweringInput(
      IotaOp op, OpAdaptor adaptor,
      OneToNPatternRewriter &rewriter) const {
    auto resultVMIType = cast<VMIVRegType>(op.getResult().getType());
    VMILayoutAttr layout = resultVMIType.getLayoutAttr();
    if (!layout) {
      return rewriter.notifyMatchFailure(op, "iota requires assigned layout");
    }
    FailureOr<int64_t> lanesPerPart =
        getDataLanesPerPart(resultVMIType.getElementType());
    if (failed(lanesPerPart)) {
      return rewriter.notifyMatchFailure(
          op, "iota requires known physical lanes per part");
    }
    FailureOr<Value> base = getSingleValue(
        op, adaptor.getBase(), "iota base must convert to one value", rewriter);
    if (failed(base)) {
      return failure();
    }
    FailureOr<SmallVector<Type>> resultTypes =
        getConvertedResultTypes(op, 0, *this->getTypeConverter());
    if (failed(resultTypes)) {
      return failure();
    }
    return IotaLoweringInput{resultVMIType, layout, *base,
                             std::move(*resultTypes), *lanesPerPart};
  }
  FailureOr<std::pair<int64_t, int64_t>> validateGroupedIotaShape(
      IotaOp op, VMIVRegType resultVMIType, VMILayoutAttr layout,
      TypeRange resultTypes, int64_t lanesPerPart,
      OneToNPatternRewriter &rewriter) const {
    if (lanesPerPart <= 0) {
      return rewriter.notifyMatchFailure(
          op, "grouped iota requires positive physical lanes per part");
    }
    int64_t numGroups = op.getGroupAttr().getInt();
    int64_t logicalLanes = resultVMIType.getElementCount();
    if (numGroups <= 0) {
      return rewriter.notifyMatchFailure(
          op, "grouped iota requires positive group count");
    }
    int64_t safeNumGroups = numGroups > 0 ? numGroups : 1;
    if (logicalLanes % safeNumGroups != 0) {
      return rewriter.notifyMatchFailure(
          op, "grouped iota requires group to divide logical lane count");
    }
    int64_t groupSize = logicalLanes / safeNumGroups;
    int64_t safeLanesPerPart = lanesPerPart > 0 ? lanesPerPart : 1;
    int64_t safeGroupSize = groupSize > 0 ? groupSize : 1;
    bool compatibleShape = groupSize % safeLanesPerPart == 0 ||
                           lanesPerPart % safeGroupSize == 0;
    if (!compatibleShape) {
      return rewriter.notifyMatchFailure(
          op, "grouped iota requires group_size to divide or be a multiple of physical lanes per part");
    }
    if (!layout.isContiguous()) {
      return rewriter.notifyMatchFailure(
          op, "grouped iota currently supports contiguous layout only; ensure_layout to contiguous before lowering");
    }
    int64_t expectedArity =
        (logicalLanes + safeLanesPerPart - 1) / safeLanesPerPart;
    bool resultArityMismatch =
        static_cast<int64_t>(resultTypes.size()) != expectedArity;
    if (resultArityMismatch) {
      return rewriter.notifyMatchFailure(
          op, "grouped contiguous iota physical result count mismatch");
    }
    return std::make_pair(groupSize, expectedArity);
  }
  LogicalResult lowerGroupedIota(
      IotaOp op, Value base, VMIVRegType resultVMIType,
      VMILayoutAttr layout, TypeRange resultTypes, int64_t lanesPerPart,
      OneToNPatternRewriter &rewriter, SmallVectorImpl<Value> &results) const {
    FailureOr<std::pair<int64_t, int64_t>> shape = validateGroupedIotaShape(
        op, resultVMIType, layout, resultTypes, lanesPerPart, rewriter);
    if (failed(shape)) {
      return failure();
    }
    int64_t groupSize = shape->first;
    int64_t safeLanesPerPart = lanesPerPart > 0 ? lanesPerPart : 1;
    int64_t safeGroupSize = groupSize > 0 ? groupSize : 1;
    bool groupSizeMultipleOfPhys = groupSize % safeLanesPerPart == 0;
    bool physMultipleOfGroupSize = lanesPerPart % safeGroupSize == 0;
    llvm::DenseMap<std::pair<Type, int64_t>, Value> sharedChunks;
    IotaMaterializationContext context{op.getLoc(), base, op.getOrderAttr(),
                                       rewriter};
    for (auto [index, resultType] : llvm::enumerate(resultTypes)) {
      if (!isa<VRegType>(resultType)) {
        return rewriter.notifyMatchFailure(op, "iota result must be vreg");
      }
      int64_t laneOffset = 0;
      if (groupSizeMultipleOfPhys) {
        laneOffset = (static_cast<int64_t>(index) * lanesPerPart) % groupSize;
      }
      auto key = std::make_pair(resultType, laneOffset);
      auto it = sharedChunks.find(key);
      if (it == sharedChunks.end()) {
        FailureOr<Value> result;
        if (physMultipleOfGroupSize && groupSize < lanesPerPart) {
          result = createSubVLGroupPeriodicChunk(context, resultType,
                                                 groupSize);
        } else {
          result = createIotaContiguousChunk(context, resultType, laneOffset);
        }
        if (failed(result)) {
          return rewriter.notifyMatchFailure(
              op, "failed to materialize grouped iota chunk");
        }
        it = sharedChunks.try_emplace(key, *result).first;
      }
      results.push_back(it->second);
    }
    return success();
  }
  LogicalResult lowerContiguousIota(
      IotaOp op, const IotaMaterializationContext &context, VMILayoutAttr layout,
      TypeRange resultTypes, int64_t lanesPerPart,
      SmallVectorImpl<Value> &results) const {
    int64_t laneStride = layout.getLaneStride();
    if (laneStride != 1 && laneStride != kIotaLaneStridePair &&
        laneStride != kIotaLaneStrideQuad) {
      return context.rewriter.notifyMatchFailure(
          op, "unsupported contiguous iota lane_stride");
    }
    if (lanesPerPart % laneStride != 0) {
      return context.rewriter.notifyMatchFailure(
          op, "contiguous iota lane_stride does not divide physical lanes");
    }
    int64_t logicalLanesPerChunk = lanesPerPart / laneStride;
    for (auto [index, resultType] : llvm::enumerate(resultTypes)) {
      if (!isa<VRegType>(resultType)) {
        return context.rewriter.notifyMatchFailure(op, "iota result must be vreg");
      }
      int64_t laneOffset = static_cast<int64_t>(index) *
                           logicalLanesPerChunk;
      FailureOr<Value> result = laneStride == 1
                                    ? createIotaContiguousChunk(
                                          context, resultType, laneOffset)
                                    : createIotaRampChunk(
                                          context, resultType, laneStride,
                                          laneOffset);
      if (failed(result)) {
        // Hard error: no other pattern covers this combination; a soft
        // notifyMatchFailure would surface as a generic legalization failure.
        return op.emitError(
            "lane-strided iota: unsupported element type or lane_stride "
            "(supported: f16/f32/i8/i16/i32, lane_stride ∈ {1,2,4})");
      }
      results.push_back(*result);
    }
    return success();
  }
  LogicalResult lowerSingleCarrierGroupSlotsIota(
      IotaOp op, const IotaMaterializationContext &context,
      VMIVRegType resultVMIType, VMILayoutAttr layout, TypeRange resultTypes,
      int64_t lanesPerPart, SmallVectorImpl<Value> &results) const {
    int64_t logicalLanes = resultVMIType.getElementCount();
    int64_t numGroups = layout.getNumGroups();
    int64_t slots = layout.getSlots();
    int64_t laneStride = layout.getLaneStride();
    // Non-positive slots are rejected below; the safe divisor is what lets the
    // ratio be checked without a division by zero (G.EXP.22).
    int64_t safeSlots = slots > 0 ? slots : 1;
    bool unsupportedShape =
        logicalLanes <= 0 || numGroups != logicalLanes || slots <= 0 ||
        numGroups > slots || laneStride <= 0 || lanesPerPart <= 0 ||
        laneStride > lanesPerPart / safeSlots || resultTypes.size() != 1;
    if (unsupportedShape) {
      return context.rewriter.notifyMatchFailure(
          op, "iota group_slots requires one logical lane per group in a "
              "single physical carrier");
    }
    Type resultType = resultTypes.front();
    if (!isa<VRegType>(resultType)) {
      return context.rewriter.notifyMatchFailure(op, "iota result must be vreg");
    }
    FailureOr<Value> result =
        createIotaRampChunk(context, resultType, laneStride, /*laneOffset=*/0);
    if (failed(result)) {
      return op.emitError(
          "group_slots iota: unsupported element type or lane_stride "
          "(supported: f16/f32/i8/i16/i32, lane_stride ∈ {1,2,4})");
    }
    results.push_back(*result);
    return success();
  }
  LogicalResult lowerDeinterleavedIota(
      IotaOp op, Value base, VMILayoutAttr layout, TypeRange resultTypes,
      int64_t lanesPerPart, OneToNPatternRewriter &rewriter,
      SmallVectorImpl<Value> &results) const {
    int64_t factor = layout.getFactor();
    int64_t safeFactor = factor > 0 ? factor : 1;
    bool resultFactorMismatch = resultTypes.size() % safeFactor != 0;
    if (resultFactorMismatch) {
      return rewriter.notifyMatchFailure(
          op, "deinterleaved iota physical result count does not match "
              "layout factor");
    }
    int64_t chunksPerPart = resultTypes.size() / safeFactor;
    IotaMaterializationContext context{op.getLoc(), base, op.getOrderAttr(),
                                       rewriter};
    for (int64_t part = 0; part < factor; ++part) {
      for (int64_t chunk = 0; chunk < chunksPerPart; ++chunk) {
        Type resultType = resultTypes[part * chunksPerPart + chunk];
        FailureOr<Value> result = createIotaDeinterleavedChunk(
            context, resultType, factor, part, chunk, lanesPerPart);
        if (failed(result)) {
          return rewriter.notifyMatchFailure(
              op, "failed to materialize deinterleaved iota chunk");
        }
        results.push_back(*result);
      }
    }
    return success();
  }
  LogicalResult lowerAndReplaceIota(
      IotaOp op, Value base, VMIVRegType resultVMIType,
      VMILayoutAttr layout, TypeRange resultTypes, int64_t lanesPerPart,
      OneToNPatternRewriter &rewriter,
      SmallVectorImpl<Value> &results) const {
    if constexpr (std::is_same_v<IotaOp, VMIGroupIotaOp>) {
      if (failed(lowerGroupedIota(op, base, resultVMIType, layout, resultTypes,
                                  lanesPerPart, rewriter, results))) {
        return failure();
      }
    } else if (layout.isContiguous()) {
      IotaMaterializationContext context{op.getLoc(), base, op.getOrderAttr(),
                                         rewriter};
      if (failed(lowerContiguousIota(op, context, layout, resultTypes,
                                    lanesPerPart, results))) {
        return failure();
      }
    } else if (layout.isGroupSlots()) {
      IotaMaterializationContext context{op.getLoc(), base, op.getOrderAttr(),
                                         rewriter};
      if (failed(lowerSingleCarrierGroupSlotsIota(
              op, context, resultVMIType, layout, resultTypes, lanesPerPart,
              results))) {
        return failure();
      }
    } else if (failed(lowerDeinterleavedIota(
                   op, base, layout, resultTypes, lanesPerPart, rewriter,
                   results))) {
      return failure();
    }
    return replacePhysicalResults(rewriter, op, results,
                                  *this->getTypeConverter());
  }
public:
  LogicalResult
  matchAndRewrite(IotaOp op, OpAdaptor adaptor,
                  OneToNPatternRewriter &rewriter) const override {
    FailureOr<IotaLoweringInput> input =
        getIotaLoweringInput(op, adaptor, rewriter);
    if (failed(input)) {
      return failure();
    }
    SmallVector<Value> results;
    results.reserve(input->resultTypes.size());
    return lowerAndReplaceIota(op, input->base, input->resultVMIType,
                               input->layout, input->resultTypes,
                               input->lanesPerPart, rewriter, results);
  }
};
struct OneToNVMIConstantOpPattern : OneToNOpConversionPattern<VMIConstantOp> {
  using OneToNOpConversionPattern<VMIConstantOp>::OneToNOpConversionPattern;
private:
  LogicalResult lowerSplat(VMIConstantOp op, TypedAttr splatAttr,
                           ArrayRef<Type> resultTypes,
                           OneToNPatternRewriter &rewriter) const {
    Value scalar =
        rewriter.create<arith::ConstantOp>(op.getLoc(), splatAttr).getResult();
    SmallVector<Value> results;
    results.reserve(resultTypes.size());
    for (Type resultType : resultTypes) {
      auto vregType = dyn_cast<VRegType>(resultType);
      if (!vregType) {
        return rewriter.notifyMatchFailure(op, "constant result must be vreg");
      }
      FailureOr<Value> mask =
          createAllTrueMaskForVReg(op.getLoc(), vregType, rewriter);
      if (failed(mask)) {
        return rewriter.notifyMatchFailure(
            op, "unsupported element type for constant mask");
      }
      results.push_back(
          rewriter
              .create<VdupOp>(op.getLoc(), resultType, scalar, *mask,
                              /*position=*/nullptr)
              .getResult());
    }
    return replacePhysicalResults(rewriter, op, results,
                                  *this->getTypeConverter());
  }
public:
  LogicalResult
  matchAndRewrite(VMIConstantOp op, OpAdaptor adaptor,
                  OneToNPatternRewriter &rewriter) const override {
    auto denseAttr = dyn_cast<DenseElementsAttr>(op.getValue());
    if (!denseAttr || !denseAttr.isSplat()) {
      return rewriter.notifyMatchFailure(
          op, "only splat dense data constants are supported");
    }
    auto splatAttr = dyn_cast<TypedAttr>(denseAttr.getSplatValue<Attribute>());
    if (!splatAttr) {
      return rewriter.notifyMatchFailure(op, "splat constant must be typed");
    }
    // arith.constant only accepts signless integer types, whereas VMI vregs may
    // carry signed/unsigned element types (e.g. ui16). Remap an unsigned/signed
    // integer splat to its signless equivalent; the downstream pto.vdup accepts
    // a signless scalar for a signed/unsigned result element.
    if (auto intAttr = dyn_cast<IntegerAttr>(splatAttr)) {
      if (auto intTy = dyn_cast<IntegerType>(intAttr.getType());
          intTy && !intTy.isSignless()) {
        splatAttr = IntegerAttr::get(rewriter.getIntegerType(intTy.getWidth()),
                                     intAttr.getValue());
      }
    }
    FailureOr<SmallVector<Type>> maybe_resultTypes =
        getConvertedResultTypesOrFailure(op, *this->getTypeConverter());
    if (failed(maybe_resultTypes)) {
      return failure();
    }
    SmallVector<Type> resultTypes = std::move(*maybe_resultTypes);
    return lowerSplat(op, splatAttr, resultTypes, rewriter);
  }
};

struct OneToNUnspecifiedValueOpPattern
    : OneToNOpConversionPattern<PTOUnspecifiedValueOp> {
    using OneToNOpConversionPattern<PTOUnspecifiedValueOp>::
        OneToNOpConversionPattern;
    using OpAdaptor =
        typename OneToNOpConversionPattern<PTOUnspecifiedValueOp>::OpAdaptor;

    LogicalResult
    matchAndRewrite(PTOUnspecifiedValueOp op, OpAdaptor adaptor,
                    OneToNPatternRewriter &rewriter) const override
    {
        (void)adaptor;
        if (!isa<VMIVRegType, VMIMaskType>(op.getResult().getType())) {
            return rewriter.notifyMatchFailure(
                op, "only VMI unspecified values need VMI-to-VPTO conversion");
        }
        FailureOr<SmallVector<Type>> resultTypes =
            getConvertedResultTypesOrFailure(op, *this->getTypeConverter());
        if (failed(resultTypes)) {
            return failure();
        }

        SmallVector<Value> results;
        results.reserve(resultTypes->size());
        for (Type resultType : *resultTypes) {
            if (!isa<VRegType, MaskType>(resultType)) {
                return rewriter.notifyMatchFailure(
                    op, "unspecified value must convert to a physical vreg or mask");
            }
            results.push_back(
                rewriter.create<PTOUnspecifiedValueOp>(op.getLoc(), resultType)
                    .getResult());
        }
        return replacePhysicalResults(rewriter, op, results,
                                      *this->getTypeConverter());
    }
};

struct OneToNVMIConstantMaskOpPattern
    : OneToNOpConversionPattern<VMIConstantMaskOp> {
  using OneToNOpConversionPattern<VMIConstantMaskOp>::OneToNOpConversionPattern;
private:
  FailureOr<SmallVector<Value>> materializePhysicalMasks(
      VMIConstantMaskOp op, ArrayRef<Type> resultTypes,
      ArrayRef<ConstantMaskChunkMaterialization> materializations,
      OneToNPatternRewriter &rewriter) const {
    SmallVector<Value> results;
    results.reserve(resultTypes.size());
    for (const ConstantMaskChunkMaterialization &materialization :
         materializations) {
      bool tooManyMasks = results.size() >= resultTypes.size();
      if (tooManyMasks) {
        return rewriter.notifyMatchFailure(
            op, "constant_mask produced too many physical masks");
      }
      auto maskType = dyn_cast<MaskType>(resultTypes[results.size()]);
      if (!maskType) {
        return rewriter.notifyMatchFailure(op,
                                           "constant_mask result must be mask");
      }
      FailureOr<Value> mask = materializeConstantMaskChunk(
          op.getLoc(), maskType, materialization.activeLanes, rewriter);
      if (failed(mask)) {
        return rewriter.notifyMatchFailure(
            op, "failed to materialize constant_mask physical chunk");
      }
      results.push_back(*mask);
    }
    bool resultArityMismatch = results.size() != resultTypes.size();
    if (resultArityMismatch) {
      return rewriter.notifyMatchFailure(
          op, "constant_mask physical result count mismatch");
    }
    return results;
  }
public:
  LogicalResult
  matchAndRewrite(VMIConstantMaskOp op, OpAdaptor adaptor,
                  OneToNPatternRewriter &rewriter) const override {
    FailureOr<SmallVector<Type>> maybe_resultTypes =
        getConvertedResultTypesOrFailure(op, *this->getTypeConverter());
    bool failedResultTypeConversion = failed(maybe_resultTypes);
    if (failedResultTypeConversion) {
      return failure();
    }
    SmallVector<Type> resultTypes = std::move(*maybe_resultTypes);
    std::string reason;
    FailureOr<SmallVector<ConstantMaskChunkMaterialization>> materializations =
        computeConstantMaskMaterialization(op, &reason);
    if (failed(materializations)) {
      return rewriter.notifyMatchFailure(op, Twine("constant_mask ") + reason);
    }
    FailureOr<SmallVector<Value>> results = materializePhysicalMasks(
        op, resultTypes, *materializations, rewriter);
    if (failed(results)) {
      return failure();
    }
    replaceOpWithFlatConvertedValues(rewriter, op, *results,
                                     *this->getTypeConverter());
    return success();
  }
};
struct OneToNVMICreateMaskOpPattern
    : OneToNOpConversionPattern<VMICreateMaskOp> {
  using OneToNOpConversionPattern<VMICreateMaskOp>::OneToNOpConversionPattern;
private:
  FailureOr<SmallVector<Type>> getResultTypes(VMICreateMaskOp op) const {
    return getConvertedResultTypes(op, 0, *this->getTypeConverter());
  }
  LogicalResult lowerDynamicCreateMask(
      VMICreateMaskOp op, OpAdaptor adaptor, VMIMaskType resultVMIType,
      VMILayoutAttr layout, int64_t lanesPerPart,
      OneToNPatternRewriter &rewriter) const {
    FailureOr<Value> active = getSingleValue(
        op, adaptor.getActiveLanes(),
        "create_mask active_lanes must convert to one value", rewriter);
    if (failed(active)) {
      return failure();
    }
    FailureOr<SmallVector<Type>> maybeResultTypes = getResultTypes(op);
    if (failed(maybeResultTypes)) {
      return failure();
    }
    SmallVector<Value> results;
    if (failed(lowerDynamicMask(op, *active, resultVMIType, layout, lanesPerPart,
                                *maybeResultTypes, rewriter, results))) {
      return failure();
    }
    return replacePhysicalResults(rewriter, op, results,
                                  *this->getTypeConverter());
  }
  LogicalResult lowerConstantCreateMask(
      VMICreateMaskOp op, int64_t activeLanes, VMIMaskType resultVMIType,
      VMILayoutAttr layout, int64_t lanesPerPart,
      OneToNPatternRewriter &rewriter) const {
    FailureOr<SmallVector<Type>> maybeResultTypes = getResultTypes(op);
    if (failed(maybeResultTypes)) {
      return failure();
    }
    SmallVector<Value> results;
    if (failed(lowerConstantMask(op, activeLanes, resultVMIType, layout,
                                 *maybeResultTypes, lanesPerPart, rewriter,
                                 results))) {
      return failure();
    }
    return replacePhysicalResults(rewriter, op, results,
                                  *this->getTypeConverter());
  }
  LogicalResult lowerDynamicMask(
      VMICreateMaskOp op, Value active, VMIMaskType resultVMIType,
      VMILayoutAttr layout, int64_t lanesPerPart, TypeRange resultTypes,
      OneToNPatternRewriter &rewriter,
      SmallVectorImpl<Value> &results) const {
    int64_t factor = layout.isDenseSplit() ? layout.getFactor() : 1;
    if (factor <= 0) {
      return rewriter.notifyMatchFailure(
          op, "dynamic create_mask requires a positive layout factor");
    }
    bool resultFactorMismatch = resultTypes.size() % factor != 0;
    if (resultFactorMismatch) {
      return rewriter.notifyMatchFailure(
          op, "dynamic create_mask physical result count does not match "
              "layout factor");
    }
    int64_t chunksPerPart = resultTypes.size() / factor;
    Value activeI32 = clampDynamicActiveLanes(
        op.getLoc(), active, resultVMIType.getElementCount(), rewriter);
    bool hasSlotPackets = layout.isGroupSlots() && layout.getSlots() > 0;
    results.reserve(resultTypes.size());
    for (int64_t part = 0; part < factor; ++part) {
      FailureOr<Value> partitioned = createLayoutPartitionActiveLanes(
          op.getLoc(), activeI32, resultVMIType, part, rewriter);
      if (failed(partitioned)) {
        return rewriter.notifyMatchFailure(
            op, "failed to partition dynamic create_mask active lanes");
      }
      Value remaining = *partitioned;
      for (int64_t chunk = 0; chunk < chunksPerPart; ++chunk) {
        Type resultType = resultTypes[part * chunksPerPart + chunk];
        int64_t capacity = lanesPerPart;
        if (hasSlotPackets) {
          auto first = mapPhysicalLaneToLogical(resultVMIType, part, chunk, 0);
          if (failed(first)) {
            return rewriter.notifyMatchFailure(op, "failed to map first lane of group-slot mask chunk");
          }
          int64_t packetRemaining = layout.getSlots() - *first % layout.getSlots();
          capacity = std::min(lanesPerPart, packetRemaining);
        }
        FailureOr<std::pair<Value, Value>> maskAndRemaining =
            buildDynamicMaskChunk(op, resultType, remaining, capacity, lanesPerPart, rewriter);
        if (failed(maskAndRemaining)) {
          return failure();
        }
        results.push_back(maskAndRemaining->first);
        remaining = maskAndRemaining->second;
      }
    }
    return success();
  }
  FailureOr<std::pair<bool, int64_t>> getConstantMaskChunkActivity(
      VMICreateMaskOp op, VMIMaskType resultVMIType, int64_t part,
      int64_t chunk, int64_t activeLanes, int64_t lanesPerPart,
      OneToNPatternRewriter &rewriter) const {
    bool anyLane = false;
    int64_t activeInChunk = 0;
    for (int64_t lane = 0; lane < lanesPerPart; ++lane) {
      FailureOr<bool> padding =
          isPaddingLane(resultVMIType, part, chunk, lane);
      if (failed(padding)) {
        return rewriter.notifyMatchFailure(
            op, "failed to map create_mask physical padding lane");
      }
      if (*padding) {
        continue;
      }
      anyLane = true;
      FailureOr<int64_t> logicalLane =
          mapPhysicalLaneToLogical(resultVMIType, part, chunk, lane);
      if (failed(logicalLane)) {
        return rewriter.notifyMatchFailure(
            op, "failed to map create_mask physical lane");
      }
      if (*logicalLane < activeLanes) {
        ++activeInChunk;
      }
    }
    return std::make_pair(anyLane, activeInChunk);
  }
  FailureOr<std::pair<Value, Value>> buildDynamicMaskChunk(
      VMICreateMaskOp op, Type resultType, Value remaining, int64_t capacity,
      int64_t lanesPerPart, OneToNPatternRewriter &rewriter) const {
    auto maskType = dyn_cast<MaskType>(resultType);
    if (!maskType) {
      return rewriter.notifyMatchFailure(op, "create_mask result must be mask");
    }
    // PLT consumes a full register. A padded packet tail consumes only its valid prefix.
    Location loc = op.getLoc();
    Value active = remaining;
    if (capacity < lanesPerPart) {
      active = rewriter.create<arith::MinUIOp>(loc, remaining, createI32Constant(loc, capacity, rewriter));
    }
    auto maskAndRemaining = createRuntimePrefixMask(loc, maskType, active, rewriter);
    if (failed(maskAndRemaining)) {
      return rewriter.notifyMatchFailure(
          op, "unsupported mask type for dynamic create_mask");
    }
    if (capacity < lanesPerPart) {
      maskAndRemaining->second = rewriter.create<arith::SubIOp>(loc, remaining, active);
    }
    return *maskAndRemaining;
  }
  FailureOr<Value> materializeConstantMaskValue(
      VMICreateMaskOp op, Type resultType, int64_t activeInChunk,
      int64_t lanesPerPart, OneToNPatternRewriter &rewriter) const {
    auto maskType = dyn_cast<MaskType>(resultType);
    if (!maskType) {
      return rewriter.notifyMatchFailure(op, "create_mask result must be mask");
    }
    std::optional<std::string> pattern =
        getPrefixPattern(activeInChunk, lanesPerPart);
    if (pattern) {
      FailureOr<Value> mask =
          createPrefixMask(op.getLoc(), maskType, *pattern, rewriter);
      if (failed(mask)) {
        return rewriter.notifyMatchFailure(
            op, "unsupported mask type for create_mask");
      }
      return *mask;
    }
    FailureOr<std::pair<Value, Value>> maskAndRemaining =
        createRuntimePrefixMask(
            op.getLoc(), maskType,
            createI32Constant(op.getLoc(), activeInChunk, rewriter), rewriter);
    if (failed(maskAndRemaining)) {
      return rewriter.notifyMatchFailure(
          op, "unsupported mask type for create_mask plt fallback");
    }
    return maskAndRemaining->first;
  }
  LogicalResult lowerConstantMask(
      VMICreateMaskOp op, int64_t activeLanes, VMIMaskType resultVMIType,
      VMILayoutAttr layout, TypeRange resultTypes, int64_t lanesPerPart,
      OneToNPatternRewriter &rewriter,
      SmallVectorImpl<Value> &results) const {
    int64_t factor = layout.isDenseSplit() ? layout.getFactor() : 1;
    results.reserve(resultTypes.size());
    for (int64_t part = 0; part < factor; ++part) {
      for (int64_t chunk = 0;; ++chunk) {
        FailureOr<std::pair<bool, int64_t>> activity =
            getConstantMaskChunkActivity(op, resultVMIType, part, chunk,
                                         activeLanes, lanesPerPart, rewriter);
        if (failed(activity)) {
          return failure();
        }
        bool anyLane = activity->first;
        int64_t activeInChunk = activity->second;
        if (!anyLane) {
          break;
        }
        bool tooManyResults = results.size() >= resultTypes.size();
        if (tooManyResults) {
          return rewriter.notifyMatchFailure(
              op, "create_mask produced too many physical masks");
        }
        FailureOr<Value> mask = materializeConstantMaskValue(
            op, resultTypes[results.size()], activeInChunk, lanesPerPart,
            rewriter);
        if (failed(mask)) {
          return failure();
        }
        results.push_back(*mask);
      }
    }
    bool resultArityMismatch = results.size() != resultTypes.size();
    if (resultArityMismatch) {
      return rewriter.notifyMatchFailure(
          op, "create_mask physical result count mismatch");
    }
    return success();
  }
public:
  LogicalResult
  matchAndRewrite(VMICreateMaskOp op, OpAdaptor adaptor,
                  OneToNPatternRewriter &rewriter) const override {
    auto activeConstant =
        op.getActiveLanes().getDefiningOp<arith::ConstantOp>();
    auto resultVMIType = cast<VMIMaskType>(op.getResult().getType());
    VMILayoutAttr layout = resultVMIType.getLayoutAttr();
    if (!layout ||
        !VMIMaskType::isConcreteGranularity(resultVMIType.getGranularity())) {
      return rewriter.notifyMatchFailure(
          op, "create_mask requires concrete layout and granularity");
    }
    FailureOr<StringRef> physicalGranularity =
        getVMIMaskPhysicalGranularity(resultVMIType);
    FailureOr<int64_t> lanesPerPart =
        failed(physicalGranularity)
            ? FailureOr<int64_t>(failure())
            : getMaskLanesPerPart(*physicalGranularity);
    if (failed(lanesPerPart)) {
      return rewriter.notifyMatchFailure(
          op, "create_mask requires known physical mask lanes per part");
    }
    if (!activeConstant) {
      return lowerDynamicCreateMask(op, adaptor, resultVMIType, layout,
                                    *lanesPerPart, rewriter);
    }
    auto activeAttr = dyn_cast<IntegerAttr>(activeConstant.getValue());
    if (!activeAttr) {
      return rewriter.notifyMatchFailure(
          op, "create_mask active_lanes must be an integer constant");
    }
    int64_t activeLanes = activeAttr.getInt();
    if (activeLanes < 0) {
      activeLanes = 0;
    }
    if (activeLanes > resultVMIType.getElementCount()) {
      activeLanes = resultVMIType.getElementCount();
    }
    return lowerConstantCreateMask(op, activeLanes, resultVMIType, layout,
                                   *lanesPerPart, rewriter);
  }
};
struct OneToNVMICreateGroupMaskOpPattern
    : OneToNOpConversionPattern<VMICreateGroupMaskOp> {
  using OneToNOpConversionPattern<
      VMICreateGroupMaskOp>::OneToNOpConversionPattern;
private:
  FailureOr<SmallVector<Value>> materializeGroupMaskResults(
      VMICreateGroupMaskOp op,
      ArrayRef<ConstantMaskChunkMaterialization> materializations,
      ArrayRef<Type> resultTypes, StringRef overflowDiagnostic,
      OneToNPatternRewriter &rewriter) const {
    SmallVector<Value> results;
    results.reserve(resultTypes.size());
    for (const ConstantMaskChunkMaterialization &materialization :
         materializations) {
      bool tooManyMasks = results.size() >= resultTypes.size();
      if (tooManyMasks) {
        return rewriter.notifyMatchFailure(op, overflowDiagnostic);
      }
      auto maskType = dyn_cast<MaskType>(resultTypes[results.size()]);
      if (!maskType) {
        return rewriter.notifyMatchFailure(
            op, "create_group_mask result must be mask");
      }
      FailureOr<Value> mask = materializeConstantMaskChunk(
          op.getLoc(), maskType, materialization.activeLanes, rewriter);
      if (failed(mask)) {
        return rewriter.notifyMatchFailure(
            op, "failed to materialize create_group_mask physical chunk");
      }
      results.push_back(*mask);
    }
    bool resultArityMismatch = results.size() != resultTypes.size();
    if (resultArityMismatch) {
      return rewriter.notifyMatchFailure(
          op, "create_group_mask physical result count mismatch");
    }
    return results;
  }
  LogicalResult lowerDynamicMask(
      VMICreateGroupMaskOp op, OpAdaptor adaptor, OneToNPatternRewriter& rewriter, VMIMaskType resultVMIType,
      ArrayRef<Type> resultTypes) const
  {
      FailureOr<Value> active = getSingleValue(
          op, adaptor.getActiveElemsPerGroup(), "create_group_mask active_elems_per_group must convert to one value",
          rewriter);
      if (failed(active)) {
          return failure();
      }
      FailureOr<SmallVector<Value>> results =
          materializeDynamicGroupMaskForType(op, *active, resultVMIType, resultTypes, rewriter);
      if (failed(results)) {
          return failure();
      }
      return replaceMaterializedResults(rewriter, op, std::move(results), *this->getTypeConverter());
  }
  LogicalResult lowerConstantMask(
      VMICreateGroupMaskOp op, OneToNPatternRewriter &rewriter,
      ArrayRef<Type> resultTypes) const {
    std::string reason;
    FailureOr<SmallVector<ConstantMaskChunkMaterialization>> materializations =
        computeGroupMaskMaterialization(op, &reason);
    if (failed(materializations)) {
      return rewriter.notifyMatchFailure(
          op, Twine("create_group_mask ") + reason);
    }
    FailureOr<SmallVector<Value>> results = materializeGroupMaskResults(
        op, *materializations, resultTypes,
        "create_group_mask produced too many physical masks", rewriter);
    if (failed(results)) {
      return failure();
    }
    replaceOpWithFlatConvertedValues(rewriter, op, *results,
                                     *this->getTypeConverter());
    return success();
  }
public:
    LogicalResult matchAndRewrite(
        VMICreateGroupMaskOp op, OpAdaptor adaptor, OneToNPatternRewriter& rewriter) const override
    {
        FailureOr<SmallVector<Type>> maybe_resultTypes =
            getConvertedResultTypesOrFailure(op, *this->getTypeConverter());
        bool failedResultTypeConversion = failed(maybe_resultTypes);
        if (failedResultTypeConversion) {
            return failure();
        }
        SmallVector<Type> resultTypes = std::move(*maybe_resultTypes);
        auto resultVMIType = cast<VMIMaskType>(op.getResult().getType());
        auto activeConstant = op.getActiveElemsPerGroup().getDefiningOp<arith::ConstantOp>();
        if (!activeConstant) {
            return lowerDynamicMask(op, adaptor, rewriter, resultVMIType, resultTypes);
        }
        return lowerConstantMask(op, rewriter, resultTypes);
    }
};
