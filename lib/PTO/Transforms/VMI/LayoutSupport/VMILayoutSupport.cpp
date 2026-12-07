// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

//===- VMILayoutSupport.cpp - VMI layout support queries --------------===//
//===----------------------------------------------------------------------===//
//
// This file is the central generated-catalog source for VMI layout support
// queries.  It holds shared query implementations and the textual include
// units that keep candidate-enumerating queries under the source-size gate.
// Layout facts
// themselves come from the generated VMIPAT catalog; do not add handwritten
// relation tables here.

#include "PTO/Transforms/VMILayoutSupport.h"
#include "PTO/Transforms/VMILayoutConflictSolver.h"
#include "PTO/Transforms/VMILayoutCostModel.h"

#include "PTO/Analysis/PTOAddressAnalysis.h"
#include "PTO/IR/PTOTypeUtils.h"
#include "PTO/IR/VMIUtils.h"
#include "PTO/IR/VPTOMemoryDist.h"
#include "PTO/Support/CodeConstants.h"
#include "PTO/Transforms/VMIPATPatterns.h"
#include "mlir/AsmParser/AsmParser.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/Twine.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <map>
#include <set>
#include <tuple>

namespace mlir {
namespace pto {

namespace {

template <typename ResultT>
static ResultT failWithReason(std::string* reason, const Twine& message)
{
    if (reason) {
        *reason = message.str();
    }
    return failure();
}

} // namespace

//===----------------------------------------------------------------------===//
// Query implementations
//===----------------------------------------------------------------------===//

static std::pair<int64_t, int64_t> getCastElementBits(VMIVRegType sourceType, VMIVRegType resultType)
{
    unsigned sourceBits = pto::getPTOStorageElemBitWidth(sourceType.getElementType());
    unsigned resultBits = pto::getPTOStorageElemBitWidth(resultType.getElementType());
    return std::pair<int64_t, int64_t>(sourceBits, resultBits);
}

static auto buildConversionIndex()
{
    using Key = std::tuple<std::string, uint32_t, uint32_t>;
    std::map<Key, SmallVector<const VMIPATPattern*>> entries;
    const StringRef roots[] = {
        "pto.vmi.ensure_layout", "pto.vmi.ensure_mask_layout", "pto.vmi.ensure_mask_granularity"};
    for (StringRef name : roots) {
        for (const VMIPATPattern* pattern : getVMIPATPatternsForRoot(name)) {
            if (pattern->sourceTypes.size() == 1 && pattern->resultTypes.size() == 1) {
                Key key{name.str(), pattern->sourceTypes.front(), pattern->resultTypes.front()};
                entries[key].push_back(pattern);
            }
        }
    }
    return entries;
}

/// Find the generated VMIPAT graph for one concrete mask signature.  The
/// generated catalog is the only legal-domain source for the ensure-mask
/// roots: a pair is supported exactly when its fully assigned type signature
/// was registered.
static FailureOr<const VMIPATPattern*> findUniqueVMIPATConversion(StringRef root, Type sourceType, Type resultType)
{
    static const auto index = buildConversionIndex();
    auto source = identifyVMIPATPort(sourceType);
    auto result = identifyVMIPATPort(resultType);
    if (!source || !result) {
        return nullptr;
    }
    auto found = index.find({root.str(), *source, *result});
    if (found == index.end()) {
        return nullptr;
    }
    if (found->second.size() > 1) {
        emitError(UnknownLoc::get(sourceType.getContext())) << "ambiguous VMIPAT lowering for " << root;
        return failure();
    }
    return found->second.front();
}

FailureOr<const VMIPATPattern*> findVMIPATMaskConversionPattern(
    StringRef root, VMIMaskType sourceType, VMIMaskType resultType)
{
    if (!sourceType || !resultType || sourceType.getContext() != resultType.getContext() ||
        !sourceType.getLayoutAttr() || !resultType.getLayoutAttr() || sourceType.getElementCount() <= 0 ||
        sourceType.getElementCount() != resultType.getElementCount() ||
        !VMIMaskType::isConcreteGranularity(sourceType.getGranularity()) ||
        !VMIMaskType::isConcreteGranularity(resultType.getGranularity())) {
        return nullptr;
    }
    bool layoutRoot = root == "pto.vmi.ensure_mask_layout";
    bool incompatibleRoot = !layoutRoot && root != "pto.vmi.ensure_mask_granularity";
    bool incompatibleGranularity = layoutRoot && sourceType.getGranularity() != resultType.getGranularity();
    if (incompatibleRoot || incompatibleGranularity) {
        return nullptr;
    }
    return findUniqueVMIPATConversion(root, sourceType, resultType);
}

FailureOr<const VMIPATPattern*> findVMIPATDataConversionPattern(VMIVRegType sourceType, VMIVRegType resultType)
{
    bool incompatibleTypes = !sourceType || !resultType || !sourceType.getLayoutAttr() || !resultType.getLayoutAttr() ||
                             sourceType.getContext() != resultType.getContext() ||
                             sourceType.getElementCount() != resultType.getElementCount() ||
                             sourceType.getElementType() != resultType.getElementType();
    if (incompatibleTypes) {
        return nullptr;
    }
    return findUniqueVMIPATConversion("pto.vmi.ensure_layout", sourceType, resultType);
}

FailureOr<VMIEnsureLayoutFact> VMILayoutSupport::getEnsureLayoutFact(
    VMIVRegType sourceType, VMIVRegType resultType, std::string* reason) const
{
    VMILayoutAttr sourceLayout = sourceType.getLayoutAttr();
    VMILayoutAttr resultLayout = resultType.getLayoutAttr();
    auto selected = findVMIPATDataConversionPattern(sourceType, resultType);
    if (failed(selected)) {
        return failWithReason<FailureOr<VMIEnsureLayoutFact>>(reason, "invalid enabled generated ensure_layout graph");
    }
    if (*selected) {
        return VMIEnsureLayoutFact{sourceLayout, resultLayout, *selected};
    }
    return failWithReason<FailureOr<VMIEnsureLayoutFact>>(
        reason, "source/result types have no generated ensure_layout graph");
}

FailureOr<VMIEnsureMaskLayoutFact> VMILayoutSupport::getEnsureMaskLayoutFact(
    VMIMaskType sourceType, VMIMaskType resultType, std::string* reason) const
{
    auto pattern = findVMIPATMaskConversionPattern("pto.vmi.ensure_mask_layout", sourceType, resultType);
    if (failed(pattern)) {
        return failWithReason<FailureOr<VMIEnsureMaskLayoutFact>>(
            reason, "generated ensure_mask_layout graph cannot be priced");
    }
    if (!*pattern) {
        return failWithReason<FailureOr<VMIEnsureMaskLayoutFact>>(
            reason, "source/result mask types have no generated ensure_mask_layout graph");
    }
    return VMIEnsureMaskLayoutFact{sourceType.getLayoutAttr(), resultType.getLayoutAttr(), sourceType == resultType};
}

// Candidate-enumerating cast queries.
#include "VMILayoutSupportSolverQueries.inc"

} // namespace pto
} // namespace mlir
