// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

//===- VMILoadSafety.h - VMI generated physical read policy ----*- C++ -*-===//
//
// One policy is shared by the two passes that decide which generated VMIPAT
// graph performs a VMI read: vmi-layout-assignment enumerates relations, and
// vmi-to-vpto validates and emits the recorded selection.  If enumeration and
// lowering use different policies, the solver can record a cheap graph that
// lowering rejects, or lowering can accept a statically out-of-bounds graph
// that enumeration already knew was illegal.
//
// Policy semantics:
//   Policy (default): Proven and Unknown are eligible.  Unknown is reported
//                     as a remark after a graph is selected.
//   Warn:             Proven and Unknown are eligible.  Unknown is reported
//                     as a warning.
//   Error:            only Proven is eligible.
// Disproven is ineligible under every policy: a statically known out-of-bounds
// read is never a legal lowerable graph.  An ineligible recorded selection is
// a hard error; it is never replaced by a different implementation.
//
// Direct users of the MLIR passes must set this option on both passes, for
// example:
//
//   pto-test-opt input.pto \
//     -vmi-layout-assignment=load-safety=error \
//     -vmi-to-vpto=load-safety=error
//
// The ptoas driver exposes the same policy as --vmi-load-safety and applies it
// to both passes. Assignment records its policy on the module; lowering rejects
// a different policy before rewriting and removes the record after success.
//
//===----------------------------------------------------------------------===//

#ifndef PTO_TRANSFORMS_VMILOADSAFETY_H
#define PTO_TRANSFORMS_VMILOADSAFETY_H

#include "PTO/Analysis/PTOAddressAnalysis.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/ErrorHandling.h"

#include <optional>

namespace mlir::pto {

// Transient pass handoff on the assigned module and its nested modules.
// Nested records allow a subsequent pipeline to lower an inner module alone.
inline constexpr llvm::StringLiteral kVMILayoutLoadSafetyAttr = "pto.vmi.layout_load_safety";

enum class VMILoadSafetyPolicy { Policy, Warn, Error };

inline std::optional<VMILoadSafetyPolicy> parseVMILoadSafetyPolicy(llvm::StringRef value)
{
    if (value == "policy") {
        return VMILoadSafetyPolicy::Policy;
    }
    if (value == "warn") {
        return VMILoadSafetyPolicy::Warn;
    }
    if (value == "error") {
        return VMILoadSafetyPolicy::Error;
    }
    return std::nullopt;
}

inline llvm::StringRef stringifyVMILoadSafetyPolicy(VMILoadSafetyPolicy policy)
{
    switch (policy) {
        case VMILoadSafetyPolicy::Policy:
            return "policy";
        case VMILoadSafetyPolicy::Warn:
            return "warn";
        case VMILoadSafetyPolicy::Error:
            return "error";
    }
    llvm_unreachable("unknown VMILoadSafetyPolicy");
}

/// Whether a generated read contract may be selected under \p policy.
/// Disproven is always ineligible.  Unknown is eligible only when the policy
/// still permits an unproven full-chunk read; Error requires Proven.  This is
/// the single predicate used by relation enumeration, pre-selection filtering,
/// and recorded-selection validation.
inline bool isVMIPATReadEligible(PTOReadEnvelopeStatus status, VMILoadSafetyPolicy policy)
{
    if (status == PTOReadEnvelopeStatus::Disproven) {
        return false;
    }
    if (status == PTOReadEnvelopeStatus::Proven) {
        return true;
    }
    return policy != VMILoadSafetyPolicy::Error;
}

} // namespace mlir::pto

#endif // PTO_TRANSFORMS_VMILOADSAFETY_H
