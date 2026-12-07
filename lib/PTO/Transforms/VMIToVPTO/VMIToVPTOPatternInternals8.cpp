// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once
//===- VMIToVPTOPatternInternals8.inc - VMIToVPTO internals -*- C++ -*-===//
//===----------------------------------------------------------------------===//

// Generated write-only graphs own their shape and address selection. Read
// graphs must still carry a generated read-envelope or exact masked-read
// contract; the generated catalog is the only lowering source.
static bool hasOnlyWriteMemoryEffects(Operation* op)
{
    auto interface = dyn_cast<MemoryEffectOpInterface>(op);
    if (!interface) {
        return false;
    }
    SmallVector<MemoryEffects::EffectInstance> effects;
    interface.getEffects(effects);
    return !effects.empty() &&
           llvm::all_of(effects, [](const auto& effect) { return isa<MemoryEffects::Write>(effect.getEffect()); });
}

// Root optimization traits and the generated lowering contract are independent.
// Older semantic roots intentionally retain conservative effects. Admit their
// dataflow fragments only after checking every physical node, never from cost
// roles (which are not a proof of memory effects).
static bool hasMemoryEffectFreeVMIPATFragment(const VMIPATPattern& pattern)
{
    return isVMIPATMemoryEffectFree(pattern.id);
}

struct GeneratedReadMatch {
    bool eligible = false;
    bool signatureMatches = false;
    std::string unsafeReason;
};

static GeneratedReadMatch matchGeneratedRead(
    Operation* op, StringRef root, IntegerAttr selected, bool pure, bool writeOnly, VMILoadSafetyPolicy loadSafety)
{
    GeneratedReadMatch match;
    SmallVector<const VMIPATPattern*> candidates;
    if (selected) {
        if (auto* chosen = findVMIPATPattern(static_cast<uint32_t>(selected.getInt()))) {
            candidates.push_back(chosen);
        }
    } else {
        candidates = getVMIPATCandidates(op, root);
    }
    for (const VMIPATPattern* pattern : candidates) {
        if (selected && selected.getInt() != pattern->id) {
            continue;
        }
        if (!matchesVMIPATPattern(op, *pattern)) {
            continue;
        }
        bool completeContract = pure || (writeOnly && pattern->memoryReads == 0) ||
                                hasVMIPATMaskedReadContract(*pattern) ||
                                hasNativeReadEnvelope(pattern->operandConditions) ||
                                hasMemoryEffectFreeVMIPATFragment(*pattern);
        match.signatureMatches = true;
        if (completeContract) {
            // Diagnose before conversion can retry this root or replace its address
            // operands. Use the same generated read contract as the matcher.
            PTOReadEnvelopeProof proof = getVMIPATReadSafety(op, pattern->operandConditions, loadSafety);
            if (isVMIPATReadEligible(proof.status, loadSafety)) {
                match.eligible = true;
                return match;
            }
            if (match.unsafeReason.empty()) {
                match.unsafeReason = proof.reason;
            }
        }
    }
    return match;
}

static WalkResult verifySupportedVMIToVPTOOp(Operation* op, VMILoadSafetyPolicy loadSafety)
{
    // A dialect operation can serve both logical and physical stages (for
    // example unspecified_value). Catalog ownership applies only to VMI ports;
    // already physical operations need no VMI lowering contract.
    if (llvm::none_of(op->getOperandTypes(), isVMIType) && llvm::none_of(op->getResultTypes(), isVMIType)) {
        return WalkResult::advance();
    }
    // Read graphs declare a byte envelope or a generated mask contract.
    // The generator checks purity and every physical read's mask: either the
    // unchanged root mask (native gather behavior), or an exact live-lane bound.
    // A root-mask contract does not claim that padding bits are inactive.
    // Only width-changing integer vcvt has a direct physical graph.
    if (auto cvt = dyn_cast<VMICvtOp>(op); cvt && op->getNumOperands() == 2) {
        auto source = cast<VMIVRegType>(cvt.getSource().getType());
        auto result = cast<VMIVRegType>(cvt.getResult().getType());
        if (!isDirectIntegerVcvtWidthChange(source.getElementType(), result.getElementType())) {
            op->emitError() << "masked pto.vmi.vcvt must be expanded by "
                               "-vmi-lower-unified-to-legacy before VMI-to-VPTO conversion "
                               "(issue #1671)";
            return WalkResult::interrupt();
        }
    }
    StringRef root = op->getName().getStringRef();
    // Catalog ownership is unconditional: missing generated graphs fail closed.
    bool ownedRoot = isVMIPATOwnedRoot(root);
    bool pure = isMemoryEffectFree(op);
    bool writeOnly = hasOnlyWriteMemoryEffects(op);
    auto selected = op->getAttrOfType<IntegerAttr>(kVMIPATSelectionAttr);
    if (op->hasAttr(kVMIPATSelectionAttr) && (!selected || !selected.getType().isSignlessInteger(32))) {
        op->emitError("invalid VMIPAT selected implementation attribute");
        return WalkResult::interrupt();
    }
    auto match = matchGeneratedRead(op, root, selected, pure, writeOnly, loadSafety);
    if (match.eligible) {
        return WalkResult::advance();
    }
    if (!match.unsafeReason.empty()) {
        op->emitError("VMI generated physical read is not proven safe: ") << match.unsafeReason;
        return WalkResult::interrupt();
    }
    // A selected ID that does not match the concrete signature is stale even if
    // another generated implementation exists. Do not fall through to it.
    if (selected && !match.signatureMatches) {
        op->emitError("selected VMIPAT implementation no longer matches the "
                      "concrete signature");
        return WalkResult::interrupt();
    }
    // Conservative compute roots have no effect interface. Keep the existing
    // read-contract diagnostic for roots that explicitly declare memory effects.
    if (ownedRoot && (pure || writeOnly || (!match.signatureMatches && !isa<MemoryEffectOpInterface>(op)))) {
        op->emitError("VMI-UNSUPPORTED: no generated VMIPAT graph matches the signature");
        return WalkResult::interrupt();
    }
    // A fully owned read root must be generated end to end. There is no native
    // read contract or emitter to fall through to after retirement; accepting
    // the op here would defer the failure to residual conversion and make the
    // OWNED flag cosmetic.
    if (ownedRoot) {
        op->emitError("VMI-UNSUPPORTED: no complete generated VMIPAT read graph "
                      "matches the signature");
        return WalkResult::interrupt();
    }
    return WalkResult::advance();
}

// Generated-catalog preflight. Every semantic root is owned, so there is no
// per-op support dispatch: an owned root either matches a complete generated
// graph or fails closed here.
LogicalResult verifySupportedVMIToVPTOOps(ModuleOp module, VMILoadSafetyPolicy loadSafety)
{
    WalkResult result = module.walk([&](Operation* op) { return verifySupportedVMIToVPTOOp(op, loadSafety); });
    return failure(result.wasInterrupted());
}
