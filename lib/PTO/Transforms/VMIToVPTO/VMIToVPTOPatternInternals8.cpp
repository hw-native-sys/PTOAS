// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under
// the terms and conditions of CANN Open Software License Agreement Version 2.0
// (the "License"). Please refer to the License for details. You may not use
// this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
// AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
// FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
// for the full text of the License.

#pragma once
//===- VMIToVPTOPatternInternals8.inc - VMIToVPTO internals -*- C++ -*-===//
//===----------------------------------------------------------------------===//

// Generated write-only graphs own their shape and address selection. Read
// graphs must still carry a generated read-envelope or exact masked-read
// contract; the generated catalog is the only lowering source.
static bool hasOnlyWriteMemoryEffects(Operation *op) {
  auto interface = dyn_cast<MemoryEffectOpInterface>(op);
  if (!interface) {
    return false;
  }
  SmallVector<MemoryEffects::EffectInstance> effects;
  interface.getEffects(effects);
  return !effects.empty() && llvm::all_of(effects, [](const auto &effect) {
    return isa<MemoryEffects::Write>(effect.getEffect());
  });
}

// Root optimization traits and the generated lowering contract are independent.
// Older semantic roots intentionally retain conservative effects. Admit their
// dataflow fragments only after checking every physical node, never from cost
// roles (which are not a proof of memory effects).
static bool hasMemoryEffectFreeVMIPATFragment(const VMIPATPattern &pattern,
                                             MLIRContext *context) {
  auto text = getVMIPATFragmentText(pattern);
  if (!text) {
    llvm::consumeError(text.takeError());
    return false;
  }
  auto module = parseSourceString<ModuleOp>(
      *text, ParserConfig(context, /*verifyAfterParse=*/false));
  if (!module) {
    return false;
  }
  auto functions = module->getOps<func::FuncOp>();
  auto it = functions.begin();
  if (it == functions.end()) {
    return false;
  }
  func::FuncOp function = *it++;
  if (it != functions.end() || !function.getBody().hasOneBlock() ||
      !isa<func::ReturnOp>(function.getBody().front().getTerminator())) {
    return false;
  }
  return llvm::all_of(function.getBody().front().without_terminator(),
                      [](Operation &node) {
    // VSQZ writes the implicit SQZN register but does not access ordinary
    // memory. Keep it non-pure for scheduling/CSE while allowing a generated
    // register-compress fragment through this memory-safety preflight.
    bool isSqznOnlyEffect = isa<VsqzOp>(node);
    return node.getNumRegions() == 0 &&
           (isMemoryEffectFree(&node) || isSqznOnlyEffect);
  });
}

static WalkResult verifySupportedVMIToVPTOOp(Operation *op, VMILoadSafetyPolicy loadSafety) {
  // A dialect operation can serve both logical and physical stages (for
  // example unspecified_value). Catalog ownership applies only to VMI ports;
  // already physical operations need no VMI lowering contract.
  if (llvm::none_of(op->getOperandTypes(), isVMIType) &&
      llvm::none_of(op->getResultTypes(), isVMIType)) {
    return WalkResult::advance();
  }
  // Read graphs declare a byte envelope or a generated mask contract.
  // The generator checks purity and every physical read's mask: either the
  // unchanged root mask (native gather behavior), or an exact live-lane bound.
  // A root-mask contract does not claim that padding bits are inactive.
  // Unified masked casts must be normalized before OneToN changes their
  // operands. They are not catalog roots, so the ownership check below cannot
  // diagnose them; otherwise the error surfaces on an incidental mask pack.
  if (isa<VMICvtOp>(op) && op->getNumOperands() == 2) {
    op->emitError()
        << "masked pto.vmi.vcvt must be expanded by "
           "-vmi-lower-unified-to-legacy before VMI-to-VPTO conversion "
           "(issue #1671)";
    return WalkResult::interrupt();
  }
  StringRef root = op->getName().getStringRef();
  // Catalog ownership is unconditional: missing generated graphs fail closed.
  bool ownedRoot = isVMIPATOwnedRoot(root);
  bool pure = isMemoryEffectFree(op);
  bool writeOnly = hasOnlyWriteMemoryEffects(op);
  auto selected = op->getAttrOfType<StringAttr>(kVMIPATSelectionAttr);
  if (op->hasAttr(kVMIPATSelectionAttr) && !selected) {
    op->emitError("invalid VMIPAT selected implementation attribute");
    return WalkResult::interrupt();
  }
  bool selectedSignatureMatches = false;
  std::string unsafeReadReason;
  for (const VMIPATPattern *pattern : getVMIPATPatternsForRoot(root)) {
    if (selected && selected.getValue() != pattern->id) {
      continue;
    }
    if (!matchesVMIPATPattern(op, *pattern)) {
      continue;
    }
    bool completeContract =
        pure || (writeOnly && pattern->memoryReads == 0) ||
        hasVMIPATMaskedReadContract(*pattern) ||
        StringRef(pattern->operandConditions).contains("=read_envelope:") ||
        hasMemoryEffectFreeVMIPATFragment(*pattern, op->getContext());
    selectedSignatureMatches = true;
    if (completeContract) {
      // Diagnose before conversion can retry this root or replace its address
      // operands. Use the same generated read contract as the matcher.
      PTOReadEnvelopeProof proof =
          getVMIPATReadSafety(op, pattern->operandConditions, loadSafety);
      if (isVMIPATReadEligible(proof.status, loadSafety)) {
        return WalkResult::advance();
      }
      if (unsafeReadReason.empty()) {
        unsafeReadReason = proof.reason;
      }
    }
  }
  if (!unsafeReadReason.empty()) {
    op->emitError("VMI generated physical read is not proven safe: ")
        << unsafeReadReason;
    return WalkResult::interrupt();
  }
  // A selected ID that does not match the concrete signature is stale even if
  // another generated implementation exists. Do not fall through to it.
  if (selected && !selectedSignatureMatches) {
    op->emitError("selected VMIPAT implementation no longer matches the "
                  "concrete signature");
    return WalkResult::interrupt();
  }
  // Conservative compute roots have no effect interface. Keep the existing
  // read-contract diagnostic for roots that explicitly declare memory effects.
  if (ownedRoot && (pure || writeOnly ||
                    (!selectedSignatureMatches &&
                     !isa<MemoryEffectOpInterface>(op)))) {
    op->emitError(
        "VMI-UNSUPPORTED: no generated VMIPAT graph matches the signature");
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
LogicalResult verifySupportedVMIToVPTOOps(ModuleOp module, VMILoadSafetyPolicy loadSafety) {
  WalkResult result =
      module.walk([&](Operation *op) { return verifySupportedVMIToVPTOOp(op, loadSafety); });
  return failure(result.wasInterrupted());
}
