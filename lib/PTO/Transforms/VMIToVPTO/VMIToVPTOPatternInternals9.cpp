// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once
//===- VMIToVPTOPatternInternals9.inc - VMIToVPTO internals -*- C++ -*-===//
//===----------------------------------------------------------------------===//

static LogicalResult verifyAssignedLoadSafety(ModuleOp module, VMILoadSafetyPolicy policy)
{
    WalkResult policyCheck = module.walk([&](ModuleOp nested) {
        Attribute recorded = nested->getAttr(kVMILayoutLoadSafetyAttr);
        if (!recorded) {
            return WalkResult::advance();
        }
        auto assigned = dyn_cast<StringAttr>(recorded);
        bool matches = assigned && assigned.getValue() == stringifyVMILoadSafetyPolicy(policy);
        if (!matches) {
            nested.emitError() << "load-safety policy differs between vmi-layout-assignment (" << recorded
                               << ") and vmi-to-vpto (\"" << stringifyVMILoadSafetyPolicy(policy)
                               << "\"); pass the same load-safety option to both passes";
            return WalkResult::interrupt();
        }
        return WalkResult::advance();
    });
    return failure(policyCheck.wasInterrupted());
}

struct VMIToVPTOPass : public mlir::pto::impl::VMIToVPTOBase<VMIToVPTOPass> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VMIToVPTOPass)

  explicit VMIToVPTOPass(const VMIToVPTOOptions &options)
      : mlir::pto::impl::VMIToVPTOBase<VMIToVPTOPass>(options) {}

  void runOnOperation() override {
    ModuleOp module = getOperation();
    // A pipeline that still passes the removed pass-local option must fail with
    // an explanation instead of silently running with the module state.  The
    // occurrence count is the only reliable "was parsed" signal: the options
    // struct's default value is copied into the pass through operator=, which
    // marks hasValue() but is not a user-given value.
    bool optionGiven = deprecatedVmiFastmath.getNumOccurrences() > 0;
    if (optionGiven) {
        module.emitError() << "-vmi-to-vpto=vmi-fastmath is no longer supported: the VMI "
                              "conversion state is pipeline-wide. Use --vmi-fastmath on the "
                              "driver, or record it with "
                              "-vmi-set-fastmath=vmi-fastmath=<bool> before the VMI passes.";
        signalPassFailure();
        return;
    }
    std::optional<VMILoadSafetyPolicy> loadSafetyPolicy = parseVMILoadSafetyPolicy(loadSafety);
    if (!loadSafetyPolicy) {
        module.emitError() << "invalid load-safety value \"" << loadSafety
                           << "\"; expected \"policy\", \"warn\" or \"error\"";
        signalPassFailure();
        return;
    }
    if (failed(verifyAssignedLoadSafety(module, *loadSafetyPolicy))) {
        signalPassFailure();
        return;
    }
    if (failed(verifyVMIToVPTOInputIR(module))) {
      signalPassFailure();
      return;
    }
    if (failed(verifySupportedVMIToVPTOOps(module, *loadSafetyPolicy))) {
        signalPassFailure();
        return;
    }

    MLIRContext *context = module.getContext();
    VMIToVPTOTypeConverter typeConverter;
    VMIPATConversionFacts facts;
    RewritePatternSet patterns(context);

    // Native patterns only adapt function/control-flow types and structural
    // pack/unpack bridges. Every semantic root is emitted by VMIPAT.
    populateVMIStructuralPatterns(typeConverter, patterns);
    populateVMIPATPatterns(typeConverter, patterns, *loadSafetyPolicy, facts);
    if (failed(applyVMIPATOneToNConversion(module, typeConverter, std::move(patterns), facts))) {
        module.emitError() << kVMIDiagResidualOpPrefix << "failed to convert all VMI ops/types to VPTO";
        signalPassFailure();
        return;
    }
    if (failed(verifyNoResidualVMIIR(module))) {
      signalPassFailure();
      return;
    }
    module.walk([](ModuleOp nested) { nested->removeAttr(kVMILayoutLoadSafetyAttr); });
  }
};
