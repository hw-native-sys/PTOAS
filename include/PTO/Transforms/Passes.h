// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

//===- Passes.h - Pass Entrypoints ------------------------------*- C++ -*-===//
//===----------------------------------------------------------------------===//
//
// Pass factory declarations for PTO transform pipelines.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_PTO_TRANSFORMS_PASSES_H
#define MLIR_DIALECT_PTO_TRANSFORMS_PASSES_H

#include <string>
#include <vector>

#include "PTO/IR/PTO.h"
#include "PTO/IR/PTODialect.h"
#include "PTO/Transforms/CVVF.h"
#include "PTO/Transforms/TileLibService.h"
#include "PTO/Transforms/VPTOBridgeWhitelist.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringRef.h"

namespace mlir {
namespace pto {

#define GEN_PASS_DECL
#include "PTO/Transforms/Passes.h.inc"

std::unique_ptr<Pass> createLoweringSyncToPipePass();
std::unique_ptr<Pass> createPTOAssignDefaultFrontendPipeIdPass();
std::unique_ptr<Pass> createPTOLowerFrontendPipeOpsPass();
std::unique_ptr<Pass> createPTOInferValidatePipeInitPass();
std::unique_ptr<Pass> createPTOResolveReservedBuffersPass();
std::unique_ptr<Pass> createPTOWrapFunctionsInSectionsPass();
std::unique_ptr<Pass> createPTONormalizeUncoveredTileSectionsPass();
std::unique_ptr<Pass> createPTOValidatePhysicalSectionBoundariesPass();
std::unique_ptr<Pass> createPTOMaterializeTileOpSectionsPass();
/// Erase the value-only `pto.assume_divisible` fact op after its last analysis
/// consumer. See PTOEraseAssumeDivisible.cpp for the pipeline placement.
std::unique_ptr<Pass> createPTOEraseAssumeDivisiblePass();
std::unique_ptr<Pass> createVPTOSplitCVModulePass();
std::unique_ptr<Pass> createVPTONormalizeContainerPass();
std::unique_ptr<Pass> createVPTOPack4StoreMaskNormalizePass();
std::unique_ptr<Pass> createVPTOResolveBridgeInstancesPass();
std::unique_ptr<Pass> createVPTOBridgeCallLoweringPass();
std::unique_ptr<Pass> createPTOLowerBridgeOpsPass(llvm::StringRef policyPath = "");
std::unique_ptr<Pass>
createVPTOPrintDTDataABIPass(llvm::StringRef mode = "implicit");
std::unique_ptr<Pass> createVPTOBridgeWrapperGenPass();
/// Pipe family typed lowering, used by the bridge routing pass.
LogicalResult lowerPipeFamilyOps(mlir::func::FuncOp func,
                                 const BridgeRoutePolicy &policy);
std::unique_ptr<Pass> createPTOVerifyTFreePass();
std::unique_ptr<Pass> createPTOVerifyA5MxScaleContractPass();

// Creates a pass for ...
std::unique_ptr<Pass> createPTOInsertSyncPass(bool deduplicateSlotEvents = true, bool inspectHelperBodies = false);
std::unique_ptr<Pass> createPTOInjectBarrierAllSyncPass();
std::unique_ptr<Pass>
createPTOBufidSyncPass(const PTOBufidSyncOptions &options = {}, bool inspectHelperBodies = false);

// Default arch is A3 unless overridden by callers.
std::unique_ptr<Pass> createEmitPTOManualPass();
// Explicitly select target arch for codegen.
std::unique_ptr<Pass> createEmitPTOManualPass(PTOArch arch);

std::unique_ptr<Pass> createPTOLowerGenericOpsPass();

// Operation-family support for PTODSL's early EmitC diagnostic. This is not
// complete operand/type legality checking; conversion still validates those.
std::vector<std::string> getPTOGenericLoweringOperationNames(MLIRContext* context);
std::vector<std::string> getEmitCSupportedOperationNames(MLIRContext *context);

/// Create a pass to infer, propagate, and add memory scope information to
/// PTO Ops.
std::unique_ptr<Pass> createInferPTOMemScopePass();

std::unique_ptr<Pass>
createPlanMemoryModernPass(const PlanMemoryOptions &options = {});
std::unique_ptr<Pass> createPTORemoveRedundantBarrierPass();
std::unique_ptr<Pass> createPTORematerializeFixpipeVectorQuantPass();
std::unique_ptr<Pass>
createPTOMaterializeImplicitTmpPass(bool requireExplicitTmp = false,
                                    bool materializeA5IndexPlaceholder = true);
std::unique_ptr<Pass> createPTOMaterializeTileIfResultsPass();
std::unique_ptr<Pass> createPTOResolveBufferSelectPass();
std::unique_ptr<Pass> createInferPTOLayoutPass();
std::unique_ptr<Pass> createPTOA5NormalizeTMovPass();
std::unique_ptr<Pass> createPTORemoveIdentityTMovPass();
std::unique_ptr<Pass> createPreFusionAnalysisPass();
std::unique_ptr<Pass> createPrintPreFusionAnalysisPass();
std::unique_ptr<Pass> createFusionPlanPass();
std::unique_ptr<Pass> createFusionPlanPass(const FusionPlanOptions& options);
std::unique_ptr<Pass> createOpSchedulingPass();
std::unique_ptr<Pass> createPTOMarkLastUsePass();
std::unique_ptr<Pass> createPTOFusionRegionGenPass();

std::unique_ptr<Pass> createPTOUnrollLoopsPass();
/// Promote a function-local vreg array whose every element access has a
/// compile-time constant index to individual SSA values.
std::unique_ptr<Pass> createVMIVRegArraySROAPass();
/// Backward-compatible alias of createPTOUnrollLoopsPass().
std::unique_ptr<Pass> createPTOUnrollSIMTForPass();
std::unique_ptr<Pass> createPTOConvertSCFToCFWithLoopHintsPass();
std::unique_ptr<Pass> createPTOPromotePersistentFragmentLoopsPass();
std::unique_ptr<Pass> createPTONarrowVPTOLoopCountersPass();
std::unique_ptr<Pass> createPTOAnalyzeSIMTPersistentFragmentPass();
std::unique_ptr<Pass> createPTOMaterializeSIMTPersistentFragmentPass();
std::unique_ptr<Pass> createPTOOutlineSIMTSectionsPass();
std::unique_ptr<Pass> createPTOInferVPTOVecScopePass();
std::unique_ptr<Pass> createPTOInsertVecScopeMemBarPass();
std::unique_ptr<Pass> createPTOInsertVecScopeMemBarAllPass();
std::unique_ptr<Pass> createVPTOExpandWrapperOpsPass();
std::unique_ptr<Pass> createVPTOSoftPostUpdatePass();
std::unique_ptr<Pass> createVPTOGuardedLICMPass();
std::unique_ptr<Pass> createPTOPrintAddressAnalysisPass();
std::unique_ptr<Pass> createPTOVPTOPtrBoundaryPass();
std::unique_ptr<Pass> createPTOLowLevelLoopFusionPass(const PTOLowLevelLoopFusionOptions& options = {});
std::unique_ptr<Pass> createPTOFusionPredicateElisionPass();
std::unique_ptr<Pass> createPTOFusionLoadStoreElisionPass();
std::unique_ptr<Pass> createPTOVexpdifFusionPass();
std::unique_ptr<Pass> createPTOUnrollAfterLoopFusionPass();
std::unique_ptr<Pass> createPTOFlattenFusionRegionPass();
std::unique_ptr<Pass> createVPTOPtrNormalizePass();
std::unique_ptr<Pass> createVPTOPtrCastCleanupPass();
std::unique_ptr<Pass> createVPTOCombineReductionsPass();
std::unique_ptr<Pass> createVPTOOptimizeCtrlStatePass();
std::unique_ptr<Pass> createVPTOOptimizeVcvtPass();
std::unique_ptr<Pass> createVPTOMaskSimplifyPass();
std::unique_ptr<Pass>
createVPTOSchedulerPass(const VPTOSchedulerOptions &options = {});
LogicalResult validateVPTOAuthoringIR(ModuleOp module,
                                      llvm::raw_ostream *diagOS = nullptr);
LogicalResult validateVPTOEmissionIR(ModuleOp module,
                                     llvm::raw_ostream *diagOS = nullptr);
std::unique_ptr<Pass> createPTOValidateVPTOIRPass();
std::unique_ptr<Pass> createPTOValidateVPTOEmissionIRPass();
LogicalResult validateVMIProducerBoundaryIR(ModuleOp module, llvm::raw_ostream* diagOS = nullptr);
LogicalResult validateVMILayoutAssignedIR(ModuleOp module,
                                          llvm::raw_ostream *diagOS = nullptr,
                                          bool verifyHelperSupports = true);
std::unique_ptr<Pass> createPTOValidateVMIIRPass();
std::unique_ptr<Pass> createPTOValidateVMILayoutIRPass();
std::unique_ptr<Pass> createVMISetFastmathStatePass();
std::unique_ptr<Pass> createVMIPreAssignmentCombinePass();
std::unique_ptr<Pass> createVMIPromoteByteGatherToVselrPass();
std::unique_ptr<Pass> createVMIMaskGranularityAssignmentPass();
std::unique_ptr<Pass> createVMILayoutRematerializeWeakProducersPass();
std::unique_ptr<Pass> createVMILayoutAssignmentPass();
std::unique_ptr<Pass> createVMILayoutAssignmentPass(const VMILayoutAssignmentOptions& options);
std::unique_ptr<Pass> createVMILayoutRematerializePass();
std::unique_ptr<Pass> createVMILayoutSinkMaterializationPass();
std::unique_ptr<Pass> createVMILegalizeArithSelectPass();
std::unique_ptr<Pass> createVMILowerUnifiedToLegacyPass();
std::unique_ptr<Pass> createVMINormalizeSignlessIntToUnsignedPass();
std::unique_ptr<Pass> createVMIToVPTOPass();
std::unique_ptr<Pass> createVMIToVPTOPass(const VMIToVPTOOptions& options);
std::unique_ptr<Pass> createVPTOStatefulStreamFusionPass();
std::unique_ptr<Pass> createPTOExpandSoftLibPass();
std::unique_ptr<Pass> createInsertTemplateAttributesPass();
std::unique_ptr<Pass> createExpandTileOpPass();
std::unique_ptr<Pass> createFoldTileBufIntrinsicsPass();
std::unique_ptr<Pass> createFoldTileBufIntrinsicsPass(llvm::StringRef foldMode);
std::unique_ptr<Pass> createPTOCanonicalizeIRPass();
std::unique_ptr<Pass> createPTOArithRangeOptimizePass();
std::unique_ptr<Pass> createLowerPTOToUBufOpsPass();
std::unique_ptr<Pass> createLowerPTOTensorDumpPass();
std::unique_ptr<Pass>
createPTOInlineLibCallPass(const PTOInlineLibCallOptions &options = {});
std::unique_ptr<Pass> createPTOInlineBackendHelpersPass(
    const PTOInlineBackendHelpersOptions &options = {});

//===----------------------------------------------------------------------===//
// Registration
//===----------------------------------------------------------------------===//

/// G3: device-id legality. `bufidCapacity` is K, the number of buffer ids the
/// arch exposes: 0 on A3, 32 on A5. `injectFault` names a synthetic fault to
/// append to the gate's own record list, so that the gate can be shown to catch
/// a class the IR cannot express -- an event id outside [0, 8) is
/// unrepresentable, because `pto.set_flag` spells its id as an
/// EVENT_ID0..EVENT_ID7 enum. Empty in normal use.
std::unique_ptr<Pass> createPTOCheckSyncIdsPass(unsigned bufidCapacity = 0, llvm::StringRef injectFault = "");

/// G2: assert no two overlapping intervals share a sync id.
std::unique_ptr<Pass> createPTOCheckSyncInterferencePass(llvm::StringRef injectFault = "");

/// G1-self: assert every dependence the front end reports is ordered by emitted
/// sync. `maxViolations` caps the per-function detail lines; 0 prints all.
std::unique_ptr<Pass> createPTOCheckSyncSelfCoveragePass(unsigned maxViolations = 8, bool inspectHelperBodies = false);

/// G1: dump the happens-before edges this run's emitted sync induces, as the
/// reference profile a later run is compared against.
std::unique_ptr<Pass> createPTODumpSyncCoveragePass();

/// G1: assert this run establishes every ordering recorded in `referenceFile`.
std::unique_ptr<Pass> createPTOCheckSyncCoveragePass(llvm::StringRef referenceFile);

/// G4: dump this run's kernel-body sync-op counts, one line per function.
std::unique_ptr<Pass> createPTODumpSyncCountsPass();

/// G4: assert this run's counts do not regress against `referenceFile`.
std::unique_ptr<Pass> createPTOCheckSyncCountFloorPass(llvm::StringRef referenceFile);

std::unique_ptr<Pass> createPTODumpSyncExtractPass();

/// The unified allocator: event ids, buffer ids and barriers as three resource
/// classes over one interval-colouring problem. `bufidCapacity` is K, the
/// number of buffer ids the arch exposes -- 0 on A3, 32 on A5 -- and it is the
/// only arch input.
std::unique_ptr<Pass> createPTOUnifiedSyncPass(
    unsigned bufidCapacity = 0, bool debugEnabled = false, llvm::StringRef forceMechanism = "",
    bool checkAddrReuse = false, bool inspectHelperBodies = false);

#undef GEN_PASS_DECL
#define GEN_PASS_REGISTRATION
#include "PTO/Transforms/Passes.h.inc"

} // namespace pto
} // namespace mlir

#endif // MLIR_DIALECT_PTO_TRANSFORMS_PASSES_H
