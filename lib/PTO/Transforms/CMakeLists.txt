# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set(_ptoas_transforms_private_link_libs)
if(TARGET vfsim::native_core)
  list(APPEND _ptoas_transforms_private_link_libs
    $<BUILD_INTERFACE:vfsim::native_core>)
endif()
if(TARGET vfsim::ir_planner)
  list(APPEND _ptoas_transforms_private_link_libs
    $<BUILD_INTERFACE:vfsim::ir_planner>)
endif()

# VMIToVPTO lowering internals are textual include units of VMIToVPTO.cpp.
# They are listed here so LLVM per-directory source check is satisfied and
# marked HEADER_FILE_ONLY so they are not compiled as separate translation
# units (VMIToVPTO.cpp includes them inside its own anonymous namespace).
set(_ptoas_vmi_split_units
  VMIToVPTO/VMIToVPTOConversionInternals.cpp
  VMIToVPTO/VMIToVPTOMaskInternals.cpp
  VMIToVPTO/VMIToVPTOPatternInternals7.cpp
  VMIToVPTO/VMIToVPTOPatternInternals8.cpp
  VMIToVPTO/VMIToVPTOPatternInternals9.cpp
  VMIToVPTO/VMIPATConversionFacts.cpp
  VMIToVPTO/VMIPATConversionPatterns.cpp
)
set_source_files_properties(${_ptoas_vmi_split_units} PROPERTIES HEADER_FILE_ONLY TRUE)

add_mlir_dialect_library(PTOTransforms
  ENABLE_AGGREGATION

  VMI/VMIPATPatterns.cpp
  VMI/VMIPATDenseRuns.cpp
  VMI/VMIPATCatalog.cpp
  VMI/VMIPATRepresentationMetadata.cpp

  TileFusion/FusionAnalysis.cpp
  TileFusion/FusionOpSemantics.cpp
  TileFusion/PTOPreFusionAnalysis.cpp
  TileFusion/PTOPrintPreFusionAnalysis.cpp
  TileFusion/PTOFusionPlan.cpp
  TileFusion/PTOOpScheduling.cpp
  TileFusion/PTOMarkLastUse.cpp
  TileFusion/PTOFusionRegionGen.cpp
  TileFusion/PTOLowLevelLoopFusion.cpp
  TileFusion/PTOFusionPredicateElision.cpp
  TileFusion/PTOFusionLoadStoreElision.cpp
  TileFusion/PTOVexpdifFusion.cpp
  TileFusion/PTOUnrollAfterLoopFusion.cpp
  TileFusion/PTOFlattenFusionRegion.cpp
  VecScopeMemBar/VecScopeMemBarOrdering.cpp
  VecScopeMemBar/VecScopeMemBarVersioning.cpp
  VecScopeMemBar/VecScopeMemBarAnalysis.cpp
  VecScopeMemBar/VecScopeMemBarPlacement.cpp
  VecScopeMemBar/VecScopeMemBarRedundancy.cpp
  VecScopeMemBar/VecScopeMemBarCodegen.cpp
  VecScopeMemBar/PTOInsertVecScopeMemBarPass.cpp
  VecScopeMemBar/PTOInsertVecScopeMemBarAllPass.cpp
  VPTO/VPTOCANN900LLVMEmitterCommon.cpp
  VPTO/VPTOCANN900LLVMEmitterUbuf.cpp
  VPTO/VPTOCANN900LLVMEmitter.cpp
  VPTO/VPTOCANN900LLVMEmitterArithmeticPatterns.cpp
  VPTO/VPTOCANN900LLVMEmitterCalleeCore.cpp
  VPTO/VPTOCANN900LLVMEmitterCalleeMemory.cpp
  VPTO/VPTOCANN900LLVMEmitterMemoryPatterns.cpp
  VPTO/VPTOCANN900LLVMEmitterPacking.cpp
  VPTO/VPTOCANN900LLVMEmitterPipeline.cpp
  VPTO/LowerUnspecifiedValueOp.cpp
  VPTO/VPTOCANN900LLVMEmitterScalarPatterns.cpp
  VPTO/VPTOCANN900LLVMEmitterTypeHelpers.cpp
  VPTO/VPTOCANN900LLVMEmitterTypePatterns.cpp
  VPTO/VPTOLLVMEmitterDispatcher.cpp
  VPTO/VPTOLLVMEmitterHelper.cpp
  VPTO/VPTOPtrNormalize.cpp
  VPTO/VPTOPtrCastCleanup.cpp
  VPTO/VPTOCombineReductions.cpp
  VPTO/VPTOOptimizeVcvt.cpp
  VPTO/VPTOMaskSimplify.cpp
  VPTOExpandMadOps.cpp
  VPTO/VPTOExpandAsyncComm.cpp
  VPTO/VPTOExpandWrapperOps.cpp
  VPTO/VPTOExpandL1L0a3d.cpp
  VPTOOptimizeCtrlState.cpp
  VPTO/VPTOSoftPostUpdate.cpp
  VPTO/VPTOGuardedLICM.cpp
  Passes/PTOPrintAddressAnalysis.cpp
  VPTOScheduler/VPTORegPressureTracker.cpp
  VPTOScheduler/VPTOSchedBoundary.cpp
  VPTOScheduler/VPTOSchedDAG.cpp
  VPTOScheduler/VPTOSchedDAGBuilder.cpp
  VPTOScheduler/VPTOSchedModel.cpp
  VPTOScheduler/VPTOSchedRegion.cpp
  VPTOScheduler/VPTOSchedResourceTracker.cpp
  VPTOScheduler/VPTOSchedStrategy.cpp
  VPTOScheduler/VPTOScheduler.cpp
  VPTOScheduler/VPTOSchedulerRematCandidates.cpp
  VPTOScheduler/VPTOSchedulerRematPlanner.cpp
  VPTOScheduler/VPTOSchedulerRematPressure.cpp
  VPTOScheduler/VPTOSchedulerRematerialization.cpp
  VPTOScheduler/VPTOSchedulerPass.cpp
  Passes/PTOVPTOPtrBoundary.cpp
  VPTO/VPTOBufferMaterialization.cpp
  VPTOBridgeWhitelist.cpp
  VPTOResolveBridgeInstances.cpp
  VPTOBridgeCallLowering.cpp
  VPTOPrintDTDataABI.cpp
  VPTOBridgeWrapperGen.cpp
  PTOLowerBridgeOps.cpp
  PTOLowerPipeFamilyOps.cpp
  VPTOBridgeTokens.cpp
  Passes/PTOValidateVPTOIR.cpp
  Passes/PTONarrowVPTOLoopCounters.cpp
  Passes/PTOConvertSCFToCFWithLoopHintsPass.cpp
  Passes/PTOPromotePersistentFragmentLoopsPass.cpp
  Passes/PTOUnrollLoopsPass.cpp
  Passes/PTOValidateVMIIR.cpp
  VMI/VMIPreAssignmentCombine.cpp
  VMI/VMIFastmathState.cpp
  VMI/VMIPackedOutputCombine.cpp
  VMI/VMIControlFlowSupport.cpp
  VMI/VMILegalizeArithSelect.cpp
  VMI/VMIMaskGranularityAssignment.cpp
  VMI/VMILowerUnifiedToLegacy.cpp
  VMI/VMINormalizeSignlessIntToUnsigned.cpp
  VMI/Layout/VMILayoutRematerializeWeakProducers.cpp
  VMI/Layout/VMILayoutAssignment.cpp
  VMI/Layout/VMILayoutPropagation.cpp
  VMI/Layout/VMILayoutConflictSolver.cpp
  VMI/Layout/VMILayoutCostModel.cpp
  VMI/LayoutSupport/VMILayoutSupport.cpp
  VMI/Layout/VMILayoutRematerialize.cpp
  VMI/Layout/VMILayoutSinkMaterialization.cpp
  VMI/Layout/VMILayoutOpClasses.cpp
  VMI/Layout/VMILayoutPlanner.cpp
  VMIToVPTO/VMIToVPTO.cpp
  ${_ptoas_vmi_split_units}
  VPTO/VPTOStatefulStreamFusion.cpp
  Lowering/PTOExpandSoftLib.cpp
  Passes/SIMTPersistentFragmentAnalysis.cpp
  Passes/PTOAnalyzeSIMTPersistentFragment.cpp
  Passes/PTOMaterializeSIMTPersistentFragment.cpp
  Passes/PTOOutlineSIMTSections.cpp
  VPTO/PTOInferVPTOVecScope.cpp

  InsertSync/PTOInsertSync.cpp
  InsertSync/DeduplicateSlotSync.cpp
  Passes/PTOInjectBarrierAllSync.cpp
  InsertSync/InsertSyncDebug.cpp
  Passes/PTOMaterializeImplicitTmp.cpp
  Lowering/PTORematerializeFixpipeVectorQuant.cpp
  TileOp/TileLibService.cpp
  Support/SoftLibService.cpp
  TileOp/InsertTemplateAttributes.cpp
  TileOp/ExpandTileOp.cpp
  TileOp/FoldTileBufIntrinsics.cpp
  Lowering/LowerPTOTensorDump.cpp
  Lowering/LowerPTOToUBufOps.cpp
  TileOp/PTOLowerToOpLibCalls.cpp
  TileOp/PTOInstantiateAndInlineOpLib.cpp
  PTOToEmitC/PTOToEmitCCommon.cpp
  PTOToEmitC/PTOToEmitCTypeConverter.cpp
  PTOToEmitC/PTOToEmitCPass.cpp
  PTOToEmitC/Arith/ArithBinary.cpp
  PTOToEmitC/Arith/ArithCast.cpp
  PTOToEmitC/Arith/ArithCmp.cpp
  PTOToEmitC/Arith/ArithFloatMinMax.cpp
  PTOToEmitC/Arith/ArithIntBinary.cpp
  PTOToEmitC/Arith/ArithIntDiv.cpp
  PTOToEmitC/Arith/ArithIntMinMax.cpp
  PTOToEmitC/Arith/ArithMisc.cpp
  PTOToEmitC/Arith/ArithShift.cpp
  PTOToEmitC/Arith/ArithSupport.cpp
  PTOToEmitC/Arith/ArithPatterns.cpp
  PTOToEmitC/Tensor/TActivation.cpp
  PTOToEmitC/Tensor/TAdd.cpp
  PTOToEmitC/Tensor/TAnd.cpp
  PTOToEmitC/Tensor/TCI.cpp
  PTOToEmitC/Tensor/TCmp.cpp
  PTOToEmitC/Tensor/TColExpand.cpp
  PTOToEmitC/Tensor/TColReduce.cpp
  PTOToEmitC/Tensor/TConcat.cpp
  PTOToEmitC/Tensor/TCvt.cpp
  PTOToEmitC/Tensor/TDiv.cpp
  PTOToEmitC/Tensor/TElemwise.cpp
  PTOToEmitC/Tensor/TExp.cpp
  PTOToEmitC/Tensor/TExtractInsert.cpp
  PTOToEmitC/Tensor/TFillPad.cpp
  PTOToEmitC/Tensor/TGather.cpp
  PTOToEmitC/Tensor/TMinMax.cpp
  PTOToEmitC/Tensor/TMov.cpp
  PTOToEmitC/Tensor/TMul.cpp
  PTOToEmitC/Tensor/TQuant.cpp
  PTOToEmitC/Tensor/TRandom.cpp
  PTOToEmitC/Tensor/TSort.cpp
  PTOToEmitC/Tensor/TSub.cpp
  PTOToEmitC/Tensor/TTrans.cpp
  PTOToEmitC/Tensor/TTri.cpp
  PTOToEmitC/Tensor/TensorSupport.cpp
  PTOToEmitC/Tensor/TensorPatterns.cpp
  PTOToEmitC/Reduce/ArithCmpI.cpp
  PTOToEmitC/Reduce/ReduceMisc.cpp
  PTOToEmitC/Reduce/TInterleave.cpp
  PTOToEmitC/Reduce/TMath.cpp
  PTOToEmitC/Reduce/TPart.cpp
  PTOToEmitC/Reduce/TPrintTrap.cpp
  PTOToEmitC/Reduce/TRowExpand.cpp
  PTOToEmitC/Reduce/TRowReduce.cpp
  PTOToEmitC/Reduce/TScatter.cpp
  PTOToEmitC/Reduce/TSel.cpp
  PTOToEmitC/Reduce/TShiftScalar.cpp
  PTOToEmitC/Reduce/ReduceSupport.cpp
  PTOToEmitC/Reduce/ReducePatterns.cpp
  PTOToEmitC/ScalarMisc/AsyncSession.cpp
  PTOToEmitC/ScalarMisc/Comm.cpp
  PTOToEmitC/ScalarMisc/GlobalEventArray.cpp
  PTOToEmitC/ScalarMisc/LocalArray.cpp
  PTOToEmitC/ScalarMisc/RuntimeQuery.cpp
  PTOToEmitC/ScalarMisc/ScalarMiscMisc.cpp
  PTOToEmitC/ScalarMisc/ScalarMiscOps.cpp
  PTOToEmitC/ScalarMisc/ScalarPtr.cpp
  PTOToEmitC/ScalarMisc/Struct.cpp
  PTOToEmitC/ScalarMisc/ScalarMiscSupport.cpp
  PTOToEmitC/ScalarMisc/ScalarMiscPatterns.cpp
  PTOToEmitC/Tile/PartitionView.cpp
  PTOToEmitC/Tile/Section.cpp
  PTOToEmitC/Tile/TensorView.cpp
  PTOToEmitC/Tile/TileAlloc.cpp
  PTOToEmitC/Tile/TileMisc.cpp
  PTOToEmitC/Tile/TileImg2col.cpp
  PTOToEmitC/Tile/TileSupport.cpp
  PTOToEmitC/Tile/TilePatterns.cpp
  PTOToEmitC/SyncComm/BlockIdx.cpp
  PTOToEmitC/SyncComm/BufPool.cpp
  PTOToEmitC/SyncComm/FuncCall.cpp
  PTOToEmitC/SyncComm/Sync.cpp
  PTOToEmitC/SyncComm/SyncCommSupport.cpp
  PTOToEmitC/SyncComm/SyncCommPatterns.cpp
  PTOToEmitC/LoadStore/TLoad.cpp
  PTOToEmitC/LoadStore/TMatmul.cpp
  PTOToEmitC/LoadStore/TStore.cpp
  PTOToEmitC/LoadStore/LoadStoreSupport.cpp
  PTOToEmitC/LoadStore/LoadStorePatterns.cpp
  PTOToEmitC/Memref/ReinterpretCast.cpp
  PTOToEmitC/Memref/Subview.cpp
  PTOToEmitC/Memref/MemrefSupport.cpp
  PTOToEmitC/Memref/MemrefPatterns.cpp
  Lowering/CppPostprocess.cpp
  Support/Utils.cpp
  Passes/OptMemPlanForPipeline.cpp
  Passes/InferPTOMemScope.cpp
  Passes/PTOPlanMemoryModern.cpp
  Passes/PTORemoveRedundantBarrier.cpp
  Passes/InferPTOLayout.cpp
  Lowering/PTOA5NormalizeTMovPass.cpp
  Lowering/PTORemoveIdentityTMov.cpp
  Lowering/PTOArithRangeOptimize.cpp
  Lowering/PTOCanonicalizeIR.cpp
  Lowering/BufferizableOpInterfaceImpl.cpp
  Lowering/PTOLowerGenericOps.cpp
  Passes/PTOAssignDefaultFrontendPipeIdPass.cpp
  Lowering/PTOLowerFrontendPipeOpsPass.cpp
  Passes/PTOInferValidatePipeInitPass.cpp
  Passes/PTOMaterializeTileIfResults.cpp
  Passes/PTOResolveBufferSelect.cpp
  Passes/PTOResolveReservedBuffersPass.cpp
  Passes/SlotAffineAnalysis.cpp
  Passes/SubviewSlotAnalysis.cpp
  Passes/PTOWrapFunctionsInSectionsPass.cpp
  Passes/PTONormalizeUncoveredTileSections.cpp
  Passes/PTOValidatePhysicalSectionBoundaries.cpp
  Passes/PTOMaterializeTileOpSections.cpp
  VPTO/VPTONormalizeContainer.cpp
  VPTO/VPTOSplitCVModule.cpp
  VPTO/VPTOPack4StoreMaskNormalize.cpp
  InsertSync/PTOIRTranslator.cpp
  InsertSync/SyncMacroModel.cpp
  InsertSync/SyncCommon.cpp
  InsertSync/InsertSyncAnalysis.cpp
  InsertSync/UFTokenModel.cpp
  InsertSync/MemoryDependentAnalyzer.cpp
  InsertSync/MoveSyncState.cpp
  InsertSync/RemoveRedundantSync.cpp
  InsertSync/RemoveSlotRedundantSync.cpp
  InsertSync/SyncEventIdAllocation.cpp
  InsertSync/SyncCodegen.cpp
  InsertSync/UnifiedSyncModel.cpp
  InsertSync/PTOUnifiedSync.cpp
  InsertSync/SyncOracleExtract.cpp
  InsertSync/SyncOracleDeviceId.cpp
  InsertSync/SyncOracleGates.cpp
  BufidSync/BufidSyncPass.cpp
  BufidSync/BufidSyncAnalysis.cpp
  BufidSync/BufidSyncIdAlloc.cpp
  BufidSync/BufidSyncCodegen.cpp
  Passes/LoweringSyncToPipe.cpp
  Passes/PTOVerifyTFreePass.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/PTO

  DEPENDS
  PTOPassesIncGen
  PTOOpsIncGen

  LINK_COMPONENTS
  Analysis

  LINK_LIBS
  PUBLIC
  PTOAnalysis
  PTOIR
  MLIRAnalysis
  MLIRBytecodeWriter
  MLIRIR
  MLIRLLVMDialect
  MLIRPass
  MLIRFuncDialect
  MLIRMemRefDialect
  MLIRMathDialect
  MLIRArithDialect
  MLIRAffineDialect
  MLIREmitCDialect
  MLIRTargetCpp
  MLIRTransformUtils
  MLIRTransforms
  MLIRTensorDialect
  MLIRSCFDialect
  MLIRSCFUtils
  MLIRVectorDialect
  MLIRParser
  MLIRRewrite
  MLIRArithTransforms
  MLIRSCFToEmitC
  MLIRSCFDialect
  MLIRSCFToControlFlow
  MLIRConvertToLLVMPass
  MLIRMathToLLVM
  MLIRTargetLLVMIRExport
  MLIRToLLVMIRTranslationRegistration
  PRIVATE
  ${_ptoas_transforms_private_link_libs}
)

install(TARGETS PTOTransforms
  EXPORT PTOASTargets      # 将此 Target 加入导出集
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
  RUNTIME DESTINATION bin
)

# 设置头文件包含路径，确保自动获得头文件路径
target_include_directories(PTOTransforms INTERFACE
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

# Sources grouped in subdirectories keep including headers that live directly in
# this directory by bare name (e.g. "Utils.h"), so keep it on the private
# include path.
target_include_directories(PTOTransforms PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(PTOTransforms PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/Support)
# PTOValidateVPTOIR.cpp shares the SIMT keep/resume verify helpers with the
# PTO IR implementation (lib/PTO/IR/PTOPipeline); expose that internal dir.
target_include_directories(PTOTransforms PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../IR)
if(TARGET obj.PTOTransforms)
  target_include_directories(obj.PTOTransforms PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_include_directories(obj.PTOTransforms PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/Support)
  target_include_directories(obj.PTOTransforms PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../IR)
endif()

# MLIR conversion patterns legitimately hide base-class virtual
# matchAndRewrite overloads; upstream advice is to silence the warning.
# https://discourse.llvm.org/t/matchandrewrite-hiding-virtual-functions/84933/6
# (Replaces the per-file #pragma GCC diagnostic ignored "-Woverloaded-virtual"
# that PTOToEmitC.cpp carried before the split.)
if(TARGET obj.PTOTransforms)
  target_compile_options(obj.PTOTransforms PRIVATE -Wno-overloaded-virtual)
endif()
target_compile_options(PTOTransforms PRIVATE -Wno-overloaded-virtual)

# GCC 12/13 emit a false-positive -Warray-bounds when SmallVector's inline-buffer
# move assignment is inlined: moving the SyncModel temporary returned by
# unified::buildSyncModel() into the member at PTOUnifiedSync.cpp triggers a bogus
# "__builtin_memmove ... out of bounds" on the SmallVector<HiddenReservation>
# inline storage. The access is in-bounds; GCC models the small buffer wrongly. Keep
# the warning visible but non-fatal for just this one unit, mirroring the project's
# -Wno-error=deprecated-declarations policy for upstream/compiler churn. Clang does
# not emit this, so scope it to GNU.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  set_source_files_properties(InsertSync/PTOUnifiedSync.cpp
    PROPERTIES COMPILE_OPTIONS "-Wno-error=array-bounds")
endif()

if(TARGET vfsim::native_core AND TARGET obj.PTOTransforms)
  # Preserve the simulator target's compile usage requirements on the object
  # library; its link dependency is already captured in aggregation metadata.
  target_link_libraries(obj.PTOTransforms PRIVATE
    $<BUILD_INTERFACE:vfsim::native_core>)
endif()

if(TARGET vfsim::ir_planner)
  target_compile_definitions(PTOTransforms PRIVATE PTO_ENABLE_VFSIM_IR_PLANNER=1)
  if(TARGET obj.PTOTransforms)
    target_link_libraries(obj.PTOTransforms PRIVATE
      $<BUILD_INTERFACE:vfsim::ir_planner>)
    target_compile_definitions(obj.PTOTransforms PRIVATE PTO_ENABLE_VFSIM_IR_PLANNER=1)
  endif()
endif()


# =========================================================
# Optional ODS schema export by pto-tblgen
# =========================================================
if(PTOAS_ENABLE_ODS_SCHEMA_GEN)
  set(_ptoas_ods_schema_gen_dir ${CMAKE_CURRENT_BINARY_DIR}/ods-schema)
  file(MAKE_DIRECTORY ${_ptoas_ods_schema_gen_dir})
  set(_ptoas_ods_schema_includes -I ${PROJECT_SOURCE_DIR}/include)
  foreach(_inc IN LISTS LLVM_INCLUDE_DIRS MLIR_INCLUDE_DIRS)
    list(APPEND _ptoas_ods_schema_includes -I ${_inc})
  endforeach()
  add_custom_command(
    OUTPUT ${_ptoas_ods_schema_gen_dir}/PTOODSOpSchema.gen.inc
    COMMAND pto-tblgen -gen-ods-op-schema
            ${_ptoas_ods_schema_includes}
            ${PROJECT_SOURCE_DIR}/include/PTO/IR/PTOOps.td
            -o ${_ptoas_ods_schema_gen_dir}/PTOODSOpSchema.gen.inc
    DEPENDS pto-tblgen ${PROJECT_SOURCE_DIR}/include/PTO/IR/PTOOps.td
    COMMENT "Generating optional PTO ODS operation schema"
    VERBATIM)
  add_custom_target(ptoas-ods-op-schema
    DEPENDS ${_ptoas_ods_schema_gen_dir}/PTOODSOpSchema.gen.inc)
endif()
# PTOIR's build step generates both the arity contract and this catalog from
# Python. Transforms consumes the already generated pattern artifact.
set(_ptoas_vmipat_output_dir ${PROJECT_BINARY_DIR}/vmipat)
set(_ptoas_vmipat_catalog
  ${_ptoas_vmipat_output_dir}/VMIPATPatterns.gen.inc)
set(_ptoas_vmipat_representation_metadata
  ${_ptoas_vmipat_output_dir}/VMIPATRepresentationMetadata.gen.inc)
add_custom_target(ptoas-vmi-pattern-catalog-check ALL
  DEPENDS PTO_VMIArtifactsGen)
foreach(_target PTOTransforms obj.PTOTransforms)
  if(TARGET ${_target})
    target_include_directories(${_target} PRIVATE ${_ptoas_vmipat_output_dir})
    add_dependencies(${_target} ptoas-vmi-pattern-catalog-check)
  endif()
endforeach()
set_source_files_properties(
  VMIToVPTO/VMIToVPTO.cpp
  VMI/Layout/VMILayoutPlanner.cpp
  VMI/Layout/VMILayoutCostModel.cpp
  VMI/Layout/VMILayoutAssignment.cpp
  VMI/VMILowerUnifiedToLegacy.cpp
  PROPERTIES OBJECT_DEPENDS ${_ptoas_vmipat_catalog})
set_source_files_properties(
  VMI/VMIPATRepresentationMetadata.cpp
  PROPERTIES OBJECT_DEPENDS ${_ptoas_vmipat_representation_metadata})

if(PTOAS_VMIPAT_BINARY_CATALOG)
  enable_language(ASM)
  set(_ptoas_vmipat_binary ${_ptoas_vmipat_output_dir}/VMIPATCatalog.bin)
  set(_ptoas_vmipat_assembly ${_ptoas_vmipat_output_dir}/VMIPATCatalog.S)
  configure_file(VMI/VMIPATCatalog.S.in ${_ptoas_vmipat_assembly} @ONLY)
  if(TARGET obj.PTOTransforms)
    target_sources(obj.PTOTransforms PRIVATE ${_ptoas_vmipat_assembly})
  else()
    target_sources(PTOTransforms PRIVATE ${_ptoas_vmipat_assembly})
  endif()
  set_source_files_properties(${_ptoas_vmipat_assembly}
    PROPERTIES OBJECT_DEPENDS ${_ptoas_vmipat_binary})
  foreach(_target PTOTransforms obj.PTOTransforms)
    if(TARGET ${_target})
      target_compile_definitions(${_target} PRIVATE PTO_VMIPAT_BINARY_CATALOG=1)
    endif()
  endforeach()
  set_source_files_properties(VMI/VMIPATCatalog.cpp
    PROPERTIES OBJECT_DEPENDS ${_ptoas_vmipat_catalog})
else()
  set_source_files_properties(VMI/VMIPATCatalog.cpp
    PROPERTIES OBJECT_DEPENDS "${_ptoas_vmipat_catalog};${_ptoas_vmipat_output_dir}/VMIPATCatalog.gen.inc")
endif()
