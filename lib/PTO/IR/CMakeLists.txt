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

# [关键] 库名重命名为 PTOIR，避免与 LLVM 里的 PTODialect/MLIRPTODialect 冲突
add_mlir_dialect_library(PTOIR
  ENABLE_AGGREGATION

  PTO.cpp
  TileProvenance.cpp
  VPTOBridgeRegistry.cpp
  VPTOBridgeOps.cpp
  VPTO.cpp
  VPTOAddressSemantics.cpp
  PTOGenericOps.cpp
  VPTOMemoryDist.cpp
  VPTOScheduling.cpp
  VMI/VMIHelpers.cpp
  VMI/VMI.cpp
  VMI/VMIMem.cpp
  VMI/VMICvt.cpp
  VMI/VMIGroup.cpp
  VMI/VMIArith.cpp
  VPTO/ubops/VPTOUBSetMask.cpp
  VPTO/ubops/VPTOUBSetMaskCount.cpp
  VPTO/ubops/VPTOUBSetMaskNorm.cpp
  VPTO/vecscope/VPTOVecScope.cpp
  VPTO/vecscope/VPTOStrictVecScope.cpp
  VPTO/ubv/VPTOUBVabs.cpp
  VPTO/ubv/VPTOUBVadd.cpp
  VPTO/ubv/VPTOUBVaddRelu.cpp
  VPTO/ubv/VPTOUBVaddS.cpp
  VPTO/ubv/VPTOUBVand.cpp
  VPTO/ubv/VPTOUBVdiv.cpp
  VPTO/ubv/VPTOUBVdup.cpp
  VPTO/ubv/VPTOUBVexp.cpp
  VPTO/ubv/VPTOUBVgather.cpp
  VPTO/ubv/VPTOUBVgatherb.cpp
  VPTO/ubv/VPTOUBVln.cpp
  VPTO/ubv/VPTOUBVmax.cpp
  VPTO/ubv/VPTOUBVmaxS.cpp
  VPTO/ubv/VPTOUBVmin.cpp
  VPTO/ubv/VPTOUBVminS.cpp
  VPTO/ubv/VPTOUBVmul.cpp
  VPTO/ubv/VPTOUBVmulS.cpp
  VPTO/ubv/VPTOUBVnot.cpp
  VPTO/ubv/VPTOUBVor.cpp
  VPTO/ubv/VPTOUBVrelu.cpp
  VPTO/ubv/VPTOUBVrsqrt.cpp
  VPTO/ubv/VPTOUBVshl.cpp
  VPTO/ubv/VPTOUBVshr.cpp
  VPTO/ubv/VPTOUBVsqrt.cpp
  VPTO/ubv/VPTOUBVsub.cpp
  VPTO/align/VPTOAlign.cpp
  VPTO/align/VPTOInitAlign.cpp
  VPTO/align/VPTOPstu.cpp
  VPTO/align/VPTOVstus.cpp
  VPTO/align/VPTOVstur.cpp
  VPTO/align/VPTOVstas.cpp
  VPTO/align/VPTOVstar.cpp
  VPTO/align/VPTOVldas.cpp
  VPTO/align/VPTOVldus.cpp
  VPTO/vcvt/VPTOVcvt.cpp
  VPTO/vcvt/VPTOVcvtShared.cpp
  VPTO/mte/VPTOMteShared.cpp
  VPTO/mte/VPTOMteGmL1.cpp
  VPTO/mte/VPTOMteGmL1Frac.cpp
  VPTO/mte/VPTOMteGmUb.cpp
  VPTO/mte/VPTOMteL0cGm.cpp
  VPTO/mte/VPTOMteL0cL1.cpp
  VPTO/mte/VPTOMteL0cUb.cpp
  VPTO/mte/VPTOMteL1Bt.cpp
  VPTO/mte/VPTOMteL1Fb.cpp
  VPTO/mte/VPTOMteL1L0a.cpp
  VPTO/mte/VPTOMteL1L0aMx.cpp
  VPTO/mte/VPTOMteL1L0b.cpp
  VPTO/mte/VPTOMteL1L0bMx.cpp
  VPTO/mte/VPTOMteL1Ub.cpp
  VPTO/mte/VPTOMteUbGm.cpp
  VPTO/mte/VPTOMteUbL1.cpp
  VPTO/mte/VPTOMteUbUb.cpp
  VPTO/mteasm/VPTOMteGmL1FracAsm.cpp
  VPTO/mteasm/VPTOMteGmUbAsm.cpp
  VPTO/mteasm/VPTOMteL0cGmAsm.cpp
  VPTO/mteasm/VPTOMteL0cL1Asm.cpp
  VPTO/mteasm/VPTOMteL0cUbAsm.cpp
  VPTO/mteasm/VPTOMteL1L0Asm.cpp
  VPTO/mteasm/VPTOMteUbGmAsm.cpp
  VPTO/cbridge/VPTOCubeBridge.cpp
  VPTO/cbridge/VPTOLoadCbufToCa.cpp
  VPTO/cbridge/VPTOLoadCbufToCb.cpp
  VPTO/cbridge/VPTOLoadCbufToCaS4.cpp
  VPTO/cbridge/VPTOLoadCbufToCbS4.cpp
  VPTO/cbridge/VPTOLoadCbufToCaMx.cpp
  VPTO/cbridge/VPTOLoadCbufToCbMx.cpp
  VPTO/structuredacc/VPTOStructuredAcc.cpp
  VPTO/structuredacc/VPTOStructuredAccParse.cpp
  VPTO/structuredacc/VPTOStructuredAccPrint.cpp
  VPTO/structuredacc/VPTOStructuredAccVerify.cpp
  VPTO/dma/VPTODma.cpp
  VPTO/dma/VPTOSetMovPadVal.cpp
  VPTO/dma/VPTOCopyGmToUbuf.cpp
  VPTO/dma/VPTOCopyUbufToUbuf.cpp
  VPTO/dma/VPTOCopyCbufToUbuf.cpp
  VPTO/dma/VPTOCopyUbufToCbuf.cpp
  VPTO/dma/VPTOCopyUbufToGm.cpp
  VPTO/dma/VPTOVlds.cpp
  VPTO/dma/VPTOVldsx2.cpp
  VPTO/dma/VPTOVsts.cpp
  VPTO/dma/VPTOVstsx2.cpp
  VPTO/dma/VPTOSessionInit.cpp
  VPTO/dma/VPTOSdmaGmGm.cpp
  VPTO/mad/VPTOMadOp.cpp
  VPTO/mad/VPTOMadAccOp.cpp
  VPTO/mad/VPTOMadBiasOp.cpp
  VPTO/mad/VPTOMadMxOp.cpp
  VPTO/mad/VPTOMadMxAccOp.cpp
  VPTO/mad/VPTOMadMxBiasOp.cpp
  VPTO/mad/VPTOMadRawOp.cpp
  VPTO/mad/VPTOCtrlState.cpp
  VPTO/mad/VPTOMadBiasRawOp.cpp
  VPTO/mad/VPTOMadMxRawOp.cpp
  VPTO/mad/VPTOMadMxBiasRawOp.cpp
  VPTO/vecop/pred/VPTOPand.cpp
  VPTO/vecop/pred/VPTOPbitcast.cpp
  VPTO/vecop/pred/VPTOPdintlvB16.cpp
  VPTO/vecop/pred/VPTOPdintlvB32.cpp
  VPTO/vecop/pred/VPTOPdintlvB8.cpp
  VPTO/vecop/pred/VPTOPgeB16.cpp
  VPTO/vecop/pred/VPTOPgeB32.cpp
  VPTO/vecop/pred/VPTOPgeB8.cpp
  VPTO/vecop/pred/VPTOPintlvB16.cpp
  VPTO/vecop/pred/VPTOPintlvB32.cpp
  VPTO/vecop/pred/VPTOPintlvB8.cpp
  VPTO/vecop/pred/VPTOPltB16.cpp
  VPTO/vecop/pred/VPTOPltB32.cpp
  VPTO/vecop/pred/VPTOPltB8.cpp
  VPTO/vecop/pred/VPTOPltmB16.cpp
  VPTO/vecop/pred/VPTOPltmB32.cpp
  VPTO/vecop/pred/VPTOPltmB8.cpp
  VPTO/vecop/pred/VPTOPnot.cpp
  VPTO/vecop/pred/VPTOPor.cpp
  VPTO/vecop/pred/VPTOPpack.cpp
  VPTO/vecop/pred/VPTOPsel.cpp
  VPTO/vecop/pred/VPTOPsetB16.cpp
  VPTO/vecop/pred/VPTOPsetB32.cpp
  VPTO/vecop/pred/VPTOPsetB8.cpp
  VPTO/vecop/pred/VPTOPunpack.cpp
  VPTO/vecop/pred/VPTOPxor.cpp
  VPTO/vecop/arith/VPTOVabs.cpp
  VPTO/vecop/arith/VPTOVadd.cpp
  VPTO/vecop/arith/VPTOVaddc.cpp
  VPTO/vecop/arith/VPTOVaddcs.cpp
  VPTO/vecop/arith/VPTOVaddreluconv.cpp
  VPTO/vecop/arith/VPTOVadds.cpp
  VPTO/vecop/arith/VPTOVaxpy.cpp
  VPTO/vecop/arith/VPTOVcadd.cpp
  VPTO/vecop/arith/VPTOVcbmax.cpp
  VPTO/vecop/arith/VPTOVcbmin.cpp
  VPTO/vecop/arith/VPTOVcgadd.cpp
  VPTO/vecop/arith/VPTOVcgmax.cpp
  VPTO/vecop/arith/VPTOVcgmin.cpp
  VPTO/vecop/arith/VPTOVcmax.cpp
  VPTO/vecop/arith/VPTOVcmin.cpp
  VPTO/vecop/arith/VPTOVcmp.cpp
  VPTO/vecop/arith/VPTOVcmps.cpp
  VPTO/vecop/arith/VPTOVcpadd.cpp
  VPTO/vecop/arith/VPTOVdiv.cpp
  VPTO/vecop/arith/VPTOVexp.cpp
  VPTO/vecop/arith/VPTOVexpdif.cpp
  VPTO/vecop/arith/VPTOVln.cpp
  VPTO/vecop/arith/VPTOVlrelu.cpp
  VPTO/vecop/arith/VPTOVmadd.cpp
  VPTO/vecop/arith/VPTOVmax.cpp
  VPTO/vecop/arith/VPTOVmaxs.cpp
  VPTO/vecop/arith/VPTOVmin.cpp
  VPTO/vecop/arith/VPTOVmins.cpp
  VPTO/vecop/arith/VPTOVmul.cpp
  VPTO/vecop/arith/VPTOVmula.cpp
  VPTO/vecop/arith/VPTOVmulconv.cpp
  VPTO/vecop/arith/VPTOVmull.cpp
  VPTO/vecop/arith/VPTOVmuls.cpp
  VPTO/vecop/arith/VPTOVmulscvt.cpp
  VPTO/vecop/arith/VPTOVneg.cpp
  VPTO/vecop/arith/VPTOVprelu.cpp
  VPTO/vecop/arith/VPTOVrelu.cpp
  VPTO/vecop/arith/VPTOVsqrt.cpp
  VPTO/vecop/arith/VPTOVsub.cpp
  VPTO/vecop/arith/VPTOVsubc.cpp
  VPTO/vecop/arith/VPTOVsubcs.cpp
  VPTO/vecop/bitwise/VPTOVand.cpp
  VPTO/vecop/bitwise/VPTOVbitcast.cpp
  VPTO/vecop/bitwise/VPTOVbitsort.cpp
  VPTO/vecop/bitwise/VPTOVnot.cpp
  VPTO/vecop/bitwise/VPTOVor.cpp
  VPTO/vecop/bitwise/VPTOVshl.cpp
  VPTO/vecop/bitwise/VPTOVshls.cpp
  VPTO/vecop/bitwise/VPTOVshr.cpp
  VPTO/vecop/bitwise/VPTOVshrs.cpp
  VPTO/vecop/bitwise/VPTOVxor.cpp
  VPTO/vecop/datamov/VPTOVbr.cpp
  VPTO/vecop/datamov/VPTOVci.cpp
  VPTO/vecop/datamov/VPTOVdintlv.cpp
  VPTO/vecop/datamov/VPTOVdintlvv2.cpp
  VPTO/vecop/datamov/VPTOVdup.cpp
  VPTO/vecop/datamov/VPTOVintlv.cpp
  VPTO/vecop/datamov/VPTOVintlvv2.cpp
  VPTO/vecop/datamov/VPTOVpack.cpp
  VPTO/vecop/datamov/VPTOVsel.cpp
  VPTO/vecop/datamov/VPTOVselr.cpp
  VPTO/vecop/datamov/VPTOVselrv2.cpp
  VPTO/vecop/datamov/VPTOVsldb.cpp
  VPTO/vecop/datamov/VPTOVsqz.cpp
  VPTO/vecop/datamov/VPTOVstar.cpp
  VPTO/vecop/datamov/VPTOVsunpack.cpp
  VPTO/vecop/datamov/VPTOVtrc.cpp
  VPTO/vecop/datamov/VPTOVusqz.cpp
  VPTO/vecop/datamov/VPTOVzunpack.cpp
  VPTO/vecop/mulred/VPTOMulI32ToI64.cpp
  VPTO/vecop/mulred/VPTOMulhi.cpp
  VPTO/vecop/mulred/VPTOReduxAdd.cpp
  VPTO/vecop/mulred/VPTOReduxMax.cpp
  VPTO/vecop/mulred/VPTOReduxMin.cpp
  VPTO/vecop/mulred/VPTOShuffleBfly.cpp
  VPTO/vecop/mulred/VPTOShuffleDown.cpp
  VPTO/vecop/mulred/VPTOShuffleIdx.cpp
  VPTO/vecop/mulred/VPTOShuffleUp.cpp
  VPTO/vecop/VPTOVecOp.cpp
  VPTO/memop/VPTOMemOp.cpp
  VPTO/memop/VPTOAtomicAdd.cpp
  VPTO/memop/VPTOAtomicAnd.cpp
  VPTO/memop/VPTOAtomicCas.cpp
  VPTO/memop/VPTOAtomicExch.cpp
  VPTO/memop/VPTOAtomicMax.cpp
  VPTO/memop/VPTOAtomicMin.cpp
  VPTO/memop/VPTOAtomicOr.cpp
  VPTO/memop/VPTOAtomicSub.cpp
  VPTO/memop/VPTOAtomicXor.cpp
  VPTO/memop/VPTOChistv2.cpp
  VPTO/memop/VPTOCreateCbufMatrix.cpp
  VPTO/memop/VPTODhistv2.cpp
  VPTO/memop/VPTOPTOLdDev.cpp
  VPTO/memop/VPTOPTOLdg.cpp
  VPTO/memop/VPTOPTOLoad.cpp
  VPTO/memop/VPTOPTOStDev.cpp
  VPTO/memop/VPTOPTOStg.cpp
  VPTO/memop/VPTOPTOStore.cpp
  VPTO/memop/VPTOPldi.cpp
  VPTO/memop/VPTOPlds.cpp
  VPTO/memop/VPTOPsti.cpp
  VPTO/memop/VPTOPsts.cpp
  VPTO/memop/VPTOPstu.cpp
  VPTO/memop/VPTORawFillL1.cpp
  VPTO/memop/VPTOSimtLaunch.cpp
  VPTO/memop/VPTOSprclr.cpp
  VPTO/memop/VPTOSprsti.cpp
  VPTO/memop/VPTOSprsts.cpp
  VPTO/memop/VPTOTensorViewAddr.cpp
  VPTO/memop/VPTOTileBufAddr.cpp
  VPTO/memop/VPTOUvld.cpp
  VPTO/memop/VPTOVgather2.cpp
  VPTO/memop/VPTOVgather2Bc.cpp
  VPTO/memop/VPTOVgatherb.cpp
  VPTO/memop/VPTOVldas.cpp
  VPTO/memop/VPTOVldus.cpp
  VPTO/memop/VPTOVscatter.cpp
  VPTO/memop/VPTOVsstb.cpp
  VPTO/memop/VPTOVstas.cpp
  VPTO/memop/VPTOVstur.cpp
  VPTO/memop/VPTOVstus.cpp
  PTOAttrs.cpp
  PTOLayoutUtils.cpp
  PTOSyncUtils.cpp
  PTOTypeDefs.cpp
  PTOTypeUtils.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/PTO

  DEPENDS
  PTOOpsIncGen  # 对应 include/PTO/IR/CMakeLists.txt 里定义的那个目标

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRFuncDialect
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRControlFlowInterfaces
  MLIRInferTypeOpInterface
  MLIRSideEffectInterfaces
)

install(TARGETS PTOIR
  EXPORT PTOASTargets      # 将此 Target 加入导出集
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
  RUNTIME DESTINATION bin
)

# 设置头文件包含路径，确保自动获得头文件路径
target_include_directories(PTOIR INTERFACE
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

# VMI/ VPTO/ 子目录源文件仍按文件名裸引用本目录内部头 (VMIInternal.h /
# VPTOInternal.h), 将本目录加入 PRIVATE 搜索路径保持自包含解析
target_include_directories(PTOIR PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
)

add_subdirectory(Linx)
# Generate both VMI artifacts from Python before compiling PTOIR or Transforms.
# ODS exports op signatures; the Python arity expression supplies all ports.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(_ptoas_vmipat_dir ${PROJECT_SOURCE_DIR}/tools/vmipat-gen)
set(_ptoas_vmipat_output_dir ${PROJECT_BINARY_DIR}/vmipat)
set(_ptoas_vmipat_ods_json ${_ptoas_vmipat_output_dir}/PTOOps.json)
set(_ptoas_vmi_arity_inc ${_ptoas_vmipat_output_dir}/VMIPhysicalArity.gen.inc)
set(_ptoas_vmipat_catalog ${_ptoas_vmipat_output_dir}/VMIPATPatterns.gen.inc)
set(_ptoas_vmipat_binary ${_ptoas_vmipat_output_dir}/VMIPATCatalog.bin)
set(_ptoas_vmipat_definitions ${_ptoas_vmipat_output_dir}/VMIPATCatalog.gen.inc)
set(_ptoas_vmipat_representation_metadata
  ${_ptoas_vmipat_output_dir}/VMIPATRepresentationMetadata.gen.inc)
set(_ptoas_vmipat_sources
  ${_ptoas_vmipat_dir}/vmipat_gen.py
  ${_ptoas_vmipat_dir}/read_contract.py
  ${_ptoas_vmipat_dir}/catalog_text.py
  ${_ptoas_vmipat_dir}/catalog_binary.py
  ${_ptoas_vmipat_dir}/catalog_schema.py
  ${_ptoas_vmipat_dir}/layout_metadata.py
  ${_ptoas_vmipat_dir}/memory_defaults.py
  ${_ptoas_vmipat_dir}/memory_deinterleaved_defaults.py
  ${_ptoas_vmipat_dir}/memory_residual_defaults.py
  ${_ptoas_vmipat_dir}/vmipat_framework.py
  ${_ptoas_vmipat_dir}/arity_contract.py
  ${_ptoas_vmipat_dir}/type_expansion.py
  ${_ptoas_vmipat_dir}/patterns/fp_to_int.py
  ${_ptoas_vmipat_dir}/patterns/int_to_fp.py
  ${_ptoas_vmipat_dir}/patterns/integer_extension.py
  ${_ptoas_vmipat_dir}/patterns/integer_extension_natural.py
  ${_ptoas_vmipat_dir}/patterns/integer_narrowing.py
  ${_ptoas_vmipat_dir}/patterns/bitcast.py
  ${_ptoas_vmipat_dir}/patterns/channel_merge.py
  ${_ptoas_vmipat_dir}/patterns/channel_split.py
  ${_ptoas_vmipat_dir}/patterns/iota.py
  ${_ptoas_vmipat_dir}/patterns/group_iota.py
  ${_ptoas_vmipat_dir}/patterns/fused_elementwise.py
  ${_ptoas_vmipat_dir}/patterns/unary.py
  ${_ptoas_vmipat_dir}/patterns/binary.py
  ${_ptoas_vmipat_dir}/patterns/vdiv_common.py
  ${_ptoas_vmipat_dir}/patterns/vdiv_compensated.py
  ${_ptoas_vmipat_dir}/patterns/vdiv_ieee754.py
  ${_ptoas_vmipat_dir}/patterns/vdiv_parts.py
  ${_ptoas_vmipat_dir}/patterns/broadcast.py
  ${_ptoas_vmipat_dir}/patterns/create_mask.py
  ${_ptoas_vmipat_dir}/patterns/bitwise.py
  ${_ptoas_vmipat_dir}/patterns/shift.py
  ${_ptoas_vmipat_dir}/patterns/lane_mapping.py
  ${_ptoas_vmipat_dir}/patterns/masks.py
  ${_ptoas_vmipat_dir}/patterns/ensure_masks.py
  ${_ptoas_vmipat_dir}/patterns/ensure_masks_residual.py
  ${_ptoas_vmipat_dir}/patterns/residual_mask_graphs.py
  ${_ptoas_vmipat_dir}/patterns/predicate_alignment.py
  ${_ptoas_vmipat_dir}/patterns/ensure_layout.py
  ${_ptoas_vmipat_dir}/patterns/carry.py
  ${_ptoas_vmipat_dir}/patterns/vselr.py)
list(APPEND _ptoas_vmipat_sources
  ${_ptoas_vmipat_dir}/patterns/compare_select.py
  ${_ptoas_vmipat_dir}/patterns/cast.py
  ${_ptoas_vmipat_dir}/patterns/cast_masked.py
  ${_ptoas_vmipat_dir}/patterns/group_load.py
  ${_ptoas_vmipat_dir}/patterns/group_load_dense_layouts.py
  ${_ptoas_vmipat_dir}/patterns/group_slot_load.py
  ${_ptoas_vmipat_dir}/patterns/group_broadcast_load.py
  ${_ptoas_vmipat_dir}/patterns/group_broadcast_load_e2b.py
  ${_ptoas_vmipat_dir}/patterns/group_store.py
  ${_ptoas_vmipat_dir}/patterns/group_store_exact.py
  ${_ptoas_vmipat_dir}/patterns/group_store_packed.py)
list(APPEND _ptoas_vmipat_sources
  ${_ptoas_vmipat_dir}/patterns/zip_unzip.py
  ${_ptoas_vmipat_dir}/patterns/interleave.py
  ${_ptoas_vmipat_dir}/patterns/reductions.py
  ${_ptoas_vmipat_dir}/patterns/group_broadcast.py
  ${_ptoas_vmipat_dir}/patterns/create_group_mask.py
  ${_ptoas_vmipat_dir}/patterns/active_prefix_index.py
  ${_ptoas_vmipat_dir}/patterns/constants.py
  ${_ptoas_vmipat_dir}/patterns/unspecified.py
  ${_ptoas_vmipat_dir}/patterns/memory_basic.py
  ${_ptoas_vmipat_dir}/patterns/memory_deinterleaved.py
  ${_ptoas_vmipat_dir}/patterns/indexed_memory.py
  ${_ptoas_vmipat_dir}/patterns/expand_load_static.py
  ${_ptoas_vmipat_dir}/patterns/exp_difference.py
  ${_ptoas_vmipat_dir}/patterns/histogram.py
  ${_ptoas_vmipat_dir}/patterns/multiply_wide.py)
list(APPEND _ptoas_vmipat_sources
  ${_ptoas_vmipat_dir}/patterns/vector_scalar_ops.py)
file(GLOB_RECURSE _ptoas_vmipat_ods_sources CONFIGURE_DEPENDS
  ${PROJECT_SOURCE_DIR}/include/PTO/IR/*.td)
set(_ptoas_vmipat_ods_includes -I ${PROJECT_SOURCE_DIR}/include)
foreach(_inc ${MLIR_INCLUDE_DIRS})
  list(APPEND _ptoas_vmipat_ods_includes -I ${_inc})
  foreach(_builtin_td BuiltinOps.td BuiltinDialect.td)
    if(EXISTS "${_inc}/mlir/IR/${_builtin_td}")
      list(APPEND _ptoas_vmipat_ods_sources "${_inc}/mlir/IR/${_builtin_td}")
    endif()
  endforeach()
endforeach()
file(MAKE_DIRECTORY ${_ptoas_vmipat_output_dir})
add_custom_command(
  OUTPUT ${_ptoas_vmipat_ods_json}
  COMMAND ${LLVM_TOOLS_BINARY_DIR}/llvm-tblgen --dump-json
          ${_ptoas_vmipat_ods_includes}
          ${_ptoas_vmipat_dir}/VMIPATEmissionOps.td
          -o ${_ptoas_vmipat_ods_json}
  DEPENDS ${_ptoas_vmipat_ods_sources} ${_ptoas_vmipat_dir}/VMIPATEmissionOps.td
  COMMENT "Exporting PTO and builtin ODS records for vmipat"
  VERBATIM)
set(PTOAS_VMIPAT_JOBS "1" CACHE STRING "Number of VMIPAT graph generation workers")
if(NOT PTOAS_VMIPAT_JOBS MATCHES "^[1-9][0-9]*$")
  message(FATAL_ERROR "PTOAS_VMIPAT_JOBS must be a positive integer")
endif()
set(_ptoas_vmipat_binary_default OFF)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(_ptoas_vmipat_binary_default ON)
endif()
option(PTOAS_VMIPAT_BINARY_CATALOG
  "Embed VMIPAT catalog as binary data on ELF platforms" ${_ptoas_vmipat_binary_default})
if(PTOAS_VMIPAT_BINARY_CATALOG AND NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "Binary VMIPAT catalog currently requires Linux; use PTOAS_VMIPAT_BINARY_CATALOG=OFF")
endif()
set(_ptoas_vmipat_backend_args --catalog-output ${_ptoas_vmipat_definitions})
set(_ptoas_vmipat_backend_output ${_ptoas_vmipat_definitions})
if(PTOAS_VMIPAT_BINARY_CATALOG)
  set(_ptoas_vmipat_backend_output ${_ptoas_vmipat_output_dir}/VMIPATCatalog.bin)
  set(_ptoas_vmipat_backend_args --binary-output ${_ptoas_vmipat_backend_output})
endif()
add_custom_command(
  OUTPUT ${_ptoas_vmi_arity_inc} ${_ptoas_vmipat_catalog} ${_ptoas_vmipat_backend_output}
         ${_ptoas_vmipat_representation_metadata}
  COMMAND ${Python3_EXECUTABLE} -S
          ${_ptoas_vmipat_dir}/vmipat_gen.py
          --ods-json ${_ptoas_vmipat_ods_json}
          --jobs ${PTOAS_VMIPAT_JOBS}
          --arity-output ${_ptoas_vmi_arity_inc}
          --output ${_ptoas_vmipat_catalog}
          ${_ptoas_vmipat_backend_args}
          --representation-metadata-output
            ${_ptoas_vmipat_representation_metadata}
  DEPENDS ${_ptoas_vmipat_ods_json} ${_ptoas_vmipat_sources}
  COMMENT "Generating VMI arity, pattern, and representation metadata from Python"
  VERBATIM)
add_custom_target(PTO_VMIArtifactsGen
  DEPENDS ${_ptoas_vmi_arity_inc} ${_ptoas_vmipat_catalog} ${_ptoas_vmipat_backend_output}
          ${_ptoas_vmipat_representation_metadata})
add_dependencies(PTOIR PTO_VMIArtifactsGen)
target_include_directories(PTOIR PRIVATE ${_ptoas_vmipat_output_dir})
set_source_files_properties(VMI/VMI.cpp
  PROPERTIES OBJECT_DEPENDS ${_ptoas_vmi_arity_inc})
