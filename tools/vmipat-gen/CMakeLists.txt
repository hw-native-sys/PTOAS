# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set(_ptoas_vmipat_ods_includes -I ${PROJECT_SOURCE_DIR}/include)
foreach(_inc ${MLIR_INCLUDE_DIRS})
  list(APPEND _ptoas_vmipat_ods_includes -I ${_inc})
endforeach()
file(GLOB_RECURSE _ptoas_vmipat_ods_sources CONFIGURE_DEPENDS
  ${PROJECT_SOURCE_DIR}/include/PTO/IR/*.td)
add_llvm_executable(pto-vmipat-ods-gen
  ${CMAKE_CURRENT_SOURCE_DIR}/framework/ods/ods-constraints-gen.cpp PARTIAL_SOURCES_INTENDED)
target_link_libraries(pto-vmipat-ods-gen PRIVATE MLIRTableGen LLVMTableGen LLVMSupport)
set(_ptoas_type_constraints ${PROJECT_BINARY_DIR}/vmipat/VMIPATTypeConstraints.gen.inc)
add_custom_command(
  OUTPUT ${_ptoas_type_constraints}
  COMMAND pto-vmipat-ods-gen ${_ptoas_vmipat_ods_includes}
          ${CMAKE_CURRENT_SOURCE_DIR}/framework/ods/VMIPATEmissionOps.td -o ${_ptoas_type_constraints}
  DEPENDS pto-vmipat-ods-gen ${_ptoas_vmipat_ods_sources}
          ${CMAKE_CURRENT_SOURCE_DIR}/framework/ods/VMIPATEmissionOps.td
  VERBATIM)
add_llvm_executable(pto-vmipat-type-check ${CMAKE_CURRENT_SOURCE_DIR}/framework/validation/type-check.cpp
                    ${_ptoas_type_constraints} PARTIAL_SOURCES_INTENDED)
target_include_directories(pto-vmipat-type-check PRIVATE ${PROJECT_BINARY_DIR}/vmipat)
target_link_libraries(pto-vmipat-type-check PRIVATE PTOIR MLIRAsmParser MLIRIR MLIRSupport)
