# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set(LLVM_LINK_COMPONENTS
  Support
)

add_llvm_executable(pto-test-opt
  pto-test-opt.cpp
  PARTIAL_SOURCES_INTENDED
)

target_link_libraries(pto-test-opt PRIVATE
  PTOIR
  PTOTransforms
  MLIRMlirOptMain
  MLIRIR
  MLIRParser
  MLIRPass
  MLIRSupport
  MLIRFuncDialect
  MLIRArithDialect
  MLIRMemRefDialect
  MLIRMathDialect
  MLIRLLVMDialect
  MLIRSCFDialect
  MLIRControlFlowDialect
)

add_dependencies(pto-test-opt
  PTOOpsIncGen
  PTOPassesIncGen
)

add_llvm_executable(pto-vpto-scheduler-tracker-test
  pto-vpto-scheduler-tracker-test.cpp
  PARTIAL_SOURCES_INTENDED
)

target_link_libraries(pto-vpto-scheduler-tracker-test PRIVATE
  PTOIR
  PTOTransforms
  MLIRArithDialect
  MLIRFuncDialect
  MLIRIR
  MLIRParser
  MLIRSupport
)

add_dependencies(pto-vpto-scheduler-tracker-test
  PTOOpsIncGen
  PTOPassesIncGen
)

add_llvm_executable(pto-vfsimt-size-patcher-test
  pto-vfsimt-size-patcher-test.cpp
  PARTIAL_SOURCES_INTENDED
)

target_include_directories(pto-vfsimt-size-patcher-test PRIVATE
  "${CMAKE_SOURCE_DIR}/tools/ptoas"
)

target_link_libraries(pto-vfsimt-size-patcher-test PRIVATE
  PTOASVFSIMTSizePatcher
  LLVMCore
  LLVMIRReader
  LLVMSupport
  MLIRSupport
)

add_llvm_executable(pto-bisheng-scheduler-test
  pto-bisheng-scheduler-test.cpp
  PARTIAL_SOURCES_INTENDED
)

target_link_libraries(pto-bisheng-scheduler-test PRIVATE PTOASBishengScheduler)


add_llvm_executable(pto-read-envelope-test
  pto-read-envelope-test.cpp
  PARTIAL_SOURCES_INTENDED
)
target_include_directories(pto-read-envelope-test PRIVATE
  "${PROJECT_BINARY_DIR}/vmipat"
)
target_link_libraries(pto-read-envelope-test PRIVATE
  PTOTransforms
  PTOAnalysis
  PTOIR
  MLIRArithDialect
  MLIRFuncDialect
  MLIRMemRefDialect
  MLIRParser
  MLIRSupport
)
add_dependencies(pto-read-envelope-test PTOOpsIncGen PTO_VMIArtifactsGen)

add_llvm_executable(pto-vmi-mask-cost-test
  pto-vmi-mask-cost-test.cpp
  PARTIAL_SOURCES_INTENDED
)
target_include_directories(pto-vmi-mask-cost-test PRIVATE
  "${PROJECT_BINARY_DIR}/vmipat"
)
target_link_libraries(pto-vmi-mask-cost-test PRIVATE
  PTOTransforms
  PTOIR
  MLIRArithDialect
  MLIRFuncDialect
  MLIRIR
  MLIRParser
  MLIRSupport
)
add_dependencies(pto-vmi-mask-cost-test PTOOpsIncGen PTO_VMIArtifactsGen)

add_llvm_executable(pto-vmi-data-cost-test
  pto-vmi-data-cost-test.cpp
  PARTIAL_SOURCES_INTENDED
)
target_include_directories(pto-vmi-data-cost-test PRIVATE
  "${PROJECT_BINARY_DIR}/vmipat"
)
target_link_libraries(pto-vmi-data-cost-test PRIVATE
  PTOTransforms
  PTOIR
  MLIRArithDialect
  MLIRControlFlowDialect
  MLIRFuncDialect
  MLIRIR
  MLIRParser
  MLIRSupport
)
add_dependencies(pto-vmi-data-cost-test PTOOpsIncGen PTO_VMIArtifactsGen)

add_llvm_executable(pto-uf-token-model-test
  pto-uf-token-model-test.cpp
  PARTIAL_SOURCES_INTENDED
)

target_link_libraries(pto-uf-token-model-test PRIVATE PTOTransforms PTOIR MLIRIR MLIRSupport)
add_dependencies(pto-uf-token-model-test PTOOpsIncGen PTOPassesIncGen)

add_llvm_executable(pto-slot-sync-dedup-test
  pto-slot-sync-dedup-test.cpp
  PARTIAL_SOURCES_INTENDED
)

target_link_libraries(pto-slot-sync-dedup-test PRIVATE
  PTOIR
  PTOTransforms
  MLIRFuncDialect
  MLIRIR
  MLIRParser
  MLIRSupport
)

add_dependencies(pto-slot-sync-dedup-test PTOOpsIncGen PTOPassesIncGen)
