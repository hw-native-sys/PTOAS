# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# Build for the pto-tblgen driver.  The top-level PTOAS CMakeLists.txt adds this
# directory, so the target is created inside that project's LLVM package and its
# .gen.inc outputs are consumed by lib/PTO/Transforms.  It can still be built on
# its own against the pinned LLVM 19.1.7 package, for example:
#
#   cmake -S tools/pto-tblgen -B /tmp/pto-tblgen-build -G Ninja
#         -DLLVM_DIR=<llvm-19-build>/lib/cmake/llvm
#
# Standalone configure owns the project; when added by the top-level PTOAS
# build the target is created inside that project's LLVM package.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  cmake_minimum_required(VERSION 3.20)
  project(pto-tblgen LANGUAGES CXX)
endif()

find_package(LLVM REQUIRED CONFIG)
find_package(MLIR REQUIRED CONFIG)

if(NOT LLVM_PACKAGE_VERSION VERSION_EQUAL "19.1.7")
  message(FATAL_ERROR "pto-tblgen is pinned to LLVM 19.1.7, found ${LLVM_PACKAGE_VERSION}")
endif()

add_executable(pto-tblgen
  pto-tblgen.cpp
  PTOODSOpSchemaEmitter.cpp
  StructuredDAGShadowEmitter.cpp
)

target_include_directories(pto-tblgen SYSTEM PRIVATE ${LLVM_INCLUDE_DIRS})
target_include_directories(pto-tblgen SYSTEM PRIVATE ${MLIR_INCLUDE_DIRS})
target_compile_features(pto-tblgen PRIVATE cxx_std_17)
separate_arguments(LLVM_DEFINITIONS_LIST NATIVE_COMMAND "${LLVM_DEFINITIONS}")
target_compile_options(pto-tblgen PRIVATE ${LLVM_DEFINITIONS_LIST} -Wall -Wextra)
target_link_libraries(pto-tblgen PRIVATE MLIRTableGen LLVMTableGen LLVMSupport)

if(NOT LLVM_ENABLE_RTTI)
  target_compile_options(pto-tblgen PRIVATE -fno-rtti)
endif()
if(NOT LLVM_ENABLE_EH)
  target_compile_options(pto-tblgen PRIVATE -fno-exceptions)
endif()
