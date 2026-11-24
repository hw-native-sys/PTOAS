// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

//===- pto-tblgen.cpp - PTOAS TableGen driver -----------------------------===//
//
// Part of tools/pto-tblgen, wired into the top-level PTOAS build.
//
// TableGen driver for PTO ODS and structured DAG validation backends. It parses
// the requested .td file exactly like llvm-tblgen and dispatches to the backend
// selected by the registered -gen-* option.
//
// The main build runs this driver from lib/PTO/Transforms/CMakeLists.txt; its
// outputs are build-directory .gen.inc files, with real target dependencies
// on the ODS sources.
//===----------------------------------------------------------------------===//

#include "PTOODSOpSchemaEmitter.h"
#include "StructuredDAGShadowEmitter.h"

#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/TableGen/Main.h"
#include "llvm/TableGen/TableGenBackend.h"

static llvm::TableGen::Emitter::Opt GenPTOODSOpSchema(
    "gen-ods-op-schema", emitPTOODSOpSchema,
    "Generate the PTO ODS operation schema");
static llvm::TableGen::Emitter::Opt GenStructuredDAGShadow(
    "gen-structured-dag-shadow", emitStructuredDAGShadow,
    "Validate and print structured DAG operations against MLIR ODS");

int main(int argc, char **argv) {
  // TableGenMain reads the parsed cl::opt values (input, -I, -o) and dispatches
  // to the emitter selected by the registered -gen-* option, so the command
  // line must be parsed first, exactly as llvm-tblgen does.
  llvm::InitLLVM initLLVM(argc, argv);
  llvm::cl::ParseCommandLineOptions(argc, argv);
  return llvm::TableGenMain(argv[0]);
}
