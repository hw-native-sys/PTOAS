// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

//===- PTODialect.td - PTO dialect definition --------------*- tablegen -*-===//
//===----------------------------------------------------------------------===//
//
// Defines the MLIR PTO dialect.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_PTO_IR_PTODIALECT
#define MLIR_DIALECT_PTO_IR_PTODIALECT

include "mlir/IR/OpBase.td"

//===----------------------------------------------------------------------===//
// PTO Dialect
//===----------------------------------------------------------------------===//

def PTO_Dialect : Dialect {
  let summary = "...";
  let description = [{
    ...
  }];

  let name = "pto";
  let cppNamespace = "::mlir::pto";

  let hasOperationAttrVerify = 1;
  let useDefaultTypePrinterParser = 1;
  let useDefaultAttributePrinterParser = 1;
  let extraClassDeclaration = [{
    std::optional<ParseOpHook> getParseOperationHook(
        ::llvm::StringRef opName) const override;
  }];
}

#endif // MLIR_DIALECT_PTO_IR_PTODIALECT
