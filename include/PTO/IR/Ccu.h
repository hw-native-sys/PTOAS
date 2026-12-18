// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#ifndef PTO_IR_CCU_H
#define PTO_IR_CCU_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace mlir::pto {
bool inCcuFunction(Operation *op);
LogicalResult verifyCcuStage(Operation *op);
LogicalResult verifyCcuCall(func::CallOp call, func::FuncOp fn);
LogicalResult prepareCcuFusion(ModuleOp module, bool a5EmitC, bool autoSync);
} // namespace mlir::pto

#endif
