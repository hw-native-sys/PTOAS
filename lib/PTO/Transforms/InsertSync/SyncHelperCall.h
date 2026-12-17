// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#ifndef PTO_TRANSFORMS_INSERTSYNC_SYNCHELPERCALL_H
#define PTO_TRANSFORMS_INSERTSYNC_SYNCHELPERCALL_H

#include "PTO/IR/PTO.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

#include <cstdint>
#include <optional>

namespace mlir::pto {

enum class A5MxScaleCallKind { Unrelated, Modeled, Opaque };
enum class PipelineType : uint32_t;

bool isMxTileOp(Operation* op);
bool hasImplicitMxScaleAccess(Operation* op);
bool isScaleStorage(Value value);
bool hasHelperCallFences(Operation* call);
bool isPipeAllBarrier(Operation* op);
func::FuncOp lookupSyncHelper(func::CallOp call);
std::optional<PipelineType> getSyncHelperPipe(func::FuncOp callee);
StringRef getSyncHelperEffect(func::FuncOp callee, OpOperand& operand);

// Body inspection is only legal when the caller owns the whole module.
A5MxScaleCallKind classifyA5MxScaleCall(Operation* call, bool inspectHelperBodies);

} // namespace mlir::pto

#endif // PTO_TRANSFORMS_INSERTSYNC_SYNCHELPERCALL_H
