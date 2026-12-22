// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#ifndef PTO_TRANSFORMS_CVVF_H
#define PTO_TRANSFORMS_CVVF_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

namespace mlir::pto {
/// Verified effects of an address-parameterized VF. The body, not an external
/// annotation, is authoritative. Unknown effects are an error.
struct CVVFEffects {
    SmallVector<bool> reads;
    SmallVector<bool> writes;
};
FailureOr<CVVFEffects> getCVVFEffects(func::FuncOp function);
FailureOr<CVVFEffects> getCVVFEffects(func::CallOp call);
Value getCVStorageRoot(Value value);
std::unique_ptr<Pass> createCVOutlineVFPass();
std::unique_ptr<Pass> createCVValidateVFPass();
std::unique_ptr<Pass> createCVApplySchedulePass(bool inferMinimumSlots = false, bool drainVFCalls = true);
std::unique_ptr<Pass> createCVBindSharedStoragePass();
/// Analyze prepared VFs with their final, uniquely bound UB call operands.
std::unique_ptr<Pass> createCVInsertVecScopeMemBarPass();
} // namespace mlir::pto
#endif
