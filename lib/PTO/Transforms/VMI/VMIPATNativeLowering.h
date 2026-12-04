// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "mlir/IR/PatternMatch.h"
#include <cstdint>

namespace mlir::pto {
bool buildVMIPATFragment(
    uint32_t row, Operation* root, ValueRange inputs, ArrayRef<Value> memrefs, PatternRewriter& builder,
    SmallVectorImpl<Value>& outputs);
bool buildVMIPATDenseFragment(
    uint32_t row, Operation* root, ValueRange inputs, ArrayRef<Value> memrefs, PatternRewriter& builder,
    SmallVectorImpl<Value>& outputs);
bool isVMIPATMemoryEffectFree(uint32_t row);
} // namespace mlir::pto
