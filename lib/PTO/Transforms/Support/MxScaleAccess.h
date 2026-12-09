// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#ifndef PTO_TRANSFORMS_SUPPORT_MXSCALEACCESS_H
#define PTO_TRANSFORMS_SUPPORT_MXSCALEACCESS_H

#include "mlir/IR/Value.h"
#include <cstdint>

namespace mlir::pto {
enum class MxScaleBank;

// Returns the byte extent of a Cube scale read, or zero if it cannot be bounded.
// Planning can use the tile shapes as bounds for dynamic valid dimensions.
uint64_t getA5MxScaleReadSize(Value lhs, Value rhs, MxScaleBank bank, bool isGemv, bool boundDynamicValid);
} // namespace mlir::pto

#endif
