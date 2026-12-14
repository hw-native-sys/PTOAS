// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "PTO/Transforms/InsertSync/SyncCommon.h"
#include "PTO/Support/CodeConstants.h"

namespace mlir::pto {
// Outstanding physical lanes at a loop boundary. The first set or wait on
// each lane determines whether a token must already be present.
inline uint32_t getPendingSlots(
    unsigned phase, unsigned producer, unsigned consumer, unsigned count, bool producerFirst)
{
    const bool validCount = count >= mlir::pto::kValue2 && count <= kMaxMultiBufferCount;
    if (!validCount || phase >= count || producer >= count || consumer >= count) {
        return 0;
    }
    // The guard above already excludes a zero `count`; the safe divisor is what
    // lets the remainders be checked without a division by zero (G.EXP.22).
    unsigned safeCount = count > 0 ? count : 1;
    uint32_t mask = 0;
    for (unsigned lane = 0; lane < count; ++lane) {
        unsigned firstSet = (lane + 2 * count - phase - producer) % safeCount;
        unsigned firstWait = (lane + 2 * count - phase - consumer) % safeCount;
        bool pending = producerFirst ? firstWait < firstSet : firstWait <= firstSet;
        if (pending) {
            mask |= uint32_t{1} << lane;
        }
    }
    return mask;
}

} // namespace mlir::pto
