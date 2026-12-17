// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#ifndef PTO_TRANSFORMS_INSERTSYNC_VECTORWRITECOMPLETION_H
#define PTO_TRANSFORMS_INSERTSYNC_VECTORWRITECOMPLETION_H

#include "PTO/Transforms/InsertSync/SyncCommon.h"
#include "llvm/ADT/SetVector.h"

namespace mlir::pto {

/// Returns where an MTE3-only tail would leave a Vector GM write pending.
using PendingVectorReturns = llvm::SmallSetVector<Operation*, 4>;
PendingVectorReturns getPendingVectorReturns(func::FuncOp func, const SyncIRs& syncIR);

/// Complete A5 Vector GM writes on the single-node and all-placeholder paths
/// where the normal dependency analysis does not request a tail barrier.
void completeVectorWrites(func::FuncOp func, const SyncIRs& syncIR, bool debug = false);

} // namespace mlir::pto

#endif // PTO_TRANSFORMS_INSERTSYNC_VECTORWRITECOMPLETION_H
