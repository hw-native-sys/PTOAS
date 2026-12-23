// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#ifndef PTO_TRANSFORMS_PASSES_PTOPLANMEMORYPOLICY_H
#define PTO_TRANSFORMS_PASSES_PTOPLANMEMORYPOLICY_H

#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/SmallVector.h"
#include <cstdint>

namespace mlir::pto {
class AllocTileOp;

enum class DestinationAccess { Unknown, ReadOrReadWrite, WriteOnly };

// Deferring the first write requires a definite write and no possible read.
DestinationAccess classifyDestinationAccess(Operation* op, Value value);

struct InplacePolicy {
    bool notInplaceSafe = false;
    SmallVector<unsigned> forbidOutputAliasOperands;
    SmallVector<Value> forbidOutputAliasValues;
};

// Address projections do not observe buffer contents. Region branches are
// deliberately excluded: their entry operands can carry data across backedges.
bool isRootProjectionOp(Operation* op);

// Returns true iff `lhs` (rooted at `lhsRoot`) and `rhs` (rooted at `rhsRoot`)
// map every logical element position to the exact same byte address and width
// when both roots share a base offset.
bool operandsCanSafelyCoPlace(
    Value lhs, Value lhsRoot, uint64_t lhsSlotBytes, Value rhs, Value rhsRoot, uint64_t rhsSlotBytes);

// Per-operation in-place aliasing policy for local memory planning.
InplacePolicy getInplacePolicy(Operation* op);

// Returns true only when `op` is semantically guaranteed to write every logical
// element of its destination `init` operand (default false for partial-write
// and unmodelled ops such as tsetval, tinsert, tscatter, tpart*) and `init`
// covers the entire `root` storage without subviews or partial valid shapes.
bool opMustFullyOverwriteRoot(Operation* op, Value init, Value root, uint64_t rootRawSlotBytes);

// Returns true when `allocTile` is an A5-ignored temporary buffer operand.
bool isA5IgnoredTmpAlloc(AllocTileOp allocTile);
} // namespace mlir::pto

#endif
