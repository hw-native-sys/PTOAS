// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#ifndef PTO_TRANSFORMS_INSERTSYNC_TINSERTWRITEREGION_H
#define PTO_TRANSFORMS_INSERTSYNC_TINSERTWRITEREGION_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include <cstdint>

namespace mlir::pto {

class TileBufType;
struct BaseMemInfo;

uint64_t getMatTileFootprintBytes(TileBufType type, uint64_t storageBytes);
void widenMatViewAccessFootprint(Value view, BaseMemInfo& info);
bool canRefineTInsertWrites(func::FuncOp func);
bool hasMatchingTilePhysicalShape(Value tile);

// Shared with the translator so addresses and indices use identical cast semantics.
bool getConstIndexValue(Value value, int64_t& out);

} // namespace mlir::pto

#endif
