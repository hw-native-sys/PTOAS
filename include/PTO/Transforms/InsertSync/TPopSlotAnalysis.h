// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#ifndef PTO_TRANSFORMS_INSERTSYNC_TPOPSLOTANALYSIS_H
#define PTO_TRANSFORMS_INSERTSYNC_TPOPSLOTANALYSIS_H

#include "PTO/Transforms/InsertSync/SyncCommon.h"

namespace mlir::pto {

// Snapshots are keyed by the binding operation, not the tile SSA value.
// The same descriptor may be bound to different slots at different uses.
class TPopSlotAnalysis {
public:
    void build(func::FuncOp func);
    ArrayRef<BaseMemInfo> lookup(Operation *pop) const;
    // Exact number of trips, if known. With n trips a carried access
    // distance must be strictly less than n.
    static std::optional<uint64_t> tripCount(Operation *loop);

private:
    DenseMap<Operation *, SmallVector<BaseMemInfo, 1>> snapshots;
};

} // namespace mlir::pto

#endif
