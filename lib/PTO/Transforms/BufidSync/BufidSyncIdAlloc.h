// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#ifndef MLIR_DIALECT_PTO_TRANSFORMS_BUFIDSYNC_BUFIDSYNCIDALLOC_H
#define MLIR_DIALECT_PTO_TRANSFORMS_BUFIDSYNC_BUFIDSYNCIDALLOC_H

#include <map>
#include <string>
#include "BufidSyncAnalysis.h"

namespace mlir {
namespace pto {

class BufidSyncIdAlloc {
public:
    BufidSyncIdAlloc(
        SmallVector<VirtualBufId>& virtualBufIds, DenseMap<Operation*, BufSyncPipeBuild>& op2BufSync,
        const SyncIRs& syncIR, unsigned physicalBufIdCount, bool debugEnabled = false)
        : virtualBufIds_(virtualBufIds),
          op2BufSync_(op2BufSync),
          syncIR_(syncIR),
          physicalBufIdCount_(physicalBufIdCount),
          debugEnabled_(debugEnabled)
    {}

    bool computeLifeIntervals(std::string* error = nullptr);
    void linearScanAllocate();
    bool needsReuse() const { return maxPhysicalIdUsed_ >= static_cast<int>(physicalBufIdCount_); }
    bool reuseIds(std::string* error = nullptr);
    void compactPhysicalIds();

    const DenseMap<int, int>& getLogicToPhysical() const { return logicToPhysical_; }

private:
    void collectPipeSignature(int logicId, SmallVector<PipelineType>& pipes) const;
    unsigned getOutermostLoopBegin(Operation* op) const;
    unsigned getOutermostLoopEnd(Operation* op) const;

    // reuseIds() helpers. A single reuse iteration (reuseIdsStep) selects a
    // non-conflicting signature group, merges logic ids onto donors, and
    // recompacts; it returns false when no further reuse is possible.
    bool reuseIdsStep(int iteration, std::string* error);
    void collectLogicIdPipes(
        DenseMap<int, SmallVector<PipelineType>>& logicIdPipes, DenseMap<int, unsigned>& logicIdFirstPos) const;
    SmallVector<std::string> rankReusableSigGroups(const std::map<std::string, SmallVector<int>>& sigGroups) const;
    bool isConsecutiveOnPipe(const SmallVector<int>& ids, PipelineType pipe) const;
    bool applyMerges(const DenseMap<int, int>& mergeMap, std::string* error);

    SmallVector<VirtualBufId>& virtualBufIds_;
    DenseMap<Operation*, BufSyncPipeBuild>& op2BufSync_;
    const SyncIRs& syncIR_;
    unsigned physicalBufIdCount_;
    bool debugEnabled_;

    SmallVector<BufIdInterval> intervals_;
    DenseMap<int, int> logicToPhysical_;
    int maxPhysicalIdUsed_ = -1;
};

bool validateEmittedPhysicalIdNesting(
    func::FuncOp func, const DenseMap<Operation*, BufSyncPipeBuild>& op2BufSync,
    const DenseMap<int, int>& logicToPhysical, std::string* error = nullptr);

} // namespace pto
} // namespace mlir

#endif // MLIR_DIALECT_PTO_TRANSFORMS_BUFIDSYNC_BUFIDSYNCIDALLOC_H
