// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#ifndef MLIR_DIALECT_PTO_TRANSFORMS_INJECTSYNC_MEMORYDEPENDENTANALYZER_H
#define MLIR_DIALECT_PTO_TRANSFORMS_INJECTSYNC_MEMORYDEPENDENTANALYZER_H
 
#include "PTO/Transforms/InsertSync/SyncCommon.h"
 
namespace mlir {
namespace pto {
 
// A context-free query (e.g. code motion) must include all physical aliases.
enum class IterationRelation { Unknown, Same, Carried };

class MemoryDependentAnalyzer {
public:
  MemoryDependentAnalyzer() = default;
  ~MemoryDependentAnalyzer() = default;
 
  // 检查两组内存信息之间是否存在依赖
  bool DepBetween(const SmallVector<const BaseMemInfo *> &a,
                  const SmallVector<const BaseMemInfo *> &b,
                  DepBaseMemInfoPairVec &depBaseMemInfosVec,
                  IterationRelation relation = IterationRelation::Unknown,
                  Operation *loop = nullptr) const;
 
  // 检查两个具体的 MemInfo 是否别名
  bool MemAlias(const BaseMemInfo *a, const BaseMemInfo *b,
                IterationRelation relation = IterationRelation::Unknown,
                Operation *loop = nullptr) const;

  // For a previously established alias, return the first possible trip
  // distance in this direction. Unknown positions need protection by trip 1.
  static uint64_t firstCarriedDistance(const BaseMemInfo *src,
                                       const BaseMemInfo *dst, Operation *loop);
 
private:
  bool isGMBufferOverlap(const BaseMemInfo *a, const BaseMemInfo *b) const;

  // Proves two same-root GM accesses cannot share a byte, using the strided
  // window recorded by PTOIRTranslator. Returns false whenever no proof is
  // available, which leaves the caller's conservative answer in place.
  bool isGMWindowProvenDisjoint(const BaseMemInfo *a,
                                const BaseMemInfo *b) const;

  bool isBufferAddressRangeOverlap(const BaseMemInfo *a, const BaseMemInfo *b) const;

  bool isBufferOverlap(const BaseMemInfo *a, const BaseMemInfo *b,
                       int aIndex, int bIndex) const;
};
 
} // namespace pto
} // namespace mlir
 
#endif
