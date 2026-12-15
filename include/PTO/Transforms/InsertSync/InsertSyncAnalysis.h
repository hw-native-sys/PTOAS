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

#ifndef MLIR_DIALECT_PTO_TRANSFORMS_INSERTSYNCANALYSIS_H
#define MLIR_DIALECT_PTO_TRANSFORMS_INSERTSYNCANALYSIS_H
 
#include "PTO/Transforms/InsertSync/SyncCommon.h"
#include "PTO/Transforms/InsertSync/MemoryDependentAnalyzer.h"
#include "PTO/Transforms/InsertSync/UFTokenModel.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/ADT/DenseSet.h"
#include <array>
#include <memory>
 
namespace mlir {
namespace pto {
 
struct SyncRecord {
  // Record pipes that have already been waited for (per multi-buffer slot).
  //
  // Use PIPE_LAST + 1 to keep indices stable even if PIPE_UNASSIGNED (99)
  // appears transiently in intermediate states.
  std::array<bool, static_cast<unsigned>(PipelineType::PIPE_LAST) + 1U>
      alreadySync{false};

  // Pipes whose ordering was provided by a unit-flag handshake rather than an
  // inserted event. Kept apart from `alreadySync` so event-id reuse never
  // mistakes a hardware handshake for an allocated event.
  std::array<bool, static_cast<unsigned>(PipelineType::PIPE_LAST) + 1U>
      alreadySyncByUF{false};

  // Record the pairing status of set/wait within a syncIndex.
  llvm::DenseMap<int, bool> syncFinder;
};
 
using SyncRecordList = std::array<SyncRecord, kMaxMultiBufferCount>;
 
class InsertSyncAnalysis {
public:
  InsertSyncAnalysis(SyncIRs &syncIR,
                     MemoryDependentAnalyzer &memDepAnalyzer,
                     SyncOperations &syncOperations, func::FuncOp func,
                     SyncAnalysisMode syncAnalysisMode =
                         SyncAnalysisMode::NORMALSYNC)
      : syncIR_(syncIR), 
        memAnalyzer_(memDepAnalyzer),
        syncOperations_(syncOperations), 
        func_(func),
        syncAnalysisMode_(syncAnalysisMode) {}
 
  ~InsertSyncAnalysis() = default;
 
  /// 入口函数：执行分析并注入同步
  /// insertBarAllAtLast: 是否在最后插入一个全局 Barrier (通常需要)
  void Run(bool insertBarAllAtLast = true);
 
private:
  // --- Data Members ---
  SyncIRs &syncIR_;
  MemoryDependentAnalyzer &memAnalyzer_;
  SyncOperations &syncOperations_;
  func::FuncOp func_;
  SyncAnalysisMode syncAnalysisMode_;
  std::unique_ptr<UFTokenModel> ufTokenModel_;
  // Compounds whose ACC hand-off is proven before dependency traversal. A same-element
  // back-edge pair has no event left to read from pipeAfter/pipeBefore, so this
  // set restores the transitive suppression that event insertion used to give.
  llvm::DenseSet<unsigned> ufOrderedCompounds_;

  void InitializeUFOrderedCompounds();
  // 全局同步索引计数
  unsigned syncIndex_{0};
 
private:
  // --- Core Logic Methods ---
 
  /// 主调度器：处理 Compound (Op) 节点的同步
  void DealWithCompoundSync(CompoundInstanceElement *nowCompound);
 
  /// 递归调度器：处理 Loop 节点
  void DealWithLoopSync(LoopInstanceElement *nowElement);
 
  /// 核心算法：在前向扫描中，尝试插入同步
  /// 遍历 range [begin, end) 之间的节点
  void InsertSeqSync(CompoundInstanceElement *nowCompound, 
                     SyncIRs &syncElement,
                     int begin, int end, 
                     SyncRecordList &syncRecordList,
                     const std::optional<unsigned> &forEndIndex,
                     bool includeEndSync = true);
                     
  /// 处理 Loop 内部的递归调用
  unsigned InsertLoopSync(
    unsigned index, CompoundInstanceElement *nowCompound, unsigned begin,
    LoopInstanceElement *loopElement, SyncIRs &syncElement,
    SyncRecordList &syncRecordList,
    const std::optional<unsigned> &forEndIndex);

  unsigned InsertBranchSync(
    unsigned index, CompoundInstanceElement *nowCompound, unsigned begin,
    BranchInstanceElement *branchElement, SyncIRs &syncElement,
    SyncRecordList &syncRecordList,
    const std::optional<unsigned> &forEndIndex);

  /// 合并两个分支的同步状态 (Intersection)
  void MergeAlreadySync(SyncRecordList &syncRecordList,
                              const SyncRecordList &syncRecordIfList,
                              const SyncRecordList &syncRecordElseList) const;
 
  // --- Dependency & Sync Insertion ---

  /// Inset backward sync with LoopInstanceElement's end by copying a loop body
  /// slice and running the sequential inserter on the copied structure.
  void InsertBackForSync(CompoundInstanceElement *nowCompound,
                         SyncIRs &backSyncIr,
                         const LoopInstanceElement *loopElement);

  /// A local FIFO can wrap across sites in either static order and across
  /// disjoint arms. Collect those requirements before choosing event anchors.
  void InsertTPopBackEdges(const LoopInstanceElement &loop);

  bool HasForwardOrder(const CompoundInstanceElement &front,
                       const CompoundInstanceElement &now) const;
 
  /// 检查 nowCompound 和 frontCompound 是否需要同步
  void InsertSync(CompoundInstanceElement *nowCompound,
                  CompoundInstanceElement *frontCompound,
                  SyncRecordList &syncRecordList,
                  const std::optional<unsigned> &forEndIndex);
 
  /// 调用 memAnalyzer 判断内存依赖
  void MemAnalyze(CompoundInstanceElement *nowCompound,
                  CompoundInstanceElement *frontCompound,
                  SyncRecordList &syncRecordList,
                  const std::optional<unsigned> &forEndIndex);
 
  /// 判断两个节点是否存在 RAW/WAR/WAW 依赖
  bool IsMemInfoHasDependency(CompoundInstanceElement *nowCompound,
                              CompoundInstanceElement *frontCompound,
                              DepBaseMemInfoPairVec &depBaseMemInfosVec,
                              IterationRelation relation = IterationRelation::Unknown,
                              Operation *loop = nullptr);

  /// Return true only when PTO unit-flag semantics cover this exact memory
  /// dependency. Unknown aliases, branches, and loop-carried dependencies are
  /// intentionally conservative.
  bool IsUFCoveredDependency(
      const CompoundInstanceElement *nowCompound,
      const CompoundInstanceElement *frontCompound,
      const std::pair<const BaseMemInfo *, const BaseMemInfo *> &dependency,
      const std::optional<unsigned> &forEndIndex) const;
 
  /// 实际创建 SyncOperation 对象并插入列表
  void InsertSyncOperation(const CompoundInstanceElement *nowCompound,
                           const CompoundInstanceElement *frontCompound,
                           DepBaseMemInfoPairVec &depBaseMemInfosVec,
                           const std::optional<unsigned> &forEndIndex);
  
  /// Insert a PIPE_BARRIER sync for same-pipe dependencies
  void InsertPipeBarrierSync(const CompoundInstanceElement *nowCompound,
                             const CompoundInstanceElement *frontCompound,
                             const std::optional<unsigned> &forEndIndex);

  void InsertBarrierAt(unsigned anchor, unsigned source, PipelineType pipe,
                       const std::optional<unsigned> &forEndIndex);
  
  /// Insert a SET_EVENT / WAIT_EVENT sync pair for cross-pipe dependencies
  void InsertCrossPipeEventSync(const CompoundInstanceElement *nowCompound,
                                const CompoundInstanceElement *frontCompound,
                                DepBaseMemInfoPairVec &depBaseMemInfosVec,
                                const std::optional<unsigned> &forEndIndex,
                                unsigned insertWaitId, unsigned insertSetId);
 
  // --- Utility Methods ---
 
  /// 检查是否已经同步过 (Transitive Dependency Elimination)
  bool isAlreadySync(const CompoundInstanceElement *nowCompound,
                           const CompoundInstanceElement *frontCompound,
                           SyncRecordList &syncRecordList,
                           unsigned recordListIndex) const;

  bool CanPrunePipeVBarrier(
      const CompoundInstanceElement *nowCompound,
      const CompoundInstanceElement *frontCompound,
      const DepBaseMemInfoPairVec &depBaseMemInfosVec,
      const std::optional<unsigned> &forEndIndex) const;

  /// Drop dependency pairs whose ACC portion is already ordered by a UF phase;
  /// any remaining pair keeps the group's event synchronization.
  void DropUFOrderedSelfDeps(const CompoundInstanceElement *compound,
                             DepBaseMemInfoPairVec &depVec) const;

  void DropUFCoveredDeps(CompoundInstanceElement *nowCompound,
                         CompoundInstanceElement *frontCompound,
                         DepBaseMemInfoPairVec &depVec,
                         const std::optional<unsigned> &forEndIndex) const;

  /// Record a fully UF-covered pair in the traversal's sync record. The mark is
  /// tagged as unit-flag coverage so event-id reuse never counts it as an event.
  void MarkUFCovered(const CompoundInstanceElement *nowCompound,
                     const CompoundInstanceElement *frontCompound,
                     SyncRecordList &syncRecordList) const;

  /// True when any request event id (1..N-1) already has a recorded sync.
  bool IsAlreadySyncedForAnyEventId(
      CompoundInstanceElement *nowCompound,
      CompoundInstanceElement *frontCompound,
      const DepBaseMemInfoPairVec &depVec,
      SyncRecordList &syncRecordList) const;

  /// 更新 SyncRecord (当插入新同步后)
  void UpdateAlreadySync(const SyncOps &syncVector,
                         SyncRecordList &syncRecordList,
                         const PipelineType nowPipeValue) const;
                            
  void UpdateSyncRecordInfo(const CompoundInstanceElement *frontCompound,
                            SyncRecordList &syncRecordList) const;
 
  void UpdateSyncRecord(const SyncOperation *sync, SyncRecord &syncRecord,
                              PipelineType nowPipeValue) const;
                        
  void InsertLastPipeAll();
  
  /// 快速判断是否不需要插入同步 (Fast Path Pruning)
  /// isBackwardDep: 是否是跨循环迭代的依赖 (Back-edge)
  bool IsNoNeedToInsertSync(const CompoundInstanceElement *nowCompound,
                            const CompoundInstanceElement *frontCompound,
                            bool isBackwardDep) const;
 
  /// 获取依赖对涉及的 Event ID 数量 (用于 Multi-Buffer 分析)
  int GetEventIdNum(const DepBaseMemInfoPairVec &depBaseMemInfosVec) const;
 
  /// 辅助函数：获取所有涉及的 Buffer (用于 LCA 计算，虽然现在简化了，保留接口)
  SmallVector<Value> GetMemInfoBuffers(const DepBaseMemInfoPairVec &depBaseMemInfosVec) const;
 
  /// 判断两个操作是否构成GM的读写冲突
  bool IsGMHazard(const CompoundInstanceElement *nowCompound,
                  const CompoundInstanceElement *frontCompound) const;
 
  // 暂时不需要处理 unlikely scope, block sync, virtual pipe 等复杂逻辑
};
 
} // namespace pto
} // namespace mlir
 
#endif // MLIR_DIALECT_PTO_TRANSFORMS_INSERTSYNCANALYSIS_H
