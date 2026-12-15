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

#include "PTO/Transforms/InsertSync/InsertSyncAnalysis.h"
#include "PTO/Transforms/InsertSync/InsertSyncDebug.h"
#include "ColumnBroadcastSyncUtils.h"
#include "PTO/IR/PTO.h"
#include "PTO/IR/PTOMultiBuffer.h"
#include "PTO/IR/PTOSyncUtils.h"
#include "PTO/IR/PTOTypeUtils.h"
#include "PTO/Support/CodeConstants.h"
#include "PTO/Transforms/InsertSync/SyncCommon.h"
#include "PTO/Transforms/InsertSync/TPopSlotAnalysis.h"
#include "PTO/Transforms/SlotAffineAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/ErrorHandling.h"
#include <algorithm>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <utility>

#include "PTO/IR/PTO.h"
#include "PTO/IR/PTOMultiBuffer.h"
#include "PTO/IR/PTOTypeUtils.h"
#include "PTO/Support/CodeConstants.h"
#include "PTO/Transforms/InsertSync/InsertSyncAnalysis.h"
#include "PTO/Transforms/InsertSync/SyncCommon.h"
#include "PTO/Transforms/SlotAffineAnalysis.h"


#define DEBUG_TYPE "pto-insert-sync-analysis"

using namespace mlir;
using namespace mlir::pto;

namespace mlir::pto {

namespace {

static constexpr uint64_t kVectorRegisterSizeInBytes = 256U;
static constexpr unsigned kPipeVPruneMinRepeat = 16U;

static bool isTPopAccess(const BaseMemInfo *info) {
  return info && info->tpop.pop;
}

static bool isTPopDependency(
    const std::pair<const BaseMemInfo *, const BaseMemInfo *> &pair) {
  return isTPopAccess(pair.first) || isTPopAccess(pair.second);
}

// A while condition executes one more time than its after region. An
// unconditional event pair cannot straddle that boundary, even if the two
// operations are adjacent in the flattened SyncIR.
static bool crossesWhileCondition(Operation *src, Operation *dst) {
  for (auto loop = src->getParentOfType<scf::WhileOp>(); loop;
       loop = loop->getParentOfType<scf::WhileOp>()) {
    const bool fromCondition = loop.getBefore().isAncestor(src->getParentRegion());
    const bool toCondition = loop.getBefore().isAncestor(dst->getParentRegion());
    if (fromCondition != toCondition && loop->isAncestor(dst)) {
      return true;
    }
  }
  return false;
}

static bool hasReadWriteScratchDependency(
    Operation *op, const DepBaseMemInfoPairVec &dependencies) {
  auto effectsOp = dyn_cast_or_null<MemoryEffectOpInterface>(op);
  if (!effectsOp) {
    return false;
  }

  llvm::DenseSet<Value> reads;
  llvm::DenseSet<Value> writes;
  SmallVector<SideEffects::EffectInstance<MemoryEffects::Effect>, mlir::pto::kValue8> effects;
  effectsOp.getEffects(effects);
  for (const auto &effect : effects) {
    Value value = effect.getValue();
    if (!value) {
      continue;
    }
    if (isa<MemoryEffects::Read>(effect.getEffect())) {
      reads.insert(value);
    }
    if (isa<MemoryEffects::Write>(effect.getEffect())) {
      writes.insert(value);
    }
  }

  ValueRange dpsInits;
  if (auto ptoDpsOp = dyn_cast<pto::PTO_DpsInitOpInterface>(op)) {
    dpsInits = ptoDpsOp.getDpsInits();
  } else if (auto dpsOp = dyn_cast<DestinationStyleOpInterface>(op)) {
    dpsInits = dpsOp.getDpsInits();
  }
  return llvm::any_of(writes, [&reads, &dpsInits, &dependencies](Value value) {
    if (!reads.contains(value) || llvm::is_contained(dpsInits, value)) {
      return false;
    }
    return llvm::any_of(dependencies, [&value](const auto &dependency) {
      auto matches = [&value](const BaseMemInfo *info) {
        return info &&
               (info->baseBuffer == value || info->rootBuffer == value);
      };
      return matches(dependency.first) || matches(dependency.second);
    });
  });
}

struct RepeatAccessShape {
  SmallVector<int64_t, mlir::pto::kValue2> fullShape;
  SmallVector<int64_t, mlir::pto::kValue2> validShape;
  Type elementType;
};

static std::optional<RepeatAccessShape> getKnownRepeatAccessShapeFromType(Type ty) {
  if (auto tileTy = dyn_cast<TileBufType>(ty)) {
    ArrayRef<int64_t> fullShape = tileTy.getShape();
    ArrayRef<int64_t> validShape = tileTy.getValidShape();
    if (fullShape.size() != mlir::pto::kValue2 || validShape.size() != mlir::pto::kValue2) {
      return std::nullopt;
    }
    if (fullShape[0] < 0 || fullShape[1] < 0 || validShape[0] < 0 ||
        validShape[1] < 0) {
      return std::nullopt;
    }
    if (validShape[0] > fullShape[0] || validShape[1] > fullShape[1]) {
      return std::nullopt;
    }
    return RepeatAccessShape{
        SmallVector<int64_t, 2>{fullShape[0], fullShape[1]},
        SmallVector<int64_t, 2>{validShape[0], validShape[1]},
        tileTy.getElementType()};
  }

  return std::nullopt;
}

static std::optional<RepeatAccessShape> getKnownRepeatAccessShape(Value access) {
  if (!access) {
    return std::nullopt;
  }
  auto shape = getKnownRepeatAccessShapeFromType(access.getType());
  if (!shape) {
    return std::nullopt;
  }

  return shape;
}

static std::optional<BLayout> getKnownBLayout(Type ty) {
  if (auto tileTy = dyn_cast<TileBufType>(ty)) {
    int32_t layout = tileTy.getBLayoutValueI32();
    if (layout == static_cast<int32_t>(BLayout::RowMajor)) {
      return BLayout::RowMajor;
    }
    if (layout == static_cast<int32_t>(BLayout::ColMajor)) {
      return BLayout::ColMajor;
    }
  }

  return std::nullopt;
}

static bool isProvenContiguousAccess(Value access,
                                     const RepeatAccessShape &shape) {
  auto layout = getKnownBLayout(access.getType());
  if (!layout) {
    return false;
  }

  int64_t fullRow = shape.fullShape[0];
  int64_t fullCol = shape.fullShape[1];
  int64_t validRow = shape.validShape[0];
  int64_t validCol = shape.validShape[1];

  if (*layout == BLayout::RowMajor) {
    return validCol == fullCol || validRow == 1;
  }
  if (*layout == BLayout::ColMajor) {
    return validRow == fullRow || validCol == 1;
  }
  return false;
}

static std::optional<unsigned> getRepeatCountForAccess(Value access) {
  if (!access) {
    return std::nullopt;
  }
  auto shape = getKnownRepeatAccessShape(access);
  if (!shape || !isProvenContiguousAccess(access, *shape)) {
    return std::nullopt;
  }

  unsigned elemBytes = pto::getPTOStorageElemByteSize(shape->elementType);
  if (elemBytes == 0) {
    return std::nullopt;
  }

  uint64_t validElems = static_cast<uint64_t>(shape->validShape[0]) *
                        static_cast<uint64_t>(shape->validShape[1]);
  uint64_t elemsPerRepeat = kVectorRegisterSizeInBytes / elemBytes;
  if (elemsPerRepeat == 0) {
    return std::nullopt;
  }

  uint64_t repeat = (validElems + elemsPerRepeat - 1U) / elemsPerRepeat;
  if (repeat > std::numeric_limits<unsigned>::max()) {
    return std::nullopt;
  }
  return static_cast<unsigned>(repeat);
}

static bool isSameExactAccess(const BaseMemInfo *lhs, const BaseMemInfo *rhs) {
  return lhs && rhs && *lhs == *rhs;
}

static bool containsExactAccess(const SmallVector<const BaseMemInfo *> &infos,
                                const BaseMemInfo *access) {
  return llvm::any_of(infos, [&access](const BaseMemInfo *info) {
    return isSameExactAccess(info, access);
  });
}

static bool isErasedA5VectorBarrier(func::FuncOp func,
                                    const SyncOperation *sync) {
  return isTargetArchA5(func) &&
         sync->GetType() == SyncOperation::TYPE::PIPE_BARRIER &&
         sync->GetSrcPipe() == PipelineType::PIPE_V;
}

} // namespace

static constexpr unsigned kPipeStateSize =
    static_cast<unsigned>(PipelineType::PIPE_LAST) + 1U;

static bool isValidPipeIndex(PipelineType pipe) {
  return static_cast<unsigned>(pipe) < kPipeStateSize;
}

static bool isTLoadCompound(const CompoundInstanceElement *compound) {
  return compound && compound->elementOp && isa<pto::TLoadOp>(compound->elementOp);
}

static bool isTLoadToTLoadWAWExempt(const CompoundInstanceElement *nowCompound,
                                    const CompoundInstanceElement *frontCompound) {
  return isTLoadCompound(nowCompound) && isTLoadCompound(frontCompound) &&
         nowCompound->kPipeValue == PipelineType::PIPE_MTE2 &&
         frontCompound->kPipeValue == PipelineType::PIPE_MTE2;
}

// ==============================================================================
// 1. Entry Point
// ==============================================================================

void InsertSyncAnalysis::Run(bool insertBarAllAtLast) {
  syncIndex_ = syncOperations_.size();

  // The unit-flag model is structural and does not change while the insertion
  // runs; build it once so every dependency query shares the same region tree.
  ufTokenModel_ = std::make_unique<UFTokenModel>(syncIR_);
  ufTokenModel_->build();
  InitializeUFOrderedCompounds();
  ufTokenModel_->emitDeadlockDiagnostics();

  for (auto &nowElement : syncIR_) {
    if (auto *nowCompound =
            dyn_cast<CompoundInstanceElement>(nowElement.get())) {
      DealWithCompoundSync(nowCompound);
    } else if (auto *loopElement =
                   dyn_cast<LoopInstanceElement>(nowElement.get())) {
      DealWithLoopSync(loopElement);
    } else if (isa<BranchInstanceElement>(nowElement.get())) {
      continue;
    } else if (isa<PlaceHolderInstanceElement>(nowElement.get())) {
      continue;
    }
  }

  if (insertBarAllAtLast) {
    InsertLastPipeAll();
  }
}

// ==============================================================================
// 2. High-Level Traversal
// ==============================================================================

void InsertSyncAnalysis::DealWithCompoundSync(
    CompoundInstanceElement *nowCompound) {
  SyncRecordList syncRecordList;
  InsertSeqSync(nowCompound, syncIR_, 0, nowCompound->GetIndex(), syncRecordList,
                std::nullopt);
}

void InsertSyncAnalysis::DealWithLoopSync(LoopInstanceElement *nowElement) {
  // Insert backward sync by copying the loop body slice and running the same
  // sequential insertion on the copied structure.
  if (nowElement->getLoopKind() != KindOfLoop::LOOP_END) {
    return;
  }

  SyncIRs backSyncIr;
  assert(syncIR_.size() >= nowElement->endId);
  for (unsigned i = nowElement->beginId; i < nowElement->endId; i++) {
    if (auto *compound = dyn_cast<CompoundInstanceElement>(syncIR_[i].get())) {
      InsertBackForSync(compound, backSyncIr, nowElement);
    } else if (auto *loopElement =
                   dyn_cast<LoopInstanceElement>(syncIR_[i].get())) {
      auto loopKind = loopElement->getLoopKind();
      backSyncIr.emplace_back(loopElement->CloneFor(loopKind));
    } else if (auto *branchElement =
                   dyn_cast<BranchInstanceElement>(syncIR_[i].get())) {
      backSyncIr.emplace_back(
          branchElement->CloneBranch(branchElement->getBranchKind()));
    } else if (auto *placeHolderElement =
                   dyn_cast<PlaceHolderInstanceElement>(syncIR_[i].get())) {
      backSyncIr.emplace_back(placeHolderElement->Clone());
    }
  }
  InsertTPopBackEdges(*nowElement);
}

void InsertSyncAnalysis::InsertBackForSync(
    CompoundInstanceElement *nowCompound, SyncIRs &backSyncIr,
    const LoopInstanceElement *loopElement) {
  SyncRecordList syncRecordList;

  auto backCompound = std::make_unique<CompoundInstanceElement>(
      nowCompound->GetIndex(), nowCompound->defVec, nowCompound->useVec,
      nowCompound->kPipeValue, nowCompound->opName);
  backCompound->compoundCoreType = nowCompound->compoundCoreType;
  backCompound->elementOp = nowCompound->elementOp;
  backCompound->ufInfo = nowCompound->ufInfo;

  auto *backCompoundPtr = backCompound.get();
  backSyncIr.emplace_back(std::move(backCompound));

  // Insert sync between the copied commands (j+1 slice).
  InsertSeqSync(backCompoundPtr, backSyncIr, 0,
                static_cast<int>(backSyncIr.size()) - 1, syncRecordList,
                loopElement->endId);

  // Insert sync between original and copied commands to model loop-carried deps.
  InsertSeqSync(nowCompound, syncIR_, nowCompound->GetIndex(), loopElement->endId,
                syncRecordList, loopElement->endId);
}

namespace {

// The outermost structured operation containing an access in one trip.
// Its boundaries execute once even when the access is conditional or sits
// inside a zero-trip inner loop. An unguarded access is its own boundary.
struct LoopAccess {
  CompoundInstanceElement *op;
  unsigned begin;
  unsigned end;
  Block *block;
  bool touchesPop;
};

static SmallVector<LoopAccess> loopAccesses(const SyncIRs &ir,
                                           const LoopInstanceElement &loop) {
  SmallVector<LoopAccess> accesses;
  unsigned begin = 0, end = 0;
  for (unsigned i = loop.beginId + 1; i < loop.endId; ++i) {
    if (i > end) {
      begin = end = i;
      if (auto *branch = dyn_cast<BranchInstanceElement>(ir[i].get())) {
        end = branch->endId;
      } else if (auto *inner = dyn_cast<LoopInstanceElement>(ir[i].get())) {
        end = inner->endId;
      }
    }
    auto *op = dyn_cast<CompoundInstanceElement>(ir[i].get());
    if (!op) {
      continue;
    }
    bool pop = llvm::any_of(op->defVec, isTPopAccess) ||
               llvm::any_of(op->useVec, isTPopAccess);
    auto *anchor = ir[begin]->elementOp;
    accesses.push_back({op, begin, end,
                        anchor ? getSyncExecutionBlock(anchor) : nullptr, pop});
  }
  return accesses;
}

// A single static pair orders all accesses on a pipeline, regardless of
// buffer root. Keep distinct directions (e.g. V and MTE3 readers) separate.
struct TPopBackEdge {
  const LoopAccess *src;
  const LoopAccess *dst;
  DepBaseMemInfoPairVec deps;
  llvm::DenseSet<const BaseMemInfo *> buffers;

  TPopBackEdge(const LoopAccess &front, const LoopAccess &now)
      : src(&front), dst(&now) {}

  void include(const LoopAccess &front, const LoopAccess &now,
               const DepBaseMemInfoPairVec &pairs) {
    if (front.end > src->end) {
      src = &front;
    }
    if (now.begin < dst->begin) {
      dst = &now;
    }
    // Keep all physical witnesses for event allocation and prime motion.
    // Repeated sites need at most one copy of each access.
    for (const auto &pair : pairs) {
      if (!isTPopDependency(pair)) {
        continue;
      }
      bool newDst = buffers.insert(pair.first).second;
      bool newSrc = buffers.insert(pair.second).second;
      if (newDst || newSrc) {
        deps.push_back(pair);
      }
    }
  }
};

} // namespace

bool InsertSyncAnalysis::HasForwardOrder(
    const CompoundInstanceElement &front,
    const CompoundInstanceElement &now) const {
  // Reuse this proof only at the receive itself. Two derived accesses
  // without a receive anchor need their own carried coverage.
  auto isReceive = [](Operation *op) {
    auto pop = dyn_cast_or_null<pto::TPopOp>(op);
    return pop && isa<pto::TileBufType>(pop.getTile().getType());
  };
  bool received = isReceive(front.elementOp) || isReceive(now.elementOp);
  if (!received) {
    return false;
  }
  // A static handshake on either endpoint's own path orders the earlier
  // trip's source before the later trip's target. Require both ends in the
  // same block: a conditional wait or a set outside the loop cannot prove it.
  auto orders = [&](const SyncOperation *sync) {
    const bool samePipes = sync->GetSrcPipe() == front.kPipeValue &&
                           sync->GetDstPipe() == now.kPipeValue;
    const bool isForward = !sync->GetForEndIndex() && !isSlotKeyedSync(sync);
    if (!isForward || !samePipes) {
      return false;
    }
    const auto &group = syncOperations_[sync->GetSyncIndex()];
    const bool pair = group.size() == 2 && group.front()->isSyncSetType() &&
                      group.back()->isSyncWaitType();
    if (!pair) {
      return false;
    }
    auto *set = syncIR_[group.front()->GetSyncIRIndex()]->elementOp;
    auto *wait = syncIR_[group.back()->GetSyncIRIndex()]->elementOp;
    return set && wait && getSyncExecutionBlock(set) == getSyncExecutionBlock(wait);
  };
  return llvm::any_of(front.pipeAfter, orders) ||
         llvm::any_of(now.pipeBefore, orders);
}

void InsertSyncAnalysis::InsertTPopBackEdges(const LoopInstanceElement &loop) {
  auto accesses = loopAccesses(syncIR_, loop);
  auto trips = TPopSlotAnalysis::tripCount(loop.elementOp);
  if (trips && *trips <= 1) {
    return;
  }
  SmallVector<TPopBackEdge, 4> edges;
  DepBaseMemInfoPairVec deps;
  // Even a non-wrapping ring reuses the ready bit of a static TPOP
  // on its next execution. Acknowledge the wait before re-signalling
  // that bit. Only the innermost repeating loop owns the handshake.
  auto needsReadyAck = [&](const LoopAccess &reader, const LoopAccess &recv) {
    Operation *pop = recv.op->elementOp;
    const bool ordered = recv.op->GetIndex() < reader.op->GetIndex();
    if (!recv.touchesPop || !ordered || !isa_and_nonnull<TPopOp>(pop)) {
      return false;
    }
    for (auto *p = pop->getParentOp(); p && p != loop.elementOp; p = p->getParentOp()) {
      const bool repeating = isa<scf::WhileOp>(p) ||
          (isa<scf::ForOp>(p) && TPopSlotAnalysis::tripCount(p).value_or(2) > 1);
      if (repeating) {
        return false;
      }
    }
    return llvm::any_of(recv.op->pipeAfter, [&](const SyncOperation *ready) {
      const bool forward = ready->isSyncSetType() && !ready->GetForEndIndex();
      if (!forward) {
        return false;
      }
      const auto &pair = syncOperations_[ready->GetSyncIndex()];
      return pair.size() == kValue2 && pair.back()->GetSyncIRIndex() == reader.op->GetIndex();
    });
  };
  auto check = [&](const LoopAccess &front, const LoopAccess &now) {
    if (IsNoNeedToInsertSync(now.op, front.op, true)) {
      return;
    }
    deps.clear();
    bool ack = needsReadyAck(front, now);
    auto relation = ack ? IterationRelation::Same : IterationRelation::Carried;
    if (!IsMemInfoHasDependency(now.op, front.op, deps, relation, loop.elementOp)) {
      return;
    }
    // Dependency discovery stores (destination, source). A distance of
    // exactly n would first overwrite the source on the absent (n+1)st trip.
    if (trips && !ack) {
      llvm::erase_if(deps, [&](const auto &pair) {
        return isTPopDependency(pair) &&
               MemoryDependentAnalyzer::firstCarriedDistance(
                   pair.second, pair.first, loop.elementOp) >= *trips;
      });
    }
    bool touchesPop = llvm::any_of(deps, isTPopDependency);
    if (!touchesPop || HasForwardOrder(*front.op, *now.op)) {
      return;
    }
    auto match = [&](const TPopBackEdge &edge) {
      return edge.src->op->kPipeValue == front.op->kPipeValue &&
             edge.dst->op->kPipeValue == now.op->kPipeValue &&
             edge.src->block == front.block && edge.dst->block == now.block;
    };
    auto it = llvm::find_if(edges, match);
    if (it == edges.end()) {
      edges.emplace_back(front, now);
      it = std::prev(edges.end());
    }
    it->include(front, now, deps);
  };

  // A suffix search alone misses front < now and mutually exclusive arms.
  // Visit every directed pair involving a local binding exactly once.
  for (const auto &site : accesses) {
    if (!site.touchesPop) {
      continue;
    }
    for (const auto &other : accesses) {
      check(site, other);
      if (!other.touchesPop) {
        check(other, site);
      }
    }
  }

  for (auto &edge : edges) {
    auto &src = *edge.src;
    auto &dst = *edge.dst;
    if (src.block != dst.block) {
      // The final while condition has no matching after region. Drain at
      // the destination rather than leaving one side of a primed pair live.
      InsertBarrierAt(dst.begin, src.op->GetIndex(), PipelineType::PIPE_ALL,
                      loop.endId);
    } else if (src.op->kPipeValue == dst.op->kPipeValue) {
      InsertBarrierAt(dst.begin, src.op->GetIndex(), src.op->kPipeValue,
                      loop.endId);
    } else {
      // A forward-positioned requirement cannot use a primed set followed
      // by wait. Pull the wait up to the source boundary if needed so the
      // previous trip's signal is always consumed before the next set.
      unsigned wait = std::min(src.begin, dst.begin);
      InsertCrossPipeEventSync(dst.op, src.op, edge.deps, loop.endId,
                               wait, src.end);
    }
  }
}

// ==============================================================================
// 3. Sequential Sync Insertion (Core Logic)
// ==============================================================================

bool InsertSyncAnalysis::IsNoNeedToInsertSync(
    const CompoundInstanceElement *nowCompound,
    const CompoundInstanceElement *frontCompound, bool isBackwardDep) const {
    const PipelineType frontPipe = frontCompound->kPipeValue;
    const PipelineType nowPipe = nowCompound->kPipeValue;
    if (frontPipe == nowPipe && frontPipe == PipelineType::PIPE_S) {
        return true;
    }

    // A5 orders M-pipe dependencies. A3 small-output matmul pairs still
    // require memory analysis, including loop-carried dependencies.
    if (frontPipe == PipelineType::PIPE_M && nowPipe == frontPipe &&
        (isTargetArchA5(func_) ||
         (isTargetArchA3(func_) &&
          !requiresA3MatmulDependencyBarrier(frontCompound->elementOp, nowCompound->elementOp)))) {
        return true;
    }

    if (nowCompound->elementOp == frontCompound->elementOp && !isBackwardDep) {
        return true;
    }

    // Other same-pipe pairs still need analysis. If a real memory dependency is
    // present, MemAnalyze will insert a PIPE_BARRIER to serialize that pipe,
    // matching the intra-pipe synchronization expected by
    // higher-level frontends.

    return false;
}

void InsertSyncAnalysis::InsertSeqSync(
    CompoundInstanceElement *nowCompound, SyncIRs &syncElement, int begin,
    int end, SyncRecordList &syncRecordList,
    const std::optional<unsigned> &forEndIndex, bool includeEndSync) {
  const PipelineType nowPipeValue = nowCompound->kPipeValue;

  checkSyncIRIndex(syncElement, begin);
  checkSyncIRIndex(syncElement, end);

  if (includeEndSync) {
    unsigned syncIRIndex = syncElement[end]->GetIndex();
    UpdateAlreadySync(syncIR_[syncIRIndex]->pipeBefore, syncRecordList, nowPipeValue);
  }

  for (int i = end - 1; i >= begin; i--) {
    auto &frontPtr = syncElement[i];
    unsigned frontIndex = frontPtr->GetIndex();
    assert(frontIndex < syncIR_.size());
    assert(syncIR_[frontIndex] != nullptr);

    if (auto *frontCompound =
            dyn_cast<CompoundInstanceElement>(frontPtr.get())) {
      UpdateAlreadySync(syncIR_[frontIndex]->pipeAfter, syncRecordList,
                        nowPipeValue);
      InsertSync(nowCompound, frontCompound, syncRecordList, forEndIndex);
      UpdateAlreadySync(syncIR_[frontIndex]->pipeBefore, syncRecordList,
                        nowPipeValue);
    } else if (auto *loopInstance =
                   dyn_cast<LoopInstanceElement>(frontPtr.get())) {
      int skipLoop = static_cast<int>(InsertLoopSync(
          i, nowCompound, begin, loopInstance, syncElement, syncRecordList,
          forEndIndex));
      i -= skipLoop;
    } else if (auto *branchElement =
                   dyn_cast<BranchInstanceElement>(frontPtr.get())) {
      int skipBranch = static_cast<int>(InsertBranchSync(
          i, nowCompound, begin, branchElement, syncElement, syncRecordList,
          forEndIndex));
      i -= skipBranch;
    }
  }
}

unsigned InsertSyncAnalysis::InsertLoopSync(
    unsigned index, CompoundInstanceElement *nowCompound, unsigned begin,
    LoopInstanceElement *loopElement, SyncIRs &syncElement,
    SyncRecordList &syncRecordList,
    const std::optional<unsigned> &forEndIndex) {
  if (loopElement->getLoopKind() == KindOfLoop::LOOP_END) {
    SyncRecordList syncRecordForList = syncRecordList;
    unsigned newBegin =
        std::max(begin, index - (loopElement->endId - loopElement->beginId));
    // The last evaluation of a while condition exits directly. When
    // looking back from outside, visit the optional body separately so
    // even a complete event pair there cannot cover a condition access.
    unsigned newEnd = index;
    if (auto loop = dyn_cast_or_null<scf::WhileOp>(loopElement->elementOp)) {
      for (unsigned i = newBegin; i < index; ++i) {
        Operation *op = syncIR_[syncElement[i]->GetIndex()]->elementOp;
        if (op && loop.getAfter().isAncestor(op->getParentRegion())) {
          newEnd = i;
          break;
        }
      }
      if (newEnd < index) {
        InsertSeqSync(nowCompound, syncElement, static_cast<int>(newEnd),
                      static_cast<int>(index), syncRecordForList, forEndIndex);
        syncRecordForList = syncRecordList;
      }
    }
    // A wait before the first body op is also absent on the exit path.
    InsertSeqSync(nowCompound, syncElement, static_cast<int>(newBegin),
                  static_cast<int>(newEnd), syncRecordForList, forEndIndex,
                  /*includeEndSync=*/newEnd == index);
    // A loop may execute zero iterations at runtime. Keep correctness for both
    // paths by not promoting alreadySync from the loop-body traversal into the
    // outer state. We only carry syncFinder updates, matching no-else branch
    // behavior in InsertBranchSync.
    for (size_t bufferIdx = 0; bufferIdx < syncRecordList.size(); bufferIdx++) {
      syncRecordList[bufferIdx].syncFinder =
          syncRecordForList[bufferIdx].syncFinder;
    }
    return (loopElement->endId - loopElement->beginId);
  }
  return 0;
}

unsigned InsertSyncAnalysis::InsertBranchSync(
    unsigned index, CompoundInstanceElement *nowCompound, unsigned begin,
    BranchInstanceElement *branchElement, SyncIRs &syncElement,
    SyncRecordList &syncRecordList,
    const std::optional<unsigned> &forEndIndex) {
  if (branchElement->getBranchKind() == KindOfBranch::IF_END) {
    SyncRecordList syncRecordIfList = syncRecordList;

    // The indices here are positions in `syncElement` (which may be a slice
    // like backSyncIr), so compute ranges relative to `index`.
    unsigned branchIf =
        index - (branchElement->endId - branchElement->beginId);
    unsigned branchElse =
        index - (branchElement->endId - branchElement->branchId);
    unsigned branchEnd = index;

    InsertSeqSync(nowCompound, syncElement, static_cast<int>(branchIf),
                  static_cast<int>(branchElse), syncRecordIfList, forEndIndex);

    if (branchElement->branchId != branchElement->endId) {
      SyncRecordList syncRecordElseList = syncRecordList;
      InsertSeqSync(nowCompound, syncElement, static_cast<int>(branchElse),
                    static_cast<int>(branchEnd), syncRecordElseList, forEndIndex);
      MergeAlreadySync(syncRecordList, syncRecordIfList, syncRecordElseList);
    } else {
      // No else-branch: do not promote `alreadySync`, but keep syncFinder
      // updates from the then-branch.
      for (size_t bufferIdx = 0; bufferIdx < syncRecordList.size(); bufferIdx++) {
        syncRecordList[bufferIdx].syncFinder = syncRecordIfList[bufferIdx].syncFinder;
      }
    }
    return (branchElement->endId - branchElement->beginId);
  } else if (branchElement->getBranchKind() == KindOfBranch::ELSE_BEGIN &&
             index != begin) {
    assert(nowCompound->GetIndex() > branchElement->branchId);
    return (branchElement->branchId - branchElement->beginId);
  }
  return 0;
}

void InsertSyncAnalysis::MergeAlreadySync(
    SyncRecordList &syncRecordList, const SyncRecordList &syncRecordIfList,
    const SyncRecordList &syncRecordElseList) const {
  for (size_t bufferIdx = 0; bufferIdx < syncRecordList.size(); bufferIdx++) {
    for (size_t pipeIdx = 0; pipeIdx < kPipeStateSize; pipeIdx++) {
      if (syncRecordIfList[bufferIdx].alreadySync[pipeIdx] &&
          syncRecordElseList[bufferIdx].alreadySync[pipeIdx]) {
        syncRecordList[bufferIdx].alreadySync[pipeIdx] = true;
      }
    }
  }
}

// ==============================================================================
// 4. Dependency Analysis & Operation Insertion
// ==============================================================================

void InsertSyncAnalysis::InsertSync(
    CompoundInstanceElement *nowCompound, CompoundInstanceElement *frontCompound,
    SyncRecordList &syncRecordList,
    const std::optional<unsigned> &forEndIndex) {
  if (IsNoNeedToInsertSync(nowCompound, frontCompound, forEndIndex.has_value())) {
    return;
  }
  MemAnalyze(nowCompound, frontCompound, syncRecordList, forEndIndex);
}

//===----------------------------------------------------------------------===//
// Affine-disjoint carried accesses
//===----------------------------------------------------------------------===//
// An access has no loop-carried dependence on itself when it moves far enough per
// iteration that the memory two iterations touch never meets. This proves that for
// a `pto.partition_view` whose offset is affine in the induction variable of the loop
// whose back edge carries the dependence, which is the shape a store walking a tensor
// takes. Every condition is cumulative and the default is to keep the sync: each helper
// refuses the moment an input is not a compile-time constant.

/// The `scf.for` whose back edge `forEndIndex` denotes, or null.
/// THE INNERMOST ENCLOSING LOOP IS THE WRONG ANSWER, and silently so. A carried
/// dependence is analysed once per back edge, and for an access inside a nest the
/// outer back edge and the inner one are different questions: inner iterations can
/// be disjoint while the outer loop restarts and revisits the same addresses. Proving
/// disjointness against the innermost enclosing loop therefore answers the inner
/// question and applies the result to whichever edge is under analysis.
/// `forEndIndex` indexes `syncIR_`, and its element is the loop's LOOP_END marker.
/// `UpdateForOpInfo` records the op on both markers, so the loop is recovered exactly
/// rather than inferred. Note the index refers to `syncIR_` even while a back edge is
/// being analysed over the copied body slice, so it must not be resolved against the
/// SyncIRs the current traversal happens to walk.
/// Null on every path that does not resolve to an `scf.for`: an out-of-range index, an
/// element that is not a loop, a loop marker with no op, and an `scf.while`, which
/// reaches the same element type through `UpdateWhileOpInfo`. Callers must treat null
/// as "not proven".
static scf::ForOp carryingForOf(const SyncIRs &syncIR, const std::optional<unsigned> &forEndIndex) {
  if (!forEndIndex.has_value() || forEndIndex.value() >= syncIR.size()) {
    return {};
  }
  const auto *loopEl = dyn_cast_or_null<LoopInstanceElement>(syncIR[forEndIndex.value()].get());
  if (!loopEl || !loopEl->elementOp) {
    return {};
  }
  return dyn_cast<scf::ForOp>(loopEl->elementOp);
}

/// True when the back edge denoted by `forEndIndex` can take part in the UF
/// proof. `scf.for` and `scf.while` both qualify; the token model checks the
/// while body's before/after summaries and exit-state consistency.
static bool isUFSupportedCarryingLoop(
    const SyncIRs &syncIR, const std::optional<unsigned> &forEndIndex) {
  const bool invalidIndex =
      !forEndIndex.has_value() || forEndIndex.value() >= syncIR.size();
  if (invalidIndex) {
    return false;
  }
  const auto *loopEl =
      dyn_cast_or_null<LoopInstanceElement>(syncIR[forEndIndex.value()].get());
  if (!loopEl || !loopEl->elementOp) {
    return false;
  }
  return isa<scf::ForOp, scf::WhileOp>(loopEl->elementOp);
}

/// `v` as a compile-time constant index, or nullopt.
static std::optional<int64_t> constantIndexOf(Value v) {
  APInt value;
  if (!v || !matchPattern(v, m_ConstantInt(&value))) {
    return std::nullopt;
  }
  return value.getSExtValue();
}

/// How far `v` moves per iteration of `forOp`: the coefficient of its induction
/// variable, or nullopt when that is not a compile-time constant.
/// `v` qualifies when it is a sum of terms that are each either loop-invariant or a
/// constant multiple of the induction variable. A load, `iv * iv`, a select, or a
/// non-constant scale on the induction variable all yield nullopt.
/// Loop-invariance, not constant-ness, is the base case that matters: offsets are
/// built from the block index and from enclosing loops' induction variables, none of
/// which folds to a constant, but a value defined outside this loop's body cannot
/// change between its iterations.
static std::optional<int64_t> movementPerIteration(Value v, scf::ForOp forOp, unsigned depth = 0);

static std::optional<int64_t> scaledMovement(arith::MulIOp mul, scf::ForOp forOp, unsigned depth)
{
    // Only a constant scale is usable: `iv * n` with n loop-invariant but unknown
    // moves by an unknown amount, which must refuse.
    if (auto c = constantIndexOf(mul.getRhs())) {
        auto l = movementPerIteration(mul.getLhs(), forOp, depth + 1);
        if (!l) {
            return std::nullopt;
        }
        int64_t result;
        if (__builtin_mul_overflow(*l, *c, &result)) {
            return std::nullopt;
        }
        return result;
    }
    if (auto c = constantIndexOf(mul.getLhs())) {
        auto r = movementPerIteration(mul.getRhs(), forOp, depth + 1);
        if (!r) {
            return std::nullopt;
        }
        int64_t result;
        if (__builtin_mul_overflow(*r, *c, &result)) {
            return std::nullopt;
        }
        return result;
    }
    return std::nullopt;
}

static std::optional<int64_t> movementPerIteration(Value v, scf::ForOp forOp, unsigned depth)
{
    if (!v || !forOp || depth > mlir::pto::kValue8) {
        return std::nullopt;
    }
    if (v == forOp.getInductionVar()) {
        return 1;
    }
    if (forOp.isDefinedOutsideOfLoop(v) || constantIndexOf(v)) {
        return 0;
    }
    if (auto add = v.getDefiningOp<arith::AddIOp>()) {
        auto l = movementPerIteration(add.getLhs(), forOp, depth + 1);
        auto r = movementPerIteration(add.getRhs(), forOp, depth + 1);
        if (!l || !r) {
            return std::nullopt;
        }
        int64_t result;
        if (__builtin_add_overflow(*l, *r, &result)) {
            return std::nullopt;
        }
        return result;
    }
    if (auto sub = v.getDefiningOp<arith::SubIOp>()) {
        auto l = movementPerIteration(sub.getLhs(), forOp, depth + 1);
        auto r = movementPerIteration(sub.getRhs(), forOp, depth + 1);
        if (!l || !r) {
            return std::nullopt;
        }
        int64_t result;
        if (__builtin_sub_overflow(*l, *r, &result)) {
            return std::nullopt;
        }
        return result;
    }
    if (auto mul = v.getDefiningOp<arith::MulIOp>()) {
        return scaledMovement(mul, forOp, depth);
    }
    return std::nullopt;
}

/// The strides of the tensor view a `pto.partition_view` reads, as compile-time
/// constants, or nullopt when the view is not a `pto.make_tensor_view` with
/// constant strides of the expected rank.
static std::optional<SmallVector<int64_t>> viewStrides(Value source, unsigned rank) {
  auto make = source.getDefiningOp<pto::MakeTensorViewOp>();
  if (!make || make.getStrides().size() != rank) {
    return std::nullopt;
  }
  SmallVector<int64_t> strides;
  for (Value stride : make.getStrides()) {
    auto c = constantIndexOf(stride);
    if (!c) {
      return std::nullopt;
    }
    strides.push_back(*c);
  }
  return strides;
}

/// Whether the base pointer the `pto.partition_view` ultimately reads is invariant
/// across the carrying loop.
/// The disjointness proof below tracks only how the `partition_view`'s OFFSETS move
/// per iteration, scaled by the view strides. It silently assumes the underlying
/// `pto.make_tensor_view` base pointer is fixed. If that pointer instead moves with
/// the induction variable -- e.g. `moving = pto.addptr base, -i*stride` feeding the
/// view while the offset advances by `+i*stride` -- the two movements cancel and
/// every iteration lands on the same addresses, yet the offset-only math still
/// reports a non-zero shift. Dropping the dependence then deletes a real
/// cross-iteration hazard. Guard against it conservatively: require the base pointer
/// to be defined outside the loop. When it cannot be proven invariant, the caller
/// keeps the dependence. (Supporting a dynamic base would mean folding the pointer's
/// own per-iteration movement into the address-shift proof, which this does not do.)
static bool viewBaseInvariant(Value source, scf::ForOp forOp) {
  auto make = source.getDefiningOp<pto::MakeTensorViewOp>();
  if (!make) {
    return false;
  }
  return forOp.isDefinedOutsideOfLoop(make.getPtr());
}

/// Locate the single offset dimension that advances with this loop.
static std::optional<std::pair<unsigned, int64_t>> varyingOffset(ValueRange offsets, scf::ForOp forOp) {
  unsigned rank = offsets.size();
  std::optional<unsigned> varyingDim;
  int64_t coeff = 0;
  for (unsigned d = 0; d < rank; ++d) {
    auto c = movementPerIteration(offsets[d], forOp);
    if (!c) {
      return std::nullopt; // offset not affine in the induction variable
    }
    if (*c == 0) {
      continue; // affine but loop-invariant
    }
    if (varyingDim) {
      return std::nullopt; // two dimensions moving at once: not modelled
    }
    varyingDim = d;
    coeff = *c;
  }
  if (!varyingDim) {
    return std::nullopt; // nothing moves: every iteration hits the same region
  }
  return std::make_pair(*varyingDim, coeff);
}

static constexpr int64_t kMaxViewFactor = 1LL << 30;

static bool boundedViewFactor(int64_t v) { return v > -kMaxViewFactor && v < kMaxViewFactor; }

static std::optional<int64_t> viewAddressWindow(ValueRange sizes, llvm::ArrayRef<int64_t> strides) {
  unsigned rank = sizes.size();
  // Bound each factor and the accumulated address window before using it as proof.
  int64_t window = 0;
  for (unsigned d = 0; d < rank; ++d) {
    auto size = constantIndexOf(sizes[d]);
    if (!size || *size <= 0) {
      return std::nullopt;
    }
    int64_t stride = strides[d];
    if (!boundedViewFactor(*size) || !boundedViewFactor(stride)) {
      return std::nullopt;
    }
    window += (*size - 1) * std::abs(stride);
    if (!boundedViewFactor(window)) {
      return std::nullopt;
    }
  }

  return window;
}

/// Do two consecutive iterations of `view` touch disjoint memory?
/// Requires, cumulatively: a constant loop step; exactly one dimension whose offset
/// varies with the induction variable, with a compile-time constant coefficient, and
/// every other offset loop-invariant; constant sizes in every dimension; constant
/// view strides; a base pointer that does not move with the loop; and the separation
/// itself.
/// The separation is proven in ADDRESS space, not index space. Disjoint index ranges
/// imply disjoint addresses only if the layout maps distinct index tuples to
/// distinct addresses, which a strided view does not promise: two dimensions may
/// share a stride, and a stride may be zero. So the footprint is bounded directly.
/// One iteration touches addresses within `window` of its base, and the next
/// iteration's base sits `shift` away, where a `pto.partition_view` selects a
/// contiguous box -- it carries offsets and sizes and no strides, so its step within
/// each dimension is one by construction and the view stride alone gives the
/// address step. Strictly greater means the two windows cannot overlap whatever the
/// layout does, and a zero stride on the varying dimension makes `shift` zero, so it
/// refuses without needing a special case.
/// The bound is tight rather than slack: an access that walks a tensor with no gap
/// between iterations has `shift` exactly one greater than `window`, which is the
/// intended reading -- adjacent is disjoint.
static bool partitionViewIterationsDisjoint(pto::PartitionViewOp view, scf::ForOp forOp) {
  if (!view || !forOp) {
    return false;
  }

  auto step = constantIndexOf(forOp.getStep());
  if (!step || *step == 0) {
    return false;
  }

  ValueRange offsets = view.getOffsets();
  ValueRange sizes = view.getSizes();
  unsigned rank = offsets.size();
  if (rank == 0 || sizes.size() != rank) {
    return false;
  }

  std::optional<SmallVector<int64_t>> strides = viewStrides(view.getSource(), rank);
  if (!strides) {
    return false;
  }

  // The offset math below assumes a fixed base; a base that moves with the loop can
  // cancel the offset movement and alias the exact same addresses every iteration.
  if (!viewBaseInvariant(view.getSource(), forOp)) {
    return false;
  }

  auto varying = varyingOffset(offsets, forOp);
  auto window = viewAddressWindow(sizes, *strides);
  if (!varying || !window) {
    return false;
  }

  int64_t indexDelta;
  int64_t shift;
  if (__builtin_mul_overflow(varying->second, *step, &indexDelta) ||
      __builtin_mul_overflow(indexDelta, (*strides)[varying->first], &shift)) {
    return false;
  }
  if (!boundedViewFactor(indexDelta) || !boundedViewFactor(shift)) {
    return false;
  }
  return std::abs(shift) > *window;
}

/// The carried dependence `pair` claims between `element` and its own next execution
/// does not exist, because both sides are the same `pto.partition_view` and
/// consecutive iterations of it touch disjoint memory.
/// Scoped to a self pair: the general case of two different accesses proven never to
/// meet at any iteration distance needs a pairwise comparison this does not attempt.
/// The multi-address refusal below is a precondition rather than a discriminator.
/// A `pto.partition_view` source is constrained to `TensorViewType`; more than one
/// base address arises only from a multi-tile argument or `pto.subview`, neither of
/// which can inhabit that type.
static bool isCarriedSelfDepAffineDisjoint(const CompoundInstanceElement *nowCompound,
                                           const CompoundInstanceElement *frontCompound,
                                           const std::pair<const BaseMemInfo *, const BaseMemInfo *> &pair,
                                           scf::ForOp carryingFor) {
  if (nowCompound != frontCompound || !nowCompound) {
    return false;
  }
  if (!pair.first || !pair.second || !(*pair.first == *pair.second)) {
    return false;
  }
  if (pair.first->baseAddresses.size() > 1 || pair.second->baseAddresses.size() > 1) {
    return false;
  }

  // The loop under analysis, not the innermost one enclosing the access. Null means
  // the back edge did not resolve to an `scf.for`, which is never a proof of
  // disjointness.
  if (!carryingFor) {
    return false;
  }

  auto viewOf = [](const BaseMemInfo *mi) -> pto::PartitionViewOp {
    if (!mi || !mi->baseBuffer) {
      return {};
    }
    return mi->baseBuffer.getDefiningOp<pto::PartitionViewOp>();
  };
  pto::PartitionViewOp a = viewOf(pair.first);
  pto::PartitionViewOp b = viewOf(pair.second);
  if (!a || a != b) {
    return false;
  }

  return partitionViewIterationsDisjoint(a, carryingFor);
}

static bool isOutsideLoops(Operation *op) {
  for (Operation *parent = op; parent; parent = parent->getParentOp()) {
    if (isa<LoopLikeOpInterface>(parent)) {
      return false;
    }
  }
  return op != nullptr;
}

static bool canUseDescriptorSlots(const BaseMemInfo *a, const BaseMemInfo *b)
{
    // An MX scale address follows its payload and a TPOP address follows
    // the FIFO cursor. Neither can be inferred from the descriptor's slot.
    return a && b && !isTPopAccess(a) && !isTPopAccess(b) &&
           a->scope != AddressSpace::SCALING && b->scope != AddressSpace::SCALING;
}

// Returns true if a *same-iter* multi-buffer dep pair can be dropped
// because the producer's and consumer's slot SSA expressions are provably
// disjoint modulo N. Only applied to forward (non-back-edge) deps -- the
// back-edge path still needs to sync per-slot via dyn event id (the
// prefetch idiom). When the analysis is inconclusive (kUnknown / kEqual)
// the dep is kept and the existing conservative path runs.
static bool isMultiTileEventScope(AddressSpace scope)
{
    return scope == AddressSpace::MAT || scope == AddressSpace::VEC;
}

static bool hasUniformMultiTileSlotCount(const DepBaseMemInfoPairVec& depVec)
{
    size_t expected = 1;
    for (const auto& pair : depVec) {
        const bool localA = pair.first && isMultiTileEventScope(pair.first->scope);
        const bool localB = pair.second && isMultiTileEventScope(pair.second->scope);
        if (!localA && !localB) {
            continue;
        }
        size_t countA = pair.first ? pair.first->baseAddresses.size() : 1;
        size_t countB = pair.second ? pair.second->baseAddresses.size() : 1;
        size_t pairCount = std::max(countA, countB);
        if (pairCount <= 1) {
            continue;
        }
        if (expected == 1) {
            expected = pairCount;
        } else if (expected != pairCount) {
            return false;
        }
    }
    return true;
}

static bool isMultiSlotMemInfo(const BaseMemInfo* info)
{
    if (!info) {
        return false;
    }
    auto getOp = findMultiTileGetOp(info->baseBuffer);
    const bool hasMultiRoot = info->rootBuffer && isa<pto::MultiTileBufType>(info->rootBuffer.getType());
    if (!getOp && !hasMultiRoot) {
        return false;
    }
    const bool constSlot = getOp && matchPattern(getOp.getSlot(), m_Constant());
    const bool collapsedDynamic = !constSlot && (info->aliasesUnknownRange || info->allocateSize == 0);
    return info->baseAddresses.size() > 1 || collapsedDynamic;
}

static bool hasMultiSlotDescriptorDep(const DepBaseMemInfoPairVec& dependencies)
{
    return llvm::any_of(dependencies, [](const auto& pair) {
        return isMultiSlotMemInfo(pair.first) || isMultiSlotMemInfo(pair.second);
    });
}

static bool isForwardDepDroppableBySlotAffine(
    const BaseMemInfo* a, const BaseMemInfo* b, bool allowSubviewSlots, scf::ForOp loop)
{
    if (!canUseDescriptorSlots(a, b)) {
        return false;
    }
    if (allowSubviewSlots && areDisjointSubviewSlots(a->baseBuffer, b->baseBuffer)) {
        return true;
    }
    const bool supportedScope = isMultiTileEventScope(a->scope) && isMultiTileEventScope(b->scope);
    if (!supportedScope) {
        return false;
    }
    size_t aN = a->baseAddresses.size();
    size_t bN = b->baseAddresses.size();
    size_t n = std::max(aN, bN);
    if (!loop || n < kPtoMultiBufferMinNum || n > kMaxMultiBufferCount) {
        return false;
    }
    auto getA = findMultiTileGetOp(a->baseBuffer);
    auto getB = findMultiTileGetOp(b->baseBuffer);
    const bool sameFamily = haveDisjointMultiTileSlots(*a, *b, getA, getB, static_cast<unsigned>(n));
    if (!sameFamily) {
        return false;
    }
    auto proof = proveEventSlotSelectors(getA.getSlot(), getB.getSlot(), loop, static_cast<unsigned>(n));
    return proof && proof->rotation && proof->rotation->producerOffset != proof->rotation->consumerOffset;
}

// Drops *same-iteration* (forward) dependency pairs that the affine analysis
// proves touch disjoint multi-buffer slots in every iteration of the loop.
// Subviews still use a single conservative memory range on backedges, so
// pruning their forward edges inside a loop would change event priming
// without a slot-keyed event model; keep the existing loop behavior.
static void dropForwardSlotDisjointDeps(const CompoundInstanceElement* nowCompound,
                                        const CompoundInstanceElement* frontCompound, DepBaseMemInfoPairVec& depVec)
{
    Operation* now = nowCompound->elementOp;
    Operation* front = frontCompound->elementOp;
    if (!now || !front) {
        return;
    }
    const bool allowSubviewSlots = isOutsideLoops(now) && isOutsideLoops(front);
    auto nowLoop = now->getParentOfType<LoopLikeOpInterface>();
    auto frontLoop = front->getParentOfType<LoopLikeOpInterface>();
    const bool sameCarrier = nowLoop && frontLoop && nowLoop.getOperation() == frontLoop.getOperation();
    const bool uniformSlots = sameCarrier && hasUniformMultiTileSlotCount(depVec);
    auto sameLoop = uniformSlots ? dyn_cast<scf::ForOp>(nowLoop.getOperation()) : scf::ForOp();
    auto isDroppable = [allowSubviewSlots, sameLoop](const auto& pair) {
        return isForwardDepDroppableBySlotAffine(pair.first, pair.second, allowSubviewSlots, sameLoop);
    };
    depVec.erase(std::remove_if(depVec.begin(), depVec.end(), isDroppable), depVec.end());
}

// Drops carried dependency pairs whose two iterations provably touch disjoint
// memory. This case only arrives on the back-edge pass, which the forward drop
// deliberately does not look at.
static void dropCarriedDisjointDeps(
    const SyncIRs& syncIR, const CompoundInstanceElement* nowCompound, const CompoundInstanceElement* frontCompound,
    DepBaseMemInfoPairVec& depVec, const std::optional<unsigned>& forEndIndex)
{
    scf::ForOp carryingFor = carryingForOf(syncIR, forEndIndex);
    // InsertBackForSync first scans the copied slice with forEndIndex set, but
    // those pairs are still in the same iteration. Only its second scan uses an
    // original syncIR_ consumer to compare different iterations.
    const bool isCarriedTraversal = syncIR[nowCompound->GetIndex()].get() == nowCompound;
    auto isDroppableCarried = [&isCarriedTraversal, &carryingFor, &nowCompound,
                               &frontCompound](const std::pair<const BaseMemInfo*, const BaseMemInfo*>& pair) {
        // Unlike the self-only GM proof, disjoint UB rows may be accessed by
        // different operations, including mutually exclusive branch writers.
        // The row proof excludes reuse at every positive iteration distance.
        const bool hasDescriptorSlots = canUseDescriptorSlots(pair.first, pair.second) &&
                                        isMultiTileEventScope(pair.first->scope) &&
                                        isMultiTileEventScope(pair.second->scope);
        if (isCarriedTraversal && hasDescriptorSlots &&
            areSubviewIterationsDisjoint(pair.first->baseBuffer, pair.second->baseBuffer, carryingFor)) {
            return true;
        }
        return isCarriedSelfDepAffineDisjoint(nowCompound, frontCompound, pair, carryingFor);
    };
    depVec.erase(std::remove_if(depVec.begin(), depVec.end(), isDroppableCarried), depVec.end());
}

void InsertSyncAnalysis::DropUFOrderedSelfDeps(
    const CompoundInstanceElement *compound, DepBaseMemInfoPairVec &depVec) const
{
    const bool orderedByUF = ufOrderedCompounds_.count(compound->GetIndex()) != 0;
    if (!orderedByUF) {
        return;
    }
    // UF orders ACC reuse; preserve scratch and bias dependencies.
    depVec.erase(std::remove_if(depVec.begin(), depVec.end(), [&](const auto &dependency) {
        if (!dependency.first || !dependency.second) {
            return false;
        }
        if (dependency.first->scope == AddressSpace::ACC && dependency.second->scope == AddressSpace::ACC) {
            return true;
        }
        // Consecutive drains on FIX issue their GM writes in order. Do not
        // confuse that WAW with a scratch read or a bias input dependency.
        return compound->ufInfo.role == UFRole::AccStore &&
               dependency.first == dependency.second && dependency.first->scope == AddressSpace::GM &&
               llvm::is_contained(compound->defVec, dependency.first) &&
               !llvm::is_contained(compound->useVec, dependency.first);
    }), depVec.end());
}

void InsertSyncAnalysis::MemAnalyze(
    CompoundInstanceElement *nowCompound, CompoundInstanceElement *frontCompound,
    SyncRecordList &syncRecordList,
    const std::optional<unsigned> &forEndIndex)
{
    if (isAlreadySync(nowCompound, frontCompound, syncRecordList, 0)) {
        return;
    }

    // The copied prefix of InsertBackForSync is still the current trip.
    // Never reinterpret its forward dependencies as primed back edges.
    const bool carried = forEndIndex &&
        syncIR_[nowCompound->GetIndex()].get() == nowCompound;
    DepBaseMemInfoPairVec depVec;
    if (!IsMemInfoHasDependency(
            nowCompound, frontCompound, depVec,
            carried ? IterationRelation::Carried : IterationRelation::Same,
            carried ? syncIR_[*forEndIndex]->elementOp : nullptr)) {
        return;
    }

    if (forEndIndex) {
        // Forward TPOP edges were inserted by DealWithCompoundSync. The
        // complete set of carried edges is handled by InsertTPopBackEdges,
        // including sources invisible to this suffix traversal.
        llvm::erase_if(depVec, isTPopDependency);
        if (depVec.empty()) {
            return;
        }
    } else if (llvm::any_of(depVec, isTPopDependency) &&
               crossesWhileCondition(frontCompound->elementOp, nowCompound->elementOp)) {
        InsertBarrierAt(nowCompound->GetIndex(), frontCompound->GetIndex(),
                        PipelineType::PIPE_ALL, std::nullopt);
        return;
    }

    if (nowCompound == frontCompound) {
        DropUFOrderedSelfDeps(nowCompound, depVec);
        if (depVec.empty()) {
            return;
        }
    }

    // Same-iter (forward) deps: drop pairs that the affine analysis proves
    // touch disjoint slots in every iteration of the multi-buffer loop.
    // THIS drop never looks at back-edge deps: a rotating slot set still needs
    // per-slot syncing through the dyn-event-id pipeline, so a slot-disjointness
    // argument does not transfer to the back edge.
    if (!forEndIndex.has_value()) {
        dropForwardSlotDisjointDeps(nowCompound, frontCompound, depVec);
        if (depVec.empty()) {
            return;
        }
    }

    // Carried deps whose two iterations provably touch disjoint memory. Kept separate
    // from the forward drop above because this case only arrives on the back-edge pass,
    // which the forward drop deliberately does not look at.
    if (forEndIndex.has_value()) {
        dropCarriedDisjointDeps(syncIR_, nowCompound, frontCompound, depVec,
                                forEndIndex);
        if (depVec.empty()) {
            return;
        }
    }

    // A UF phase covers only the ACC portion of a dependency. Keep any other
    // dependency pair in the group so a matmul with additional scratch/bias
    // accesses still receives the required event synchronization.
    DropUFCoveredDeps(nowCompound, frontCompound, depVec, forEndIndex);
    if (depVec.empty()) {
        // Record the hand-off before returning. Without this record the next
        // traversal believes the pair was never synchronized and falls back to a
        // same-pipe barrier every iteration (issue #1694, phase A3).
        MarkUFCovered(nowCompound, frontCompound, syncRecordList);
        return;
    }

    if (CanPrunePipeVBarrier(nowCompound, frontCompound, depVec, forEndIndex)) {
        return;
    }

    // InsertBackForSync reuses the request event ids; stop once any of them is
    // already recorded for this pair.
    const bool alreadySynced =
        forEndIndex.has_value() &&
        IsAlreadySyncedForAnyEventId(nowCompound, frontCompound, depVec,
                                     syncRecordList);
    if (alreadySynced) {
        return;
    }

    InsertSyncOperation(nowCompound, frontCompound, depVec, forEndIndex);
    UpdateSyncRecordInfo(frontCompound, syncRecordList);
}

// Establish membership from canonical SyncIR before inserting any events.
// Self comparisons therefore do not depend on which UF pair was visited first.
void InsertSyncAnalysis::InitializeUFOrderedCompounds() {
  ufOrderedCompounds_.clear();
  SmallVector<CompoundInstanceElement *> endpoints;
  for (const auto &element : syncIR_) {
    auto *compound = dyn_cast<CompoundInstanceElement>(element.get());
    if (compound && compound->ufInfo.role != UFRole::None) {
      endpoints.push_back(compound);
    }
  }
  for (auto *front : endpoints) {
    for (auto *now : endpoints) {
      if (front == now || front->ufInfo.role == now->ufInfo.role) {
        continue;
      }
      std::optional<unsigned> loopEnd;
      const bool wrapsLoop = front->GetIndex() > now->GetIndex();
      if (wrapsLoop) {
        loopEnd = ufTokenModel_->enclosingLoopEnd(now->GetIndex());
        if (!loopEnd) {
          continue;
        }
      }
      DepBaseMemInfoPairVec dependencies;
      IsMemInfoHasDependency(now, front, dependencies);
      if (llvm::any_of(dependencies, [&](const auto &dependency) {
            return IsUFCoveredDependency(now, front, dependency, loopEnd);
          })) {
        ufOrderedCompounds_.insert(front->GetIndex());
        ufOrderedCompounds_.insert(now->GetIndex());
      }
    }
  }
}

void InsertSyncAnalysis::DropUFCoveredDeps(
    CompoundInstanceElement *nowCompound,
    CompoundInstanceElement *frontCompound,
    DepBaseMemInfoPairVec &depVec,
    const std::optional<unsigned> &forEndIndex) const {
    depVec.erase(
        std::remove_if(depVec.begin(), depVec.end(), [&](const auto &dependency) {
          return IsUFCoveredDependency(nowCompound, frontCompound, dependency,
                                       forEndIndex);
        }),
        depVec.end());
}

void InsertSyncAnalysis::MarkUFCovered(
    const CompoundInstanceElement *nowCompound,
    const CompoundInstanceElement *frontCompound,
    SyncRecordList &syncRecordList) const {
    const PipelineType frontPipe = frontCompound->kPipeValue;
    if (isValidPipeIndex(frontPipe)) {
      for (SyncRecord &record : syncRecordList) {
        record.alreadySyncByUF[static_cast<unsigned>(frontPipe)] = true;
      }
    }
    if (isInsertSyncDebugEnabled(InsertSyncDebugLevel::Trace)) {
      llvm::errs() << "[UF] covered " << frontCompound->opName.getStringRef()
                   << " -> " << nowCompound->opName.getStringRef() << " (pipe "
                   << static_cast<unsigned>(frontPipe) << ")\n";
    }
}

bool InsertSyncAnalysis::IsAlreadySyncedForAnyEventId(
    CompoundInstanceElement *nowCompound,
    CompoundInstanceElement *frontCompound,
    const DepBaseMemInfoPairVec &depVec,
    SyncRecordList &syncRecordList) const {
    const int eventIdNum = GetEventIdNum(depVec);
    for (int i = 1; i < eventIdNum; i++) {
        if (isAlreadySync(nowCompound, frontCompound, syncRecordList,
                          static_cast<unsigned>(i))) {
            return true;
        }
    }
    return false;
}

static bool hasUFAccAccess(const CompoundInstanceElement *compound,
                           const BaseMemInfo *access) {
  return compound && access &&
         llvm::is_contained(compound->ufInfo.accAccesses, access);
}

static bool sameUFAccRegion(const CompoundInstanceElement *nowCompound,
                            const CompoundInstanceElement *frontCompound,
                            const BaseMemInfo *nowAccess,
                            const BaseMemInfo *frontAccess) {
  if (!nowAccess || !frontAccess ||
      nowAccess->scope != pto::AddressSpace::ACC ||
      frontAccess->scope != pto::AddressSpace::ACC ||
      nowAccess->aliasesUnknownRange || frontAccess->aliasesUnknownRange ||
      nowAccess->rootBuffer != frontAccess->rootBuffer ||
      nowAccess->baseAddresses.empty() || frontAccess->baseAddresses.empty() ||
      nowAccess->allocateSize == 0 || frontAccess->allocateSize == 0 ||
      !hasUFAccAccess(nowCompound, nowAccess) ||
      !hasUFAccAccess(frontCompound, frontAccess)) {
    return false;
  }

  // The dependency was already established by MemAlias. Requiring the exact
  // root, a bounded range, and the same access records prevents UF from
  // masking an imprecise or cross-allocation alias.
  return true;
}

// A Final-phase matmul produces the accumulator that a subsequent ACC store
// writes out: the unit flag orders exactly this PIPE_M -> PIPE_FIX hand-off.
// Only the ops in the hand-off-eligible set may be removed here; newly visible
// phased ops still block the token proof but are not optimized yet.
static bool isUFMatmulToAccStore(const CompoundInstanceElement *matmul,
                                 const CompoundInstanceElement *store) {
  return matmul && store &&
         matmul->kPipeValue == PipelineType::PIPE_M &&
         store->kPipeValue == PipelineType::PIPE_FIX &&
         matmul->ufInfo.role == UFRole::MatmulProducer &&
         store->ufInfo.role == UFRole::AccStore &&
         matmul->ufInfo.handoffEligible && store->ufInfo.handoffEligible &&
         matmul->ufInfo.accPhase &&
         *matmul->ufInfo.accPhase == pto::AccPhase::Final &&
         store->ufInfo.stPhase &&
         *store->ufInfo.stPhase != pto::STPhase::Unspecified;
}

// The symmetric hand-off: a Final-phase ACC store publishes the accumulator
// that the following matmul consumes.
static bool isUFAccStoreToMatmul(const CompoundInstanceElement *store,
                                 const CompoundInstanceElement *matmul) {
  return store && matmul &&
         store->kPipeValue == PipelineType::PIPE_FIX &&
         matmul->kPipeValue == PipelineType::PIPE_M &&
         store->ufInfo.role == UFRole::AccStore &&
         matmul->ufInfo.role == UFRole::MatmulProducer &&
         store->ufInfo.handoffEligible && matmul->ufInfo.handoffEligible &&
         store->ufInfo.stPhase &&
         *store->ufInfo.stPhase == pto::STPhase::Final &&
         matmul->ufInfo.accPhase &&
         *matmul->ufInfo.accPhase != pto::AccPhase::Unspecified;
}

// The A5 unit flag is one producer/consumer token per core, not a per-tile
// state: a MAD with a Final accumulate phase publishes it (check_and_set) and a
// fixpipe with a Final store phase consumes and clears it (check_and_clear).
// The phases are only 2-bit control fields on those instructions, so a pairwise
// role/phase match proves that both ends speak the protocol, not that
// `frontCompound` is the publication `nowCompound` observes. Two Final matmuls
// publish the same token, and a store that follows both can pass its check on
// the first publication while the second producer is still writing.
// The structural proof lives in UFTokenModel: it bounds both the backward and
// forward walks to the region the pair actually shares, and wraps the backward
// walk around a loop body instead of walking out of the loop.
// No architecture gate is needed here. PTOAS only accepts a2/a3/a5, and
// pto-isa forwards the phase to the hardware on both the a2a3 and a5 backends
// (a2a3/TMatmul.hpp and a5/TMatmul.hpp both pass static_cast<uint8_t>(Phase)
// to mad). Targets that accept a phase but silently drop it (kirin9050, a6)
// are not supported by PTOAS and must not reach this path.

bool InsertSyncAnalysis::IsUFCoveredDependency(
    const CompoundInstanceElement *nowCompound,
    const CompoundInstanceElement *frontCompound,
    const std::pair<const BaseMemInfo *, const BaseMemInfo *> &dependency,
    const std::optional<unsigned> &forEndIndex) const {
  if (!nowCompound || !frontCompound) {
    return false;
  }
  const bool eligibleBoundary = frontCompound->ufInfo.handoffEligible &&
      nowCompound->ufInfo.handoffEligible;
  if (eligibleBoundary && ufTokenModel_ && !forEndIndex &&
      ufTokenModel_->isPipelineBoundaryOrdered(frontCompound->GetIndex(), nowCompound->GetIndex())) {
    return sameUFAccRegion(nowCompound, frontCompound, dependency.first, dependency.second);
  }
  if (nowCompound->kPipeValue == frontCompound->kPipeValue) {
    return false;
  }
  const bool matmulThenStore =
      isUFMatmulToAccStore(frontCompound, nowCompound);
  const bool storeThenMatmul =
      isUFAccStoreToMatmul(frontCompound, nowCompound);
  if (!matmulThenStore && !storeThenMatmul) {
    return false;
  }

  // InsertBackForSync runs two scans with forEndIndex set: the copied slice is
  // still a same-iteration body, while only the original consumer represents
  // the loop-carried pairing. Distinguishing them keeps the same-iteration
  // proof (A phase) working inside loops without letting the copied slice pay
  // the loop-body balance requirement.
  const bool nowIsOriginal =
      nowCompound->GetIndex() < syncIR_.size() &&
      syncIR_[nowCompound->GetIndex()].get() == nowCompound;
  const bool backEdge = forEndIndex.has_value() && nowIsOriginal;
  // A publish-first body carries WAR; a consume-first body carries RAW.
  // The circular token span decides coverage in either direction.
  // The loop-carried proof is defined for both `scf.for` and `scf.while`; the
  // token model checks the while body's before/after summaries and the exit
  // state. An unsupported loop kind keeps the explicit event.
  if (backEdge && !isUFSupportedCarryingLoop(syncIR_, forEndIndex)) {
    return false;
  }
  if (!ufTokenModel_ || !ufTokenModel_->isBuilt()) {
    return false;
  }
  if (!ufTokenModel_->isHandoffAdjacent(frontCompound->GetIndex(),
                                        nowCompound->GetIndex(), backEdge,
                                        forEndIndex.value_or(0))) {
    return false;
  }
  return sameUFAccRegion(nowCompound, frontCompound, dependency.first,
                         dependency.second);
}


static void collectAccReadReadDependencies(DepBaseMemInfoPairVec &rrDepVec,
                                           DepBaseMemInfoPairVec &out,
                                           bool &hasDependency) {
  for (auto &pair : rrDepVec) {
    if (pair.first && pair.first->scope == pto::AddressSpace::ACC) {
      out.push_back(pair);
      hasDependency = true;
    }
  }
}

bool InsertSyncAnalysis::IsMemInfoHasDependency(
    CompoundInstanceElement *nowCompound,
    CompoundInstanceElement *frontCompound,
    DepBaseMemInfoPairVec &depBaseMemInfosVec,
    IterationRelation relation, Operation *loop) {
  bool hasDependency = false;
  if (memAnalyzer_.DepBetween(nowCompound->useVec, frontCompound->defVec,
                              depBaseMemInfosVec, relation, loop)) {
    hasDependency = true;
  }
  if (memAnalyzer_.DepBetween(nowCompound->defVec, frontCompound->useVec,
                              depBaseMemInfosVec, relation, loop)) {
    hasDependency = true;
  }
  if (!isTLoadToTLoadWAWExempt(nowCompound, frontCompound)) {
    if (memAnalyzer_.DepBetween(nowCompound->defVec, frontCompound->defVec,
                                depBaseMemInfosVec, relation, loop)) {
      hasDependency = true;
    }
  }
  // Special hazard: ACC (L0C) read/read cross-pipe ordering.
  //
  // Some PTO-ISA sequences have semantically "read/read" patterns on ACC, but
  // executing them concurrently across pipelines can trigger device-side issues.
  if (nowCompound->kPipeValue != frontCompound->kPipeValue) {
    DepBaseMemInfoPairVec rrDepVec;
    if (memAnalyzer_.DepBetween(nowCompound->useVec, frontCompound->useVec,
                               rrDepVec, relation, loop)) {
      collectAccReadReadDependencies(rrDepVec, depBaseMemInfosVec,
                                      hasDependency);
    }
  }
  return hasDependency;
}

bool InsertSyncAnalysis::CanPrunePipeVBarrier(
    const CompoundInstanceElement *nowCompound,
    const CompoundInstanceElement *frontCompound,
    const DepBaseMemInfoPairVec &depBaseMemInfosVec,
    const std::optional<unsigned> &forEndIndex) const {
  if (forEndIndex.has_value()) {
    return false;
  }
  if (!nowCompound || !frontCompound) {
    return false;
  }
  if (nowCompound->kPipeValue != PipelineType::PIPE_V ||
      frontCompound->kPipeValue != PipelineType::PIPE_V) {
    return false;
  }
  // The same-access fast path only applies to a producer output consumed by
  // the next op. A read/write non-DPS operand is scratch state; pruning its
  // WAW dependency would allow two vector instructions to use it concurrently.
  if (hasReadWriteScratchDependency(nowCompound->elementOp,
                                    depBaseMemInfosVec) ||
      hasReadWriteScratchDependency(frontCompound->elementOp,
                                    depBaseMemInfosVec)) {
    return false;
  }
  // PIPE_V has a hardware-safe same-access chain case: exact same-access
  // dependencies from the producer result to the consumer source do not require
  // a vector-pipe barrier once the producer repeat is large enough. Keep the
  // check conservative: all dependency pairs for this candidate must describe
  // the exact same access.
  SmallVector<const BaseMemInfo *, 2> producerAccesses;
  for (const auto &pair : depBaseMemInfosVec) {
    if (isTPopDependency(pair)) {
      return false;
    }
    if (!isSameExactAccess(pair.first, pair.second)) {
      return false;
    }
    if (containsExactAccess(nowCompound->useVec, pair.first) &&
        containsExactAccess(frontCompound->defVec, pair.second)) {
      if (!llvm::is_contained(producerAccesses, pair.second)) {
        producerAccesses.push_back(pair.second);
      }
    } else {
      return false;
    }
  }
  if (producerAccesses.empty()) {
    return false;
  }
  // The caller is analyzing this specific front->now dependency. Do not look
  // for a later text-order writer here; it may belong to a different branch
  // path or a zero-trip loop body.
  for (const BaseMemInfo *producerAccess : producerAccesses) {
    auto repeat = getRepeatCountForAccess(producerAccess->baseBuffer);
    if (!repeat || *repeat < kPipeVPruneMinRepeat) {
      return false;
    }
  }
  return true;
}

void InsertSyncAnalysis::InsertPipeBarrierSync(
    const CompoundInstanceElement *nowCompound,
    const CompoundInstanceElement *frontCompound,
    const std::optional<unsigned> &forEndIndex) {
  unsigned insertBarrierId = nowCompound->GetIndex();
  PipelineType barrierPipe = frontCompound->kPipeValue;
  if (barrierPipe == PipelineType::PIPE_V &&
      isTargetArchA5(func_) &&
      sync_detail::overwritesColumnBroadcastInput(nowCompound, frontCompound, memAnalyzer_)) {
    // A5 broadcasts reread the column vector for every output row. Reusing
    // that storage through a differently shaped tile can overwrite later
    // reads even when the elementwise output dependency is ordered. PIPE_V
    // barriers are erased on A5, so drain the vector work before this reuse.
    barrierPipe = PipelineType::PIPE_ALL;
  }
  InsertBarrierAt(insertBarrierId, frontCompound->GetIndex(), barrierPipe,
                  forEndIndex);
}

void InsertSyncAnalysis::InsertBarrierAt(
    unsigned insertBarrierId, unsigned source, PipelineType barrierPipe,
    const std::optional<unsigned> &forEndIndex) {
  auto barrierOp = std::make_unique<SyncOperation>(
      SyncOperation::TYPE::PIPE_BARRIER, barrierPipe,
      barrierPipe, syncIndex_, insertBarrierId, forEndIndex);
  barrierOp->SetDepSyncIRIndex(source);
  syncIR_[insertBarrierId]->pipeBefore.push_back(barrierOp.get());
  barrierOp->SetSyncIRIndex(insertBarrierId);

  SmallVector<std::unique_ptr<SyncOperation>> newSync;
  newSync.emplace_back(std::move(barrierOp));
  syncOperations_.emplace_back(std::move(newSync));
  ++syncIndex_;
}

static bool isInCarryingLoop(const CompoundInstanceElement* element, const Operation* carryingLoopOp)
{
    if (!element || !element->elementOp) {
        return false;
    }
    auto innerLoop = element->elementOp->getParentOfType<LoopLikeOpInterface>();
    return innerLoop && innerLoop.getOperation() == carryingLoopOp;
}

static bool haveEqualEventSelectors(Value a, Value b, scf::ForOp loop, unsigned count)
{
    if (a == b) {
        return true;
    }
    auto proof = proveEventSlotSelectors(a, b, loop, count);
    return proof && (!proof->rotation || proof->rotation->producerOffset == proof->rotation->consumerOffset);
}

static std::optional<std::pair<Value, Value>> getDependencySlotSelectors(
    const DepBaseMemInfoPairVec& dependencies, scf::ForOp loop, unsigned count)
{
    std::optional<std::pair<Value, Value>> slots;
    for (const auto& pair : dependencies) {
        const bool hasDescriptorSlots = canUseDescriptorSlots(pair.first, pair.second) &&
                                        isMultiTileEventScope(pair.first->scope) &&
                                        isMultiTileEventScope(pair.second->scope);
        if (!hasDescriptorSlots) {
            return std::nullopt;
        }
        auto producerGet = findMultiTileGetOp(pair.second->baseBuffer);
        auto consumerGet = findMultiTileGetOp(pair.first->baseBuffer);
        const bool sameFamily = haveDisjointMultiTileSlots(*pair.second, *pair.first, producerGet, consumerGet, count);
        if (!sameFamily) {
            return std::nullopt;
        }
        std::pair<Value, Value> selectors{producerGet.getSlot(), consumerGet.getSlot()};
        const bool constantSlot = matchPattern(selectors.first, m_Constant()) ||
                                  matchPattern(selectors.second, m_Constant());
        const bool commonSelectors = !slots || (haveEqualEventSelectors(slots->first, selectors.first, loop, count) &&
                                               haveEqualEventSelectors(slots->second, selectors.second, loop, count));
        if (constantSlot || !commonSelectors) {
            return std::nullopt;
        }
        if (!slots) {
            slots = selectors;
        }
    }
    return slots;
}

// Prove the selectors before motion. The settled endpoints still need a
// common execution domain and boundary plan before allocation.
static int configureDynEventSlots(
    SyncOperation* setOp, SyncOperation* waitOp, const DepBaseMemInfoPairVec& depBaseMemInfosVec, int eventIdNum,
    const CompoundInstanceElement* nowCompound, const CompoundInstanceElement* frontCompound, scf::ForOp carryingFor)
{
    if (eventIdNum <= 1) {
        if (hasMultiSlotDescriptorDep(depBaseMemInfosVec)) {
            degradeSlotSyncPairToStatic(*setOp, *waitOp);
        }
        return eventIdNum;
    }
    const Operation* carryingLoopOp = carryingFor.getOperation();
    const bool sameLoop = carryingFor && isInCarryingLoop(frontCompound, carryingLoopOp) &&
                          isInCarryingLoop(nowCompound, carryingLoopOp);
    const auto count = static_cast<unsigned>(eventIdNum);
    const bool validCount = count <= kMaxMultiBufferCount;
    auto selectors = sameLoop && validCount ? getDependencySlotSelectors(depBaseMemInfosVec, carryingFor, count) :
                                             std::nullopt;
    const bool compatible = selectors && bool(proveEventSlotSelectors(selectors->first, selectors->second,
                                                                      carryingFor, count));
    if (!compatible) {
        if (hasMultiSlotDescriptorDep(depBaseMemInfosVec)) {
            degradeSlotSyncPairToStatic(*setOp, *waitOp);
        }
        return 1;
    }
    setOp->slotSSAExpr = selectors->first;
    setOp->slotCount = count;
    waitOp->slotSSAExpr = selectors->second;
    waitOp->slotCount = count;
    return eventIdNum;
}

void InsertSyncAnalysis::InsertCrossPipeEventSync(
    const CompoundInstanceElement *nowCompound,
    const CompoundInstanceElement *frontCompound,
    DepBaseMemInfoPairVec &depBaseMemInfosVec,
    const std::optional<unsigned> &forEndIndex,
    unsigned insertWaitId, unsigned insertSetId) {
  auto setOp = std::make_unique<SyncOperation>(
      SyncOperation::TYPE::SET_EVENT, frontCompound->kPipeValue,
      nowCompound->kPipeValue, syncIndex_, insertSetId, forEndIndex);
  auto waitOp = setOp->GetMatchSync(insertWaitId);
  SmallVector<Value> depRoots = GetMemInfoBuffers(depBaseMemInfosVec);
  setOp->depRootBuffers = depRoots;
  waitOp->depRootBuffers = depRoots;
  // Keep the BaseMemInfo objects too, not just their roots. The root is the
  // root ALLOCATION and is far coarser than a buffer -- many tiles share one --
  // so a consumer that needs to know *which tile* this dependency is on cannot
  // recover it from `depRoots`. Both halves get the same vector, exactly as
  // the roots do.
  SmallVector<const BaseMemInfo *> depMemInfos;
  for (const auto &memInfoPair : depBaseMemInfosVec) {
    if (memInfoPair.first) {
      depMemInfos.push_back(memInfoPair.first);
    }
    if (memInfoPair.second) {
      depMemInfos.push_back(memInfoPair.second);
    }
  }
  setOp->depMemInfos = depMemInfos;
  waitOp->depMemInfos = depMemInfos;
  setOp->SetDepSyncIRIndex(frontCompound->GetIndex());
  waitOp->SetDepSyncIRIndex(frontCompound->GetIndex());

  // Back-edge dependencies may require multi-buffer event IDs. When N
  // dyn event IDs are warranted, also plumb the per-side slot SSA so
  // codegen can lower into `pto.set_flag_dyn` / `pto.wait_flag_dyn`.
  if (forEndIndex.has_value()) {
    int eventIdNum = configureDynEventSlots(
        setOp.get(), waitOp.get(), depBaseMemInfosVec,
        GetEventIdNum(depBaseMemInfosVec), nowCompound, frontCompound,
        carryingForOf(syncIR_, forEndIndex));
    setOp->eventIdNum = eventIdNum;
    waitOp->eventIdNum = eventIdNum;
  }

  syncIR_[insertSetId]->pipeAfter.push_back(setOp.get());
  syncIR_[insertWaitId]->pipeBefore.push_back(waitOp.get());

  SmallVector<std::unique_ptr<SyncOperation>> newSync;
  newSync.emplace_back(std::move(setOp));
  newSync.emplace_back(std::move(waitOp));
  syncOperations_.emplace_back(std::move(newSync));
  ++syncIndex_;
}

void InsertSyncAnalysis::InsertSyncOperation(
    const CompoundInstanceElement *nowCompound,
    const CompoundInstanceElement *frontCompound,
    DepBaseMemInfoPairVec &depBaseMemInfosVec,
    const std::optional<unsigned> &forEndIndex) {
  PipelineType nowPipe = nowCompound->kPipeValue;
  PipelineType frontPipe = frontCompound->kPipeValue;
  if (nowPipe == frontPipe) {
    InsertPipeBarrierSync(nowCompound, frontCompound, forEndIndex);
  } else {
    InsertCrossPipeEventSync(nowCompound, frontCompound, depBaseMemInfosVec,
                             forEndIndex, nowCompound->GetIndex(),
                             frontCompound->GetIndex());
  }
  assert(syncOperations_.size() == syncIndex_);
}

// ==============================================================================
// 5. Sync Record Maintenance
// ==============================================================================

bool InsertSyncAnalysis::isAlreadySync(
    const CompoundInstanceElement *nowCompound,
    const CompoundInstanceElement *frontCompound,
    SyncRecordList &syncRecordList, unsigned recordListIndex) const {
  (void)nowCompound;
  const PipelineType frontPipe = frontCompound->kPipeValue;
  if (recordListIndex >= syncRecordList.size()) {
    return false;
  }
  if (!isValidPipeIndex(frontPipe)) {
    return false;
  }
  if (syncRecordList[recordListIndex]
          .alreadySync[static_cast<unsigned>(frontPipe)]) {
    return true;
  }
  // Unit-flag coverage is consulted only for the top-level "is this front
  // already ordered" question. Event-id reuse (recordListIndex >= 1) must not
  // treat a hardware handshake as an allocated event.
  return recordListIndex == 0 &&
         syncRecordList[recordListIndex]
             .alreadySyncByUF[static_cast<unsigned>(frontPipe)];
}

void InsertSyncAnalysis::UpdateAlreadySync(const SyncOps &syncVector,
                                           SyncRecordList &syncRecordList,
                                           const PipelineType nowPipeValue) const {
  for (auto *sync : syncVector) {
    // A slot-keyed event orders only the selected physical slot. It must not
    // make later accesses through another slot look globally synchronized.
    if (isSlotKeyedSync(sync)) {
      continue;
    }
    for (size_t bufferIdx = 0; bufferIdx < syncRecordList.size(); bufferIdx++) {
      UpdateSyncRecord(sync, syncRecordList[bufferIdx], nowPipeValue);
    }
  }
}

void InsertSyncAnalysis::UpdateSyncRecord(const SyncOperation *sync,
                                          SyncRecord &syncRecord,
                                          PipelineType nowPipeValue) const {
  PipelineType setPipeValue = sync->GetSrcPipe();
  PipelineType waitPipeValue = sync->GetDstPipe();
  // SyncCodegen erases A5 vector barriers. They cannot cover an earlier
  // broadcast read whose storage is reused after an intervening vector op.
  if (isErasedA5VectorBarrier(func_, sync)) {
    return;
  }

  // Block-sync mode behaves like a global blocking pipe-s wait.
  if (syncAnalysisMode_ == SyncAnalysisMode::BLOCKSYNC) {
    nowPipeValue = PipelineType::PIPE_S;
    waitPipeValue = PipelineType::PIPE_S;
  }

  if (!isValidPipeIndex(nowPipeValue) || !isValidPipeIndex(waitPipeValue) ||
      !isValidPipeIndex(setPipeValue)) {
    return;
  }

  auto &recordAlready = syncRecord.alreadySync;
  auto &recordFinder = syncRecord.syncFinder;

  bool barrierFinder =
      (nowPipeValue == waitPipeValue) &&
      (sync->GetType() == SyncOperation::TYPE::PIPE_BARRIER);
  if (barrierFinder) {
    recordAlready[static_cast<unsigned>(nowPipeValue)] = true;
    return;
  }

  bool canTransitivelyEliminate =
      recordAlready[static_cast<unsigned>(waitPipeValue)] ||
      (nowPipeValue == waitPipeValue);
  if (!canTransitivelyEliminate) {
    return;
  }

  if (recordFinder[sync->GetSyncIndex()] &&
      (sync->GetType() == SyncOperation::TYPE::SET_EVENT ||
       sync->GetType() == SyncOperation::TYPE::SYNC_BLOCK_SET)) {
    recordAlready[static_cast<unsigned>(setPipeValue)] = true;
  }

  if (sync->GetType() == SyncOperation::TYPE::WAIT_EVENT ||
      sync->GetType() == SyncOperation::TYPE::SYNC_BLOCK_WAIT) {
    recordFinder[sync->GetSyncIndex()] = true;
  }
}

void InsertSyncAnalysis::UpdateSyncRecordInfo(
    const CompoundInstanceElement *frontCompound,
    SyncRecordList &syncRecordList) const {
  (void)frontCompound;
  assert(!syncOperations_.empty());
  auto &syncPair = syncOperations_.back();
  assert(!syncPair.empty());

  auto *newSync = syncPair[0].get();
  if (isErasedA5VectorBarrier(func_, newSync)) {
    return;
  }
  // Dynamic event IDs cover one runtime-selected slot, not the complete pipe
  // dependency represented by this record.
  if (isSlotKeyedSync(newSync)) {
    return;
  }
  for (size_t bufferIdx = 0; bufferIdx < syncRecordList.size(); bufferIdx++) {
    if (!isValidPipeIndex(newSync->GetSrcPipe())) {
      continue;
    }
    syncRecordList[bufferIdx]
        .alreadySync[static_cast<unsigned>(newSync->GetSrcPipe())] = true;
  }
}

// ==============================================================================
// 6. Final Barrier
// ==============================================================================

void InsertSyncAnalysis::InsertLastPipeAll() {
  for (auto it = syncIR_.rbegin(); it != syncIR_.rend(); ++it) {
    auto *element = it->get();
    if (isa<PlaceHolderInstanceElement>(element)) {
      continue;
    }

    auto barrierOp = std::make_unique<SyncOperation>(
        SyncOperation::TYPE::PIPE_BARRIER, PipelineType::PIPE_ALL,
        PipelineType::PIPE_ALL, syncIndex_, element->GetIndex(), std::nullopt);
    barrierOp->MarkAutoSyncTailBarrier();

    SyncOperation *barrierRawPtr = barrierOp.get();
    SmallVector<std::unique_ptr<SyncOperation>> syncGroup;
    syncGroup.emplace_back(std::move(barrierOp));
    syncOperations_.emplace_back(std::move(syncGroup));
    syncIndex_++;

    element->pipeAfter.push_back(barrierRawPtr);
    return;
  }
}

// ==============================================================================
// 7. Helpers
// ==============================================================================

SmallVector<Value> InsertSyncAnalysis::GetMemInfoBuffers(
    const DepBaseMemInfoPairVec &depBaseMemInfosVec) const {
  llvm::DenseSet<Value> touchedBuffer;
  SmallVector<Value> result;
  for (auto &pair : depBaseMemInfosVec) {
    if (pair.first && pair.first->rootBuffer) {
      touchedBuffer.insert(pair.first->rootBuffer);
    }
    if (pair.second && pair.second->rootBuffer) {
      touchedBuffer.insert(pair.second->rootBuffer);
    }
  }
  for (auto v : touchedBuffer) {
    result.push_back(v);
  }
  llvm::sort(result, [](Value lhs, Value rhs) {
    return lhs.getAsOpaquePointer() < rhs.getAsOpaquePointer();
  });
  return result;
}

int InsertSyncAnalysis::GetEventIdNum(
    const DepBaseMemInfoPairVec &depBaseMemInfosVec) const {
  // A back-edge dependency benefits from N dynamic event IDs whenever at
  // least one side is a multi-buffer access. We detect that from the
  // BaseMemInfo's `baseAddresses` size, which the translator and alias
  // propagation keep aligned with the represented slot set:
  //   - kSingle / const-slot              : size == 1
  //   - dyn-slot (PTOIRTranslator default) : size == N (all slots, conservative)
  // For the alias to even reach this point both sides share a root, so the
  // slot count derived from either side's full address set should be the
  // same N. We pick the max to be robust against accidental narrowing.
  int eventIdNum = 1;
  for (const auto &pair : depBaseMemInfosVec) {
    // FIFO candidates are physical alternatives, not dynamic event lanes.
    if (isTPopDependency(pair)) {
      return 1;
    }
    bool isLocalA =
        pair.first && (pair.first->scope == pto::AddressSpace::MAT ||
                       pair.first->scope == pto::AddressSpace::VEC);
    bool isLocalB =
        pair.second && (pair.second->scope == pto::AddressSpace::MAT ||
                        pair.second->scope == pto::AddressSpace::VEC);
    if (!isLocalA && !isLocalB) {
      continue;
    }
    size_t aN = pair.first ? pair.first->baseAddresses.size() : 1;
    size_t bN = pair.second ? pair.second->baseAddresses.size() : 1;
    int pairN = static_cast<int>(std::max(aN, bN));
    if (pairN <= 1) {
      continue;
    }
    if (eventIdNum == 1) {
      eventIdNum = pairN;
    } else if (eventIdNum != pairN) {
      // Multiple dep pairs disagreeing on N: fall back to single event id
      // for safety. With more work this could be relaxed by per-pair
      // multi-buffer reasoning.
      return 1;
    }
  }
  return eventIdNum;
}

bool InsertSyncAnalysis::IsGMHazard(
    const CompoundInstanceElement *nowCompound,
    const CompoundInstanceElement *frontCompound) const {
  auto hasGM = [](const SmallVector<const BaseMemInfo *> &vec) {
    for (const auto *info : vec) {
      if (info->scope == pto::AddressSpace::GM) {
        return true;
      }
    }
    return false;
  };

  bool frontWritesGM = hasGM(frontCompound->defVec);
  bool frontReadsGM = hasGM(frontCompound->useVec);

  bool nowWritesGM = hasGM(nowCompound->defVec);
  bool nowReadsGM = hasGM(nowCompound->useVec);
  if (frontWritesGM && nowReadsGM) {
    return true; // RAW
  }
  if (frontReadsGM && nowWritesGM) {
    return true; // WAR
  }
  if (frontWritesGM && nowWritesGM) {
    return true; // WAW
  }

  // RAR is considered safe for GM in this simplified model.
  return false;
}

} // namespace mlir::pto
