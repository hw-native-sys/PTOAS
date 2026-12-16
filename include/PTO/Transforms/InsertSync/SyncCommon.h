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

#ifndef MLIR_DIALECT_PTO_TRANSFORMS_SYNC_COMMON_H
#define MLIR_DIALECT_PTO_TRANSFORMS_SYNC_COMMON_H
 
#include <cstddef>
#include <utility>

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include <deque>
#include <string>
#include <map>
#include <algorithm>
#include <memory>
#include <optional>
#include <vector>
 
#include "mlir/IR/Value.h"
#include "mlir/IR/Operation.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
 
// 引入 PTO Dialect 定义 (获取 AddressSpace 等)
#include "PTO/Support/CodeConstants.h"
#include "PTO/IR/PTO.h"
#include "PTO/IR/TileProvenance.h"
 
namespace mlir {
class DominanceInfo;

namespace pto {

inline constexpr size_t kMaxMultiBufferCount = 16;

enum class SyncAnalysisMode {
  NORMALSYNC, // 核内同步 (Intra-Core): 解决流水线冒险
  BLOCKSYNC   // 核间同步 (Inter-Core): 解决 CV 分离后的通讯
};
 
/// Pipeline 类型定义 (对应硬件流水线)
/// 必须与 PTOIRTranslator 中的 getOpPipeline 保持一致
enum class PipelineType : uint32_t {
  PIPE_S = 0,
  PIPE_V = 1,
  PIPE_M = 2,
  PIPE_MTE1 = 3,   // L1 -> L0
  PIPE_MTE2 = 4,   // GM -> L1 (Load)
  PIPE_MTE3 = 5,   // L1 -> GM (Store)
  PIPE_ALL = 6,    // Barrier
  
  // 预留/扩展
  PIPE_MTE4 = 7,
  PIPE_MTE5 = 8,
  PIPE_V2 = 9,
  PIPE_FIX = 10,
  
  // 虚拟 Pipe (如果有)
  VIRTUAL_PIPE_MTE2_L1A = 11,
  VIRTUAL_PIPE_MTE2_L1B = 12,
  
  PIPE_NUM = 13,
  PIPE_UNASSIGNED = 99,
  PIPE_LAST = PIPE_UNASSIGNED
};
 
// 辅助函数：获取 Pipeline 数量
static constexpr unsigned getPipeNum() {
  return static_cast<unsigned>(PipelineType::PIPE_LAST);
}
 
/// 核心类型定义：对应计算单元类型
enum class TCoreType {
  VECTOR,
  CUBE,
  CUBE_OR_VECTOR,
  CUBE_AND_VECTOR
};
 
/// Byte granularity a GM access may touch around the bytes it logically
/// addresses. `pto.tstore` from `loc=acc` drains through fixpipe, whose burst
/// unit is 64 bytes (`FIXP_BURST_UNIT_LEN` in pto-isa
/// `include/pto/common/constants.hpp`); the MTE3 path moves 32-byte DMA blocks
/// (`BLOCK_BYTE_SIZE`). The ISA does not specify whether the bus
/// read-modify-writes a partially covered burst, so disjointness is proven at
/// the coarser of the two units and the proof holds either way.
inline constexpr uint64_t kGmAccessGranuleBytes = 64;

/// A strided byte-range window selected inside a GM root buffer.
///
/// Models what a chain of `pto.make_tensor_view` / `pto.partition_view`
/// selects: `contigBytes` consecutive bytes, repeated over `outerDims`,
/// counted from `byteOffset`. Two column slices of the same tensor interleave
/// in the address space, so their flat bounding intervals always overlap even
/// when no byte is shared — which a single `baseAddresses`/`allocateSize`
/// interval cannot express, and enumerating one address per row cannot afford
/// on GM-sized views (issue #1624).
struct GMWindow {
    /// First selected byte, relative to the root buffer.
    uint64_t byteOffset{0};
    /// Length of the innermost contiguous run, in bytes.
    uint64_t contigBytes{0};
    /// Enclosing dimensions, outermost first: (stride in bytes, trip count).
    SmallVector<std::pair<uint64_t, uint64_t>, mlir::pto::kValue4> outerDims;

    /// Bytes spanned from `byteOffset` to the last selected byte, inclusive of
    /// the gaps between runs.
    uint64_t spanBytes() const
    {
        uint64_t span = contigBytes;
        for (auto [stride, count] : outerDims) {
            if (count > 1) {
                span += stride * (count - 1);
            }
        }
        return span;
    }

    bool operator==(const GMWindow& other) const
    {
        return byteOffset == other.byteOffset && contigBytes == other.contigBytes && outerDims == other.outerDims;
    }

    // std::optional<GMWindow> comparison needs both halves before C++20.
    bool operator!=(const GMWindow& other) const { return !(*this == other); }
};

// Conditions required to reach one physical candidate within a trip.
// Each bit identifies a branch of this consumer. A join retains only
// constraints common to all paths that reach the same residue.
struct TPopPath {
    uint32_t thenArms = 0;
    uint32_t elseArms = 0;

    bool conflicts(const TPopPath &other) const
    {
        return (thenArms & other.elseArms) || (elseArms & other.thenArms);
    }
};

// One physical candidate of a local FIFO binding. Position is meaningful
// only relative to the same dynamic origin (e.g. the start of a loop trip).
struct TPopBinding {
    Operation *pop = nullptr;
    Operation *origin = nullptr;
    Operation *loop = nullptr;
    uint64_t index = 0;  // Pops since origin, modulo count.
    uint64_t count = 0;  // Number of local slots.
    uint64_t stride = 0; // Pops per trip, modulo count.
    uint64_t slot = 0;   // Physical candidate, valid when count != 0.
    TPopPath path;

    void dropPosition()
    {
        origin = nullptr;
        loop = nullptr;
        index = 0;
        stride = 0;
        path = {};
    }

    bool operator==(const TPopBinding &other) const
    {
        return pop == other.pop && origin == other.origin && loop == other.loop &&
               index == other.index && count == other.count && stride == other.stride && slot == other.slot &&
               path.thenArms == other.path.thenArms && path.elseArms == other.path.elseArms;
    }
};

/// Meminfo of the target buffer
/// 用于追踪 Buffer 的别名和根节点
struct BaseMemInfo {
    BaseMemInfo(
        Value baseBuffer, Value rootBuffer, pto::AddressSpace scope, SmallVector<uint64_t> baseAddresses,
        uint64_t allocateSize, bool hasKnownPhysicalAddresses = false, bool aliasesUnknownRange = false)
        : baseBuffer(baseBuffer),
          rootBuffer(rootBuffer),
          scope(scope),
          baseAddresses(std::move(baseAddresses)),
          allocateSize(allocateSize),
          hasKnownPhysicalAddresses(hasKnownPhysicalAddresses),
          aliasesUnknownRange(aliasesUnknownRange)
    {}

    /// baseBuffer: 当前操作直接使用的 Buffer (可能是 View 或 Alias)
    Value baseBuffer;
    /// rootBuffer: 最底层的分配源头 (alloc_tile 或 Kernel Argument)
    Value rootBuffer;

    pto::AddressSpace scope;
    SmallVector<uint64_t> baseAddresses; // 用于 Offset 分析
    uint64_t allocateSize;
    // PlanMemory materializes static local allocations as physical addresses.
    // This distinguishes their physical addresses from root-relative offsets.
    bool hasKnownPhysicalAddresses;
    // An explicit dynamic local allocation address or an integer-to-pointer cast
    // can refer to an unknown physical range. This object and its views may alias
    // other roots in the same address space; shared-root offsets remain usable.
    bool aliasesUnknownRange;
    // The record's base address is a conservative envelope start (e.g. a subview
    // whose offsets could not be resolved cloned the parent buffer's record),
    // not the value's actual placement. Set on the conservative-alias path and
    // carried by every clone, so downstream consumers that narrow records into
    // byte ranges (macro-derived scratch) cannot mistake the envelope for an
    // exact base -- regardless of which alias-construction path produced the
    // value. Value-level alias checks are unchanged: the envelope interval
    // itself stays usable there.
    //
    // Indented one level deeper than the struct's legacy members to satisfy the
    // repo G.FMT.02 4-space rule for changed lines.
    bool impreciseBase = false;
    // Strided GM extent relative to rootBuffer, when the view chain that produced
    // this object was fully static. Only ever used to prove two accesses on the
    // SAME root cannot touch a common byte; absent means "no proof available" and
    // leaves the baseAddresses/allocateSize behaviour untouched. Never set on a
    // value that crosses a loop boundary, where the modelled offsets would
    // describe the first iteration only.
    // (Reindented to the repo 4-space rule together with the neighboring
    // changed member above.)
    std::optional<GMWindow> gmWindow;
    // Physical bank of this scale access. An absent bank may overlap either one.
    std::optional<MxScaleBank> scaleBank;
    TPopBinding tpop;

    bool areVectorEqual(const SmallVector<uint64_t>& vec1, const SmallVector<uint64_t>& vec2) const
    {
        if (vec1.size() != vec2.size()) {
            return false;
        }
        for (size_t i = 0; i < vec1.size(); ++i) {
            if (vec1[i] != vec2[i]) {
                return false;
            }
        }
        return true;
    }

    bool operator==(const BaseMemInfo& other) const
    {
        if (!areVectorEqual(baseAddresses, other.baseAddresses)) {
            return false;
        }
        if (rootBuffer != other.rootBuffer) {
            return false;
        }
        if (scope != other.scope) {
            return false;
        }
        if (hasKnownPhysicalAddresses != other.hasKnownPhysicalAddresses) {
            return false;
        }
        if (aliasesUnknownRange != other.aliasesUnknownRange) {
            return false;
        }
        // allocateSize 和 baseBuffer 的严格相等性在某些别名分析中可能太强了，
        // 但为了保持原有逻辑，先保留。重点是 rootBuffer 必须一致。
        if (allocateSize != other.allocateSize) {
            return false;
        }
        if (baseBuffer != other.baseBuffer) {
            return false;
        }
        if (gmWindow != other.gmWindow || scaleBank != other.scaleBank || !(tpop == other.tpop)) {
            return false;
        }
        return true;
    }

    std::unique_ptr<BaseMemInfo> clone() const { return clone(baseBuffer); }

    std::unique_ptr<BaseMemInfo> clone(Value cloneBaseBuffer) const
    {
        auto cloned = std::make_unique<BaseMemInfo>(
            cloneBaseBuffer, rootBuffer, scope, baseAddresses, allocateSize, hasKnownPhysicalAddresses,
            aliasesUnknownRange);
        cloned->gmWindow = gmWindow;
        cloned->scaleBank = scaleBank;
        cloned->tpop = tpop;
        cloned->impreciseBase = impreciseBase;
        return cloned;
    }
};

using DepBaseMemInfoPairVec =
    SmallVector<std::pair<const BaseMemInfo *, const BaseMemInfo *>>;

/// Prove one descriptor source and nonoverlapping footprints across its lanes.
bool haveDisjointMultiTileSlots(
    const BaseMemInfo& a, const BaseMemInfo& b, MultiTileGetOp aGet, MultiTileGetOp bGet, unsigned count);

/// Discardable owner metadata used by the sync oracle on emitted PTO IR.
inline constexpr char kSlotBoundaryOwnerAttr[] = "pto.slot_boundary_owner";

// Bit i names a physical slot before event IDs are assigned. For a dynamic
// upper bound, drain is rotated by the exit phase relative to the lower bound.
struct SlotEventBoundaryMasks {
    uint32_t prime{0};
    uint32_t drain{0};
    Value lowerBound{};
    Value upperBound{};
    std::optional<unsigned> distance{};

    bool operator==(const SlotEventBoundaryMasks& other) const
    {
        return prime == other.prime && drain == other.drain && lowerBound == other.lowerBound &&
               upperBound == other.upperBound && distance == other.distance;
    }

    bool operator!=(const SlotEventBoundaryMasks& other) const { return !(*this == other); }
};
 
// 表示一个具体的同步指令 (Set, Wait, Barrier)
class SyncOperation {
public:
  enum class TYPE {
    SET_EVENT,
    WAIT_EVENT,
    PIPE_BARRIER,
    PIPE_BARRIER_CUBE,
    PIPE_BARRIER_VECTOR,
    SYNC_BLOCK_SET,
    SYNC_BLOCK_WAIT,
    SYNC_BLOCK_ALL,
  };

  /// Which hardware resource backs this sync -- and therefore, per the buf-id
  /// design revision, WHERE it may be placed.
  ///
  /// This is deliberately a DIFFERENT axis from TYPE. `TYPE` is the op *shape*
  /// (a set, a wait, a barrier) and is decided by the analysis. `MECHANISM` is
  /// the resource *class* that backs it, and is decided by the allocator:
  ///
  ///   EVENT   Per-(src,dst) private pool of 8 flags. Carried at a SyncIR
  ///           position, so `MoveSyncState` may hoist it out of a branch or
  ///           loop. This is what every in-tree sync is today.
  ///   BUFID   Shared rotating pool of K buffer-ID tokens (K=0 on A3, 32 on A5).
  ///           A token's get/rel counters are BIDIRECTIONAL: one token discharges
  ///           the forward RAW *and* the reverse WAR. Two consequences, and they
  ///           are the reason this enum exists rather than a bool:
  ///             - no backward-matched pair is needed (`UpdateBackwardMatchSync`
  ///               lives in SyncEventIdAllocation, which the unified allocator
  ///               never runs -- so there is nothing to delete);
  ///             - it MUST be emitted OP-ANCHORED, bracketing the access, not at
  ///               a hoisted SyncIR position.
  ///           Set by the allocator when it routes a hazard off events.
  ///   BARRIER Spill. Carries no id.
  ///   BLOCK   Cross-core block sync (reserved ids 14/15). Not routed by this
  ///           allocator; present so a block sync can never be mistaken for an
  ///           event.
  ///
  /// Every value EXCEPT BUFID is derivable from TYPE, and the constructor does
  /// derive it (see `DefaultMechanismFor`), so no construction site has to
  /// remember to set it and a barrier can never silently claim to be an event.
  /// BUFID is the one value that is *not* derivable -- buffer-ID sync does not
  /// go through `SyncOperation` at all today -- and it is precisely the routing
  /// decision the unified allocator exists to make.
  enum class MECHANISM { EVENT, BUFID, BARRIER, BLOCK };

    /// Boundary operations are independent of the original carrying loop.
    enum class BoundaryPolicy { NONE, STATIC_PRIME_DRAIN, SLOT };

  bool isCompensation = false;
  /// For a compensation op (head-set / tail-wait), the `kSyncIndex_` of the in-body
  /// hazard it primes and drains; -1 otherwise. Needed because a compensation pair is
  /// created as its OWN sync group, so `GetSyncIndex()` does not identify its owner --
  /// and G2 must be able to tell "these two records are halves of one hazard" from
  /// "two different hazards collide on an id". Without it the exemption would have to
  /// excuse every compensation record, which would drop real conflicts.
  int compensationOf = -1;

  static const int kNullEventId{-1};
 
public:
    SmallVector<int> eventIds;
    // Root buffers participating in the dependency that created this sync pair.
    // These are kept for allocation/widening heuristics and debug printing; set/
    // wait redundancy pruning is based on the pipe pair semantics.
    //
    // `rootBuffer` is the ROOT ALLOCATION, which is much COARSER than a buffer: many
    // distinct tiles share one root. It is therefore NOT a buffer identity, and must
    // not be used as one -- see `depMemInfos` below.
    SmallVector<Value> depRootBuffers;
    // The BaseMemInfo objects behind this dependency, kept so a consumer can
    // recover the TILE identity `(scope, baseAddr, size)` rather than the coarse
    // root above. Owned by the translator's `Buffer2MemInfoMap` or, for
    // instruction-specific ranges, its `OpAccessMemInfos`; these are raw
    // pointers into those arenas, which every analysis in the pipeline shares.
    //
    // This exists because `InsertSyncAnalysis` HAS these pointers when it builds a
    // sync pair and used to discard them, keeping only the roots -- which left the
    // unified allocator unable to tell which buffer a hazard was actually on.
    SmallVector<const BaseMemInfo*> depMemInfos;
    bool uselessSync{false};
    int eventIdNum{1};
    // For multi-buffer dyn-event sync: the slot SSA expression at this access
    // site. set_flag_dyn / wait_flag_dyn use `slotSSAExpr % slotCount` as the
    // hardware event-id index. Empty when this sync is single-buffer.
    Value slotSSAExpr;
    uint32_t slotCount{1};
    std::optional<SlotEventBoundaryMasks> slotBoundaryMasks;
    BoundaryPolicy boundaryPolicy{BoundaryPolicy::NONE};
    bool hasExplicitSlotProtocol{false};
    std::optional<unsigned> originalWaitSyncIRIndex;
    Value lowestCommonAncestorBuffer{nullptr};
    int reuseCntForWiden{0};
    bool reallocatedLoopHeadTailSync{false};
    bool autoSyncTailBarrier{false};
    TCoreType syncCoreType{TCoreType::CUBE_OR_VECTOR};
    Value block_sync_event_value{nullptr};
 
public:
    SyncOperation(
        TYPE type, pto::PipelineType srcPipe, pto::PipelineType dstPipe, unsigned kSyncIndex, unsigned syncIRIndex,
        std::optional<int> forEndIndex, bool isComp = false)
        : isCompensation(isComp),
          eventIds({}),
          boundaryPolicy(forEndIndex ? BoundaryPolicy::STATIC_PRIME_DRAIN : BoundaryPolicy::NONE),
          type_(type),
          mechanism_(DefaultMechanismFor(type)),
          srcPipe_(srcPipe),
          dstPipe_(dstPipe),
          kSyncIndex_(kSyncIndex),
          syncIRIndex_(syncIRIndex),
          initialSyncIRIndex_(syncIRIndex),
          forEndIndex_(forEndIndex) {};

  ~SyncOperation() = default;

  std::unique_ptr<SyncOperation> GetMatchSync(unsigned index) const;

  TYPE GetType() const { return type_; }

  /// The resource class backing this sync. Defaults from TYPE; only the
  /// allocator moves a sync off its default (today: onto BUFID).
  MECHANISM GetMechanism() const { return mechanism_; }
  void SetMechanism(MECHANISM m) { mechanism_ = m; }

  /// The mechanism a given TYPE implies. Kept next to the enum so the two can
  /// never drift; `SetPipeAll` and the constructor are its only callers.
  static MECHANISM DefaultMechanismFor(TYPE t);
  pto::PipelineType GetSrcPipe() const { return srcPipe_; }
  pto::PipelineType GetDstPipe() const { return dstPipe_; }
  
  // PTO 暂时不需要 Virtual Pipe 映射，直接返回原值
  pto::PipelineType GetActualSrcPipe() const { return srcPipe_; }
  pto::PipelineType GetActualDstPipe() const { return dstPipe_; }
 
  SmallVector<int> GetEventIDs() const { return eventIds; }
  unsigned GetSyncIndex() const { return kSyncIndex_; }
  unsigned GetSyncIRIndex() const { return syncIRIndex_; }
    unsigned GetInitialSyncIRIndex() const { return initialSyncIRIndex_; }
  void SetSyncIRIndex(unsigned index) { syncIRIndex_ = index; }
  std::optional<int> GetForEndIndex() const { return forEndIndex_; }
    void SetForEndIndex(std::optional<int> index) { forEndIndex_ = index; }
    void ClearForEndIndex() { forEndIndex_.reset(); }
    bool needsLoopCompensation() const { return boundaryPolicy != BoundaryPolicy::NONE; }
    // Even a slot pair with an empty boundary owns all its IDs across the loop.
    bool usesLoopEventLifetime() const { return needsLoopCompensation() || (forEndIndex_ && slotBoundaryMasks); }
  void SetDepSyncIRIndex(unsigned index) { depSyncIRIndex_ = index; }
  unsigned GetDepSyncIRIndex() const { return depSyncIRIndex_; }
  void SetType(TYPE syncType) { type_ = syncType; }
  bool operator==(const SyncOperation &other) const;
 
  bool isSyncSetType() const;
  bool isSyncWaitType() const;
  bool isBarrierType() const;
  bool hasTPopDependency() const;
  bool isStaticEvent() const;
 
  static std::string TypeName(TYPE t);
  static std::string MechanismName(MECHANISM m);
  std::string GetCoreTypeName(TCoreType t) const;
 
    using SyncOperations = SmallVector<SmallVector<std::unique_ptr<SyncOperation>>>;
 
  // 设置为 PipeAll (用于资源耗尽时的降级)
  void SetPipeAll();
  bool IsAutoSyncTailBarrier() const { return autoSyncTailBarrier; }
  void MarkAutoSyncTailBarrier() { autoSyncTailBarrier = true; }
 
private:
    TYPE type_;
    // Private on purpose: it must stay consistent with type_ (see SetPipeAll,
    // which downgrades both together). Write it through SetMechanism only.
    MECHANISM mechanism_;
    pto::PipelineType srcPipe_;
    pto::PipelineType dstPipe_;
    const unsigned kSyncIndex_;
    unsigned syncIRIndex_;
    const unsigned initialSyncIRIndex_;
    std::optional<int> forEndIndex_{};
    unsigned depSyncIRIndex_{0};
};

SmallVector<const void *>
canonicalizeSyncDepRoots(const SmallVector<Value> &roots);

bool hasSameSyncDepRoots(const SyncOperation *lhs, const SyncOperation *rhs);

/// True iff the slot SSA value is available before/after the insertion anchor.
bool isSlotValueAvailableAtAnchor(mlir::Value slot, mlir::Operation *anchor,
                                  bool insertBefore, mlir::DominanceInfo &dominance);

/// Degrade both endpoints while retaining the carrier until motion has settled.
void degradeSlotSyncPairToStatic(SyncOperation &setOp, SyncOperation &waitOp);

/// True when `sync` lowers to `pto.set_flag_dyn` / `pto.wait_flag_dyn`, i.e.
/// its rendezvous is keyed on the runtime slot index rather than on a fixed
/// event id.
/// Such a sync orders ONLY the accesses that resolve to its own event lane
/// (`slotSSAExpr % slotCount`); it does not serialize its (src, dst) pipe pair
/// the way a static flag does. Every place that reasons about one sync
/// "covering" another must therefore exclude it unless it proves coverage for
/// the exact operation instances, including their slot and iteration distance.
/// Otherwise a second access through a different slot is left unguarded (#1118).
/// `slotSSAExpr` is the discriminator, NOT `GetForEndIndex()`. Slot keying can
/// protect both forward and carried dependencies. The synthetic prologue-prime and
/// epilogue-drain pairs that SyncEventIdAllocation::UpdateBackwardMatchSync
/// derives from such a pair inherit both `forEndIndex` and `eventIdNum` while
/// deliberately carrying no slot, and they lower to STATIC flags. Keying off
/// the back edge would misclassify exactly those.
inline bool isSlotKeyedSync(const SyncOperation *sync) {
  return sync && sync->eventIdNum > 1 && sync->slotSSAExpr;
}
 
using SyncOps = std::deque<SyncOperation *>;
 
// SyncIR 的基类节点
class InstanceElement {
public:
  Operation *elementOp = nullptr;
  SyncOps pipeBefore;
  SyncOps pipeAfter;
  enum class KindTy { COMPOUND, LOOP, BRANCH, PLACE_HOLDER };
 
public:
  virtual ~InstanceElement() = default;
  unsigned GetIndex() const { return kIndex; }
  KindTy GetKind() const { return kKindTy; }
  static bool RemoveSync(SyncOps &syncVector, const SyncOperation *sync);
 
protected:
  const unsigned kIndex;
  InstanceElement(KindTy kind, unsigned index)
      : kIndex(index), kKindTy(kind) {};
 
private:
  const KindTy kKindTy;
};
 
class PlaceHolderInstanceElement : public InstanceElement {
public:
  unsigned parentScopeId;
  PlaceHolderInstanceElement(unsigned index, unsigned parentScopeId)
      : InstanceElement(KindTy::PLACE_HOLDER, index),
        parentScopeId(parentScopeId) {};
 
  std::unique_ptr<PlaceHolderInstanceElement> Clone() const;
  static bool classof(const InstanceElement *e);
 
  // [新增] 标记这是一个为了同步而虚拟出来的 Else 块
  bool isVirtualElse = false; 
  // [新增] 保存父 Op (scf.if)，以便后续操作
  Operation* parentIfOp = nullptr;
};
 
enum class KindOfLoop { LOOP_BEGIN, LOOP_END };
 
class LoopInstanceElement : public InstanceElement {
public:
  unsigned beginId;
  unsigned endId;
 
public:
  LoopInstanceElement(unsigned index, unsigned beginId, unsigned endId,
                      KindOfLoop loopKind = KindOfLoop::LOOP_BEGIN)
      : InstanceElement(KindTy::LOOP, index), beginId(beginId), endId(endId),
        kLoopKind(loopKind) {}
 
  ~LoopInstanceElement() override = default;
  std::unique_ptr<InstanceElement> CloneFor(KindOfLoop loopKind) const;
  KindOfLoop getLoopKind() const { return kLoopKind; }
  static bool classof(const InstanceElement *e);
  bool ignore_block_sync_move_out{false};
 
private:
  const KindOfLoop kLoopKind;
};
 
enum class KindOfBranch { IF_BEGIN, ELSE_BEGIN, IF_END };
 
class BranchInstanceElement : public InstanceElement {
public:
  unsigned beginId;
  unsigned branchId;
  unsigned endId{0};
 
public:
  BranchInstanceElement(unsigned index, unsigned beginId,
                        KindOfBranch branchKind = KindOfBranch::IF_BEGIN)
      : InstanceElement(KindTy::BRANCH, index), beginId(beginId),
        branchId(beginId), kBranchKind(branchKind) {}
 
  ~BranchInstanceElement() override = default;
  std::unique_ptr<BranchInstanceElement>
  CloneBranch(KindOfBranch branchKind) const;
 
  KindOfBranch getBranchKind() const { return kBranchKind; }
  static bool classof(const InstanceElement *e);
 
  BranchInstanceElement(unsigned index, unsigned beginId, unsigned branchId,
                        unsigned endId,
                        KindOfBranch branchKind = KindOfBranch::IF_BEGIN)
      : InstanceElement(KindTy::BRANCH, index), beginId(beginId),
        branchId(branchId), endId(endId), kBranchKind(branchKind) {}
 
private:
  const KindOfBranch kBranchKind;
};
 
// Unit Flag 状态 (用于指令级同步优化)
enum class UNIT_FLAG {
  DISABLED,
  ENABLED_WITH_UPDATE,
  ENABLED_ONLY_FIRST_ITER,
  ENABLED_ONLY_LAST_ITER,
  ENABLED_ONLY_FIRST_AND_LAST_ITERS
};

// Unit-flag metadata carried by an operation's semantic phase.  This is kept
// separate from the legacy UNIT_FLAG state, which describes event priming for
// loop boundaries rather than PTO matmul/store phases.
enum class UFRole {
  None,
  MatmulProducer,
  AccStore,
};

struct UFInfo {
  UFRole role{UFRole::None};
  std::optional<pto::AccPhase> accPhase;
  std::optional<pto::STPhase> stPhase;
  // Every phased op is visible to the token model, but only a subset is
  // currently allowed to be one end of a removable hand-off. Keeping the two
  // sets separate lets a new phased op participate in the token bookkeeping
  // (soundness) without silently widening the optimization surface.
  bool handoffEligible{false};
  SmallVector<const BaseMemInfo *, 4> accAccesses;
};
 
// 核心节点：代表一个计算或搬运指令
class CompoundInstanceElement : public InstanceElement {
public:
  // Def/Use 列表 (指向 BaseMemInfo)
  SmallVector<const BaseMemInfo *> defVec;
  SmallVector<const BaseMemInfo *> useVec;
 
  // 该指令归属的 Pipeline
  pto::PipelineType kPipeValue;
 
  OperationName opName;
  TCoreType compoundCoreType{TCoreType::CUBE_OR_VECTOR};
  SyncOperation *BwdPipeMPipeMTE1SyncPtr{nullptr};
 
  UNIT_FLAG unitFlagModeAsSet{UNIT_FLAG::DISABLED};
  UNIT_FLAG unitFlagModeAsWait{UNIT_FLAG::DISABLED};
  CompoundInstanceElement *linkedUnitFlagCompAsSet{nullptr};
  CompoundInstanceElement *linkedUnitFlagCompAsWait{nullptr};
  UFInfo ufInfo;
  // Macro-like operations may be represented by multiple SyncIR compounds that
  // point at the same source operation. The phase id distinguishes those
  // synthetic compounds without changing the source IR.
  int macroOpInstanceId{-1};
 
public:
  CompoundInstanceElement(unsigned index,
                          SmallVector<const BaseMemInfo *> defVec,
                          SmallVector<const BaseMemInfo *> useVec,
                          const pto::PipelineType PipeValue, OperationName opName)
      : InstanceElement(KindTy::COMPOUND, index), defVec(std::move(defVec)),
        useVec(std::move(useVec)), kPipeValue(PipeValue), opName(opName) {}
 
  ~CompoundInstanceElement() override = default;
 
  static bool classof(const InstanceElement *e);
  UNIT_FLAG getUnitFlagMode() const;
  
  // PTO 暂时简化，去掉复杂的 UnitFlag 条件生成逻辑，或者稍后在 CPP 中适配
  std::optional<mlir::Value> getUnitFlagCond(Location loc,
                                             OpBuilder &rewriter) const;
};
 
using SyncIRs = SmallVector<std::unique_ptr<InstanceElement>>;
using SyncOperations = SmallVector<SmallVector<std::unique_ptr<SyncOperation>>>;

/// Half-open end of a forward ID reservation, including the return path
/// from a static wait to its producer or a hoisted loop-entry marker.
unsigned getForwardEventLifetimeEnd(const SyncIRs& syncIR, const SyncOperation& wait);

/// Settle affected static protocols after motion and before redundancy pruning.
LogicalResult finalizeSlotSyncProtocols(SyncIRs& syncIR, SyncOperations& syncOperations, func::FuncOp func);

/// Re-check fully-primed explicit-slot pairs to a fixed point and replace any pair lacking a same-iteration forward
/// ack with a PIPE_ALL barrier.
LogicalResult enforcePrimedSlotForwardAcks(SyncIRs& syncIR, SyncOperations& syncOperations, func::FuncOp func);

/// Complete static event handshakes over repeating loops after sync motion.
LogicalResult finalizeStaticEventProtocols(SyncIRs& ir, SyncOperations& operations, func::FuncOp func);

/// Return the group indices of forward flags whose return paths were lost
/// when event pairs were routed to another synchronization mechanism.
llvm::DenseSet<unsigned> findUnacknowledgedLoopEvents(const SyncIRs& ir, const SyncOperations& operations);

/// Exact trip count of a constant scf.for, if known.
std::optional<uint64_t> getSyncTripCount(Operation* loop);

/// Return true if a primed rotating slot release brackets an unkeyed single-ID static inverse forward pair lacking a
/// covering static reverse sync on the same loop.
bool needsDegradeForUnkeyedInverseForward(
    const SyncIRs& syncIR, const SyncOperations& operations, const SyncOperation& set, const SyncOperation& wait);

/// Return true if `set`/`wait` form a live fully-primed explicit-slot event pair.
bool isFullyPrimedExplicitSlotPair(const SyncOperation& set, const SyncOperation& wait);

/// Return true if `backWait` (on `dstPipe`) reaches `backSet` (on `srcPipe`) inside the same block via an
/// unconditional separating PIPE_ALL or unprimed same-iteration forward event chain.
bool hasSameIterationForwardAck(
    const SyncIRs& syncIR, const SyncOperations& operations, const SyncOperation& backSet,
    const SyncOperation& backWait);

using Buffer2MemInfoMap =
    llvm::DenseMap<Value, llvm::SmallVector<std::unique_ptr<BaseMemInfo>>>;
// Access ranges that belong to one instruction rather than to a buffer value,
// e.g. the source window actually read by a TEXTRACT. They must not be stored
// in Buffer2MemInfoMap, which every user of the value shares. Compounds hold
// raw pointers into this storage, so it must live as long as the SyncIR.
using OpAccessMemInfos = llvm::SmallVector<std::unique_ptr<BaseMemInfo>>;
 
// Utilities
bool checkAllParentLoopsAreForLoops(Operation *op);

// A fusion group executes once at its place in the parent block. Its
// expanded members share that execution frequency. Stop at any real
// control-flow boundary, including each of the two scf.while regions.
inline Block *getSyncExecutionBlock(Operation *op) {
  while (auto group = dyn_cast_or_null<FusionRegionOp>(op->getParentOp())) {
    op = group.getOperation();
  }
  return op->getBlock();
}

/// Whether the function already carries explicit synchronization ops
/// (pto.set_flag / pto.wait_flag / pto.record_event / pto.wait_event). The
/// automatic sync passes skip such functions: re-inserting on top of manual
/// sync can duplicate or mismatch event dependencies and fail on NPU.
bool hasExplicitSyncOps(func::FuncOp func);

/// Fence opaque calls in A5 MX functions. Returns true when a multi-block CFG
/// required whole-function barriers in place of event analysis.
bool insertConservativeBarriersForMxCFG(func::FuncOp func, bool inspectHelperBodies = false);

/// Returns the first explicit intra-core synchronization op under `root`, or
/// nullptr if none exists. Includes static and dynamic buffer and flag ops,
/// event ops, pipeline barriers, and tsync. Cross-core sync, GM visibility
/// fences, and vecscope/SIMT thread synchronization are excluded.
Operation *findExplicitIntraCoreSyncOp(Operation *root);

void checkSyncIRIndex(const SyncIRs &syncIR, int index);
void checkCondition(bool condition, const std::string &message);
 
} // namespace pto
} // namespace mlir
 
#endif // MLIR_DIALECT_PTO_TRANSFORMS_SYNC_COMMON_H
