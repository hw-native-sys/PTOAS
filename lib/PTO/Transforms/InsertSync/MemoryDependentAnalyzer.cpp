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

#include "PTO/Transforms/InsertSync/MemoryDependentAnalyzer.h"
#include "PTO/Transforms/InsertSync/InsertSyncDebug.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include <numeric>

using namespace mlir;
using namespace mlir::pto;

static bool isTraceEnabled() {
  return isInsertSyncDebugEnabled(InsertSyncDebugLevel::Trace);
}
 
// [Debug] 打印 Value 详细信息
static void printValueDebug(const char* tag, Value v) {
  if (!isTraceEnabled()) {
    return;
  }
  llvm::errs() << tag << ": ";
  if (!v) {
    llvm::errs() << "NULL\n";
    return;
  }
  
  if (auto *op = v.getDefiningOp()) {
    llvm::errs() << "OpResult defined by [" << op->getName() << "]";
  } else {
    llvm::errs() << "BlockArgument";
  }
  llvm::errs() << " | Type: " << v.getType() << "\n";
}
 
// [Fix & Debug] 增强版 GetRealRoot
static Value GetRealRoot(Value v) {
  const bool trace = isTraceEnabled();
  if (trace) {
    llvm::errs() << "  [Trace] GetRealRoot Start:\n";
    printValueDebug("    Current", v);
  }

  Operation *defOp = v ? v.getDefiningOp() : nullptr;
  if (!defOp) {
    if (trace && v) {
      llvm::errs() << "    -> Reached BlockArgument. Stop.\n";
    }
    return v;
  }

  if (trace) {
    llvm::errs() << "    -> Hit Alloc/Other [" << defOp->getName()
                 << "]. Stop.\n";
  }
  return v;
}

// Extract an absolute base address when a root is represented by an integer
// constant. Tile roots otherwise carry their planned addresses in
// `BaseMemInfo::baseAddresses`.
static uint64_t getRootBaseAddress(Value rootBuffer) {
  if (!rootBuffer) {
    return 0;
  }
  if (auto cst = rootBuffer.getDefiningOp<arith::ConstantOp>()) {
    if (auto attr = dyn_cast<IntegerAttr>(cst.getValue())) {
      return attr.getValue().getZExtValue();
    }
  }
  return 0;
}

static bool isIntegerConstant(Value value) {
  if (!value) {
    return false;
  }
  auto cst = value.getDefiningOp<arith::ConstantOp>();
  return cst && isa<IntegerAttr>(cst.getValue());
}

static bool hasKnownLocalAbsoluteAddress(const BaseMemInfo *info) {
  if (!info || info->baseAddresses.empty() || info->allocateSize == 0) {
    return false;
  }

  Value root = info->rootBuffer;
  if (!root) {
    return false;
  }

  if (auto alloc = root.getDefiningOp<pto::AllocTileOp>()) {
    return isIntegerConstant(alloc.getAddr());
  }

  if (isIntegerConstant(root)) {
    return true;
  }

  return false;
}

// Cross-root byte-range overlap check for local memory (UB/L1).
// `MemAlias` historically only checked byte-range overlap when the two
// `rootBuffer` SSA values were identical (same `alloc_tile`).
// When PlanMemory reuses the same physical UB region for two *different*
// allocations, their `rootBuffer` values differ even though their byte ranges
// overlap — so `MemAlias` returned false and InsertSync silently dropped the
// cross-pipe hazard (issue #934: MTE3 tstore racing a V-pipe write into an
// overlapping-but-different-root buffer).
// This helper re-derives the absolute address as `getRootBaseAddress(root) +
// baseAddresses[i]` and performs the same `maxStart < minEnd` overlap test
// across every address pair, regardless of root identity.
static bool isLocalBufferOverlapCrossRoot(const BaseMemInfo *a,
                                           const BaseMemInfo *b) {
  // Cross-root checks are only meaningful after physical addresses have been
  // materialized. For unknown-address roots keep the historical behavior:
  // different roots are treated as independent.
  if (!hasKnownLocalAbsoluteAddress(a) || !hasKnownLocalAbsoluteAddress(b)) {
    return false;
  }

  uint64_t rootBaseA = getRootBaseAddress(a->rootBuffer);
  uint64_t rootBaseB = getRootBaseAddress(b->rootBuffer);

  for (uint64_t addrA : a->baseAddresses) {
    for (uint64_t addrB : b->baseAddresses) {
      uint64_t aStart = rootBaseA + addrA;
      uint64_t bStart = rootBaseB + addrB;
      uint64_t aEnd = aStart + a->allocateSize;
      uint64_t bEnd = bStart + b->allocateSize;
      uint64_t maxStart = std::max(aStart, bStart);
      uint64_t minEnd = std::min(aEnd, bEnd);
      if (maxStart < minEnd) {
        return true;
      }
    }
  }
  return false;
}

bool MemoryDependentAnalyzer::DepBetween(
    const SmallVector<const BaseMemInfo *> &a,
    const SmallVector<const BaseMemInfo *> &b,
    DepBaseMemInfoPairVec &depBaseMemInfosVec, IterationRelation relation,
    Operation *loop) const {
  // [Debug Log] 关键入口信息
  if (isTraceEnabled()) {
    llvm::errs() << "\n[DepBetween] Checking dependency...\n";
    llvm::errs() << "  Vec A Size: " << a.size() << "\n";
    llvm::errs() << "  Vec B Size: " << b.size() << "\n";
  }
 
  bool hasAlias = false;
  for (auto &i : a) {
    for (auto &j : b) {
      if (MemAlias(i, j, relation, loop)) {
        depBaseMemInfosVec.push_back(std::make_pair(i, j));
        hasAlias = true;
      }
    }
  }
  return hasAlias;
}
 
static bool sameConsumer(const TPopBinding &a, const TPopBinding &b) {
  return a.pop && b.pop &&
         cast<TPopOp>(a.pop).getPipeHandle() == cast<TPopOp>(b.pop).getPipeHandle();
}

static bool sharePosition(const TPopBinding &a, const TPopBinding &b) {
  return a.origin && a.origin == b.origin && a.count && a.count == b.count && sameConsumer(a, b);
}

static bool shareRotation(const TPopBinding &a, const TPopBinding &b,
                          Operation *loop) {
  return loop && loop == a.loop && loop == b.loop && a.stride == b.stride &&
         sharePosition(a, b);
}

uint64_t MemoryDependentAnalyzer::firstCarriedDistance(
    const BaseMemInfo *src, const BaseMemInfo *dst, Operation *loop) {
  const auto &a = src->tpop;
  const auto &b = dst->tpop;
  if (!shareRotation(a, b, loop)) {
    return 1;
  }
  // count is bounded by the slot analysis budget. Search a single cycle
  // for the earliest positive solution to r*K + j = i (mod N).
  uint64_t slot = b.index;
  for (uint64_t distance = 1; distance <= a.count; ++distance) {
    slot = (slot + a.stride) % a.count;
    if (slot == a.index) {
      return distance;
    }
  }
  return 1;
}

static bool disjointTPopSlots(const TPopBinding& x, const TPopBinding& y,
                              IterationRelation relation, Operation* loop)
{
    if (relation == IterationRelation::Same) {
        // A slot reached only on the bypass cannot overwrite a read in
        // the taken arm. Different iterations can take opposite arms.
        const bool disjointPaths = x.path.conflicts(y.path) && sameConsumer(x, y);
        if (disjointPaths) {
            return true;
        }
        return x.index != y.index && sharePosition(x, y);
    }
    if (relation == IterationRelation::Carried && shareRotation(x, y, loop)) {
        // Discard only if no positive trip distance can reuse the slot.
        const uint64_t period = std::gcd(x.count, x.stride);
        return x.index % period != y.index % period;
    }
    return false;
}

static bool haveDisjointScaleBanks(const BaseMemInfo& lhs, const BaseMemInfo& rhs)
{
    return lhs.scaleBank && rhs.scaleBank && lhs.scaleBank != rhs.scaleBank;
}

static bool mustAssumeAliasForUnknownRange(const BaseMemInfo* a, const BaseMemInfo* b)
{
    if (!a->aliasesUnknownRange && !b->aliasesUnknownRange) {
        return false;
    }
    // A receive can rebind even an alloc_tile descriptor to a new address.
    if (a->tpop.pop || b->tpop.pop) {
        return true;
    }
    // Views of the same tile allocation can still use relative byte ranges.
    const Value root = a->rootBuffer;
    const bool sharesRoot = root && root == b->rootBuffer;
    return !sharesRoot || !root.getDefiningOp<pto::AllocTileOp>();
}

static bool canCompareLocalRangesDirectly(const BaseMemInfo* a, const BaseMemInfo* b)
{
    // PlanMemory and constant alloc_tile addresses both provide physical ranges.
    if (a->hasKnownPhysicalAddresses && b->hasKnownPhysicalAddresses) {
        if (isTraceEnabled()) {
            llvm::errs() << "    -> Comparing known physical local ranges.\n";
        }
        return true;
    }
    if (a->rootBuffer == b->rootBuffer) {
        return true;
    }

    const Value realRootA = GetRealRoot(a->rootBuffer);
    const Value realRootB = GetRealRoot(b->rootBuffer);
    const bool sharesRealRoot = realRootA && realRootA == realRootB;
    if (isTraceEnabled()) {
        llvm::errs() << "    [Deep Check] Surface Roots differ. Digging deeper...\n";
        printValueDebug("      Real Root A", realRootA);
        printValueDebug("      Real Root B", realRootB);
        llvm::errs() << (sharesRealRoot ? "      -> MATCH! Real roots are the same.\n" :
            "      -> Mismatch. Real roots differ.\n");
    }
    return sharesRealRoot;
}

bool MemoryDependentAnalyzer::MemAlias(const BaseMemInfo* a, const BaseMemInfo* b,
                                       IterationRelation relation, Operation* loop) const
{
    const auto scopeA = a->scope;
    const auto scopeB = b->scope;
    const bool trace = isTraceEnabled();
    if (trace) {
        llvm::errs() << "  [MemAlias Check]\n";
        printValueDebug("    Root A", a->rootBuffer);
        printValueDebug("    Root B", b->rootBuffer);
        llvm::errs() << "    Scope A: " << static_cast<int>(scopeA)
            << ", Scope B: " << static_cast<int>(scopeB) << "\n";
    }

    if (scopeA != scopeB) {
        if (trace) {
            llvm::errs() << "    -> Scope Mismatch. False.\n";
        }
        return false;
    }

    if (scopeA == pto::AddressSpace::SCALING && haveDisjointScaleBanks(*a, *b)) {
        return false;
    }

    if (mustAssumeAliasForUnknownRange(a, b)) {
        if (trace) {
            llvm::errs() << "    -> Unknown range in same scope. True.\n";
        }
        return true;
    }

    if (a->tpop.pop && b->tpop.pop && disjointTPopSlots(a->tpop, b->tpop, relation, loop)) {
        return false;
    }

    if (scopeA == pto::AddressSpace::GM) {
        return isGMBufferOverlap(a, b);
    }

    if (canCompareLocalRangesDirectly(a, b)) {
        const bool hasEmptyAddressSet = a->baseAddresses.empty() || b->baseAddresses.empty();
        const bool hasUnknownSize = a->allocateSize == 0 || b->allocateSize == 0;
        return hasEmptyAddressSet || hasUnknownSize || isBufferAddressRangeOverlap(a, b);
    }

    const bool crossRootOverlap = isLocalBufferOverlapCrossRoot(a, b);
    if (trace) {
        llvm::errs() << "      -> Cross-root overlap check: " << (crossRootOverlap ? "true" : "false") << "\n";
    }
    return crossRootOverlap;
}

bool MemoryDependentAnalyzer::isGMBufferOverlap(const BaseMemInfo *a,
                                                const BaseMemInfo *b) const {
  if (a->baseAddresses.empty() || b->baseAddresses.empty()) {
    return true;
  }
  if (a->rootBuffer != b->rootBuffer) {
    Value realRootA = GetRealRoot(a->rootBuffer);
    Value realRootB = GetRealRoot(b->rootBuffer);
    if (realRootA != realRootB) {
        return false;
    }
    if (a->allocateSize == 0 || b->allocateSize == 0) {
      return true;
    }
    return isBufferAddressRangeOverlap(a, b);
  }

  // Window offsets are relative to the root, so they are only comparable on a
  // shared root. A proof here is the only way the interleaved column slices of
  // one tensor are seen as independent: their flat ranges always overlap, and
  // the allocateSize == 0 short circuit below would answer "overlap" anyway for
  // a bare !pto.ptr kernel argument, whose byte size is never modelled.
  if (isGMWindowProvenDisjoint(a, b)) {
    return false;
  }

  if (a->allocateSize == 0 || b->allocateSize == 0) {
    return true;
  }

  return isBufferAddressRangeOverlap(a, b);
}

// Inflates a window's contiguous run to whole access granules. Sound only when
// the strides are granule multiples, which the caller checks: otherwise an
// inflated run could reach into a neighbouring run of the same window and the
// per-run reasoning below would no longer describe the access.
static GMWindow inflateToGranule(const GMWindow &window) {
  constexpr uint64_t granule = kGmAccessGranuleBytes;
  GMWindow inflated = window;
  uint64_t end = window.byteOffset + window.contigBytes;
  inflated.byteOffset = window.byteOffset / granule * granule;
  inflated.contigBytes =
      (end + granule - 1) / granule * granule - inflated.byteOffset;
  return inflated;
}

// (b) of isGMWindowProvenDisjoint: same lattice of run starts, and the two
// runs never meet inside one period. This is the column-slice case, where the
// bounding-interval check (a) can never succeed.
// With identical outerDims the run starts are offA + L and offB + L for a
// common lattice L. Let d0 = (offA - offB) mod S for the innermost stride S.
// A byte of window A at intra-run position i (0 <= i < contigA) and a byte of
// window B at position j (0 <= j < contigB) collide iff their run-start
// difference plus i - j is a multiple of S, i.e. iff some t with
// -(contigB - 1) <= t <= contigA - 1 satisfies d0 + t = 0 (mod S). The set of
// achievable -t mod S is {0 .. contigB - 1} ∪ {S - contigA + 1 .. S - 1}, so
// the windows are disjoint iff contigB <= d0 <= S - contigA. Requiring
// contigA + contigB <= S keeps both sides of that interval from overlapping,
// and it also follows from the caller's granule-alignment precondition that
// the inflated runs stay inside one period.
static bool gmWindowRunsNeverMeet(const GMWindow &windowA,
                                  const GMWindow &windowB) {
  if (windowA.outerDims != windowB.outerDims || windowA.outerDims.empty()) {
    return false;
  }
  uint64_t innerStride = windowA.outerDims.back().first;
  if (innerStride == 0) {
    return false;
  }
  if (llvm::any_of(windowA.outerDims, [&](std::pair<uint64_t, uint64_t> dim) {
        return dim.first % innerStride != 0;
      })) {
    return false;
  }
  if (windowA.contigBytes + windowB.contigBytes > innerStride) {
    return false;
  }

  uint64_t startDelta = (windowA.byteOffset % innerStride + innerStride -
                         windowB.byteOffset % innerStride) %
                        innerStride;
  // Disjoint iff B's first run starts at or after A's run end (d0 >= contigB)
  // and A's first run starts at or after B's run end of the previous period
  // (d0 <= innerStride - contigA). A narrower window nested inside a wider one
  // fails one of the two, exactly as it must.
  if (startDelta < windowB.contigBytes ||
      startDelta > innerStride - windowA.contigBytes) {
    return false;
  }

  if (isTraceEnabled()) {
    llvm::errs() << "    -> GM windows disjoint: runs of "
                 << windowA.contigBytes << "B and " << windowB.contigBytes
                 << "B at start delta " << startDelta << " of stride "
                 << innerStride << "\n";
  }
  return true;
}

bool MemoryDependentAnalyzer::isGMWindowProvenDisjoint(
    const BaseMemInfo *a, const BaseMemInfo *b) const {
  if (!a->gmWindow || !b->gmWindow) {
    return false;
  }
  const GMWindow &rawA = *a->gmWindow;
  const GMWindow &rawB = *b->gmWindow;
  if (rawA.contigBytes == 0 || rawB.contigBytes == 0) {
    return false;
  }

  // Every stride must be a granule multiple, both so inflating a run cannot
  // spill into the next one and so the lattice of run starts stays
  // granule-aligned.
  auto stridesAreGranuleAligned = [](const GMWindow &window) {
    return llvm::all_of(window.outerDims, [](std::pair<uint64_t, uint64_t> dim) {
      return dim.first != 0 && dim.first % kGmAccessGranuleBytes == 0;
    });
  };
  if (!stridesAreGranuleAligned(rawA) || !stridesAreGranuleAligned(rawB)) {
    return false;
  }

  const GMWindow windowA = inflateToGranule(rawA);
  const GMWindow windowB = inflateToGranule(rawB);

  // (a) Bounding intervals do not meet. Covers the common row-block tiling,
  // where two views take different row ranges of the same tensor.
  uint64_t endA = windowA.byteOffset + windowA.spanBytes();
  uint64_t endB = windowB.byteOffset + windowB.spanBytes();
  if (endA <= windowB.byteOffset || endB <= windowA.byteOffset) {
    if (isTraceEnabled()) {
      llvm::errs() << "    -> GM windows disjoint: bounding ranges ["
                   << windowA.byteOffset << ", " << endA << ") vs ["
                   << windowB.byteOffset << ", " << endB << ")\n";
    }
    return true;
  }

  // (b) Same lattice of run starts, and the two runs never meet inside one
  // period. This is the column-slice case, where (a) can never succeed.
  return gmWindowRunsNeverMeet(windowA, windowB);
}
 
bool MemoryDependentAnalyzer::isBufferAddressRangeOverlap(
    const BaseMemInfo *a, const BaseMemInfo *b) const {
  int aBaseAddressesSize = static_cast<int>(a->baseAddresses.size());
  int bBaseAddressesSize = static_cast<int>(b->baseAddresses.size());
  
  for (int i = 0; i < aBaseAddressesSize; i++) {
    for (int j = 0; j < bBaseAddressesSize; j++) {
      if (isBufferOverlap(a, b, i, j)) {
        return true;
      }
    }
  }
  return false;
}
 
bool MemoryDependentAnalyzer::isBufferOverlap(const BaseMemInfo *a,
                                              const BaseMemInfo *b, int aIndex,
                                              int bIndex) const {
  uint64_t aStart = a->baseAddresses[aIndex];
  uint64_t bStart = b->baseAddresses[bIndex];
  // Compare relative offsets so a large end address cannot wrap around.
  return aStart <= bStart ? bStart - aStart < a->allocateSize
                          : aStart - bStart < b->allocateSize;
}
