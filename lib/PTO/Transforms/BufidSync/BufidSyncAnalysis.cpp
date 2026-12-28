// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include <algorithm>
#include <functional>
#include <map>
#include <tuple>

#include "PTO/IR/PTO.h"
#include "PTO/Support/CodeConstants.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "llvm/ADT/STLExtras.h"
#include "BufidSyncAnalysis.h"


#define DEBUG_TYPE "pto-bufid-sync"

using namespace mlir;
using namespace mlir::pto;

namespace {

// insertSyncOperations() helper: append a sync to `list` unless one with the
// same (logicId, pipe) is already present.
void addSyncIfAbsent(SmallVector<BufSyncOperation> &list, BufSyncType type,
                     PipelineType pipe, int logicId, unsigned syncIRIndex,
                     unsigned depSyncIRIndex) {
  for (auto &s : list) {
    if (s.logicId == logicId && s.pipe == pipe) {
      return;
    }
  }
  BufSyncOperation op;
  op.type = type;
  op.pipe = pipe;
  op.logicId = logicId;
  op.syncIRIndex = syncIRIndex;
  op.depSyncIRIndex = depSyncIRIndex;
  list.push_back(op);
}

// Both dependency collection and same-pipe merging need RAW, WAR and WAW.
// Evaluate all three without short-circuiting so a GM hit never masks a
// co-existing local on-chip hazard between the same pair of compounds.
bool detectDependency(
    const MemoryDependentAnalyzer& analyzer, const CompoundInstanceElement* src, const CompoundInstanceElement* dst,
    DepBaseMemInfoPairVec& out)
{
    const bool hasRaw = analyzer.DepBetween(src->defVec, dst->useVec, out);
    const bool hasWar = analyzer.DepBetween(src->useVec, dst->defVec, out);
    const bool hasWaw = analyzer.DepBetween(src->defVec, dst->defVec, out);
    return hasRaw || hasWar || hasWaw;
}

bool isIntraMacroPhasePair(const CompoundInstanceElement* src, const CompoundInstanceElement* dst)
{
    const bool sameSourceOp = src->elementOp != nullptr && src->elementOp == dst->elementOp;
    return sameSourceOp && src->macroOpInstanceId >= 0 && dst->macroOpInstanceId >= 0;
}

using Compounds = ArrayRef<const CompoundInstanceElement*>;

// Only the most recent release of a physical ID can cancel a get. Another
// logical buffer or pipe using that ID ends the cancellation window.
struct PendingRelease {
    int logicId;
    PipelineType pipe;
    BufSyncPipeBuild* build;
    SmallVector<const CompoundInstanceElement*, kValue4> ops;
};

using RlsKey = std::pair<int, int>;
using RlsMap = DenseMap<RlsKey, PendingRelease>;

// An unmapped logical ID has its own namespace, including logical ID zero.
RlsKey getRlsKey(int logicId, const DenseMap<int, int>& physicalIds)
{
    auto it = physicalIds.find(logicId);
    return it == physicalIds.end() ? RlsKey{0, logicId} : RlsKey{1, it->second};
}

// Each cancellation extends the held interval. Check all earlier accesses,
// including those hidden by a previous cancellation on this physical ID.
bool independent(Compounds previous, Compounds current, const MemoryDependentAnalyzer& analyzer)
{
    const bool missing = previous.empty() || current.empty();
    if (missing) {
        return false;
    }
    for (const auto* prev : previous) {
        for (const auto* cur : current) {
            DepBaseMemInfoPairVec deps;
            if (detectDependency(analyzer, prev, cur, deps)) {
                return false;
            }
        }
    }
    return true;
}

struct ReleaseMerger {
    DenseMap<Operation*, BufSyncPipeBuild>& op2BufSync;
    const DenseMap<int, int>& physicalIds;
    const MemoryDependentAnalyzer& memAnalyzer;
    bool debugEnabled;
    DenseMap<Operation*, SmallVector<const CompoundInstanceElement*, 1>> opToCompounds{};

    bool tryCancelGet(const BufSyncOperation& sync, Compounds current, RlsMap& releases,
                      SmallVectorImpl<PendingRelease>& merged) const
    {
        auto it = releases.find(getRlsKey(sync.logicId, physicalIds));
        if (it == releases.end()) {
            return false;
        }
        auto pending = std::move(it->second);
        releases.erase(it);
        const bool matches = pending.logicId == sync.logicId && pending.pipe == sync.pipe;
        if (!matches || !independent(pending.ops, current, memAnalyzer)) {
            return false;
        }
        llvm::erase_if(pending.build->pipeAfter, [&sync](const BufSyncOperation& release) {
            return release.type == BufSyncType::RLS_BUF && release.logicId == sync.logicId && release.pipe == sync.pipe;
        });
        merged.push_back(std::move(pending));
        return true;
    }

    void cancelBuildGetRls(BufSyncPipeBuild& build, Compounds current, RlsMap& releases) const
    {
        for (const auto& fence : build.beforeFence) {
            releases.erase(getRlsKey(fence.logicId, physicalIds));
        }
        SmallVector<PendingRelease, 1> merged;
        llvm::erase_if(build.pipeBefore, [this, &current, &releases, &merged](const BufSyncOperation& sync) {
            return sync.type == BufSyncType::GET_BUF && tryCancelGet(sync, current, releases, merged);
        });
        for (const auto& sync : build.pipeAfter) {
            if (sync.type != BufSyncType::RLS_BUF) {
                continue;
            }
            auto it = llvm::find_if(merged, [&sync](const PendingRelease& pending) {
                return pending.logicId == sync.logicId && pending.pipe == sync.pipe;
            });
            PendingRelease next{sync.logicId, sync.pipe, &build, {}};
            if (it != merged.end()) {
                next.ops = std::move(it->ops);
            }
            next.ops.append(current.begin(), current.end());
            releases[getRlsKey(sync.logicId, physicalIds)] = std::move(next);
            if (debugEnabled) {
                llvm::outs() << "  ADD to map: RLS_BUF(pipe=" << static_cast<int>(sync.pipe)
                             << ", lid=" << sync.logicId << ")\n";
            }
        }
        for (const auto& fence : build.afterFence) {
            releases.erase(getRlsKey(fence.logicId, physicalIds));
        }
    }

    // A call or nested block can independently acquire the same physical ID.
    void cancelGetRlsInBlock(Block& block)
    {
        RlsMap releases;
        for (auto& op : block) {
            const bool call = isa<CallOpInterface, SimtLaunchOp>(op);
            if (call) {
                releases.clear();
            }
            auto it = op2BufSync.find(&op);
            if (it != op2BufSync.end()) {
                cancelBuildGetRls(it->second, opToCompounds[&op], releases);
            }
            if (!call && !op.getNumRegions()) {
                continue;
            }
            releases.clear();
            for (auto& region : op.getRegions()) {
                for (auto& subBlock : region.getBlocks()) {
                    cancelGetRlsInBlock(subBlock);
                }
            }
        }
    }
};

} // namespace

// Shared with BufidSyncIdAlloc.cpp: remap each sync's logicId through mergeMap
// and drop duplicates by (pipe, remapped logicId).
void mlir::pto::remapSyncList(const SmallVector<BufSyncOperation> &in,
                              const DenseMap<int, int> &mergeMap,
                              SmallVector<BufSyncOperation> &out) {
  DenseSet<std::pair<int, int>> seen;
  for (auto &s : in) {
    int newLogicId = s.logicId;
    auto it = mergeMap.find(newLogicId);
    if (it != mergeMap.end()) {
      newLogicId = it->second;
    }
    auto key = std::make_pair(static_cast<int>(s.pipe), newLogicId);
    if (seen.insert(key).second) {
      BufSyncOperation newS = s;
      newS.logicId = newLogicId;
      out.push_back(newS);
    }
  }
}

void mlir::pto::sortBufSyncListByKey(
    const DenseMap<int, int>& logicToPhysical, SmallVector<BufSyncOperation>& syncs, bool descending)
{
    std::sort(syncs.begin(), syncs.end(), [&logicToPhysical, descending](const auto& lhs, const auto& rhs) {
        auto lhsKey = std::make_tuple(logicToPhysical.lookup(lhs.logicId), static_cast<int>(lhs.pipe), lhs.logicId);
        auto rhsKey = std::make_tuple(logicToPhysical.lookup(rhs.logicId), static_cast<int>(rhs.pipe), rhs.logicId);
        return descending ? (lhsKey > rhsKey) : (lhsKey < rhsKey);
    });
}

bool BufidSyncAnalysis::isGMDependency(
    const SmallVector<const BaseMemInfo *> &tiles) const {
  for (auto *tile : tiles) {
    if (tile->scope == pto::AddressSpace::GM) {
      return true;
    }
  }
  return false;
}

bool BufidSyncAnalysis::isSamePipe(const CompoundInstanceElement *a,
                                   const CompoundInstanceElement *b) const {
  return a->kPipeValue == b->kPipeValue;
}

void BufidSyncAnalysis::collectDependencies() {
  SmallVector<CompoundInstanceElement *> compounds;
  for (auto &element : syncIR_) {
    if (auto *comp = dyn_cast<CompoundInstanceElement>(element.get())) {
      compounds.push_back(comp);
    }
  }
  if (debugEnabled_) {
    llvm::outs() << "[bufid_sync] collectDependencies: compounds count="
               << compounds.size() << "\n";
  }

  for (unsigned i = 0; i < compounds.size(); ++i) {
    for (unsigned j = i + 1; j < compounds.size(); ++j) {
      if (auto dp = tryBuildDepPair(compounds[i], compounds[j])) {
        depPairs_.push_back(std::move(*dp));
      }
    }
  }

  collectTilesFromDepPairs();

  if (debugEnabled_) {
    printDepPairs(llvm::outs(), depPairs_);
  }
}

static SmallVector<const BaseMemInfo*> collectLocalSameScopeTiles(const DepBaseMemInfoPairVec& depPairs)
{
    SmallVector<const BaseMemInfo*> depTiles;
    for (const auto& pair : depPairs) {
        const bool isGm = pair.first->scope == pto::AddressSpace::GM || pair.second->scope == pto::AddressSpace::GM;
        if (isGm || pair.first->scope != pair.second->scope) {
            continue;
        }
        depTiles.push_back(pair.first);
        depTiles.push_back(pair.second);
    }
    return depTiles;
}

std::optional<DepPair> BufidSyncAnalysis::tryBuildDepPair(
    CompoundInstanceElement* src, CompoundInstanceElement* dst) const
{
    if (isSamePipe(src, dst)) {
        return std::nullopt;
    }
    CompoundInstanceElement* effectiveSrc = src;
    CompoundInstanceElement* effectiveDst = dst;
    if (isIntraMacroPhasePair(src, dst)) {
        if (!src->elementOp->getParentOfType<LoopLikeOpInterface>()) {
            return std::nullopt;
        }
        // Forward intra-macro phases are synchronized inside pto-isa, whereas
        // across loop iterations the trailing phase may race with the next
        // iteration's leading phase unless ordered by a loop-carried handoff.
        effectiveSrc = dst;
        effectiveDst = src;
    }

    DepBaseMemInfoPairVec depBaseMemInfosVec;
    if (!detectDependency(memAnalyzer_, effectiveSrc, effectiveDst, depBaseMemInfosVec)) {
        return std::nullopt;
    }

    SmallVector<const BaseMemInfo*> depTiles = collectLocalSameScopeTiles(depBaseMemInfosVec);
    if (depTiles.empty()) {
        return std::nullopt;
    }

    DepPair dp;
    dp.srcElement = effectiveSrc;
    dp.dstElement = effectiveDst;
    dp.depTiles = std::move(depTiles);
    dp.srcPipe = effectiveSrc->kPipeValue;
    dp.dstPipe = effectiveDst->kPipeValue;
    return dp;
}

void BufidSyncAnalysis::collectRawTiles()
{
    DenseMap<Value, SmallVector<const BaseMemInfo*, kValue2>> seenAccesses;
    for (auto& dp : depPairs_) {
        for (auto* memInfo : dp.depTiles) {
            Value baseBuf = memInfo->baseBuffer;
            auto& accesses = seenAccesses[baseBuf];
            if (llvm::any_of(accesses, [memInfo](const BaseMemInfo* access) { return *access == *memInfo; })) {
                continue;
            }
            accesses.push_back(memInfo);
            TileInfo ti;
            ti.memInfo = memInfo;
            ti.scope = memInfo->scope;
            ti.baseAddr = memInfo->baseAddresses.empty() ? 0 : memInfo->baseAddresses[0];
            ti.size = memInfo->allocateSize;
            ti.tileValue = baseBuf;
            Value rootBuf = memInfo->rootBuffer;
            auto* rootDef = rootBuf ? rootBuf.getDefiningOp() : nullptr;
            if (rootDef && rootDef->hasTrait<mlir::OpTrait::ConstantLike>()) {
                rootBuf = baseBuf;
            }
            ti.rootBuffer = rootBuf;
            allTiles_.push_back(ti);
        }
    }
}

DenseSet<unsigned> BufidSyncAnalysis::computeRemovedTileIndices() const
{
    std::map<std::tuple<int, uint64_t, uint64_t>, SmallVector<unsigned>> keyToIndices;
    for (unsigned i = 0; i < allTiles_.size(); ++i) {
        auto& t = allTiles_[i];
        // The coarse key describes only a single known physical interval.
        if (!t.memInfo || t.scope == AddressSpace::SCALING || !t.memInfo->hasKnownPhysicalAddresses ||
            t.memInfo->aliasesUnknownRange || t.memInfo->baseAddresses.size() != 1) {
            continue;
        }
        auto key = std::make_tuple(static_cast<int>(t.scope), t.baseAddr, t.size);
        keyToIndices[key].push_back(i);
    }

    DenseSet<unsigned> removed;
    for (auto& [key, indices] : keyToIndices) {
        const bool hasCandidates = indices.size() > 1;
        if (!hasCandidates) {
            continue;
        }
        DenseMap<Value, unsigned> rootToFirst;
        for (unsigned idx : indices) {
            Value root = allTiles_[idx].rootBuffer;
            auto it = rootToFirst.find(root);
            if (it != rootToFirst.end()) {
                removed.insert(idx);
            } else {
                rootToFirst[root] = idx;
            }
        }
    }

    for (auto& [key, indices] : keyToIndices) {
        const bool hasCandidates = indices.size() > 1;
        if (!hasCandidates) {
            continue;
        }
        for (unsigned k = 1; k < indices.size(); ++k) {
            if (removed.contains(indices[k])) {
                continue;
            }
            auto& a = allTiles_[indices[0]];
            auto& b = allTiles_[indices[k]];
            if (a.scope == b.scope && a.baseAddr == b.baseAddr && a.size == b.size &&
                memAnalyzer_.MemAlias(a.memInfo, b.memInfo)) {
                removed.insert(indices[k]);
            }
        }
    }
    return removed;
}

void BufidSyncAnalysis::dedupTiles() {
  DenseSet<unsigned> removed = computeRemovedTileIndices();
  if (removed.empty()) {
    return;
  }
  SmallVector<TileInfo> deduped;
  for (unsigned i = 0; i < allTiles_.size(); ++i) {
    if (!removed.contains(i)) {
      deduped.push_back(std::move(allTiles_[i]));
    }
  }
  if (debugEnabled_) {
    llvm::outs() << "[bufid_sync] allTiles dedup: " << allTiles_.size()
               << " -> " << deduped.size() << "\n";
  }
  allTiles_ = std::move(deduped);
}

void BufidSyncAnalysis::collectTilesFromDepPairs() {
  collectRawTiles();
  dedupTiles();
  if (debugEnabled_) {
    printAllTiles(llvm::outs(), allTiles_);
  }
}

void BufidSyncAnalysis::classifyTiles() {
  if (allTiles_.empty()) {
    return;
  }

  DenseMap<pto::AddressSpace, SmallVector<unsigned>> spaceGroups;
  for (unsigned i = 0; i < allTiles_.size(); ++i) {
    spaceGroups[allTiles_[i].scope].push_back(i);
  }

  for (auto &[space, indices] : spaceGroups) {
    unsigned n = indices.size();
    SmallVector<unsigned> parent(n);
    for (unsigned i = 0; i < n; ++i) {
      parent[i] = i;
    }

    auto find = [&parent](unsigned x) -> unsigned {
      while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
      }
      return x;
    };

    auto unite = [&find, &parent](unsigned a, unsigned b) {
      a = find(a);
      b = find(b);
      if (a != b) {
        parent[a] = b;
      }
    };

    for (unsigned i = 0; i < n; ++i) {
      for (unsigned j = i + 1; j < n; ++j) {
        if (memAnalyzer_.MemAlias(allTiles_[indices[i]].memInfo,
                                  allTiles_[indices[j]].memInfo)) {
          unite(i, j);
        }
      }
    }

    DenseMap<unsigned, SmallVector<unsigned>> components;
    for (unsigned i = 0; i < n; ++i) {
      components[find(i)].push_back(indices[i]);
    }

    for (auto &[root, tileIndices] : components) {
      tileGroups_.push_back(tileIndices);
    }
  }

  if (debugEnabled_) {
    printTileGroups(llvm::outs(), tileGroups_, allTiles_);
  }
}

void BufidSyncAnalysis::bronKerbosch(
    const SmallVector<unsigned>& R, SmallVector<unsigned> P, SmallVector<unsigned> X,
    const SmallVector<SmallVector<bool>>& adjMatrix, SmallVector<SmallVector<unsigned>>& maximalCliques,
    unsigned& stepsLeft, bool& aborted)
{
    if (stepsLeft == 0) {
        aborted = true;
        return;
    }
    --stepsLeft;
    const bool maximal = P.empty() && X.empty();
    if (maximal) {
        if (!R.empty()) {
            maximalCliques.push_back(R);
            aborted = maximalCliques.size() > kValue32;
        }
        return;
    }

    unsigned pivot = P.empty() ? X.front() : P.front();
    SmallVector<unsigned> candidates;
    for (unsigned v : P) {
        if (!adjMatrix[pivot][v]) {
            candidates.push_back(v);
        }
    }

    for (unsigned v : candidates) {
        SmallVector<unsigned> newR = R;
        newR.push_back(v);
        SmallVector<unsigned> newP;
        SmallVector<unsigned> newX;
        for (unsigned u : P) {
            if (adjMatrix[v][u]) {
                newP.push_back(u);
            }
        }
        for (unsigned u : X) {
            if (adjMatrix[v][u]) {
                newX.push_back(u);
            }
        }

        bronKerbosch(newR, std::move(newP), std::move(newX), adjMatrix, maximalCliques, stepsLeft, aborted);
        if (aborted) {
            return;
        }
        P.erase(llvm::find(P, v));
        X.push_back(v);
    }
}

void BufidSyncAnalysis::allocateVirtualBufIds()
{
    int nextLogicId = 0;
    for (unsigned gi = 0; gi < tileGroups_.size(); ++gi) {
        auto& group = tileGroups_[gi];
        unsigned n = group.size();
        if (n == 0) {
            continue;
        }

        SmallVector<SmallVector<bool>> adjMatrix(n, SmallVector<bool>(n, false));
        SmallVector<unsigned> members;
        for (unsigned i = 0; i < n; ++i) {
            members.push_back(i);
            for (unsigned j = i + 1; j < n; ++j) {
                const bool alias = memAnalyzer_.MemAlias(allTiles_[group[i]].memInfo, allTiles_[group[j]].memInfo);
                adjMatrix[i][j] = alias;
                adjMatrix[j][i] = alias;
            }
        }

        SmallVector<SmallVector<unsigned>> maximalCliques;
        // Bound search per component even when few maximal cliques have been found.
        constexpr unsigned kMaxBronKerboschSteps = 4096;
        unsigned stepsLeft = kMaxBronKerboschSteps;
        bool aborted = false;
        bronKerbosch({}, members, {}, adjMatrix, maximalCliques, stepsLeft, aborted);
        if (aborted) {
            // A partial enumeration can omit a dependency. Cover the entire group with one token.
            maximalCliques.clear();
            maximalCliques.push_back(std::move(members));
            llvm::errs() << "[bufid_sync] clique budget exceeded, using one buffer ID for the group"
                         << ", maximalCliques=" << maximalCliques.size() << "\n";
        }
        if (debugEnabled_) {
            llvm::outs() << "[bufid_sync] allocateVirtualBufIds: group[" << gi
                         << "] bronKerbosch done, maximalCliques=" << maximalCliques.size() << "\n";
        }

        for (const auto& clique : maximalCliques) {
            VirtualBufId vbid;
            vbid.logicId = nextLogicId++;
            vbid.scope = allTiles_[group[clique.front()]].scope;
            for (unsigned idx : clique) {
                vbid.tiles.push_back(allTiles_[group[idx]]);
            }
            virtualBufIds_.push_back(std::move(vbid));
        }
    }

    if (debugEnabled_) {
        printVirtualBufIds(llvm::outs(), virtualBufIds_);
    }
}

bool BufidSyncAnalysis::virtualBufIdContainsTile(const VirtualBufId& vbid, const BaseMemInfo* tile) const
{
    if (!tile) {
        return false;
    }
    if (vbid.scope != tile->scope) {
        return false;
    }
    for (auto& t : vbid.tiles) {
        const bool matches = t.memInfo ? t.memInfo == tile || memAnalyzer_.MemAlias(t.memInfo, tile) :
                                         tile->scope != AddressSpace::SCALING && t.tileValue == tile->baseBuffer;
        if (matches) {
            return true;
        }
    }
    return false;
}

int BufidSyncAnalysis::findBestVirtualBufId(const BaseMemInfo *tile) const {
  int bestLogicId = -1;
  unsigned bestTileCount = 0;
  for (auto &vbid : virtualBufIds_) {
    if (virtualBufIdContainsTile(vbid, tile) &&
        (vbid.tiles.size() > bestTileCount ||
         (vbid.tiles.size() == bestTileCount &&
          (bestLogicId < 0 || vbid.logicId < bestLogicId)))) {
      bestLogicId = vbid.logicId;
      bestTileCount = vbid.tiles.size();
    }
  }
  return bestLogicId;
}

int BufidSyncAnalysis::findBestVirtualBufId(const DepPair &depPair) const {
  int bestLogicId = -1;
  unsigned bestMatchedTiles = 0;
  unsigned bestCliqueSize = 0;

  for (auto &vbid : virtualBufIds_) {
    unsigned matchedTiles = 0;
    for (auto *tile : depPair.depTiles) {
      if (virtualBufIdContainsTile(vbid, tile)) {
        ++matchedTiles;
      }
    }

    if (matchedTiles == 0) {
      continue;
    }

    bool isBetter =
        matchedTiles > bestMatchedTiles ||
        (matchedTiles == bestMatchedTiles &&
         vbid.tiles.size() > bestCliqueSize) ||
        (matchedTiles == bestMatchedTiles &&
         vbid.tiles.size() == bestCliqueSize &&
         (bestLogicId < 0 || vbid.logicId < bestLogicId));
    if (isBetter) {
      bestLogicId = vbid.logicId;
      bestMatchedTiles = matchedTiles;
      bestCliqueSize = vbid.tiles.size();
    }
  }

  return bestLogicId;
}

namespace {

bool hasFenceUseOnBuild(const BufSyncPipeBuild& build, int logicId)
{
    auto matchesId = [logicId](const BufSyncOperation& sync) { return sync.logicId == logicId; };
    return llvm::any_of(build.beforeFence, matchesId) || llvm::any_of(build.afterFence, matchesId);
}

bool hasBodyUseOnBuild(const BufSyncPipeBuild& build, int logicId)
{
    auto matchesId = [logicId](const BufSyncOperation& sync) { return sync.logicId == logicId; };
    return llvm::any_of(build.pipeBefore, matchesId) || llvm::any_of(build.pipeAfter, matchesId);
}

bool hasCrossPipeUseOnBuild(const BufSyncPipeBuild& build, int logicId, PipelineType pipe)
{
    auto mismatchesPipe = [logicId, pipe](const BufSyncOperation& sync) {
        return sync.logicId == logicId && sync.pipe != pipe;
    };
    const bool bodyMismatch =
        llvm::any_of(build.pipeBefore, mismatchesPipe) || llvm::any_of(build.pipeAfter, mismatchesPipe);
    return bodyMismatch || hasFenceUseOnBuild(build, logicId);
}

bool conflictsOnEndpoint(
    const DenseMap<Operation*, BufSyncPipeBuild>& op2BufSync, Operation* const op, PipelineType pipe, int logicId)
{
    auto it = op2BufSync.find(op);
    if (it == op2BufSync.end()) {
        return false;
    }
    return hasCrossPipeUseOnBuild(it->second, logicId, pipe);
}

int resolveMergedLogicId(int logicId, const DenseMap<int, int>& mergeMap)
{
    int current = logicId;
    while (mergeMap.contains(current)) {
        current = mergeMap.lookup(current);
    }
    return current;
}

bool hasDifferentPipePair(const DenseSet<int>& lhsPipes, const DenseSet<int>& rhsPipes)
{
    for (int lhs : lhsPipes) {
        for (int rhs : rhsPipes) {
            if (lhs != rhs) {
                return true;
            }
        }
    }
    return false;
}

bool hasFenceResolvedId(
    const BufSyncPipeBuild& build, const DenseMap<int, int>& mergeMap, int targetId)
{
    for (const auto* syncs : {&build.beforeFence, &build.afterFence}) {
        for (const auto& sync : *syncs) {
            if (resolveMergedLogicId(sync.logicId, mergeMap) == targetId) {
                return true;
            }
        }
    }
    return false;
}

void collectResolvedBodyPipes(
    const BufSyncPipeBuild& build, const DenseMap<int, int>& mergeMap, int targetId, DenseSet<int>& pipesOut)
{
    for (const auto* syncs : {&build.pipeBefore, &build.pipeAfter}) {
        for (const auto& sync : *syncs) {
            if (resolveMergedLogicId(sync.logicId, mergeMap) == targetId) {
                pipesOut.insert(static_cast<int>(sync.pipe));
            }
        }
    }
}

bool buildConflictsAfterMerge(
    const BufSyncPipeBuild& build, const DenseMap<int, int>& mergeMap, int candidateId, int survivorId)
{
    DenseSet<int> pipesForCandidate;
    DenseSet<int> pipesForSurvivor;
    collectResolvedBodyPipes(build, mergeMap, candidateId, pipesForCandidate);
    collectResolvedBodyPipes(build, mergeMap, survivorId, pipesForSurvivor);
    const bool fenceCandidate = hasFenceResolvedId(build, mergeMap, candidateId);
    const bool fenceSurvivor = hasFenceResolvedId(build, mergeMap, survivorId);
    if ((fenceCandidate && !pipesForSurvivor.empty()) || (fenceCandidate && fenceSurvivor)) {
        return true;
    }
    if (fenceSurvivor && !pipesForCandidate.empty()) {
        return true;
    }
    if (pipesForCandidate.empty() || pipesForSurvivor.empty()) {
        return false;
    }
    return hasDifferentPipePair(pipesForCandidate, pipesForSurvivor);
}

bool exceedsTwoPipesWithPair(
    const DenseMap<int, DenseSet<int>>& logicIdPipes, int logicId, PipelineType srcPipe, PipelineType dstPipe)
{
    constexpr size_t kMaxPipesPerPhysicalBufId = 2;
    auto it = logicIdPipes.find(logicId);
    if (it == logicIdPipes.end()) {
        return false;
    }
    DenseSet<int> combined = it->second;
    combined.insert(static_cast<int>(srcPipe));
    combined.insert(static_cast<int>(dstPipe));
    return combined.size() > kMaxPipesPerPhysicalBufId;
}

DenseSet<const Operation*> collectMultiPhaseOperations(const SyncIRs& syncIR)
{
    DenseMap<const Operation*, unsigned> counts;
    DenseSet<const Operation*> multiPhaseOps;
    for (const auto& element : syncIR) {
        const auto* comp = dyn_cast<CompoundInstanceElement>(element.get());
        if (!comp || !comp->elementOp) {
            continue;
        }
        if (++counts[comp->elementOp] > 1U) {
            multiPhaseOps.insert(comp->elementOp);
        }
    }
    return multiPhaseOps;
}

struct VirtualBufIdSplitState {
    VirtualBufIdSplitState(
        const SmallVector<VirtualBufId>& baseVbufs, const DenseMap<Operation*, BufSyncPipeBuild>& syncs,
        DenseSet<const Operation*> multiOps)
        : baseVirtualBufIds(baseVbufs), op2BufSync(syncs), multiPhaseOps(std::move(multiOps))
    {}

    const SmallVector<VirtualBufId>& baseVirtualBufIds;
    const DenseMap<Operation*, BufSyncPipeBuild>& op2BufSync;
    DenseSet<const Operation*> multiPhaseOps;
    SmallVector<VirtualBufId> clonedVirtualBufIds;
    DenseMap<int, DenseSet<int>> logicIdPipes;
    DenseSet<int> multiPhaseBoundIds;
    DenseMap<int, SmallVector<int>> splitIds;
    int nextLogicId = 0;
};

bool canAssignVirtualBufId(
    int candidateId, const DepPair& dp, bool involvesMultiPhaseOp, const VirtualBufIdSplitState& state)
{
    Operation* srcOp = dp.srcElement->elementOp;
    Operation* dstOp = dp.dstElement->elementOp;
    if (isIntraMacroPhasePair(dp.srcElement, dp.dstElement)) {
        auto it = state.op2BufSync.find(srcOp);
        const bool usedOnMacroOp =
            it != state.op2BufSync.end() &&
            (hasBodyUseOnBuild(it->second, candidateId) || hasFenceUseOnBuild(it->second, candidateId));
        if (usedOnMacroOp) {
            return false;
        }
        return !exceedsTwoPipesWithPair(state.logicIdPipes, candidateId, dp.srcPipe, dp.dstPipe);
    }
    if (conflictsOnEndpoint(state.op2BufSync, srcOp, dp.srcPipe, candidateId)) {
        return false;
    }
    if (conflictsOnEndpoint(state.op2BufSync, dstOp, dp.dstPipe, candidateId)) {
        return false;
    }
    const bool checkTwoPipeCap = involvesMultiPhaseOp || state.multiPhaseBoundIds.contains(candidateId);
    return !checkTwoPipeCap || !exceedsTwoPipesWithPair(state.logicIdPipes, candidateId, dp.srcPipe, dp.dstPipe);
}

int resolveNonConflictingVirtualBufId(int baseLogicId, const DepPair& dp, VirtualBufIdSplitState& state)
{
    Operation* srcOp = dp.srcElement->elementOp;
    Operation* dstOp = dp.dstElement->elementOp;
    const bool involvesMultiPhaseOp = state.multiPhaseOps.contains(srcOp) || state.multiPhaseOps.contains(dstOp);
    if (canAssignVirtualBufId(baseLogicId, dp, involvesMultiPhaseOp, state)) {
        return baseLogicId;
    }
    auto& siblings = state.splitIds[baseLogicId];
    for (int siblingId : siblings) {
        if (canAssignVirtualBufId(siblingId, dp, involvesMultiPhaseOp, state)) {
            return siblingId;
        }
    }
    auto baseIt = llvm::find_if(
        state.baseVirtualBufIds, [baseLogicId](const VirtualBufId& vbid) { return vbid.logicId == baseLogicId; });
    if (baseIt == state.baseVirtualBufIds.end()) {
        return baseLogicId;
    }
    VirtualBufId cloned;
    cloned.logicId = state.nextLogicId++;
    cloned.scope = baseIt->scope;
    cloned.tiles = baseIt->tiles;
    int clonedId = cloned.logicId;
    siblings.push_back(clonedId);
    state.clonedVirtualBufIds.push_back(std::move(cloned));
    return clonedId;
}

bool hasMatchingMacroFence(const BufSyncPipeBuild& build, PipelineType beforePipe, PipelineType afterPipe)
{
    for (const auto& before : build.beforeFence) {
        if (before.pipe != beforePipe) {
            continue;
        }
        for (const auto& after : build.afterFence) {
            if (after.logicId == before.logicId && after.pipe == afterPipe) {
                return true;
            }
        }
    }
    return false;
}

void recordPipeSetForBuild(const BufSyncPipeBuild& build, DenseMap<int, DenseSet<int>>& logicIdToPipeInts)
{
    for (const auto* syncs : {&build.pipeBefore, &build.pipeAfter, &build.beforeFence, &build.afterFence}) {
        for (const auto& sync : *syncs) {
            logicIdToPipeInts[sync.logicId].insert(static_cast<int>(sync.pipe));
        }
    }
}

SmallVector<Operation*> collectDeterministicSyncOps(
    func::FuncOp func, const DenseMap<Operation*, BufSyncPipeBuild>& op2BufSync)
{
    DenseMap<const Operation*, unsigned> walkOrder;
    unsigned nextOrder = 0;
    func.walk([&walkOrder, &nextOrder](Operation* op) { walkOrder[op] = nextOrder++; });

    SmallVector<Operation*> orderedOps;
    orderedOps.reserve(op2BufSync.size());
    for (const auto& entry : op2BufSync) {
        orderedOps.push_back(entry.first);
    }
    llvm::sort(orderedOps, [&walkOrder](const Operation* lhs, const Operation* rhs) {
        return walkOrder.lookup(lhs) < walkOrder.lookup(rhs);
    });
    return orderedOps;
}

} // namespace

bool mlir::pto::canMergeBufSyncLogicIds(
    const DenseMap<Operation*, BufSyncPipeBuild>& op2BufSync, const DenseMap<int, int>& mergeMap, int candidateId,
    int survivorId)
{
    int resolvedCandidate = resolveMergedLogicId(candidateId, mergeMap);
    int resolvedSurvivor = resolveMergedLogicId(survivorId, mergeMap);
    if (resolvedCandidate == resolvedSurvivor) {
        return false;
    }
    for (const auto& entry : op2BufSync) {
        if (buildConflictsAfterMerge(entry.second, mergeMap, resolvedCandidate, resolvedSurvivor)) {
            return false;
        }
    }
    return true;
}

static void insertIntraMacroHandoffFence(
    int baseLogicId, const DepPair& dp, VirtualBufIdSplitState& splitState,
    DenseMap<Operation*, BufSyncPipeBuild>& op2BufSync)
{
    Operation* macroOp = dp.srcElement->elementOp;
    if (hasMatchingMacroFence(op2BufSync[macroOp], dp.dstPipe, dp.srcPipe)) {
        return;
    }
    unsigned srcIdx = dp.srcElement->GetIndex();
    unsigned dstIdx = dp.dstElement->GetIndex();
    int fenceId = resolveNonConflictingVirtualBufId(baseLogicId, dp, splitState);
    splitState.multiPhaseBoundIds.insert(fenceId);
    splitState.logicIdPipes[fenceId].insert(static_cast<int>(dp.srcPipe));
    splitState.logicIdPipes[fenceId].insert(static_cast<int>(dp.dstPipe));
    addSyncIfAbsent(op2BufSync[macroOp].beforeFence, BufSyncType::GET_BUF, dp.dstPipe, fenceId, dstIdx, srcIdx);
    addSyncIfAbsent(op2BufSync[macroOp].afterFence, BufSyncType::GET_BUF, dp.srcPipe, fenceId, srcIdx, dstIdx);
}

void BufidSyncAnalysis::insertSyncOperations()
{
    VirtualBufIdSplitState splitState(virtualBufIds_, op2BufSync_, collectMultiPhaseOperations(syncIR_));
    for (const auto& vbid : virtualBufIds_) {
        splitState.nextLogicId = std::max(splitState.nextLogicId, vbid.logicId + 1);
    }

    for (auto& dp : depPairs_) {
        int baseLogicId = findBestVirtualBufId(dp);
        if (baseLogicId < 0) {
            continue;
        }
        if (isIntraMacroPhasePair(dp.srcElement, dp.dstElement)) {
            insertIntraMacroHandoffFence(baseLogicId, dp, splitState, op2BufSync_);
            continue;
        }

        Operation* srcOp = dp.srcElement->elementOp;
        Operation* dstOp = dp.dstElement->elementOp;
        unsigned srcIdx = dp.srcElement->GetIndex();
        unsigned dstIdx = dp.dstElement->GetIndex();
        int bestLogicId = resolveNonConflictingVirtualBufId(baseLogicId, dp, splitState);
        if (splitState.multiPhaseOps.contains(srcOp) || splitState.multiPhaseOps.contains(dstOp)) {
            splitState.multiPhaseBoundIds.insert(bestLogicId);
        }
        splitState.logicIdPipes[bestLogicId].insert(static_cast<int>(dp.srcPipe));
        splitState.logicIdPipes[bestLogicId].insert(static_cast<int>(dp.dstPipe));

        addSyncIfAbsent(op2BufSync_[srcOp].pipeBefore, BufSyncType::GET_BUF, dp.srcPipe, bestLogicId, srcIdx, dstIdx);
        addSyncIfAbsent(op2BufSync_[srcOp].pipeAfter, BufSyncType::RLS_BUF, dp.srcPipe, bestLogicId, srcIdx, dstIdx);
        addSyncIfAbsent(op2BufSync_[dstOp].pipeBefore, BufSyncType::GET_BUF, dp.dstPipe, bestLogicId, dstIdx, srcIdx);
        addSyncIfAbsent(op2BufSync_[dstOp].pipeAfter, BufSyncType::RLS_BUF, dp.dstPipe, bestLogicId, dstIdx, srcIdx);
    }
    virtualBufIds_.append(splitState.clonedVirtualBufIds.begin(), splitState.clonedVirtualBufIds.end());

    if (debugEnabled_) {
        printOp2BufSync(llvm::outs(), op2BufSync_, func_);
    }
}

DenseMap<int, DenseSet<int>> BufidSyncAnalysis::computeLogicIdToPipeInts() const
{
    DenseMap<int, DenseSet<int>> logicIdToPipeInts;
    for (const auto& entry : op2BufSync_) {
        recordPipeSetForBuild(entry.second, logicIdToPipeInts);
    }
    return logicIdToPipeInts;
}

DenseMap<int, SmallVector<int>>
BufidSyncAnalysis::computeCrossPipeSignatureGroups(
    int pipeInt, const SmallVector<int> &logicIds,
    const DenseMap<int, DenseSet<int>> &logicIdToPipeInts) const {
  DenseMap<int, SmallVector<int>> sigPipeToIds;
  for (int lid : logicIds) {
    auto it = logicIdToPipeInts.find(lid);
    if (it == logicIdToPipeInts.end()) {
      continue;
    }
    SmallVector<int> otherPipes;
    for (int p : it->second) {
      if (p != pipeInt) {
        otherPipes.push_back(p);
      }
    }
    if (otherPipes.size() == 1) {
      sigPipeToIds[otherPipes[0]].push_back(lid);
    }
  }
  return sigPipeToIds;
}

void BufidSyncAnalysis::mergeSignatureGroups(
    const DenseMap<int, SmallVector<int>>& sigGroups, DenseMap<int, int>& mergeMap) const
{
    SmallVector<int> sortedSigPipes;
    sortedSigPipes.reserve(sigGroups.size());
    for (const auto& entry : sigGroups) {
        sortedSigPipes.push_back(entry.first);
    }
    llvm::sort(sortedSigPipes);
    for (int sigPipe : sortedSigPipes) {
        const SmallVector<int>& ids = sigGroups.find(sigPipe)->second;
        if (ids.size() <= 1) {
            continue;
        }
        int survivor = *std::min_element(ids.begin(), ids.end());
        for (int id : ids) {
            if (id == survivor || mergeMap.contains(id)) {
                continue;
            }
            if (canMergeBufSyncLogicIds(op2BufSync_, mergeMap, id, survivor)) {
                mergeMap[id] = survivor;
            }
        }
    }
}

void BufidSyncAnalysis::accumulateMergesForOp(
    const DenseMap<int, SmallVector<int>>& pipeIntToLogicIds, const DenseMap<int, DenseSet<int>>& logicIdToPipeInts,
    DenseMap<int, int>& mergeMap) const
{
    SmallVector<int> sortedPipes;
    sortedPipes.reserve(pipeIntToLogicIds.size());
    for (const auto& entry : pipeIntToLogicIds) {
        sortedPipes.push_back(entry.first);
    }
    llvm::sort(sortedPipes);
    for (int pipeInt : sortedPipes) {
        const SmallVector<int>& logicIds = pipeIntToLogicIds.find(pipeInt)->second;
        if (logicIds.size() <= 1) {
            continue;
        }
        DenseMap<int, SmallVector<int>> sigGroups =
            computeCrossPipeSignatureGroups(pipeInt, logicIds, logicIdToPipeInts);
        mergeSignatureGroups(sigGroups, mergeMap);
    }
}

DenseMap<int, int> BufidSyncAnalysis::computeSamePipeMergeMap(
    const DenseMap<int, DenseSet<int>>& logicIdToPipeInts) const
{
    DenseMap<int, int> mergeMap;
    SmallVector<Operation*> orderedOps = collectDeterministicSyncOps(func_, op2BufSync_);
    for (Operation* op : orderedOps) {
        const BufSyncPipeBuild& build = op2BufSync_.find(op)->second;
        DenseMap<int, SmallVector<int>> pipeIntToLogicIds;
        DenseSet<std::pair<int, int>> seen;
        for (const auto* syncs : {&build.pipeBefore, &build.pipeAfter}) {
            for (const auto& sync : *syncs) {
                auto key = std::make_pair(static_cast<int>(sync.pipe), sync.logicId);
                if (seen.insert(key).second) {
                    pipeIntToLogicIds[static_cast<int>(sync.pipe)].push_back(sync.logicId);
                }
            }
        }
        accumulateMergesForOp(pipeIntToLogicIds, logicIdToPipeInts, mergeMap);
    }
    return mergeMap;
}

void BufidSyncAnalysis::rebuildOp2BufSyncWithMerge(const DenseMap<int, int>& mergeMap)
{
    DenseMap<Operation*, BufSyncPipeBuild> newOp2BufSync;
    for (const auto& entry : op2BufSync_) {
        const BufSyncPipeBuild& build = entry.second;
        BufSyncPipeBuild newBuild;
        remapSyncList(build.pipeBefore, mergeMap, newBuild.pipeBefore);
        remapSyncList(build.pipeAfter, mergeMap, newBuild.pipeAfter);
        remapSyncList(build.beforeFence, mergeMap, newBuild.beforeFence);
        remapSyncList(build.afterFence, mergeMap, newBuild.afterFence);
        newOp2BufSync[entry.first] = std::move(newBuild);
    }
    op2BufSync_ = std::move(newOp2BufSync);
}

void BufidSyncAnalysis::optimizeSamePipeMerge() {
  DenseMap<int, DenseSet<int>> logicIdToPipeInts = computeLogicIdToPipeInts();
  DenseMap<int, int> mergeMap = computeSamePipeMergeMap(logicIdToPipeInts);

  if (debugEnabled_) {
    llvm::outs() << "[bufid_sync] optimizeSamePipeMerge: mergeMap size=" << mergeMap.size() << "\n";
    for (auto &[id, target] : mergeMap) {
      llvm::outs() << "[bufid_sync]   merge logicId=" << id << " -> " << target << "\n";
    }
  }

  for (auto &[id, target] : mergeMap) {
    while (mergeMap.contains(target)) {
      target = mergeMap[target];
    }
  }

  rebuildOp2BufSyncWithMerge(mergeMap);

  virtualBufIds_.erase(
      std::remove_if(virtualBufIds_.begin(), virtualBufIds_.end(),
                     [&mergeMap](const VirtualBufId &vbid) {
                       return mergeMap.count(vbid.logicId);
                     }),
      virtualBufIds_.end());

  if (debugEnabled_) {
    printOp2BufSync(llvm::outs(), op2BufSync_, func_,
                    "After optimizeSamePipeMerge");
  }
}

void BufidSyncAnalysis::mergeGetRls()
{
    ReleaseMerger merger{op2BufSync_, logicToPhysicalId_, memAnalyzer_, debugEnabled_};
    for (const auto& element : syncIR_) {
        if (const auto* cp = dyn_cast<CompoundInstanceElement>(element.get())) {
            merger.opToCompounds[cp->elementOp].push_back(cp);
        }
    }
    for (auto& block : func_.getBody()) {
        merger.cancelGetRlsInBlock(block);
    }

    SmallVector<Operation*> emptyOps;
    for (auto& [op, build] : op2BufSync_) {
        if (build.empty()) {
            emptyOps.push_back(op);
        }
    }
    for (auto *op : emptyOps) {
        op2BufSync_.erase(op);
    }

    if (debugEnabled_) {
        printOp2BufSync(llvm::outs(), op2BufSync_, func_,
                        "After mergeGetRls");
    }
}
