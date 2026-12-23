// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "IntervalMemoryAllocator.h"
#include "llvm/ADT/STLExtras.h"
#include <algorithm>
#include <limits>
#include <tuple>

using namespace mlir::pto;
namespace {
using Interval = std::pair<uint64_t, uint64_t>;
struct Candidate {
    uint64_t offset = 0;
    uint64_t waste = 0;
    uint64_t cost = 0;
};
bool overlaps(uint64_t lhs, uint64_t lhsSize, uint64_t rhs, uint64_t rhsSize)
{
    return lhsSize != 0 && rhsSize != 0 && lhs < (rhs + rhsSize) && rhs < (lhs + lhsSize);
}
std::optional<uint64_t> alignUpChecked(uint64_t value, uint64_t alignment)
{
    if (alignment == 0) {
        return std::nullopt;
    }
    uint64_t remainder = value % alignment;
    uint64_t padding = (remainder == 0) ? 0 : (alignment - remainder);
    const bool overflows = padding > (std::numeric_limits<uint64_t>::max() - value);
    if (overflows) {
        return std::nullopt;
    }
    return value + padding;
}
llvm::SmallVector<Interval> mergeIntervals(llvm::SmallVector<Interval> intervals)
{
    llvm::sort(intervals);
    llvm::SmallVector<Interval> merged;
    for (const Interval& interval : intervals) {
        const bool startsNewBlock = merged.empty() || interval.first > merged.back().second;
        if (startsNewBlock) {
            merged.push_back(interval);
        } else {
            merged.back().second = std::max(merged.back().second, interval.second);
        }
    }
    return merged;
}
llvm::SmallVector<Interval> getBlockers(
    unsigned index, llvm::ArrayRef<AllocRequest> requests, llvm::ArrayRef<unsigned> placed, const AllocResult& result,
    ConflictFn conflictFn, llvm::ArrayRef<ReservedRange> reservedRanges)
{
    llvm::SmallVector<Interval> intervals;
    for (const ReservedRange& range : reservedRanges) {
        if (range.first < range.second) {
            intervals.push_back(range);
        }
    }
    // Pinned exclusion is deliberate: dead roots can have empty lifetimes,
    // so the lifetime conflict predicate alone may allow sharing with them.
    for (unsigned other : placed) {
        const bool blocksRequest =
            requests[other].sizeBytes != 0 &&
            (requests[index].pinned || requests[other].pinned || conflictFn(index, other));
        if (blocksRequest) {
            intervals.emplace_back(result.offsets[other], result.offsets[other] + requests[other].sizeBytes);
        }
    }
    return mergeIntervals(std::move(intervals));
}
uint64_t placementCost(
    unsigned index, uint64_t offset, llvm::ArrayRef<AllocRequest> requests, llvm::ArrayRef<unsigned> placed,
    const AllocResult& result, CostFn costFn)
{
    uint64_t cost = 0;
    for (unsigned other : placed) {
        if (overlaps(offset, requests[index].sizeBytes, result.offsets[other], requests[other].sizeBytes)) {
            uint64_t penalty = costFn(index, other);
            cost += std::min(penalty, std::numeric_limits<uint64_t>::max() - cost);
        }
    }
    return cost;
}
// A co-placement pair may share an exact start offset or stay fully apart.
// Anything in between is rejected, which keeps the guarantee the earlier reuse
// groups provided structurally: two buffers an instruction touches together
// never land on partially shifted addresses.
bool violatesExactOrDisjoint(
    unsigned index, uint64_t start, llvm::ArrayRef<AllocRequest> requests, llvm::ArrayRef<unsigned> placed,
    const AllocResult& result, CoPlacementFn coPlaceFn)
{
    for (unsigned other : placed) {
        if (!coPlaceFn(index, other)) {
            continue;
        }
        uint64_t otherOffset = result.offsets[other];
        if (!overlaps(start, requests[index].sizeBytes, otherOffset, requests[other].sizeBytes)) {
            continue;
        }
        if (start != otherOffset) {
            return true;
        }
    }
    return false;
}
llvm::SmallVector<uint64_t> collectLowerCostCandidates(
    llvm::ArrayRef<Interval> startRanges, unsigned index, llvm::ArrayRef<AllocRequest> requests,
    llvm::ArrayRef<unsigned> placed, const AllocResult& result, CoPlacementFn coPlaceFn)
{
    const uint64_t alignment = requests[index].alignmentBytes;
    constexpr size_t kCandidatesPerPlaced = 2;
    llvm::SmallVector<uint64_t> candidates;
    candidates.reserve(startRanges.size() + (placed.size() * kCandidatesPerPlaced));
    auto addIfInRanges = [alignment, startRanges, &candidates](uint64_t offset) {
        const bool misaligned = (alignment == 0) || ((offset % alignment) != 0);
        if (misaligned) {
            return;
        }
        for (const Interval& range : startRanges) {
            if (offset < range.first) {
                return;
            }
            if (offset <= range.second) {
                candidates.push_back(offset);
                return;
            }
        }
    };
    for (const Interval& range : startRanges) {
        candidates.push_back(range.first);
    }
    for (unsigned other : placed) {
        if (requests[other].sizeBytes == 0) {
            continue;
        }
        uint64_t otherOffset = result.offsets[other];
        if (coPlaceFn(index, other)) {
            addIfInRanges(otherOffset);
        }
        auto alignedPast = alignUpChecked(otherOffset + requests[other].sizeBytes, alignment);
        if (alignedPast.has_value()) {
            addIfInRanges(*alignedPast);
        }
    }
    llvm::sort(candidates);
    candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
    return candidates;
}
// Since pair overlap costs are non-negative and offset-independent, the lowest
// offset achieving minimum cost inside `startRanges` can only occur at a gap
// start, right past a placed interval, or at a co-placement partner's base.
Candidate findLowerCostPlacement(
    Candidate best, llvm::ArrayRef<Interval> startRanges, unsigned index, llvm::ArrayRef<AllocRequest> requests,
    llvm::ArrayRef<unsigned> placed, const AllocResult& result, CostFn costFn, CoPlacementFn coPlaceFn)
{
    auto candidates = collectLowerCostCandidates(startRanges, index, requests, placed, result, coPlaceFn);
    for (uint64_t offset : candidates) {
        if (violatesExactOrDisjoint(index, offset, requests, placed, result, coPlaceFn)) {
            continue;
        }
        uint64_t cost = placementCost(index, offset, requests, placed, result, costFn);
        if (cost < best.cost) {
            best = {offset, best.waste, cost};
            if (cost == 0) {
                return best;
            }
        }
    }
    return best;
}
void considerGap(
    uint64_t cursor, uint64_t end, unsigned index, llvm::ArrayRef<AllocRequest> requests,
    llvm::ArrayRef<unsigned> placed, const AllocResult& result, CoPlacementFn coPlaceFn,
    llvm::SmallVectorImpl<Interval>& startRanges, std::optional<Candidate>& best, AllocFailure& failureOut)
{
    const AllocRequest& request = requests[index];
    auto alignedStart = alignUpChecked(cursor, request.alignmentBytes);
    const bool startPastEnd = !alignedStart.has_value() || *alignedStart > end;
    if (startPastEnd) {
        return;
    }
    uint64_t gapStart = *alignedStart;
    uint64_t extent = end - gapStart;
    failureOut.largestFreeGapBytes = std::max(failureOut.largestFreeGapBytes, extent);
    if (request.sizeBytes > extent) {
        return;
    }
    uint64_t gapWaste = extent - request.sizeBytes;
    startRanges.emplace_back(gapStart, end - request.sizeBytes);
    auto tryStart = [cursor, end, index, gapWaste, &request, requests, placed, &result, coPlaceFn, &best](
                        uint64_t start) {
        const bool outOfBounds = start < cursor || start > end || request.sizeBytes > (end - start) ||
            request.alignmentBytes == 0 || (start % request.alignmentBytes) != 0;
        if (outOfBounds || violatesExactOrDisjoint(index, start, requests, placed, result, coPlaceFn)) {
            return;
        }
        Candidate candidate{start, gapWaste, 0};
        const bool isBetter = !best.has_value() ||
            std::tie(candidate.waste, candidate.offset) < std::tie(best->waste, best->offset);
        if (isBetter) {
            best = candidate;
        }
    };
    tryStart(gapStart);
    // Whether a start satisfies exact-or-disjoint only changes at a partner's
    // boundaries, so every distinct region of this gap is reachable by testing
    // the gap start plus each partner's base and end.
    for (unsigned other : placed) {
        if (!coPlaceFn(index, other)) {
            continue;
        }
        uint64_t otherOffset = result.offsets[other];
        tryStart(otherOffset);
        auto alignedPast = alignUpChecked(otherOffset + requests[other].sizeBytes, request.alignmentBytes);
        const bool pastWithinEnd = alignedPast.has_value() && *alignedPast <= end;
        if (pastWithinEnd) {
            tryStart(*alignedPast);
        }
    }
}
std::optional<Candidate> chooseGap(
    unsigned index, llvm::ArrayRef<AllocRequest> requests, llvm::ArrayRef<unsigned> placed, const AllocResult& result,
    llvm::ArrayRef<Interval> blockers, uint64_t capacityBytes, CoPlacementFn coPlaceFn,
    llvm::SmallVectorImpl<Interval>& startRanges, AllocFailure& failureOut)
{
    // Pure compact selection ignores reuse cost so a co-placement partner's
    // end cannot displace the lowest-offset compact start; lower-cost
    // alternatives are evaluated afterwards and can fall back on overflow.
    std::optional<Candidate> best;
    uint64_t cursor = 0;
    for (const Interval& interval : blockers) {
        considerGap(cursor, interval.first, index, requests, placed, result, coPlaceFn, startRanges, best, failureOut);
        cursor = std::max(cursor, interval.second);
    }
    considerGap(cursor, capacityBytes, index, requests, placed, result, coPlaceFn, startRanges, best, failureOut);
    return best;
}
std::optional<AllocResult> tryPlaceIntervals(
    llvm::ArrayRef<AllocRequest> requests, llvm::ArrayRef<unsigned> order, uint64_t capacityBytes,
    ConflictFn conflictFn, CostFn costFn, CoPlacementFn coPlaceFn, bool optimizeCost, bool& usedAlternative,
    AllocFailure& failureOut, llvm::ArrayRef<ReservedRange> reservedRanges)
{
    AllocResult result;
    result.offsets.resize(requests.size());
    for (const ReservedRange& range : reservedRanges) {
        if (range.first < range.second) {
            result.plannedBytes = std::max(result.plannedBytes, range.second);
        }
    }
    llvm::SmallVector<unsigned> placed;
    for (unsigned index : order) {
        const auto& request = requests[index];
        failureOut = {request.id, request.sizeBytes, 0, result.plannedBytes};
        auto blockers = getBlockers(index, requests, placed, result, conflictFn, reservedRanges);
        llvm::SmallVector<Interval> startRanges;
        auto compact = chooseGap(
            index, requests, placed, result, blockers, capacityBytes, coPlaceFn, startRanges, failureOut);
        if (!compact.has_value()) {
            return std::nullopt;
        }
        Candidate chosen = *compact;
        if (optimizeCost) {
            chosen.cost = placementCost(index, chosen.offset, requests, placed, result, costFn);
            if (chosen.cost > 0) {
                Candidate alternative = findLowerCostPlacement(
                    chosen, startRanges, index, requests, placed, result, costFn, coPlaceFn);
                if (alternative.offset != compact->offset) {
                    usedAlternative = true;
                }
                chosen = alternative;
            }
        }
        result.offsets[index] = chosen.offset;
        result.plannedBytes = std::max(result.plannedBytes, chosen.offset + request.sizeBytes);
        placed.push_back(index);
    }
    return result;
}
bool verifyRequestPlacement(
    const AllocRequest& request, uint64_t offset, uint64_t capacityBytes, llvm::ArrayRef<ReservedRange> reservedRanges)
{
    const bool invalidBounds = request.alignmentBytes == 0 || (offset % request.alignmentBytes) != 0 ||
        offset > capacityBytes || request.sizeBytes > (capacityBytes - offset);
    if (invalidBounds) {
        return false;
    }
    for (const ReservedRange& range : reservedRanges) {
        const bool overlapsReserved = range.first < range.second &&
            overlaps(offset, request.sizeBytes, range.first, range.second - range.first);
        if (overlapsReserved) {
            return false;
        }
    }
    return true;
}
} // namespace

std::optional<AllocResult> mlir::pto::allocateIntervals(
    llvm::ArrayRef<AllocRequest> requests, uint64_t capacityBytes, ConflictFn conflictFn,
    CostFn costFn, CoPlacementFn coPlaceFn, AllocFailure& failureOut, llvm::ArrayRef<ReservedRange> reservedRanges)
{
    const bool tooManyRequests = requests.size() >= std::numeric_limits<unsigned>::max();
    if (tooManyRequests) {
        failureOut = {};
        return std::nullopt;
    }
    llvm::SmallVector<unsigned> order;
    for (auto [index, request] : llvm::enumerate(requests)) {
        failureOut = {request.id, request.sizeBytes, 0, 0};
        if (request.alignmentBytes == 0) {
            return std::nullopt;
        }
        order.push_back(static_cast<unsigned>(index));
    }
    llvm::stable_sort(order, [requests](unsigned lhs, unsigned rhs) {
        const auto& a = requests[lhs];
        const auto& b = requests[rhs];
        if (a.pinned != b.pinned) {
            return a.pinned;
        }
        if (a.sizeBytes != b.sizeBytes) {
            return a.sizeBytes > b.sizeBytes;
        }
        return std::tie(a.orderKey, a.id) < std::tie(b.orderKey, b.id);
    });
    bool usedAlternative = false;
    auto result = tryPlaceIntervals(
        requests, order, capacityBytes, conflictFn, costFn, coPlaceFn, true, usedAlternative, failureOut,
        reservedRanges);
    const bool shouldRetryCompact = !result.has_value() && usedAlternative;
    if (shouldRetryCompact) {
        // A cheaper address can split a gap needed later. Replay this address
        // space from scratch with the original compact choices.
        return tryPlaceIntervals(
            requests, order, capacityBytes, conflictFn, costFn, coPlaceFn, false, usedAlternative, failureOut,
            reservedRanges);
    }
    return result;
}

bool mlir::pto::verifyAllocationInvariants(
    llvm::ArrayRef<AllocRequest> requests, const AllocResult& result, uint64_t capacityBytes, ConflictFn conflictFn,
    CoPlacementFn coPlaceFn, llvm::ArrayRef<ReservedRange> reservedRanges)
{
    const bool invalidHeader = result.offsets.size() != requests.size() || result.plannedBytes > capacityBytes;
    if (invalidHeader) {
        return false;
    }
    for (auto [index, request] : llvm::enumerate(requests)) {
        if (!verifyRequestPlacement(request, result.offsets[index], capacityBytes, reservedRanges)) {
            return false;
        }
    }
    for (unsigned i = 0; i < requests.size(); ++i) {
        for (unsigned j = i + 1; j < requests.size(); ++j) {
            bool overlapping =
                overlaps(result.offsets[i], requests[i].sizeBytes, result.offsets[j], requests[j].sizeBytes);
            const bool forbiddenOverlap =
                (requests[i].pinned || requests[j].pinned || conflictFn(i, j)) && overlapping;
            if (forbiddenOverlap) {
                return false;
            }
            // Checked independently of conflictFn so a missing in-place policy
            // entry cannot make this assertion agree with the allocator.
            const bool partialCoPlace = coPlaceFn(i, j) && overlapping && result.offsets[i] != result.offsets[j];
            if (partialCoPlace) {
                return false;
            }
        }
    }
    return true;
}
