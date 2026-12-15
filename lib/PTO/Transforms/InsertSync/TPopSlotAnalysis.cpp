// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "PTO/Transforms/InsertSync/TPopSlotAnalysis.h"
#include "PTO/IR/PTOTileStorage.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/bit.h"
#include <array>
#include <limits>

using namespace mlir;
using namespace mlir::pto;

namespace {

using Records = DenseMap<Operation *, SmallVector<BaseMemInfo, 1>>;

// Keep a set of absolute residues for comparison with other pipes / allocs,
// and an offset from the latest common origin for correlated accesses.
struct Cursor {
    uint64_t mask;
    Operation *origin = nullptr;
    uint64_t offset = 0;
    Operation *loop = nullptr;
    uint64_t stride = 0;
    std::array<TPopPath, kMaxMultiBufferCount> paths{};
};

// Each mask is relative to the first slot at loop entry. A set bit i
// denotes i receives modulo the number of slots, so bit zero is the
// identity for a sequence and union represents alternative paths.
struct LoopSteps {
    uint64_t perTrip;
    uint64_t entries;
    uint64_t exits;
};

static std::optional<AddressSpace> localScope(TPopOp pop)
{
    auto type = dyn_cast<TileBufType>(pop.getTile().getType());
    if (!type) {
        return std::nullopt;
    }
    auto attr = dyn_cast_or_null<AddressSpaceAttr>(type.getMemorySpace());
    if (!attr) {
        return std::nullopt;
    }
    auto space = attr.getAddressSpace();
    if (space == AddressSpace::MAT || space == AddressSpace::VEC) {
        return space;
    }
    return std::nullopt;
}

// One traversal for each consumer of a pipe. A pop advances the counter
// even when its tile has no subsequent user. Push/free never advance it.
class Consumer {
public:
    Consumer(InitializeL2G2LPipeOp init, AddressSpace scope, Records &records)
        : init(init), scope(scope), records(records), count(init.getSlotNum()), slotSize(init.getSlotSize())
    {
        if (auto local = init.getLocalSlotNumAttr()) {
            count = local.getValue().getZExtValue();
        }
    }

    void run()
    {
        bool escaped = false;
        SmallVector<TPopOp> pops;
        for (Operation *user : init.getPipe().getUsers()) {
            if (!isa<TPopOp, TPushOp, TFreeOp, TAllocOp>(user)) {
                escaped = true;
            }
            if (auto pop = dyn_cast<TPopOp>(user)) {
                auto direction = localScope(pop);
                if (!direction) {
                    // An unmodelled receive can change the counter.
                    escaped = true;
                } else if (*direction == scope) {
                    pops.push_back(pop);
                }
            }
        }
        if (pops.empty()) {
            return;
        }
        if (escaped || !resolveRange()) {
            for (auto pop : pops) {
                record(pop, {});
            }
            return;
        }

        // Only control flow containing a receive of this consumer matters.
        // SSA dominance places init outside each traversed loop. If init
        // itself is in a loop, each execution starts here at slot zero.
        for (TPopOp pop : pops) {
            for (Operation *op = pop; op; op = op->getParentOp()) {
                bool firstVisit = relevant.insert(op).second;
                bool atInit = op->getBlock() == init->getBlock();
                if (!firstVisit || atInit) {
                    break;
                }
            }
        }
        scan(*init->getBlock(), {1, init});
        for (auto pop : pops) {
            if (!records.count(pop)) {
                // Across CFG blocks the receive count is unknown, but
                // every placement still lies in this consumer's ring.
                record(pop, {allSlots()});
            }
        }
    }

private:
    bool resolveRange()
    {
        static_assert(kMaxMultiBufferCount < std::numeric_limits<uint64_t>::digits);
        if (!count || count > kMaxMultiBufferCount || !slotSize) {
            return false;
        }
        Value address = scope == AddressSpace::MAT && init.getDirMask() == kValue3
                            ? init.getPeerLocalAddr() : init.getLocalAddr();
        APInt value;
        if (!address || !matchPattern(address, m_ConstantInt(&value))) {
            return false;
        }
        bool outOfRange = value.isNegative() || value.getActiveBits() > std::numeric_limits<uint64_t>::digits;
        if (outOfRange) {
            return false;
        }
        base = value.getZExtValue();
        return count <= (std::numeric_limits<uint64_t>::max() - base) / slotSize;
    }

    void record(TPopOp pop, Cursor cursor)
    {
        Value tile = pop.getTile();
        auto bytes = getPTOTileStorageBytes(cast<TileBufType>(tile.getType()));
        uint64_t size = succeeded(bytes) ? *bytes : 0;
        auto &candidates = records[pop];
        if (!cursor.mask || !size || size > slotSize) {
            auto &unknown = candidates.emplace_back(tile, tile, scope, SmallVector<uint64_t>{}, size, false, true);
            unknown.tpop.pop = pop;
            return;
        }
        // A candidate is a possible placement, not an event rotation. Give
        // each its own record, with exactly one address.
        for (uint64_t i = 0; i < count; ++i) {
            uint64_t bit = uint64_t{1} << i;
            if (!(cursor.mask & bit)) {
                continue;
            }
            auto &candidate = candidates.emplace_back(
                tile, tile, scope, SmallVector<uint64_t>{base + i * slotSize}, size, true);
            candidate.tpop = {pop, cursor.origin, cursor.loop, cursor.offset, count, cursor.stride, i, cursor.paths[i]};
        }
    }

    uint64_t allSlots() const { return (uint64_t{1} << count) - 1; }

    uint64_t advance(uint64_t mask, uint64_t step) const
    {
        return ((mask << step) & allSlots()) | (mask >> (count - step));
    }

    // Add two sets of residues modulo count. The 16-slot budget bounds
    // both the state space and the number of rotations, even when nested.
    uint64_t compose(uint64_t mask, uint64_t steps) const
    {
        uint64_t result = 0;
        while (steps) {
            result |= advance(mask, llvm::countr_zero(steps));
            steps &= steps - 1;
        }
        return result;
    }

    uint64_t blockSteps(Block &block)
    {
        uint64_t result = 1;
        for (Operation &op : block) {
            if (!relevant.contains(&op)) {
                continue;
            }
            if (isa<TPopOp>(op)) {
                result = advance(result, 1);
            } else if (auto branch = dyn_cast<scf::IfOp>(op)) {
                uint64_t left = blockSteps(*branch.thenBlock());
                uint64_t right = branch.elseBlock() ? blockSteps(*branch.elseBlock()) : 1;
                result = compose(result, left | right);
            } else if (isa<scf::ForOp, scf::WhileOp>(op)) {
                result = compose(result, loopSteps(&op).exits);
            } else {
                return allSlots();
            }
        }
        return result;
    }

    // Reachable starts of trips 0..n-1. With an unknown trip count this
    // closure also describes every exit, including the zero-trip path.
    uint64_t closure(uint64_t steps, uint64_t trips) const
    {
        uint64_t mask = 1;
        for (uint64_t i = 1; i < std::min(count, trips); ++i) {
            uint64_t next = mask | compose(mask, steps);
            if (mask == next) {
                break;
            }
            mask = next;
        }
        return mask;
    }

    // A static loop exits after exactly n trips. Compose by squaring so
    // even very large bounds never require unrolling the iteration space.
    uint64_t repeat(uint64_t steps, uint64_t trips) const
    {
        uint64_t result = 1;
        while (trips) {
            if (trips & 1) {
                result = compose(result, steps);
            }
            steps = compose(steps, steps);
            trips >>= 1;
        }
        return result;
    }

    LoopSteps loopSteps(Operation *loop)
    {
        auto it = summaries.find(loop);
        if (it != summaries.end()) {
            return it->second;
        }
        LoopSteps result;
        if (auto forOp = dyn_cast<scf::ForOp>(loop)) {
            auto trips = TPopSlotAnalysis::tripCount(loop);
            result.perTrip = blockSteps(*forOp.getBody());
            result.entries = closure(result.perTrip, trips.value_or(count));
            result.exits = trips ? repeat(result.perTrip, *trips) : result.entries;
        } else {
            auto whileOp = cast<scf::WhileOp>(loop);
            uint64_t before = blockSteps(whileOp.getBefore().front());
            uint64_t after = blockSteps(whileOp.getAfter().front());
            result.perTrip = compose(before, after);
            result.entries = closure(result.perTrip, count);
            // Every exit executes one more condition than body, even if
            // the first condition is false.
            result.exits = compose(result.entries, before);
        }
        summaries.try_emplace(loop, result);
        return result;
    }

    void advanceCursor(Cursor &cursor, uint64_t step) const
    {
        cursor.mask = advance(cursor.mask, step);
        auto end = cursor.paths.begin() + count;
        std::rotate(cursor.paths.begin(), end - step, end);
        cursor.offset = (cursor.offset + step) % count;
    }

    Cursor scanLoop(Operation *loop, Cursor entry)
    {
        LoopSteps steps = loopSteps(loop);
        Cursor body{compose(entry.mask, steps.entries), loop};
        // A common origin proves offsets within a trip. Only a unique
        // increment also proves the rotation between distinct trips.
        if (llvm::has_single_bit(steps.perTrip)) {
            body.loop = loop;
            body.stride = llvm::countr_zero(steps.perTrip);
        }
        if (auto forOp = dyn_cast<scf::ForOp>(loop)) {
            scan(*forOp.getBody(), body);
        } else {
            auto whileOp = cast<scf::WhileOp>(loop);
            Cursor after = scan(whileOp.getBefore().front(), body);
            scan(whileOp.getAfter().front(), after);
        }
        if (llvm::has_single_bit(steps.exits)) {
            advanceCursor(entry, llvm::countr_zero(steps.exits));
            return entry;
        }
        return {compose(entry.mask, steps.exits)};
    }

    Cursor scanBranch(scf::IfOp branch, Cursor entry)
    {
        // Bound the predicate set independently of the slot budget. On
        // exhaustion, forget the new predicate and keep both alternatives.
        uint32_t bit = nextBranch;
        nextBranch <<= 1;
        Cursor left = entry;
        Cursor right = entry;
        for (uint64_t i = 0; i < count; ++i) {
            left.paths[i].thenArms |= bit;
            right.paths[i].elseArms |= bit;
        }
        left = scan(*branch.thenBlock(), left);
        if (branch.elseBlock()) {
            right = scan(*branch.elseBlock(), right);
        }
        // A variable-length prefix breaks correlation with earlier sites.
        // Start a new common origin, but retain how each slot was reached.
        Cursor joined = left.origin && left.origin == right.origin && left.offset == right.offset
                            ? left : Cursor{left.mask | right.mask};
        for (uint64_t i = 0; i < count; ++i) {
            uint64_t slot = uint64_t{1} << i;
            if (!(left.mask & slot)) {
                joined.paths[i] = right.paths[i];
            } else if (!(right.mask & slot)) {
                joined.paths[i] = left.paths[i];
            } else {
                joined.paths[i] = {left.paths[i].thenArms & right.paths[i].thenArms,
                                   left.paths[i].elseArms & right.paths[i].elseArms};
            }
        }
        return joined;
    }

    Cursor scan(Block &block, Cursor cursor)
    {
        for (Operation &op : block) {
            if (!relevant.contains(&op)) {
                continue;
            }
            if (auto pop = dyn_cast<TPopOp>(op)) {
                if (!cursor.origin) {
                    cursor.origin = pop;
                }
                record(pop, cursor);
                advanceCursor(cursor, 1);
            } else if (auto branch = dyn_cast<scf::IfOp>(op)) {
                cursor = scanBranch(branch, cursor);
            } else if (isa<scf::ForOp, scf::WhileOp>(op)) {
                cursor = scanLoop(&op, cursor);
            } else {
                // Unknown region execution order or multiplicity.
                for (Region &region : op.getRegions()) {
                    for (Block &nested : region) {
                        scan(nested, {allSlots()});
                    }
                }
                cursor = {allSlots()};
            }
        }
        return cursor;
    }

    InitializeL2G2LPipeOp init;
    AddressSpace scope;
    Records &records;
    uint64_t count;
    uint64_t slotSize;
    uint64_t base = 0;
    uint32_t nextBranch = 1;
    DenseMap<Operation *, LoopSteps> summaries;
    llvm::SmallPtrSet<Operation *, kMaxMultiBufferCount> relevant;
};
} // namespace

std::optional<uint64_t> TPopSlotAnalysis::tripCount(Operation *op)
{
    auto loop = dyn_cast_or_null<scf::ForOp>(op);
    APInt lower, upper, step;
    if (!loop ||
        !matchPattern(loop.getLowerBound(), m_ConstantInt(&lower)) ||
        !matchPattern(loop.getUpperBound(), m_ConstantInt(&upper)) ||
        !matchPattern(loop.getStep(), m_ConstantInt(&step)) || !step.isStrictlyPositive()) {
        return std::nullopt;
    }
    if (lower.sge(upper)) {
        return 0;
    }
    // The positive span fits the unsigned width even for opposite-signed
    // bounds. Avoid adding step - 1 to the span before division.
    return ((upper - lower - 1).udiv(step) + 1).tryZExtValue();
}

void TPopSlotAnalysis::build(func::FuncOp func)
{
    snapshots.clear();
    if (isTargetArchA5(func)) {
        return;
    }
    func.walk([&](InitializeL2G2LPipeOp init) {
        Consumer(init, AddressSpace::VEC, snapshots).run();
        Consumer(init, AddressSpace::MAT, snapshots).run();
    });
}

ArrayRef<BaseMemInfo> TPopSlotAnalysis::lookup(Operation *pop) const
{
    auto it = snapshots.find(pop);
    if (it == snapshots.end()) {
        return {};
    }
    return it->second;
}
