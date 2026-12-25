// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "PTO/IR/PTO.h"
#include "PTO/Transforms/InsertSync/DeduplicateSlotSync.h"
#include "PTO/Transforms/InsertSync/MemoryDependentAnalyzer.h"
#include "PTO/Transforms/InsertSync/SyncCodegen.h"
#include "PTO/Transforms/InsertSync/SyncEventIdAllocation.h"
#include "PTO/Transforms/InsertSync/SyncOracleGates.h"
#include "PTO/Transforms/InsertSync/UnifiedSyncModel.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

using namespace mlir;
using namespace mlir::pto;

namespace {

// Exercise protocol metadata directly: several lifetime distinctions have no
// source-IR spelling, so end-to-end tests cannot isolate these rejection cases.
struct Fixture {
    MLIRContext context;
    OwningOpRef<ModuleOp> module;
    Value slot, otherSlot, root, otherRoot;
    std::vector<std::unique_ptr<BaseMemInfo>> memories;
    SyncIRs ir;
    SyncOperations operations;

    Fixture()
    {
        context.loadDialect<PTODialect, func::FuncDialect>();
        module = parseSourceString<ModuleOp>(
            R"mlir(
          module {
            func.func @fixture(%slot: index, %other_slot: index,
                              %root: !pto.tile_buf<mat, 16x16xf16>,
                              %other_root: !pto.tile_buf<mat, 16x16xf16>) {
              return
            }
          }
        )mlir",
            &context);
        if (!module) {
            llvm::errs() << "cannot parse slot dedup unit fixture\n";
            std::exit(2);
        }
        auto function = module->lookupSymbol<func::FuncOp>("fixture");
        slot = function.getArgument(0);
        otherSlot = function.getArgument(1);
        root = function.getArgument(2);
        otherRoot = function.getArgument(3);
        memories.push_back(
            std::make_unique<BaseMemInfo>(root, root, AddressSpace::MAT, SmallVector<uint64_t>{0, 512}, 128, true));
        memories.push_back(
            std::make_unique<BaseMemInfo>(root, root, AddressSpace::MAT, SmallVector<uint64_t>{128, 640}, 128, true));
        memories.push_back(std::make_unique<BaseMemInfo>(
            otherRoot, otherRoot, AddressSpace::MAT, SmallVector<uint64_t>{1024, 1536}, 128, true));

        // Both inner and outer loop records are valid, so changing the loop
        // identity is tested separately from malformed-loop rejection.
        ir.push_back(std::make_unique<LoopInstanceElement>(0, 0, 7));
        ir.push_back(std::make_unique<LoopInstanceElement>(1, 1, 6));
        for (unsigned index = 2; index <= 5; ++index) {
            auto pipe = index < 4 ? PipelineType::PIPE_MTE2 : PipelineType::PIPE_MTE1;
            ir.push_back(std::make_unique<CompoundInstanceElement>(
                index, SmallVector<const BaseMemInfo*>{}, SmallVector<const BaseMemInfo*>{}, pipe,
                OperationName(index < 4 ? "pto.tload" : "pto.tmov", &context)));
        }
        ir.push_back(std::make_unique<LoopInstanceElement>(6, 1, 6, KindOfLoop::LOOP_END));
        ir.push_back(std::make_unique<LoopInstanceElement>(7, 0, 7, KindOfLoop::LOOP_END));
        addPair(0);
        addPair(1);
    }

    void addPair(unsigned memory, std::optional<int> loop = 6)
    {
        unsigned index = operations.size();
        auto set = std::make_unique<SyncOperation>(
            SyncOperation::TYPE::SET_EVENT, PipelineType::PIPE_MTE1, PipelineType::PIPE_MTE2, index, 4, loop);
        set->slotSSAExpr = slot;
        set->slotCount = 2;
        set->eventIdNum = 2;
        set->depRootBuffers.push_back(root);
        set->depMemInfos.push_back(memories[memory].get());
        set->SetDepSyncIRIndex(4 + memory);
        auto wait = set->GetMatchSync(2);
        ir[4]->pipeAfter.push_back(set.get());
        ir[2]->pipeBefore.push_back(wait.get());
        SmallVector<std::unique_ptr<SyncOperation>> pair;
        pair.push_back(std::move(set));
        pair.push_back(std::move(wait));
        operations.push_back(std::move(pair));
    }

    void addShiftedPair(std::optional<int> loop = 7)
    {
        // Append an unrelated, nonduplicate family after the merge candidates.
        // Its allocation can change when any earlier family releases IDs.
        addPair(2, loop);
        for (auto& op : operations.back()) {
            op->depRootBuffers = {otherRoot};
            op->SetDepSyncIRIndex(5);
        }
        operations.back()[1]->slotSSAExpr = otherSlot;
    }

    SyncOperation* set(unsigned pair = 1) { return operations[pair][0].get(); }
    SyncOperation* wait(unsigned pair = 1) { return operations[pair][1].get(); }

    void both(const std::function<void(SyncOperation&)>& mutate)
    {
        mutate(*set());
        mutate(*wait());
    }

    void detach(SyncOperation* sync)
    {
        for (auto& element : ir) {
            for (auto* list : {&element->pipeBefore, &element->pipeAfter})
                list->erase(std::remove(list->begin(), list->end(), sync), list->end());
        }
    }

    void move(SyncOperation* sync, unsigned anchor, bool before)
    {
        detach(sync);
        sync->SetSyncIRIndex(anchor);
        (before ? ir[anchor]->pipeBefore : ir[anchor]->pipeAfter).push_back(sync);
    }

    void rebuildPair(PipelineType source, PipelineType destination, std::optional<int> loop)
    {
        auto replacement =
            std::make_unique<SyncOperation>(SyncOperation::TYPE::SET_EVENT, source, destination, 1, 4, loop);
        replacement->slotSSAExpr = slot;
        replacement->slotCount = replacement->eventIdNum = 2;
        replacement->depRootBuffers = {root};
        replacement->depMemInfos = {memories[1].get()};
        replacement->SetDepSyncIRIndex(5);
        auto replacementWait = replacement->GetMatchSync(2);
        detach(set());
        detach(wait());
        operations[1].clear();
        operations[1].push_back(std::move(replacement));
        operations[1].push_back(std::move(replacementWait));
        ir[4]->pipeAfter.push_back(set());
        ir[2]->pipeBefore.push_back(wait());
    }

    void addBlockingWaitBetweenSets()
    {
        // A valid static forward pair: SET before the source anchor, WAIT
        // interleaved between the otherwise duplicate source SETs.
        unsigned index = operations.size();
        auto set = std::make_unique<SyncOperation>(
            SyncOperation::TYPE::SET_EVENT, PipelineType::PIPE_MTE2, PipelineType::PIPE_MTE1, index, 3, std::nullopt);
        auto wait = set->GetMatchSync(4);
        ir[3]->pipeAfter.push_back(set.get());
        ir[4]->pipeAfter.insert(ir[4]->pipeAfter.begin() + 1, wait.get());
        SmallVector<std::unique_ptr<SyncOperation>> pair;
        pair.push_back(std::move(set));
        pair.push_back(std::move(wait));
        operations.push_back(std::move(pair));
    }

    void addWaitAnchorBarrier()
    {
        auto barrier = std::make_unique<SyncOperation>(
            SyncOperation::TYPE::PIPE_BARRIER, PipelineType::PIPE_MTE2, PipelineType::PIPE_MTE2, operations.size(), 2,
            std::nullopt);
        ir[2]->pipeBefore.insert(ir[2]->pipeBefore.begin() + 1, barrier.get());
        SmallVector<std::unique_ptr<SyncOperation>> group;
        group.push_back(std::move(barrier));
        operations.push_back(std::move(group));
    }

    std::vector<const SyncOperation*> attachments() const
    {
        std::vector<const SyncOperation*> result;
        for (const auto& element : ir) {
            result.insert(result.end(), element->pipeBefore.begin(), element->pipeBefore.end());
            result.insert(result.end(), element->pipeAfter.begin(), element->pipeAfter.end());
        }
        return result;
    }
};

unsigned failures = 0;
unsigned cases = 0;

void check(bool condition, StringRef name, StringRef message)
{
    if (!condition) {
        ++failures;
        llvm::errs() << "FAIL: " << name << ": " << message << '\n';
    }
}

void reject(StringRef name, const std::function<void(Fixture&)>& mutate)
{
    ++cases;
    Fixture fixture;
    mutate(fixture);
    auto attachments = fixture.attachments();
    std::vector<bool> useless;
    for (const auto& pair : fixture.operations)
        for (const auto& op : pair)
            useless.push_back(op->uselessSync);
    check(deduplicateSlotEventFamilies(fixture.ir, fixture.operations) == 0, name, "unexpected merge");
    check(fixture.attachments() == attachments, name, "rejected protocol attachments changed");
    unsigned index = 0;
    for (const auto& pair : fixture.operations)
        for (const auto& op : pair)
            check(op->uselessSync == useless[index++], name, "rejected protocol liveness changed");
}

void configureAcceptedFixture(Fixture& fixture, bool masked, bool differentEndpointSelectors, unsigned lanes)
{
    uint32_t mask = (uint32_t{1} << lanes) - 1;
    for (auto& pair : fixture.operations) {
        if (differentEndpointSelectors)
            pair[1]->slotSSAExpr = fixture.otherSlot;
        for (auto& op : pair) {
            op->slotCount = op->eventIdNum = lanes;
            if (masked)
                op->slotBoundaryMasks = SlotEventBoundaryMasks{mask, mask};
        }
    }
}

void checkRetiredFamily(Fixture& fixture, const SyncOperations::value_type& pair, StringRef name)
{
    check(pair[1]->uselessSync, name, "only half of duplicate retired");
    auto attachments = fixture.attachments();
    check(
        std::find(attachments.begin(), attachments.end(), pair[0].get()) == attachments.end() &&
            std::find(attachments.begin(), attachments.end(), pair[1].get()) == attachments.end(),
        name, "retired pair still attached");
}

void checkLiveEndpoints(
    Fixture& fixture, const SyncOperations::value_type& pair, StringRef name, bool masked, unsigned lanes)
{
    uint32_t mask = (uint32_t{1} << lanes) - 1;
    check(!pair[1]->uselessSync, name, "live pair has dead wait");
    for (const auto& op : pair) {
        check(
            op->depMemInfos.size() == 2 && llvm::is_contained(op->depMemInfos, fixture.memories[0].get()) &&
                llvm::is_contained(op->depMemInfos, fixture.memories[1].get()),
            name, "dependency metadata was not unioned on both halves");
        check(op->depRootBuffers.size() == 1 && op->depRootBuffers[0] == fixture.root, name, "closed root changed");
        check(
            op->slotCount == lanes && op->eventIdNum == int(lanes) && op->eventIds.empty(), name,
            "lane policy changed");
        check(op->slotBoundaryMasks.has_value() == masked, name, "boundary policy changed");
        if (masked && op->slotBoundaryMasks)
            check(
                op->slotBoundaryMasks->prime == mask && op->slotBoundaryMasks->drain == mask, name,
                "boundary masks changed");
    }
}

void checkLiveLifetime(
    Fixture& fixture, const SyncOperations::value_type& pair, StringRef name, bool differentEndpointSelectors)
{
    check(
        pair[0]->GetSyncIRIndex() == 4 && pair[1]->GetSyncIRIndex() == 2 && pair[0]->GetForEndIndex() == 6 &&
            pair[1]->GetForEndIndex() == 6,
        name, "event lifetime anchors changed");
    check(
        (pair[0]->GetDepSyncIRIndex() == 4 || pair[0]->GetDepSyncIRIndex() == 5) &&
            pair[0]->GetDepSyncIRIndex() == pair[1]->GetDepSyncIRIndex(),
        name, "representative dependency source was replaced");
    check(
        pair[0]->slotSSAExpr == fixture.slot &&
            pair[1]->slotSSAExpr == (differentEndpointSelectors ? fixture.otherSlot : fixture.slot),
        name, "per-endpoint selector changed");
}

void accept(bool masked, bool differentEndpointSelectors, unsigned lanes = 2)
{
    ++cases;
    StringRef name = lanes == 3 ? "three-lane duplicate" : (masked ? "masked duplicate" : "legacy duplicate");
    Fixture fixture;
    configureAcceptedFixture(fixture, masked, differentEndpointSelectors, lanes);
    check(deduplicateSlotEventFamilies(fixture.ir, fixture.operations) == 1, name, "duplicate not merged");
    unsigned live = 0;
    for (const auto& pair : fixture.operations) {
        if (pair[0]->uselessSync) {
            checkRetiredFamily(fixture, pair, name);
            continue;
        }
        ++live;
        checkLiveEndpoints(fixture, pair, name, masked, lanes);
        checkLiveLifetime(fixture, pair, name, differentEndpointSelectors);
    }
    check(live == 1, name, "expected one complete surviving family");
    check(fixture.attachments().size() == 2, name, "expected one set and one wait");
    check(deduplicateSlotEventFamilies(fixture.ir, fixture.operations) == 0, name, "not idempotent");
}

void setAllBoundaryMasks(Fixture& fixture)
{
    for (auto& pair : fixture.operations)
        for (auto& sync : pair)
            sync->slotBoundaryMasks = SlotEventBoundaryMasks{3, 3};
}

void rejectLifetimeMismatches()
{
    reject("set anchor", [](Fixture& f) { f.move(f.set(), 5, false); });
    reject("wait anchor", [](Fixture& f) { f.move(f.wait(), 3, true); });
    reject("different loop", [](Fixture& f) { f.rebuildPair(PipelineType::PIPE_MTE1, PipelineType::PIPE_MTE2, 7); });
    reject(
        "no loop", [](Fixture& f) { f.rebuildPair(PipelineType::PIPE_MTE1, PipelineType::PIPE_MTE2, std::nullopt); });
    reject("direction", [](Fixture& f) { f.rebuildPair(PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, 6); });
    reject("set selector", [](Fixture& f) {
        setAllBoundaryMasks(f);
        f.set()->slotSSAExpr = f.otherSlot;
    });
    reject("wait selector", [](Fixture& f) {
        setAllBoundaryMasks(f);
        f.wait()->slotSSAExpr = f.otherSlot;
    });
    reject("lane count", [](Fixture& f) { f.both([](auto& s) { s.slotCount = s.eventIdNum = 3; }); });
    reject("inconsistent lane count", [](Fixture& f) { f.set()->slotCount = 3; });
    reject("inconsistent event count", [](Fixture& f) { f.wait()->eventIdNum = 3; });
    reject("mask presence", [](Fixture& f) {
        f.both([](auto& s) { s.slotBoundaryMasks = SlotEventBoundaryMasks{3, 3}; });
    });
    reject("prime mask", [](Fixture& f) {
        setAllBoundaryMasks(f);
        f.both([](auto& s) { s.slotBoundaryMasks->prime = 1; });
    });
    reject("drain mask", [](Fixture& f) {
        setAllBoundaryMasks(f);
        f.both([](auto& s) { s.slotBoundaryMasks->drain = 1; });
    });
    reject("inconsistent masks", [](Fixture& f) { f.set()->slotBoundaryMasks = SlotEventBoundaryMasks{3, 3}; });
}

void rejectDependencyMismatches()
{
    reject("core", [](Fixture& f) { f.both([](auto& s) { s.syncCoreType = TCoreType::CUBE; }); });
    reject("inconsistent core", [](Fixture& f) { f.wait()->syncCoreType = TCoreType::CUBE; });
    reject("mechanism", [](Fixture& f) { f.both([](auto& s) { s.SetMechanism(SyncOperation::MECHANISM::BUFID); }); });
    reject("different root", [](Fixture& f) {
        f.both([&](auto& s) {
            s.depRootBuffers = {f.otherRoot};
            s.depMemInfos = {f.memories[2].get()};
        });
    });
    reject("mixed roots", [](Fixture& f) { f.both([&](auto& s) { s.depRootBuffers.push_back(f.otherRoot); }); });
    reject("foreign memory info", [](Fixture& f) {
        f.both([&](auto& s) { s.depMemInfos.push_back(f.memories[2].get()); });
    });
    reject("missing memory info", [](Fixture& f) { f.both([](auto& s) { s.depMemInfos.clear(); }); });
}

void rejectSpecialEventStates()
{
    reject("static pair", [](Fixture& f) {
        f.both([](auto& s) {
            s.slotCount = s.eventIdNum = 1;
            s.slotSSAExpr = {};
        });
    });
    reject("compensation", [](Fixture& f) { f.both([](auto& s) { s.isCompensation = true; }); });
    reject("compensation owner", [](Fixture& f) { f.both([](auto& s) { s.compensationOf = 0; }); });
    reject("allocated", [](Fixture& f) { f.both([](auto& s) { s.eventIds = {0, 1}; }); });
    reject("widened", [](Fixture& f) { f.both([](auto& s) { s.reuseCntForWiden = 1; }); });
    reject("reallocated", [](Fixture& f) { f.both([](auto& s) { s.reallocatedLoopHeadTailSync = true; }); });
    reject("widened ancestor", [](Fixture& f) { f.both([&](auto& s) { s.lowestCommonAncestorBuffer = f.root; }); });
    reject("tail barrier", [](Fixture& f) { f.both([](auto& s) { s.autoSyncTailBarrier = true; }); });
    reject("block value", [](Fixture& f) { f.both([&](auto& s) { s.block_sync_event_value = f.slot; }); });
}

void rejectAttachmentMismatches()
{
    reject("useless half", [](Fixture& f) { f.set()->uselessSync = true; });
    reject("wrong type", [](Fixture& f) { f.set()->SetType(SyncOperation::TYPE::WAIT_EVENT); });
    reject("missing attachment", [](Fixture& f) { f.detach(f.wait()); });
    reject("duplicate attachment", [](Fixture& f) { f.ir[4]->pipeAfter.push_back(f.set()); });
    reject("wrong side", [](Fixture& f) { f.move(f.set(), 4, true); });
    reject("attachment index mismatch", [](Fixture& f) { f.set()->SetSyncIRIndex(5); });
    reject("blocking wait between sets", [](Fixture& f) { f.addBlockingWaitBetweenSets(); });
    reject("barrier between waits", [](Fixture& f) { f.addWaitAnchorBarrier(); });
}

void rejectUnprovedRotations()
{
    reject("unmasked shifted duplicates", [](Fixture& f) { configureAcceptedFixture(f, false, true, 2); });
    reject("unrelated root and loop rotation", [](Fixture& f) { f.addShiftedPair(); });
    reject("allocated unrelated rotation", [](Fixture& f) {
        f.addShiftedPair();
        for (auto& op : f.operations.back())
            op->eventIds = {0, 1};
    });
    reject("rotation with only set mask", [](Fixture& f) {
        f.addShiftedPair();
        f.operations.back()[0]->slotBoundaryMasks = SlotEventBoundaryMasks{3, 3};
    });
    reject("rotation with only wait mask", [](Fixture& f) {
        f.addShiftedPair();
        f.operations.back()[1]->slotBoundaryMasks = SlotEventBoundaryMasks{3, 3};
    });
}

void acceptWithUnrelatedPair(bool masked, bool dead, bool forward)
{
    ++cases;
    StringRef name = masked ? "masked unrelated rotation" : (dead ? "dead unrelated rotation" : "forward pair");
    Fixture fixture;
    fixture.addShiftedPair(forward ? std::nullopt : std::optional<int>(7));
    for (auto& op : fixture.operations.back()) {
        op->uselessSync = dead;
        if (masked)
            op->slotBoundaryMasks = SlotEventBoundaryMasks{3, 3};
    }
    check(deduplicateSlotEventFamilies(fixture.ir, fixture.operations) == 1, name, "unrelated pair blocked merge");
    check(!fixture.set(0)->uselessSync && fixture.set()->uselessSync, name, "wrong duplicate retired");
    for (const auto& op : fixture.operations.back())
        check(op->uselessSync == dead, name, "unrelated pair liveness changed");
    check(deduplicateSlotEventFamilies(fixture.ir, fixture.operations) == 0, name, "not idempotent");
}

struct ContractFixture {
    MLIRContext context;
    OwningOpRef<ModuleOp> module;
    func::FuncOp function;
    Operation *constant = nullptr;
    Operation *branch = nullptr;
    Value hiddenSlot;

    ContractFixture()
    {
        context.loadDialect<PTODialect, func::FuncDialect, arith::ArithDialect, scf::SCFDialect>();
        module = parseSourceString<ModuleOp>(R"mlir(
          func.func @contract(%slot: index, %other: index, %cond: i1) {
            %zero = arith.constant 0 : index
            scf.if %cond {
              %hidden = arith.constant 1 : index
            }
            return
          }
        )mlir", &context);
        if (!module) {
            llvm::errs() << "cannot parse slot contract fixture\n";
            std::exit(2);
        }
        function = module->lookupSymbol<func::FuncOp>("contract");
        constant = &function.getBody().front().front();
        branch = constant->getNextNode();
        hiddenSlot = cast<scf::IfOp>(branch).thenBlock()->front().getResult(0);
    }

    SyncIRs anchorIR()
    {
        SyncIRs ir;
        auto element = std::make_unique<CompoundInstanceElement>(
            0, SmallVector<const BaseMemInfo*>{}, SmallVector<const BaseMemInfo*>{}, PipelineType::PIPE_MTE3,
            OperationName("func.return", &context));
        element->elementOp = function.getBody().front().getTerminator();
        ir.push_back(std::move(element));
        return ir;
    }
};

void checkSlotAvailability()
{
    ContractFixture fixture;
    DominanceInfo dominance(fixture.function);
    Value slot = fixture.constant->getResult(0);
    check(!isSlotValueAvailableAtAnchor({}, fixture.branch, true, dominance), "null slot", "accepted missing slot");
    check(!isSlotValueAvailableAtAnchor(slot, nullptr, false, dominance), "null anchor", "accepted missing anchor");
    check(!isSlotValueAvailableAtAnchor(slot, fixture.constant, true, dominance),
          "before definition", "slot unavailable");
    check(isSlotValueAvailableAtAnchor(slot, fixture.constant, false, dominance), "after definition", "slot rejected");
    check(isSlotValueAvailableAtAnchor(slot, fixture.branch, true, dominance), "dominating slot", "slot rejected");
    check(!isSlotValueAvailableAtAnchor(fixture.hiddenSlot, fixture.branch, false, dominance),
          "branch-local slot", "slot escaped its region");
}

void checkSlotDegradation(unsigned setIndex)
{
    Fixture fixture;
    auto *set = fixture.set();
    auto *wait = fixture.wait();
    set->SetSyncIRIndex(setIndex);
    for (auto *sync : {set, wait}) {
        sync->slotBoundaryMasks = SlotEventBoundaryMasks{3, 1};
    }
    degradeSlotSyncPairToStatic(*set, *wait);
    for (auto *sync : {set, wait}) {
        const bool staticSlot = sync->eventIdNum == 1 && sync->slotCount == 1 && !sync->slotSSAExpr;
        check(staticSlot && !sync->slotBoundaryMasks, "static degradation", "slot metadata survived");
        check(sync->GetForEndIndex() == 6, "static degradation", "carrying loop provenance was discarded");
        check(
            sync->hasExplicitSlotProtocol && sync->originalWaitSyncIRIndex == wait->GetInitialSyncIRIndex(),
            "static degradation", "original protected access was not retained");
    }
}

struct StaticProtocolFixture {
    ContractFixture base;
    SyncIRs ir;
    SyncOperations operations;

    StaticProtocolFixture()
    {
        OpBuilder builder(base.function.getContext());
        builder.setInsertionPoint(base.branch);
        auto zero = base.constant->getResult(0);
        auto one = builder.create<arith::ConstantIndexOp>(base.function.getLoc(), 1);
        auto loop = builder.create<scf::ForOp>(base.function.getLoc(), zero, one, one);
        base.branch->moveBefore(loop.getBody()->getTerminator());
        builder.setInsertionPoint(base.branch);
        auto first = builder.create<arith::ConstantIndexOp>(base.function.getLoc(), 2);
        builder.setInsertionPoint(loop.getBody()->getTerminator());
        auto last = builder.create<arith::ConstantIndexOp>(base.function.getLoc(), 3);
        ir.push_back(std::make_unique<LoopInstanceElement>(0, 0, 4));
        for (Operation* anchor : {first.getOperation(), base.branch, last.getOperation()}) {
            unsigned index = ir.size();
            auto element = std::make_unique<CompoundInstanceElement>(
                index, SmallVector<const BaseMemInfo*>{}, SmallVector<const BaseMemInfo*>{}, PipelineType::PIPE_MTE3,
                anchor->getName());
            element->elementOp = anchor;
            ir.push_back(std::move(element));
        }
        ir.push_back(std::make_unique<LoopInstanceElement>(4, 0, 4, KindOfLoop::LOOP_END));
        ir.front()->elementOp = ir.back()->elementOp = loop.getOperation();
        auto set = std::make_unique<SyncOperation>(
            SyncOperation::TYPE::SET_EVENT, PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, 0, 1, 4);
        auto wait = set->GetMatchSync(3);
        degradeSlotSyncPairToStatic(*set, *wait);
        operations.emplace_back();
        operations.back().push_back(std::move(set));
        operations.back().push_back(std::move(wait));
    }
};

void checkStaticProtocolFinalization(bool backward, bool splitDomain)
{
    StaticProtocolFixture fixture;
    auto& set = *fixture.operations[0][0];
    auto& wait = *fixture.operations[0][1];
    set.SetSyncIRIndex(backward ? 3 : 1);
    wait.SetSyncIRIndex(backward ? 1 : 3);
    if (splitDomain) {
        set.SetSyncIRIndex(2);
        fixture.ir[2]->elementOp = fixture.base.hiddenSlot.getDefiningOp();
    }
    fixture.ir[set.GetSyncIRIndex()]->pipeAfter.push_back(&set);
    fixture.ir[wait.GetSyncIRIndex()]->pipeBefore.push_back(&wait);
    if (backward && !splitDomain) {
        auto ackSet = std::make_unique<SyncOperation>(
            SyncOperation::TYPE::SET_EVENT, PipelineType::PIPE_MTE2, PipelineType::PIPE_MTE3, 1, 1, std::nullopt);
        auto ackWait = ackSet->GetMatchSync(3);
        fixture.ir[1]->pipeAfter.push_back(ackSet.get());
        fixture.ir[3]->pipeBefore.push_back(ackWait.get());
        fixture.operations.emplace_back();
        fixture.operations.back().push_back(std::move(ackSet));
        fixture.operations.back().push_back(std::move(ackWait));
    }
    auto finalized = finalizeSlotSyncProtocols(fixture.ir, fixture.operations, fixture.base.function);
    check(succeeded(finalized), "static finalization", "valid original access was rejected");
    if (splitDomain) {
        check(
            set.uselessSync && wait.isBarrierType() && wait.GetSyncIRIndex() == 3 && !wait.GetForEndIndex(),
            "static finalization", "unsafe pair did not return to its original protected access");
        return;
    }
    check(
        set.GetForEndIndex() == 4 && wait.GetForEndIndex() == 4 && set.needsLoopCompensation() == backward,
        "static finalization", "provenance and boundary policy were not separated");
    SyncEventIdAllocation allocator(fixture.ir, fixture.operations);
    allocator.Allocate();
    check(
        fixture.ir.front()->pipeBefore.empty() != backward && fixture.ir.back()->pipeAfter.empty() != backward,
        "static finalization", "incorrect loop-local boundary placement");
    const bool hasBoundaries = !fixture.ir.front()->pipeBefore.empty() && !fixture.ir.back()->pipeAfter.empty();
    if (backward && hasBoundaries) {
        check(
            fixture.ir.front()->pipeBefore.front()->compensationOf == 0 &&
                fixture.ir.back()->pipeAfter.front()->compensationOf == 0,
            "static finalization", "boundary family ownership was lost");
    }
}

struct ForwardKeyingFixture {
    ContractFixture base;
    scf::ForOp loop;
    Value root;
    BaseMemInfo memA;
    BaseMemInfo memB;
    SyncIRs ir;
    SyncOperations operations;

    ForwardKeyingFixture()
        : root(base.function.getArgument(0)),
          memA(root, root, AddressSpace::VEC, SmallVector<uint64_t>{0, 512}, 128, true),
          memB(root, root, AddressSpace::VEC, SmallVector<uint64_t>{128, 640}, 128, true)
    {
        OpBuilder builder(base.function.getContext());
        Location loc = base.function.getLoc();
        builder.setInsertionPoint(base.branch);
        Value c0 = builder.create<arith::ConstantIndexOp>(loc, 0);
        Value c1 = builder.create<arith::ConstantIndexOp>(loc, 1);
        Value c4 = builder.create<arith::ConstantIndexOp>(loc, 4);
        loop = builder.create<scf::ForOp>(loc, c0, c4, c1);
        builder.setInsertionPointToStart(loop.getBody());
        ir.push_back(std::make_unique<LoopInstanceElement>(0, 0, 5));
        for (unsigned index = 1; index <= 4; ++index) {
            Operation* anchor = builder.create<arith::ConstantIndexOp>(loc, index + 10);
            auto element = std::make_unique<CompoundInstanceElement>(
                index, SmallVector<const BaseMemInfo*>{}, SmallVector<const BaseMemInfo*>{}, PipelineType::PIPE_MTE3,
                anchor->getName());
            element->elementOp = anchor;
            ir.push_back(std::move(element));
        }
        ir.push_back(std::make_unique<LoopInstanceElement>(5, 0, 5, KindOfLoop::LOOP_END));
        ir.front()->elementOp = ir.back()->elementOp = loop.getOperation();
    }

    Value makeSlot(unsigned count, unsigned offset = 0)
    {
        OpBuilder builder(base.function.getContext());
        Location loc = base.function.getLoc();
        builder.setInsertionPointToStart(loop.getBody());
        Value expr = loop.getInductionVar();
        if (offset != 0) {
            Value shift = builder.create<arith::ConstantIndexOp>(loc, offset);
            expr = builder.create<arith::AddIOp>(loc, expr, shift);
        }
        Value mod = builder.create<arith::ConstantIndexOp>(loc, count);
        return builder.create<arith::RemUIOp>(loc, expr, mod);
    }

    size_t addPair(PipelineType src, PipelineType dst, unsigned setIdx, unsigned waitIdx,
                   std::optional<int> forEnd, unsigned count, Value setSlot, Value waitSlot,
                   const BaseMemInfo* mem)
    {
        size_t id = operations.size();
        auto set = std::make_unique<SyncOperation>(SyncOperation::TYPE::SET_EVENT, src, dst, id, setIdx, forEnd);
        set->eventIdNum = static_cast<int>(count);
        set->slotCount = count;
        set->slotSSAExpr = setSlot;
        set->hasExplicitSlotProtocol = count > 1;
        set->depRootBuffers = {root};
        set->depMemInfos = {mem};
        auto wait = set->GetMatchSync(waitIdx);
        wait->slotSSAExpr = waitSlot;
        ir[setIdx]->pipeAfter.push_back(set.get());
        ir[waitIdx]->pipeBefore.push_back(wait.get());
        operations.emplace_back();
        operations.back().push_back(std::move(set));
        operations.back().push_back(std::move(wait));
        return id;
    }

    bool isStatic(size_t id) const
    {
        const auto& set = *operations[id][0];
        const auto& wait = *operations[id][1];
        return set.eventIdNum == 1 && wait.eventIdNum == 1 && !set.slotBoundaryMasks && !wait.slotBoundaryMasks;
    }
};

void checkH1ReverseBracketing(
    unsigned revSet, unsigned revWait, bool compensating, bool expectDynamic, const char* msg)
{
    ForwardKeyingFixture fx;
    Value slot = fx.makeSlot(2);
    size_t rel = fx.addPair(PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, 4, 1, 5, 2, slot, slot, &fx.memA);
    fx.addPair(PipelineType::PIPE_MTE2, PipelineType::PIPE_MTE3, 2, 3, std::nullopt, 1, Value(), Value(), &fx.memB);
    size_t rev = fx.addPair(PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, revSet, revWait, 5, 1, Value(), Value(),
                            &fx.memB);
    if (!compensating) {
        fx.operations[rev][0]->boundaryPolicy = SyncOperation::BoundaryPolicy::NONE;
        fx.operations[rev][1]->boundaryPolicy = SyncOperation::BoundaryPolicy::NONE;
    }
    check(succeeded(finalizeSlotSyncProtocols(fx.ir, fx.operations, fx.base.function)), "H1 bracketing", "failed");
    const bool ok = expectDynamic ? (fx.operations[rel][0]->eventIdNum == 2)
                                  : (fx.isStatic(rel) && !fx.operations[rel][1]->isBarrierType());
    check(ok, "H1 bracketing", msg);
}

void checkM1OrderIndependentDegrade(bool reverseOrder)
{
    ForwardKeyingFixture fx;
    Value slot = fx.makeSlot(2);
    unsigned firstSet = reverseOrder ? 3 : 4;
    unsigned secondSet = reverseOrder ? 4 : 3;
    size_t r0 = fx.addPair(PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, firstSet, 1, 5, 2, slot, slot, &fx.memA);
    size_t r1 = fx.addPair(PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, secondSet, 1, 5, 2, slot, slot, &fx.memB);
    fx.addPair(PipelineType::PIPE_MTE2, PipelineType::PIPE_MTE3, 1, 2, std::nullopt, 1, Value(), Value(), &fx.memA);
    check(succeeded(finalizeSlotSyncProtocols(fx.ir, fx.operations, fx.base.function)), "M1 order degrade", "failed");
    check(fx.isStatic(r0) && fx.isStatic(r1), "M1 order degrade", "both bracketed releases must degrade to static");
}

void checkM2PartiallyPrimedRelease(bool withInverseForward)
{
    ForwardKeyingFixture fx;
    Value setSlot = fx.makeSlot(3, 0);
    Value waitSlot = fx.makeSlot(3, 1);
    size_t rel = fx.addPair(PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, 4, 1, 5, 3, setSlot, waitSlot, &fx.memA);
    if (withInverseForward) {
        fx.addPair(PipelineType::PIPE_MTE2, PipelineType::PIPE_MTE3, 2, 3, std::nullopt, 1, Value(), Value(), &fx.memB);
    }
    check(succeeded(finalizeSlotSyncProtocols(fx.ir, fx.operations, fx.base.function)), "M2 partial prime", "failed");
    const int expectedLanes = withInverseForward ? 1 : 3;
    check(fx.operations[rel][0]->eventIdNum == expectedLanes, "M2 partial prime", "unexpected multi-primed lane count");
}

void checkM3BracketAndRevert()
{
    ForwardKeyingFixture disjoint;
    Value dSlot = disjoint.makeSlot(2);
    size_t dRel =
        disjoint.addPair(PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, 2, 1, 5, 2, dSlot, dSlot, &disjoint.memA);
    disjoint.addPair(PipelineType::PIPE_MTE2, PipelineType::PIPE_MTE3, 1, 2, std::nullopt, 1, Value(), Value(),
                     &disjoint.memA);
    disjoint.addPair(PipelineType::PIPE_MTE2, PipelineType::PIPE_MTE3, 3, 4, std::nullopt, 1, Value(), Value(),
                     &disjoint.memB);
    check(succeeded(finalizeSlotSyncProtocols(disjoint.ir, disjoint.operations, disjoint.base.function)),
          "M3 disjoint forward", "failed");
    check(disjoint.operations[dRel][0]->eventIdNum == 2, "M3 disjoint forward", "unbracketed forward degraded release");

    auto verifyRevert = [](unsigned secondSet, unsigned secondWait, const char* label) {
        ForwardKeyingFixture fx;
        Value slot = fx.makeSlot(2);
        size_t rel = fx.addPair(PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, 4, 1, 5, 2, slot, slot, &fx.memA);
        size_t fwd1 =
            fx.addPair(PipelineType::PIPE_MTE2, PipelineType::PIPE_MTE3, 1, 4, std::nullopt, 1, Value(), Value(),
                       &fx.memA);
        fx.addPair(PipelineType::PIPE_MTE2, PipelineType::PIPE_MTE3, secondSet, secondWait, std::nullopt, 1, Value(),
                   Value(), &fx.memB);
        check(succeeded(finalizeSlotSyncProtocols(fx.ir, fx.operations, fx.base.function)), label, "failed");
        check(fx.isStatic(rel) && fx.isStatic(fwd1) && !fx.operations[fwd1][0]->hasExplicitSlotProtocol,
              label, "previously keyed forward partner was not reverted to static");
    };
    verifyRevert(2, 3, "M3 post-scan partner revert");
    verifyRevert(1, 4, "M3 keyForwardEvent immediate-degrade partner revert");
}

size_t addDegradedStaticBackward(
    ForwardKeyingFixture& fx, PipelineType src, PipelineType dst, unsigned setIdx, unsigned waitIdx)
{
    size_t id = fx.addPair(src, dst, setIdx, waitIdx, 5, 1, Value(), Value(), &fx.memA);
    fx.operations[id][0]->hasExplicitSlotProtocol = true;
    fx.operations[id][1]->hasExplicitSlotProtocol = true;
    return id;
}

void checkStaticPrimeDrainRequiresForwardAck()
{
    // A two-hop unprimed forward chain (MTE2 -> V -> MTE3) proves strict 1-bit ordering for MTE3 -> MTE2.
    ForwardKeyingFixture multiStage;
    size_t back = addDegradedStaticBackward(multiStage, PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, 4, 1);
    multiStage.addPair(PipelineType::PIPE_MTE2, PipelineType::PIPE_V, 1, 2, std::nullopt, 1, Value(), Value(),
                       &multiStage.memA);
    multiStage.addPair(PipelineType::PIPE_V, PipelineType::PIPE_MTE3, 2, 4, std::nullopt, 1, Value(), Value(),
                       &multiStage.memA);
    check(succeeded(finalizeSlotSyncProtocols(multiStage.ir, multiStage.operations, multiStage.base.function)),
          "static ack chain", "finalization failed");
    check(multiStage.operations[back][0]->needsLoopCompensation() && !multiStage.operations[back][1]->isBarrierType(),
          "static ack chain", "acknowledged multi-stage static pair degraded unnecessarily");

    // Opposite double-primed static pairs, a 3-pipe primed cycle, and a lone primed pair must use PIPE_ALL.
    ForwardKeyingFixture bidir;
    size_t ab = addDegradedStaticBackward(bidir, PipelineType::PIPE_MTE2, PipelineType::PIPE_MTE3, 3, 1);
    size_t ba = addDegradedStaticBackward(bidir, PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, 3, 1);
    check(succeeded(finalizeSlotSyncProtocols(bidir.ir, bidir.operations, bidir.base.function)),
          "bidir double prime", "finalization failed");
    const bool bidirBarriers = bidir.operations[ab][0]->uselessSync && bidir.operations[ab][1]->isBarrierType() &&
                               bidir.operations[ba][0]->uselessSync && bidir.operations[ba][1]->isBarrierType();
    check(bidirBarriers, "bidir double prime", "unacknowledged bidirectional static prime/drain survived");

    ForwardKeyingFixture cycle;
    size_t c0 = addDegradedStaticBackward(cycle, PipelineType::PIPE_MTE2, PipelineType::PIPE_V, 3, 1);
    size_t c1 = addDegradedStaticBackward(cycle, PipelineType::PIPE_V, PipelineType::PIPE_MTE3, 3, 1);
    size_t c2 = addDegradedStaticBackward(cycle, PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, 3, 1);
    check(succeeded(finalizeSlotSyncProtocols(cycle.ir, cycle.operations, cycle.base.function)),
          "3-pipe primed cycle", "finalization failed");
    const bool allBarriers = cycle.operations[c0][0]->uselessSync && cycle.operations[c0][1]->isBarrierType() &&
                             cycle.operations[c1][0]->uselessSync && cycle.operations[c1][1]->isBarrierType() &&
                             cycle.operations[c2][0]->uselessSync && cycle.operations[c2][1]->isBarrierType();
    check(allBarriers, "3-pipe primed cycle", "unacknowledged 3-pipe primed cycle survived");

    ForwardKeyingFixture lone;
    size_t solo = addDegradedStaticBackward(lone, PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, 3, 1);
    check(succeeded(finalizeSlotSyncProtocols(lone.ir, lone.operations, lone.base.function)),
          "lone primed static", "finalization failed");
    check(lone.operations[solo][1]->isBarrierType() && lone.operations[solo][0]->uselessSync,
          "lone primed static", "unacknowledged lone static prime/drain survived");
}

void checkSeparatingBarrierAck()
{
    auto checkBarrierAt = [](unsigned barIdx, bool inBefore, bool tailBarrier, bool expectStatic, const char* label) {
        ForwardKeyingFixture fx;
        size_t back = addDegradedStaticBackward(fx, PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, 4, 1);
        auto barrier = std::make_unique<SyncOperation>(
            SyncOperation::TYPE::PIPE_BARRIER, PipelineType::PIPE_ALL, PipelineType::PIPE_ALL, fx.operations.size(),
            barIdx, std::nullopt);
        if (tailBarrier) {
            barrier->MarkAutoSyncTailBarrier();
        }
        SyncOps& dst = inBefore ? fx.ir[barIdx]->pipeBefore : fx.ir[barIdx]->pipeAfter;
        dst.push_back(barrier.get());
        fx.operations.emplace_back();
        fx.operations.back().push_back(std::move(barrier));
        check(succeeded(finalizeSlotSyncProtocols(fx.ir, fx.operations, fx.base.function)), label, "failed");
        const bool stayedStatic = fx.operations[back][0]->needsLoopCompensation() &&
                                  !fx.operations[back][1]->isBarrierType();
        check(stayedStatic == expectStatic, label, "unexpected separating PIPE_ALL outcome");
    };
    checkBarrierAt(2, true, false, true, "interior barrier ack");
    checkBarrierAt(1, false, false, true, "start pipeAfter ack");
    checkBarrierAt(4, true, false, true, "end pipeBefore ack");
    checkBarrierAt(1, true, false, false, "start pipeBefore non-ack");
    checkBarrierAt(4, false, false, false, "end pipeAfter non-ack");
    checkBarrierAt(2, true, true, false, "autoSyncTailBarrier non-ack");
}

void checkMultiHopStaticAndPhaseShiftedSlotAck()
{
    enum class ReverseKind { NONE, PARTIAL_WINDOW, FULL_WINDOW, PER_HOP };
    auto runMultiHop = [](ReverseKind kind, bool expectDynamic, const char* label) {
        ForwardKeyingFixture fx;
        Value slot = fx.makeSlot(2);
        size_t rel = fx.addPair(PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, 4, 1, 5, 2, slot, slot, &fx.memA);
        fx.addPair(PipelineType::PIPE_MTE2, PipelineType::PIPE_V, 1, 2, std::nullopt, 1, Value(), Value(), &fx.memA);
        fx.addPair(PipelineType::PIPE_V, PipelineType::PIPE_MTE3, 2, 4, std::nullopt, 1, Value(), Value(), &fx.memB);
        if (kind == ReverseKind::PARTIAL_WINDOW) {
            fx.addPair(PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, 3, 1, 5, 1, Value(), Value(), &fx.memB);
        } else if (kind == ReverseKind::FULL_WINDOW) {
            fx.addPair(PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, 4, 1, 5, 1, Value(), Value(), &fx.memB);
        } else if (kind == ReverseKind::PER_HOP) {
            fx.addPair(PipelineType::PIPE_V, PipelineType::PIPE_MTE2, 2, 1, 5, 1, Value(), Value(), &fx.memA);
            fx.addPair(PipelineType::PIPE_MTE3, PipelineType::PIPE_V, 4, 2, 5, 1, Value(), Value(), &fx.memB);
        }
        check(succeeded(finalizeSlotSyncProtocols(fx.ir, fx.operations, fx.base.function)), label, "failed");
        const bool stayedDynamic = fx.operations[rel][0]->eventIdNum == 2 && !fx.operations[rel][1]->isBarrierType();
        const bool spilled = fx.operations[rel][0]->uselessSync && fx.operations[rel][1]->isBarrierType();
        check(expectDynamic ? stayedDynamic : spilled, label, "unexpected multi-hop static ack outcome");
    };
    runMultiHop(ReverseKind::NONE, false, "unthrottled multi-hop static ack");
    runMultiHop(ReverseKind::PARTIAL_WINDOW, false, "partial-window static reverse ack");
    runMultiHop(ReverseKind::FULL_WINDOW, true, "full-window static reverse ack");
    runMultiHop(ReverseKind::PER_HOP, true, "per-hop static reverse ack");

    // A constant-phase-shifted bijective dynamic forward hop also acknowledges a fully-primed SLOT release.
    ForwardKeyingFixture shifted;
    Value lane0 = shifted.makeSlot(2, 0);
    Value lane1 = shifted.makeSlot(2, 1);
    size_t rel = shifted.addPair(PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, 4, 1, 5, 2, lane0, lane0,
                                 &shifted.memA);
    shifted.addPair(PipelineType::PIPE_MTE2, PipelineType::PIPE_MTE3, 1, 4, 5, 2, lane1, lane1, &shifted.memB);
    check(succeeded(finalizeSlotSyncProtocols(shifted.ir, shifted.operations, shifted.base.function)),
          "phase-shifted dynamic ack", "finalization failed");
    check(shifted.operations[rel][0]->eventIdNum == 2 && !shifted.operations[rel][1]->isBarrierType(),
          "phase-shifted dynamic ack", "phase-shifted bijective dynamic hop failed to ack SLOT pair");
}

void checkUnifiedColorSkipsPreSpilledBarrier()
{
    ForwardKeyingFixture fx;
    addDegradedStaticBackward(fx, PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, 4, 1);
    unified::MemInfoToClusters clusters;
    unified::SyncModel model = unified::buildSyncModel(fx.operations, 0, clusters, fx.ir);
    unified::synthesizeLoopCompensation(model, fx.operations, fx.ir, MemoryDependentAnalyzer{});
    check(model.hazards.size() == 1 && model.hazards[0].headOp() && model.hazards[0].tailOp(),
          "unified pre-spilled barrier", "expected one compensated hazard");
    model.hazards[0].SpillToBarrier();
    unified::EventColorResult alloc = unified::colorEventIds(model);
    const auto& hazard = model.hazards[0];
    const bool untouched = alloc.assigned == 0 && alloc.overflow == 0 && alloc.spilledToBarrier == 0 &&
                           hazard.setOp()->eventIds.empty() && hazard.waitOp()->eventIds.empty() &&
                           hazard.headOp()->eventIds.empty() && hazard.tailOp()->eventIds.empty();
    check(untouched, "unified pre-spilled barrier", "colorEventIds assigned an event id to a pre-spilled barrier");
    auto records = oracle::extractFromSyncOps(fx.operations, &fx.ir);
    check(oracle::checkDeviceIdLegality(records, oracle::DeviceIdLimits{}).empty(),
          "unified pre-spilled barrier", "pre-spilled barrier violated device-id legality");
}

void checkFixedPointAndPostRedundantAck()
{
    // Mixed-chain cascade: rev (static) rejects dynamic h2 and degrades on pass 1; pass 2 re-checks and degrades rel.
    ForwardKeyingFixture cascade;
    Value slot = cascade.makeSlot(2);
    size_t rel = cascade.addPair(PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, 4, 1, 5, 2, slot, slot,
                                 &cascade.memA);
    cascade.addPair(PipelineType::PIPE_MTE2, PipelineType::PIPE_V, 1, 2, std::nullopt, 1, Value(), Value(),
                    &cascade.memA);
    cascade.addPair(PipelineType::PIPE_V, PipelineType::PIPE_MTE3, 2, 4, 5, 2, slot, slot, &cascade.memB);
    size_t rev = addDegradedStaticBackward(cascade, PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, 4, 1);
    check(succeeded(finalizeSlotSyncProtocols(cascade.ir, cascade.operations, cascade.base.function)),
          "fixed-point slot ack", "finalization failed");
    const bool bothSpilled = cascade.operations[rev][0]->uselessSync && cascade.operations[rev][1]->isBarrierType() &&
                             cascade.operations[rel][0]->uselessSync && cascade.operations[rel][1]->isBarrierType();
    check(bothSpilled, "fixed-point slot ack", "dependent SLOT pair was not re-checked after bracket degradation");

    // Re-checking after removing a forward ack (as RemoveRedundantSync may do) degrades the unacked SLOT pair.
    ForwardKeyingFixture postRemove;
    Value pSlot = postRemove.makeSlot(2);
    size_t back = postRemove.addPair(PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, 4, 1, 5, 2, pSlot, pSlot,
                                     &postRemove.memA);
    size_t fwd = postRemove.addPair(PipelineType::PIPE_MTE2, PipelineType::PIPE_MTE3, 1, 4, std::nullopt, 1, Value(),
                                    Value(), &postRemove.memA);
    check(succeeded(finalizeSlotSyncProtocols(postRemove.ir, postRemove.operations, postRemove.base.function)),
          "post-redundant ack", "finalization failed");
    check(postRemove.operations[back][0]->eventIdNum == 2, "post-redundant ack", "initial pair should stay dynamic");
    postRemove.operations[fwd][0]->uselessSync = true;
    postRemove.operations[fwd][1]->uselessSync = true;
    check(succeeded(enforcePrimedSlotForwardAcks(postRemove.ir, postRemove.operations, postRemove.base.function)),
          "post-redundant ack", "re-check failed");
    const bool degraded = postRemove.operations[back][0]->uselessSync &&
                          postRemove.operations[back][1]->isBarrierType();
    check(degraded, "post-redundant ack", "SLOT pair survived after losing its forward ack");
}

void checkReallocateSkipsUselessAndNormalizesEventIdNum()
{
    ForwardKeyingFixture fx;
    size_t wide = fx.addPair(PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, 4, 1, 5, 1, Value(), Value(), &fx.memA);
    fx.operations[wide][0]->eventIdNum = 7;
    fx.operations[wide][1]->eventIdNum = 7;
    size_t dead = fx.addPair(PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, 2, 1, 5, 1, Value(), Value(), &fx.memA);
    fx.operations[dead][0]->uselessSync = true;
    fx.operations[dead][1]->uselessSync = true;
    size_t shrunk = fx.addPair(PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, 3, 2, 5, 1, Value(), Value(),
                               &fx.memB);
    fx.operations[shrunk][0]->eventIdNum = 2;
    fx.operations[shrunk][1]->eventIdNum = 2;
    SyncEventIdAllocation alloc(fx.ir, fx.operations);
    alloc.Allocate();
    const bool deadUntouched = fx.operations[dead][0]->eventIds.empty() && fx.operations[dead][1]->eventIds.empty();
    check(deadUntouched, "reallocate useless sync", "ReallocatedEventId resurrected a uselessSync pair");
    const bool shrunkNormalized = fx.operations[shrunk][0]->eventIdNum == 1 &&
                                  fx.operations[shrunk][1]->eventIdNum == 1 &&
                                  fx.operations[shrunk][0]->eventIds.size() == 1;
    check(shrunkNormalized, "reallocate normalize idNum", "eventIdNum reduction did not normalize both halves");
    bool sawShrunkComp = false;
    for (const auto& group : fx.operations) {
        for (const auto& op : group) {
            check(op->compensationOf != static_cast<int>(dead),
                  "reallocate useless sync", "ReallocatedEventId emitted orphan boundaries for a uselessSync pair");
            if (op->compensationOf == static_cast<int>(shrunk)) {
                sawShrunkComp = true;
                check(op->eventIdNum == 1, "reallocate normalize idNum", "boundary copied stale eventIdNum > 1");
            }
        }
    }
    check(sawShrunkComp, "reallocate normalize idNum", "expected synthetic boundary ops for reallocated carried pair");
}

void checkCodegenFenceWrapsSlotBoundary()
{
    ForwardKeyingFixture fx;
    size_t body = addDegradedStaticBackward(fx, PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, 4, 1);
    size_t comp = addDegradedStaticBackward(fx, PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, 0, 5);
    fx.ir[0]->pipeAfter.pop_back();
    fx.ir[5]->pipeBefore.pop_back();
    fx.ir[0]->pipeBefore.push_back(fx.operations[comp][0].get());
    fx.ir[5]->pipeAfter.push_front(fx.operations[comp][1].get());
    for (size_t idx : {body, comp}) {
        fx.operations[idx][0]->eventIds = {0};
        fx.operations[idx][1]->eventIds = {0};
    }
    fx.operations[comp][0]->compensationOf = static_cast<int>(body);
    fx.operations[comp][1]->compensationOf = static_cast<int>(body);
    auto hoisted = std::make_unique<SyncOperation>(
        SyncOperation::TYPE::WAIT_EVENT, PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, fx.operations.size(), 0,
        std::nullopt);
    hoisted->eventIds = {0};
    fx.ir[0]->pipeBefore.insert(fx.ir[0]->pipeBefore.begin(), hoisted.get());
    fx.operations.emplace_back();
    fx.operations.back().push_back(std::move(hoisted));
    auto sunk = std::make_unique<SyncOperation>(
        SyncOperation::TYPE::SET_EVENT, PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, fx.operations.size(), 5,
        std::nullopt);
    sunk->eventIds = {0};
    fx.ir[5]->pipeAfter.push_back(sunk.get());
    fx.operations.emplace_back();
    fx.operations.back().push_back(std::move(sunk));
    SyncCodegen codegen(fx.ir, fx.base.function, SyncAnalysisMode::NORMALSYNC);
    check(succeeded(codegen.Run()), "codegen boundary fence", "SyncCodegen failed");
    SmallVector<std::string> seq;
    for (Operation& op : fx.loop->getBlock()->getOperations()) {
        const bool track = isa<pto::WaitFlagOp, pto::SetFlagOp, pto::BarrierOp, scf::ForOp>(op);
        if (track) {
            seq.push_back(op.getName().getStringRef().str());
        }
    }
    const SmallVector<std::string> expected{"pto.wait_flag", "pto.barrier", "pto.set_flag", "scf.for",
                                            "pto.wait_flag", "pto.barrier", "pto.set_flag"};
    check(seq == expected, "codegen boundary fence", "handoff fences were not placed tight around slot boundaries");
}

void checkForwardRotatingInverse()
{
    // C1: forward-ordered primed rotating release wrapping an unbracketed static inverse degrades to NONE.
    ForwardKeyingFixture fwdRot;
    Value s0 = fwdRot.makeSlot(3, 0);
    Value s1 = fwdRot.makeSlot(3, 1);
    size_t rel = fwdRot.addPair(PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, 1, 2, 5, 3, s0, s1, &fwdRot.memA);
    fwdRot.addPair(PipelineType::PIPE_MTE2, PipelineType::PIPE_MTE3, 3, 4, std::nullopt, 1, Value(), Value(),
                   &fwdRot.memB);
    check(succeeded(finalizeSlotSyncProtocols(fwdRot.ir, fwdRot.operations, fwdRot.base.function)),
          "forward rotating inverse", "finalization failed");
    const bool degradedNone = fwdRot.isStatic(rel) && !fwdRot.operations[rel][0]->needsLoopCompensation() &&
                              !fwdRot.operations[rel][1]->isBarrierType();
    check(degradedNone, "forward rotating inverse", "forward primed rotating release did not degrade to static NONE");

    // C3: forward-degraded explicit-slot pair keeping forEndIndex still triggers needsDegradeForUnkeyedInverseForward.
    ForwardKeyingFixture fwdDegraded;
    Value dSlot = fwdDegraded.makeSlot(2);
    size_t back = fwdDegraded.addPair(PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, 4, 1, 5, 2, dSlot, dSlot,
                                      &fwdDegraded.memA);
    size_t deg = addDegradedStaticBackward(fwdDegraded, PipelineType::PIPE_MTE2, PipelineType::PIPE_MTE3, 2, 3);
    fwdDegraded.operations[deg][0]->boundaryPolicy = SyncOperation::BoundaryPolicy::NONE;
    fwdDegraded.operations[deg][1]->boundaryPolicy = SyncOperation::BoundaryPolicy::NONE;
    SlotEventBoundaryMasks fullMask;
    fullMask.prime = 3;
    fullMask.drain = 3;
    fullMask.distance = 2;
    fwdDegraded.operations[back][0]->slotBoundaryMasks = fullMask;
    fwdDegraded.operations[back][1]->slotBoundaryMasks = fullMask;
    check(needsDegradeForUnkeyedInverseForward(fwdDegraded.ir, fwdDegraded.operations, *fwdDegraded.operations[back][0],
                                               *fwdDegraded.operations[back][1]),
          "forward degraded inverse", "forward-degraded explicit-slot static pair escaped inverse check");
}

void checkOracleDynamicAndSingleLaneG2()
{
    // O2 & O6: lone unowned wait_flag_dyn fails IR G2, and non-constant event id fails G3.
    ForwardKeyingFixture dynFx;
    OpBuilder builder(dynFx.base.function.getContext());
    builder.setInsertionPoint(dynFx.base.branch);
    auto src = PipeAttr::get(dynFx.base.function.getContext(), PIPE::PIPE_MTE2);
    auto dst = PipeAttr::get(dynFx.base.function.getContext(), PIPE::PIPE_V);
    Value unknownId = dynFx.loop.getLowerBound();
    builder.create<WaitFlagDynOp>(dynFx.base.function.getLoc(), src, dst,
                                  builder.create<arith::AddIOp>(dynFx.base.function.getLoc(), unknownId, unknownId));
    auto dynRecords = oracle::extractFromIR(dynFx.base.function);
    check(!oracle::checkNonInterference(dynRecords).empty(), "unowned dyn G2", "lone wait_flag_dyn passed IR G2");
    check(!oracle::checkDeviceIdLegality(dynRecords, oracle::DeviceIdLimits{}).empty(),
          "non-const dyn G3", "non-constant dynamic event id leaf passed G3");

    // O3: single-lane loop-carried record retains full carrier ownership in SyncOpRecord G2.
    using Record = oracle::SyncOpRecord;
    using Type = SyncOperation::TYPE;
    SmallVector<Record> single(6);
    for (unsigned i = 0; i < 6; ++i) {
        single[i].srcPipe = static_cast<int>(PipelineType::PIPE_MTE3);
        single[i].dstPipe = static_cast<int>(PipelineType::PIPE_MTE2);
        single[i].eventIds = {0};
        single[i].syncIndex = (i == 0 || i == 5) ? 10 : ((i == 2 || i == 3) ? 1 : 0);
        single[i].isCompensation = (i == 0 || i == 5);
        single[i].compensationOf = single[i].isCompensation ? 0 : -1;
        single[i].hasExplicitSlotProtocol = (i != 2 && i != 3);
        single[i].placementOrder = i;
    }
    const unsigned irIndices[6] = {2, 3, 3, 4, 4, 5};
    for (unsigned i = 0; i < 6; ++i) {
        single[i].irIndex = irIndices[i];
        single[i].typeCode = static_cast<int>((i % 2 == 0) ? Type::SET_EVENT : Type::WAIT_EVENT);
        if (i != 2 && i != 3) {
            single[i].carrierBeginId = 2;
            single[i].carrierEndId = 5;
        }
    }
    auto singleViolations = oracle::checkNonInterference(single);
    const bool caught = llvm::any_of(singleViolations, [](const oracle::InterferenceViolation& v) {
        return v.kind == oracle::InterferenceKind::EventIdNested;
    });
    check(caught, "single-lane carrier G2", "interleaved foreign pair escaped single-lane carrier span");
}

void checkTransitiveForwardDegrade()
{
    // Transitive fixpoint: degrading forward rel1 under conditional fwd3 must also degrade rel2 on pass 2.
    ForwardKeyingFixture fx;
    OpBuilder builder(fx.base.function.getContext());
    Location loc = fx.base.function.getLoc();
    builder.setInsertionPoint(fx.loop.getBody()->getTerminator());
    auto cond = fx.base.function.getArgument(1);
    auto cmp = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, cond, cond);
    auto innerIf = builder.create<scf::IfOp>(loc, cmp, false);
    builder.setInsertionPointToStart(innerIf.thenBlock());
    Operation* thenA = builder.create<arith::ConstantIndexOp>(loc, 21);
    Operation* thenB = builder.create<arith::ConstantIndexOp>(loc, 22);
    fx.ir.pop_back();
    auto pushAnchor = [&](unsigned idx, Operation* op) {
        auto el = std::make_unique<CompoundInstanceElement>(
            idx, SmallVector<const BaseMemInfo*>{}, SmallVector<const BaseMemInfo*>{}, PipelineType::PIPE_V,
            op->getName());
        el->elementOp = op;
        fx.ir.push_back(std::move(el));
    };
    pushAnchor(5, thenA);
    pushAnchor(6, thenB);
    static_cast<LoopInstanceElement*>(fx.ir.front().get())->endId = 7;
    fx.ir.push_back(std::make_unique<LoopInstanceElement>(7, 0, 7, KindOfLoop::LOOP_END));
    fx.ir.front()->elementOp = fx.ir.back()->elementOp = fx.loop.getOperation();
    Value s0 = fx.makeSlot(4, 0);
    Value s2 = fx.makeSlot(4, 2);
    size_t rel2 = fx.addPair(PipelineType::PIPE_MTE2, PipelineType::PIPE_V, 1, 2, 7, 4, s0, s2, &fx.memB);
    size_t rel1 = fx.addPair(PipelineType::PIPE_V, PipelineType::PIPE_MTE2, 3, 4, 7, 4, s0, s2, &fx.memA);
    fx.addPair(PipelineType::PIPE_MTE2, PipelineType::PIPE_V, 5, 6, std::nullopt, 1, Value(), Value(), &fx.memB);
    check(succeeded(finalizeSlotSyncProtocols(fx.ir, fx.operations, fx.base.function)),
          "transitive forward degrade", "finalization failed");
    const bool bothStaticNone = fx.isStatic(rel1) && !fx.operations[rel1][0]->needsLoopCompensation() &&
                                fx.isStatic(rel2) && !fx.operations[rel2][0]->needsLoopCompensation();
    check(bothStaticNone, "transitive forward degrade", "second-hop rotating release escaped fixpoint degradation");
}

void checkNonSlotCarrierG2()
{
    // Non-explicit-slot loop-carried records: reject duplicate lanes and unbalanced foreign-owner theft.
    using Record = oracle::SyncOpRecord;
    using Type = SyncOperation::TYPE;
    auto makeRec = [](unsigned idx, unsigned irIdx, Type type, SmallVector<int> ids, bool withCarrier,
                      int compOf = -1) {
        Record rec;
        rec.srcPipe = static_cast<int>(PipelineType::PIPE_MTE3);
        rec.dstPipe = static_cast<int>(PipelineType::PIPE_MTE2);
        rec.syncIndex = idx;
        rec.irIndex = irIdx;
        rec.typeCode = static_cast<int>(type);
        rec.eventIds = std::move(ids);
        rec.isCompensation = compOf >= 0;
        rec.compensationOf = compOf;
        if (withCarrier) {
            rec.carrierBeginId = 2;
            rec.carrierEndId = 5;
        }
        return rec;
    };
    SmallVector<Record> dup{
        makeRec(10, 2, Type::SET_EVENT, {0, 0}, true, 0), makeRec(0, 3, Type::WAIT_EVENT, {0, 0}, true),
        makeRec(0, 4, Type::SET_EVENT, {0, 0}, true), makeRec(10, 5, Type::WAIT_EVENT, {0, 0}, true, 0)};
    check(!oracle::checkNonInterference(dup).empty(),
          "non-slot carrier G2", "duplicate lane IDs on loop-carried non-slot record escaped G2");
    SmallVector<Record> theft{
        makeRec(1, 1, Type::SET_EVENT, {0}, false), makeRec(0, 2, Type::WAIT_EVENT, {0}, true),
        makeRec(0, 4, Type::SET_EVENT, {0}, true), makeRec(1, 5, Type::WAIT_EVENT, {0}, false)};
    check(!oracle::checkNonInterference(theft).empty(),
          "non-slot carrier G2", "unbalanced loop-carried non-slot record stole foreign event owner");
}

void checkFullyPrimedDynamicAndBarrierAck()
{
    // Bidirectional fully-primed equal-selector SLOT pairs (no unprimed forward ack) must degrade to PIPE_ALL.
    ForwardKeyingFixture bidirSlot;
    Value slot = bidirSlot.makeSlot(2);
    size_t ab = bidirSlot.addPair(PipelineType::PIPE_MTE2, PipelineType::PIPE_MTE3, 3, 1, 5, 2, slot, slot,
                                  &bidirSlot.memA);
    size_t ba = bidirSlot.addPair(PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, 3, 1, 5, 2, slot, slot,
                                  &bidirSlot.memA);
    check(succeeded(finalizeSlotSyncProtocols(bidirSlot.ir, bidirSlot.operations, bidirSlot.base.function)),
          "bidir equal-slot", "finalization failed");
    const bool degradedBoth = bidirSlot.operations[ab][0]->uselessSync &&
                              bidirSlot.operations[ab][1]->isBarrierType() &&
                              bidirSlot.operations[ba][0]->uselessSync &&
                              bidirSlot.operations[ba][1]->isBarrierType();
    check(degradedBoth, "bidir equal-slot", "unacknowledged bidirectional fully-primed SLOT pair survived");

    // Equal-selector fully-primed SLOT release acknowledged by a matching inverse forward stays dynamic.
    ForwardKeyingFixture ackedSlot;
    Value aSlot = ackedSlot.makeSlot(2);
    size_t rel = ackedSlot.addPair(PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, 4, 1, 5, 2, aSlot, aSlot,
                                   &ackedSlot.memA);
    ackedSlot.addPair(PipelineType::PIPE_MTE2, PipelineType::PIPE_MTE3, 1, 4, std::nullopt, 1, Value(), Value(),
                      &ackedSlot.memA);
    check(succeeded(finalizeSlotSyncProtocols(ackedSlot.ir, ackedSlot.operations, ackedSlot.base.function)),
          "acked equal-slot", "finalization failed");
    check(ackedSlot.operations[rel][0]->eventIdNum == 2 && !ackedSlot.operations[rel][1]->isBarrierType(),
          "acked equal-slot", "acknowledged equal-selector SLOT pair degraded unnecessarily");

    checkSeparatingBarrierAck();
    checkMultiHopStaticAndPhaseShiftedSlotAck();
    checkUnifiedColorSkipsPreSpilledBarrier();
    checkFixedPointAndPostRedundantAck();
    checkReallocateSkipsUselessAndNormalizesEventIdNum();
    checkCodegenFenceWrapsSlotBoundary();
    checkForwardRotatingInverse();
    checkOracleDynamicAndSingleLaneG2();
    checkTransitiveForwardDegrade();
    checkNonSlotCarrierG2();
}

Value buildOracleSelector(OpBuilder& builder, Value lane, ArrayRef<int> ids)
{
    Location loc = builder.getUnknownLoc();
    Value selected = builder.create<arith::ConstantIndexOp>(loc, ids.front());
    for (unsigned index = 1; index < ids.size(); ++index) {
        Value key = builder.create<arith::ConstantIndexOp>(loc, index);
        Value equal = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, lane, key);
        Value id = builder.create<arith::ConstantIndexOp>(loc, ids[index]);
        selected = builder.create<arith::SelectOp>(loc, equal, id, selected);
    }
    return selected;
}

Value buildOracleBodySelector(OpBuilder& builder, Value slot, ArrayRef<int> ids)
{
    Location loc = builder.getUnknownLoc();
    Value count = builder.create<arith::ConstantIndexOp>(loc, ids.size());
    Value lane = builder.create<arith::RemUIOp>(loc, slot, count);
    return buildOracleSelector(builder, lane, ids);
}

void checkOracleSelectorDecoder()
{
    ContractFixture fixture;
    OpBuilder builder(fixture.function.getContext());
    builder.setInsertionPoint(fixture.function.getBody().front().getTerminator());
    Value four = builder.create<arith::ConstantIndexOp>(builder.getUnknownLoc(), 4);
    Value lane = builder.create<arith::RemUIOp>(builder.getUnknownLoc(), fixture.function.getArgument(0), four);
    Value selected = buildOracleSelector(builder, lane, {1, 3, 5, 7});
    auto decoded = oracle::decodeDynamicEventSelector(selected);
    check(decoded && decoded->lane == lane && decoded->eventIds == SmallVector<int>({1, 3, 5, 7}),
          "oracle selector", "ordered physical lane map was lost");
    Value duplicate = buildOracleSelector(builder, lane, {1, 1, 5, 7});
    check(!oracle::decodeDynamicEventSelector(duplicate), "oracle selector", "duplicate event ids accepted");
    auto select = selected.getDefiningOp<arith::SelectOp>();
    auto compare = select.getCondition().getDefiningOp<arith::CmpIOp>();
    compare->setOperand(0, fixture.function.getArgument(1));
    check(!oracle::decodeDynamicEventSelector(selected), "oracle selector", "inconsistent lane expressions accepted");
    Value illegal = buildOracleSelector(builder, lane, {0, -1});
    auto src = PipeAttr::get(&fixture.context, PIPE::PIPE_MTE3);
    auto dst = PipeAttr::get(&fixture.context, PIPE::PIPE_MTE2);
    builder.create<SetFlagDynOp>(builder.getUnknownLoc(), src, dst, illegal);
    auto violations = oracle::checkDeviceIdLegality(oracle::extractFromIR(fixture.function), oracle::DeviceIdLimits{});
    check(!violations.empty(), "oracle selector", "negative dynamic event id escaped range checking");
}

void checkOraclePlacement(bool forward)
{
    ContractFixture fixture;
    auto ir = fixture.anchorIR();
    SyncOperations operations;
    operations.emplace_back();
    auto set = std::make_unique<SyncOperation>(
        SyncOperation::TYPE::SET_EVENT, PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, 0, 0, std::nullopt);
    set->eventIds = {0};
    auto wait = set->GetMatchSync(0);
    ir[0]->pipeBefore.push_back(forward ? set.get() : wait.get());
    ir[0]->pipeAfter.push_back(forward ? wait.get() : set.get());
    operations[0].push_back(std::move(set));
    operations[0].push_back(std::move(wait));
    auto records = oracle::extractFromSyncOps(operations, &ir);
    auto violations = oracle::checkNonInterference(records);
    check(violations.empty() == forward, "oracle placement", "same-anchor deque order was ignored");
}

Operation* buildOracleStaticFlag(OpBuilder& builder, bool set, unsigned id)
{
    auto src = PipeAttr::get(builder.getContext(), PIPE::PIPE_MTE3);
    auto dst = PipeAttr::get(builder.getContext(), PIPE::PIPE_MTE2);
    auto event = EventAttr::get(builder.getContext(), static_cast<EVENT>(id));
    if (set) {
        return builder.create<SetFlagOp>(builder.getUnknownLoc(), src, dst, event).getOperation();
    }
    return builder.create<WaitFlagOp>(builder.getUnknownLoc(), src, dst, event).getOperation();
}

Operation* buildOracleBoundaryFamily(StaticProtocolFixture& fixture, bool dynamicExit)
{
    auto loop = cast<scf::ForOp>(fixture.ir.front()->elementOp);
    OpBuilder builder(fixture.base.function.getContext());
    Location loc = loop.getLoc();
    if (dynamicExit) {
        loop.setUpperBound(fixture.base.function.getArgument(0));
    }
    builder.setInsertionPoint(loop);
    Value two = builder.create<arith::ConstantIndexOp>(loc, 2);
    Value one = builder.create<arith::ConstantIndexOp>(loc, 1);
    Operation* head = buildOracleStaticFlag(builder, true, 1);
    builder.setInsertionPointToStart(loop.getBody());
    Value next = builder.create<arith::AddIOp>(loc, loop.getInductionVar(), one);
    Value waitLane = builder.create<arith::RemUIOp>(loc, next, two);
    Value setLane = builder.create<arith::RemUIOp>(loc, loop.getInductionVar(), two);
    auto src = PipeAttr::get(builder.getContext(), PIPE::PIPE_MTE3);
    auto dst = PipeAttr::get(builder.getContext(), PIPE::PIPE_MTE2);
    builder.create<WaitFlagDynOp>(loc, src, dst, buildOracleBodySelector(builder, waitLane, {0, 1}));
    builder.create<SetFlagDynOp>(loc, src, dst, buildOracleBodySelector(builder, setLane, {0, 1}));
    builder.setInsertionPointAfter(loop);
    Operation* tail = nullptr;
    if (dynamicExit) {
        Value end = builder.create<arith::MaxSIOp>(loc, loop.getLowerBound(), loop.getUpperBound());
        Value endPhase = builder.create<arith::AndIOp>(loc, end, one);
        Value lowerPhase = builder.create<arith::AndIOp>(loc, loop.getLowerBound(), one);
        Value difference = builder.create<arith::SubIOp>(loc, endPhase, lowerPhase);
        Value delta = builder.create<arith::AndIOp>(loc, difference, one);
        Value shifted = builder.create<arith::AddIOp>(loc, one, delta);
        Value rotated = builder.create<arith::AndIOp>(loc, shifted, one);
        tail = builder.create<WaitFlagDynOp>(loc, src, dst, buildOracleSelector(builder, rotated, {0, 1}))
                   .getOperation();
    } else {
        tail = buildOracleStaticFlag(builder, false, 0);
    }
    for (Operation* boundary : {head, tail}) {
        boundary->setAttr(kSlotBoundaryOwnerAttr, builder.getI64IntegerAttr(0));
    }
    return tail;
}

void checkOracleBoundaryFamily(bool dynamicExit)
{
    StaticProtocolFixture fixture;
    Operation* tail = buildOracleBoundaryFamily(fixture, dynamicExit);
    auto records = oracle::extractFromIR(fixture.base.function);
    check(oracle::collectMatchedSlotBoundaries(records).size() == 1, "oracle boundaries", "bundle was not matched");
    check(oracle::checkDeviceIdLegality(records, oracle::DeviceIdLimits{}).empty(),
          "oracle boundaries", "valid partial boundaries failed ID checking");
    check(oracle::checkNonInterference(records).empty(), "oracle boundaries", "valid partial boundaries failed G2");
    OpBuilder builder(fixture.base.function.getContext());
    auto loop = cast<scf::ForOp>(fixture.ir.front()->elementOp);
    builder.setInsertionPointToStart(loop.getBody());
    buildOracleStaticFlag(builder, true, 0);
    buildOracleStaticFlag(builder, false, 0);
    records = oracle::extractFromIR(fixture.base.function);
    check(!oracle::checkNonInterference(records).empty(),
          "oracle boundaries", "unrelated interval collision was hidden");
    tail->removeAttr(kSlotBoundaryOwnerAttr);
    check(oracle::collectMatchedSlotBoundaries(oracle::extractFromIR(fixture.base.function)).empty(),
          "oracle boundaries", "unmatched boundary tag bypassed the static gate");
}

arith::AddIOp oracleExitLaneAdd(Operation* tail)
{
    auto selector = oracle::decodeDynamicEventSelector(cast<WaitFlagDynOp>(tail).getEventId());
    auto mask = selector ? selector->lane.getDefiningOp<arith::AndIOp>() : arith::AndIOp();
    return mask ? mask.getLhs().getDefiningOp<arith::AddIOp>() : arith::AddIOp();
}

void rejectOracleBoundary(StringRef name, bool dynamicExit,
                          const std::function<void(StaticProtocolFixture&, Operation*)>& mutate)
{
    StaticProtocolFixture fixture;
    Operation* tail = buildOracleBoundaryFamily(fixture, dynamicExit);
    mutate(fixture, tail);
    auto records = oracle::extractFromIR(fixture.base.function);
    check(oracle::collectMatchedSlotBoundaries(records).empty(), name, "invalid boundary bundle was certified");
    check(!oracle::checkDeviceIdLegality(records, oracle::DeviceIdLimits{}).empty(),
          name, "invalid boundary tag bypassed G3");
    check(!oracle::checkNonInterference(records).empty(), name, "invalid boundary tag bypassed G2");
}

void checkOracleBoundaryMutations()
{
    rejectOracleBoundary("wrong pending origin", true, [](auto&, Operation* tail) {
        OpBuilder builder(tail);
        Value zero = builder.create<arith::ConstantIndexOp>(tail->getLoc(), 0);
        oracleExitLaneAdd(tail)->setOperand(0, zero);
    });
    rejectOracleBoundary("wrong exit delta", true, [](auto&, Operation* tail) {
        OpBuilder builder(tail);
        Value zero = builder.create<arith::ConstantIndexOp>(tail->getLoc(), 0);
        oracleExitLaneAdd(tail)->setOperand(1, zero);
    });
    rejectOracleBoundary("wrong upper bound", true, [](auto& fixture, Operation* tail) {
        auto delta = oracleExitLaneAdd(tail).getRhs().template getDefiningOp<arith::AndIOp>();
        auto difference = delta.getLhs().template getDefiningOp<arith::SubIOp>();
        auto end = difference.getLhs().template getDefiningOp<arith::AndIOp>();
        auto maximum = end.getLhs().template getDefiningOp<arith::MaxSIOp>();
        maximum->setOperand(1, fixture.base.function.getArgument(1));
    });
    rejectOracleBoundary("wrong static exit mask", false, [](auto& fixture, Operation* tail) {
        auto event = EventAttr::get(fixture.base.function.getContext(), static_cast<EVENT>(1));
        cast<WaitFlagOp>(tail).setEventIdAttr(event);
    });
}

struct ForwardOracleFixture {
    MLIRContext context;
    OwningOpRef<ModuleOp> module;
    func::FuncOp function;
    scf::ForOp loop;
    Operation* producer = nullptr;
    Operation* consumer = nullptr;
    Value lane;

    ForwardOracleFixture()
    {
        context.loadDialect<PTODialect, func::FuncDialect, arith::ArithDialect, scf::SCFDialect>();
        module = parseSourceString<ModuleOp>(R"mlir(
          !tile = !pto.tile_buf<vec, 1x64xf32>
          !ring = !pto.multi_tile_buf<!tile, count=2>
          func.func @oracle_forward(%in: !pto.partition_tensor_view<1x64xf32>,
              %out: !pto.partition_tensor_view<1x64xf32>, %cond: i1) {
            %zero = arith.constant 0 : index
            %one = arith.constant 1 : index
            %two = arith.constant 2 : index
            %ring = pto.alloc_multi_tile : !ring
            scf.for %i = %zero to %two step %one {
              %lane = arith.remui %i, %two : index
              %tile = pto.multi_tile_get %ring[%lane] : !ring -> !tile
              pto.tload ins(%in : !pto.partition_tensor_view<1x64xf32>) outs(%tile : !tile)
              pto.tstore ins(%tile : !tile) outs(%out : !pto.partition_tensor_view<1x64xf32>)
            }
            return
          }
        )mlir", &context);
        if (!module) {
            llvm::errs() << "cannot parse forward oracle fixture\n";
            std::exit(2);
        }
        function = module->lookupSymbol<func::FuncOp>("oracle_forward");
        function.walk([&](scf::ForOp value) { loop = value; });
        function.walk([&](arith::RemUIOp value) { lane = value.getResult(); });
        function.walk([&](TLoadOp value) { producer = value.getOperation(); });
        function.walk([&](TStoreOp value) { consumer = value.getOperation(); });
        OpBuilder builder(&context);
        auto src = PipeAttr::get(&context, PIPE::PIPE_MTE2);
        auto dst = PipeAttr::get(&context, PIPE::PIPE_MTE3);
        builder.setInsertionPointAfter(producer);
        builder.create<SetFlagDynOp>(function.getLoc(), src, dst, buildOracleBodySelector(builder, lane, {0, 1}));
        builder.setInsertionPoint(consumer);
        builder.create<WaitFlagDynOp>(function.getLoc(), src, dst, buildOracleBodySelector(builder, lane, {0, 1}));
    }
};

enum class ForeignOracleKind { STATIC_PAIR, STATIC_REVERSED, DYNAMIC_PAIR, DYNAMIC_SET, DYNAMIC_WAIT };
enum class ForeignOracleMap { SAME, PARTIAL, DISJOINT };

void addForeignOraclePair(ForwardOracleFixture& fixture, bool conditional, ForeignOracleKind kind, ForeignOracleMap map)
{
    OpBuilder builder(&fixture.context);
    builder.setInsertionPoint(fixture.consumer);
    if (conditional) {
        auto branch = builder.create<scf::IfOp>(fixture.function.getLoc(), fixture.function.getArgument(2), false);
        builder.setInsertionPointToStart(branch.thenBlock());
    }
    auto src = PipeAttr::get(&fixture.context, PIPE::PIPE_MTE2);
    auto dst = PipeAttr::get(&fixture.context, PIPE::PIPE_MTE3);
    const bool staticPair = kind == ForeignOracleKind::STATIC_PAIR || kind == ForeignOracleKind::STATIC_REVERSED;
    if (!staticPair) {
        SmallVector<int> ids = map == ForeignOracleMap::DISJOINT ? SmallVector<int>{2, 3} : SmallVector<int>{1, 2};
        if (map == ForeignOracleMap::SAME) {
            ids = {0, 1};
        }
        if (kind != ForeignOracleKind::DYNAMIC_WAIT) {
            builder.create<SetFlagDynOp>(fixture.function.getLoc(), src, dst,
                                         buildOracleBodySelector(builder, fixture.lane, ids));
        }
        if (kind != ForeignOracleKind::DYNAMIC_SET) {
            builder.create<WaitFlagDynOp>(fixture.function.getLoc(), src, dst,
                                          buildOracleBodySelector(builder, fixture.lane, ids));
        }
    } else {
        auto event = EventAttr::get(&fixture.context, static_cast<EVENT>(1));
        if (kind == ForeignOracleKind::STATIC_REVERSED) {
            builder.create<WaitFlagOp>(fixture.function.getLoc(), src, dst, event);
            builder.create<SetFlagOp>(fixture.function.getLoc(), src, dst, event);
        } else {
            builder.create<SetFlagOp>(fixture.function.getLoc(), src, dst, event);
            builder.create<WaitFlagOp>(fixture.function.getLoc(), src, dst, event);
        }
    }
}

void checkUnprimedOracleFamily(bool conditional, ForeignOracleKind kind, ForeignOracleMap map)
{
    ForwardOracleFixture fixture;
    auto clean = oracle::extractFromIR(fixture.function);
    check(oracle::collectUnprimedSlotFamilies(clean, {}).size() == 1,
          "unprimed family", "forward family was not recognized");
    check(oracle::checkNonInterference(clean).empty(), "unprimed family", "single forward family failed G2");
    addForeignOraclePair(fixture, conditional, kind, map);
    auto records = oracle::extractFromIR(fixture.function);
    const bool disjoint = map == ForeignOracleMap::DISJOINT;
    check(oracle::checkNonInterference(records).empty() == disjoint,
          "unprimed family", "full carrier ownership did not distinguish overlapping lane maps");
    const bool staticPair = kind == ForeignOracleKind::STATIC_PAIR || kind == ForeignOracleKind::STATIC_REVERSED;
    if (conditional || !staticPair) {
        auto coverage = oracle::computeCoverage(fixture.function);
        bool edge = llvm::is_contained(coverage.edges, std::make_pair(0U, 1U));
        check(edge == disjoint, "unprimed family", "overlapping extra channel operation produced a G1 edge");
    }
}

void checkSiblingUnprimedFamilies()
{
    ForwardOracleFixture fixture;
    Operation* copy = fixture.loop->clone();
    OpBuilder builder(&fixture.context);
    builder.setInsertionPointAfter(fixture.loop);
    builder.insert(copy);
    auto records = oracle::extractFromIR(fixture.function);
    check(oracle::collectUnprimedSlotFamilies(records, {}).size() == 2,
          "sibling unprimed families", "separate carriers were merged");
    check(oracle::checkNonInterference(records).empty(),
          "sibling unprimed families", "separate lexical carrier intervals overlapped");
}

bool hasInterferenceKind(
    const SmallVector<oracle::InterferenceViolation>& violations, oracle::InterferenceKind kind)
{
    return llvm::any_of(violations, [&](const oracle::InterferenceViolation& v) { return v.kind == kind; });
}

SmallVector<oracle::SyncOpRecord> makeRotatingOwnershipFixture()
{
    using Type = SyncOperation::TYPE;
    SmallVector<oracle::SyncOpRecord> rotating(6);
    for (unsigned idx = 0; idx < 6; ++idx) {
        rotating[idx].srcPipe = static_cast<int>(PipelineType::PIPE_MTE3);
        rotating[idx].dstPipe = static_cast<int>(PipelineType::PIPE_MTE2);
        rotating[idx].irIndex = idx + 1;
    }
    auto markOwnerZero = [&](unsigned idx, Type type, bool isComp) {
        rotating[idx].typeCode = static_cast<int>(type);
        rotating[idx].syncIndex = isComp ? 2 : 0;
        rotating[idx].isCompensation = isComp;
        rotating[idx].compensationOf = isComp ? 0 : -1;
        rotating[idx].eventIds = {0, 1};
        rotating[idx].hasExplicitSlotProtocol = true;
        rotating[idx].carrierBeginId = 1;
        rotating[idx].carrierEndId = 6;
    };
    markOwnerZero(0, Type::SET_EVENT, true);
    markOwnerZero(1, Type::WAIT_EVENT, false);
    markOwnerZero(4, Type::SET_EVENT, false);
    markOwnerZero(5, Type::WAIT_EVENT, true);
    rotating[2].typeCode = static_cast<int>(Type::SET_EVENT);
    rotating[2].syncIndex = 1;
    rotating[2].eventIds = {0};
    rotating[3] = rotating[2];
    rotating[3].typeCode = static_cast<int>(Type::WAIT_EVENT);
    rotating[3].irIndex = 4;
    return rotating;
}

void checkForwardCarrierOwnership(const SmallVector<oracle::SyncOpRecord>& rotating)
{
    using Type = SyncOperation::TYPE;
    SmallVector<oracle::SyncOpRecord> forward(4);
    forward[0] = rotating[1];
    forward[0].typeCode = static_cast<int>(Type::SET_EVENT);
    forward[0].irIndex = 2;
    forward[1] = rotating[1];
    forward[1].irIndex = 3;
    forward[2] = rotating[2];
    forward[2].irIndex = 4;
    forward[3] = rotating[3];
    forward[3].irIndex = 5;
    check(hasInterferenceKind(oracle::checkNonInterference(forward), oracle::InterferenceKind::EventIdNested),
          "record slot ownership", "foreign pair after forward slot pair inside carrier escaped G2");
    forward[0].irIndex = 4;
    forward[1].irIndex = 5;
    forward[2].irIndex = 2;
    forward[3].irIndex = 3;
    check(hasInterferenceKind(oracle::checkNonInterference(forward), oracle::InterferenceKind::EventIdNested),
          "record slot ownership", "foreign pair before forward slot pair inside carrier escaped G2");
    forward[2].irIndex = 1;
    forward[3].irIndex = 1;
    check(hasInterferenceKind(oracle::checkNonInterference(forward), oracle::InterferenceKind::EventIdNested),
          "record slot ownership", "foreign pair at carrierBeginId escaped G2");
    forward[2].irIndex = 7;
    forward[3].irIndex = 8;
    check(oracle::checkNonInterference(forward).empty(),
          "record slot ownership", "disjoint pair after carrierEndId triggered spurious G2 violation");
}

void checkMalformedSlotRecordSpans(const SmallVector<oracle::SyncOpRecord>& rotating)
{
    using Record = oracle::SyncOpRecord;
    using Type = SyncOperation::TYPE;
    Record fwdSet = rotating[1];
    fwdSet.typeCode = static_cast<int>(Type::SET_EVENT);
    fwdSet.irIndex = 4;
    Record fwdWait = rotating[1];
    fwdWait.irIndex = 5;

    SmallVector<Record> unprimedBackward{fwdWait, fwdSet};
    unprimedBackward[0].irIndex = 2;
    unprimedBackward[1].irIndex = 3;
    check(hasInterferenceKind(oracle::checkNonInterference(unprimedBackward),
                              oracle::InterferenceKind::EventIdWaitWithoutSet),
          "record slot ownership", "unprimed backward multi-lane pair escaped G2");

    Record straySet = rotating[0];
    straySet.irIndex = 0;
    straySet.eventIds = {7};
    straySet.carrierBeginId.reset();
    straySet.carrierEndId.reset();
    Record strayWait = straySet;
    strayWait.typeCode = static_cast<int>(Type::WAIT_EVENT);
    strayWait.irIndex = 1;
    SmallVector<Record> mixedArity{straySet, fwdSet, fwdWait};
    check(hasInterferenceKind(oracle::checkNonInterference(mixedArity), oracle::InterferenceKind::EventIdNested),
          "record slot ownership", "stray single-lane explicit-slot record sharing owner was dropped");
    SmallVector<Record> balancedMixedArity{straySet, strayWait, fwdSet, fwdWait};
    check(hasInterferenceKind(oracle::checkNonInterference(balancedMixedArity),
                              oracle::InterferenceKind::EventIdNested),
          "record slot ownership", "balanced mixed-arity explicit-slot records sharing owner escaped G2");

    SmallVector<Record> noCarrier{fwdSet, fwdWait, rotating[2], rotating[3]};
    noCarrier[0].irIndex = 2;
    noCarrier[0].carrierBeginId.reset();
    noCarrier[0].carrierEndId.reset();
    noCarrier[1].irIndex = 3;
    noCarrier[1].carrierBeginId.reset();
    noCarrier[1].carrierEndId.reset();
    noCarrier[2].irIndex = 3;
    noCarrier[3].irIndex = 4;
    check(oracle::checkNonInterference(noCarrier).empty(),
          "record slot ownership", "carrier-less multi-lane span over-extended onto trailing SET_EVENT");
}

void checkFrozenRecordOwnership()
{
    using Record = oracle::SyncOpRecord;
    using Type = SyncOperation::TYPE;
    SmallVector<Record> records(4);
    records[0].typeCode = static_cast<int>(Type::SET_EVENT);
    records[0].srcPipe = static_cast<int>(PipelineType::PIPE_MTE2);
    records[0].dstPipe = static_cast<int>(PipelineType::PIPE_MTE3);
    records[0].eventIds = {0, 1};
    records[0].hasExplicitSlotProtocol = true;
    records[0].irIndex = 1;
    records[3] = records[0];
    records[3].typeCode = static_cast<int>(Type::WAIT_EVENT);
    records[3].irIndex = 4;
    records[1] = records[0];
    records[1].typeCode = static_cast<int>(Type::WAIT_EVENT);
    records[1].syncIndex = 1;
    records[1].irIndex = 2;
    records[1].eventIds = {1};
    records[1].hasExplicitSlotProtocol = false;
    records[2] = records[1];
    records[2].typeCode = static_cast<int>(Type::SET_EVENT);
    records[2].irIndex = 3;
    check(!oracle::checkNonInterference(records).empty(),
          "record slot ownership", "a foreign wait/set replaced the live owner");
    records[2].irIndex = 5;
    records[1].irIndex = 6;
    check(oracle::checkNonInterference(records).empty(),
          "record slot ownership", "closed legacy scopes changed behavior");

    // Backward rotating family must stay reserved across its in-body [inWait, inSet] gap.
    SmallVector<Record> rotating = makeRotatingOwnershipFixture();
    check(hasInterferenceKind(oracle::checkNonInterference(rotating), oracle::InterferenceKind::EventIdNested),
          "record slot ownership", "foreign pair reused a rotating lane across [inWait, inSet]");
    checkForwardCarrierOwnership(rotating);
    checkMalformedSlotRecordSpans(rotating);
}

bool hasIdViolationKind(const SmallVector<oracle::IdViolation>& violations, oracle::IdViolationKind kind)
{
    return llvm::any_of(violations, [&](const oracle::IdViolation& v) { return v.kind == kind; });
}

void checkDeepSelectDagCap()
{
    ContractFixture deepFixture;
    OpBuilder deepBuilder(deepFixture.function.getContext());
    Location deepLoc = deepBuilder.getUnknownLoc();
    deepBuilder.setInsertionPoint(deepFixture.function.getBody().front().getTerminator());
    auto deepSrc = PipeAttr::get(&deepFixture.context, PIPE::PIPE_MTE3);
    auto deepDst = PipeAttr::get(&deepFixture.context, PIPE::PIPE_MTE2);
    Value d0 = deepBuilder.create<arith::ConstantIndexOp>(deepLoc, 0);
    Value d1 = deepBuilder.create<arith::ConstantIndexOp>(deepLoc, 1);
    Value dCond = deepBuilder.create<arith::CmpIOp>(deepLoc, arith::CmpIPredicate::eq,
                                                    deepFixture.function.getArgument(0), d1);
    Value chain = d1;
    for (int depth = 0; depth < 65; ++depth) {
        chain = deepBuilder.create<arith::SelectOp>(deepLoc, dCond, d0, chain);
    }
    deepBuilder.create<SetFlagDynOp>(deepLoc, deepSrc, deepDst, chain);
    auto deepRecords = oracle::extractFromIR(deepFixture.function);
    check(hasIdViolationKind(oracle::checkDeviceIdLegality(deepRecords, oracle::DeviceIdLimits{}),
                             oracle::IdViolationKind::EventIdOutOfRange),
          "oracle deep select", "select DAG past verification cap escaped G3");
}

void checkBadBoundaryOwner(const std::function<IntegerAttr(MLIRContext*)>& makeAttr, const char* label)
{
    StaticProtocolFixture boundaryFixture;
    buildOracleBoundaryFamily(boundaryFixture, false);
    auto validRecords = oracle::extractFromIR(boundaryFixture.base.function);
    check(oracle::collectMatchedSlotBoundaries(validRecords).size() == 1, label, "baseline i64 bundle failed");
    IntegerAttr badAttr = makeAttr(&boundaryFixture.base.context);
    boundaryFixture.base.function.walk([&](Operation* op) {
        if (op->hasAttr(kSlotBoundaryOwnerAttr)) {
            op->setAttr(kSlotBoundaryOwnerAttr, badAttr);
        }
    });
    auto badRecords = oracle::extractFromIR(boundaryFixture.base.function);
    check(oracle::collectMatchedSlotBoundaries(badRecords).empty(), label, "invalid owner bundle matched");
    check(hasIdViolationKind(oracle::checkDeviceIdLegality(badRecords, oracle::DeviceIdLimits{}),
                             oracle::IdViolationKind::InvalidSlotBoundary),
          label, "invalid slot_boundary_owner escaped G3");
}

void checkOracleNonCanonicalAndUnsignedOwner()
{
    ContractFixture fixture;
    OpBuilder builder(fixture.function.getContext());
    Location loc = builder.getUnknownLoc();
    builder.setInsertionPoint(fixture.function.getBody().front().getTerminator());
    auto src = PipeAttr::get(&fixture.context, PIPE::PIPE_MTE3);
    auto dst = PipeAttr::get(&fixture.context, PIPE::PIPE_MTE2);
    Value c9 = builder.create<arith::ConstantIndexOp>(loc, 9);
    Value c1 = builder.create<arith::ConstantIndexOp>(loc, 1);
    Value cond = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, fixture.function.getArgument(0), c1);
    Value dupIllegal = builder.create<arith::SelectOp>(loc, cond, c9, c9);
    builder.create<SetFlagDynOp>(loc, src, dst, dupIllegal);
    auto records = oracle::extractFromIR(fixture.function);
    check(hasIdViolationKind(oracle::checkDeviceIdLegality(records, oracle::DeviceIdLimits{}),
                             oracle::IdViolationKind::EventIdOutOfRange),
          "oracle non-canonical selector", "duplicate out-of-range dynamic id escaped G3");

    checkDeepSelectDagCap();
    checkBadBoundaryOwner(
        [](MLIRContext* ctx) { return IntegerAttr::get(IntegerType::get(ctx, 64, IntegerType::Unsigned), 0); },
        "oracle ui64 owner");
    checkBadBoundaryOwner(
        [](MLIRContext* ctx) { return IntegerAttr::get(IntegerType::get(ctx, 64, IntegerType::Signed), 0); },
        "oracle si64 owner");
    checkBadBoundaryOwner([](MLIRContext* ctx) { return IntegerAttr::get(IntegerType::get(ctx, 32), 0); },
                          "oracle i32 owner");
    auto makeMaxOwner = [](MLIRContext* ctx) {
        return IntegerAttr::get(IntegerType::get(ctx, 64), std::numeric_limits<int64_t>::max());
    };
    checkBadBoundaryOwner(makeMaxOwner, "oracle int64_max owner");
}

unsigned countEventFlags(func::FuncOp function)
{
    unsigned count = 0;
    function.walk([&](Operation *op) {
        if (isa<SetFlagOp, WaitFlagOp, SetFlagDynOp, WaitFlagDynOp>(op)) {
            ++count;
        }
    });
    return count;
}

void checkCodegenSignature(
    StringRef name, const std::function<void(SyncOperation&, ContractFixture&)>& mutate, unsigned expected = 2)
{
    ContractFixture fixture;
    auto ir = fixture.anchorIR();
    SyncOperation first(SyncOperation::TYPE::SET_EVENT, PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, 0, 0,
                        std::nullopt);
    SyncOperation second(SyncOperation::TYPE::SET_EVENT, PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, 1, 0,
                         std::nullopt);
    for (auto *sync : {&first, &second}) {
        sync->eventIds = {0, 1};
        sync->eventIdNum = sync->slotCount = 2;
        sync->slotSSAExpr = fixture.function.getArgument(0);
        sync->slotBoundaryMasks = SlotEventBoundaryMasks{3, 3};
        ir[0]->pipeBefore.push_back(sync);
    }
    mutate(second, fixture);
    SyncCodegen codegen(ir, fixture.function, SyncAnalysisMode::NORMALSYNC);
    check(succeeded(codegen.Run()), name, "codegen failed");
    check(countEventFlags(fixture.function) == expected, name, "distinct signatures merged");
    check(succeeded(verify(*fixture.module)), name, "codegen emitted invalid IR");
}

void checkCodegenFailure()
{
    ContractFixture fixture;
    auto ir = fixture.anchorIR();
    auto lateAnchor = std::make_unique<CompoundInstanceElement>(
        1, SmallVector<const BaseMemInfo*>{}, SmallVector<const BaseMemInfo*>{}, PipelineType::PIPE_MTE3,
        OperationName("func.return", &fixture.context));
    lateAnchor->elementOp = ir[0]->elementOp;
    ir[0]->elementOp = fixture.constant;
    ir.push_back(std::move(lateAnchor));
    SyncOperation valid(SyncOperation::TYPE::SET_EVENT, PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, 1, 0,
                        std::nullopt);
    valid.eventIds = {2, 3};
    valid.eventIdNum = valid.slotCount = 2;
    valid.slotSSAExpr = fixture.function.getArgument(0);
    ir[0]->pipeBefore.push_back(&valid);
    SyncOperation set(SyncOperation::TYPE::SET_EVENT, PipelineType::PIPE_MTE3, PipelineType::PIPE_MTE2, 0, 1,
                      std::nullopt);
    set.eventIds = {0, 1};
    set.eventIdNum = set.slotCount = 2;
    set.slotSSAExpr = fixture.hiddenSlot;
    ir[1]->pipeBefore.push_back(&set);
    std::string message;
    ScopedDiagnosticHandler handler(&fixture.context, [&](Diagnostic &diagnostic) {
        llvm::raw_string_ostream stream(message);
        diagnostic.print(stream);
        return success();
    });
    SyncCodegen codegen(ir, fixture.function, SyncAnalysisMode::NORMALSYNC);
    check(failed(codegen.Run()), "unavailable slot", "codegen accepted branch-local slot");
    check(message.find("syncIndex 0") != std::string::npos, "unavailable slot", "missing sync diagnostic");
    check(countEventFlags(fixture.function) == 0, "unavailable slot", "flags emitted before validation");
}

void checkSlotWidening(bool dynamicCurrent)
{
    Fixture fixture;
    fixture.ir.clear();
    fixture.operations.clear();
    constexpr unsigned currentWait = 12;
    auto function = fixture.module->lookupSymbol<func::FuncOp>("fixture");
    for (unsigned index = 0; index <= currentWait; ++index) {
        fixture.ir.push_back(std::make_unique<CompoundInstanceElement>(
            index, SmallVector<const BaseMemInfo*>{}, SmallVector<const BaseMemInfo*>{}, PipelineType::PIPE_MTE3,
            OperationName("func.return", &fixture.context)));
        fixture.ir.back()->elementOp = function.getBody().front().getTerminator();
    }
    auto addPair = [&](unsigned setIndex, unsigned waitIndex, int lanes) {
        auto set = std::make_unique<SyncOperation>(SyncOperation::TYPE::SET_EVENT, PipelineType::PIPE_MTE3,
                                                 PipelineType::PIPE_MTE2, fixture.operations.size(), setIndex,
                                                 std::nullopt);
        set->eventIdNum = set->slotCount = lanes;
        set->depRootBuffers = {fixture.root};
        if (lanes > 1) {
            set->slotSSAExpr = fixture.slot;
        }
        auto wait = set->GetMatchSync(waitIndex);
        fixture.ir[setIndex]->pipeAfter.push_back(set.get());
        fixture.ir[waitIndex]->pipeBefore.push_back(wait.get());
        SmallVector<std::unique_ptr<SyncOperation>> pair;
        pair.push_back(std::move(set));
        pair.push_back(std::move(wait));
        fixture.operations.push_back(std::move(pair));
    };
    const unsigned candidates = dynamicCurrent ? kTotalEventIdNum : kTotalEventIdNum / 2;
    for (unsigned index = 0; index < candidates; ++index) {
        addPair(1, index + 4, dynamicCurrent ? 1 : 2);
    }
    addPair(2, currentWait, dynamicCurrent ? 2 : 1);
    SyncEventIdAllocation allocator(fixture.ir, fixture.operations);
    allocator.Allocate();
    check(fixture.wait(candidates)->isBarrierType(), "slot widening", "unsafe widening replaced safe fallback");
    for (unsigned index = 0; index < candidates; ++index) {
        check(fixture.set(index)->GetSyncIRIndex() == 1, "slot widening", "candidate set moved");
    }
}

void checkSlotContracts()
{
    checkSlotAvailability();
    checkSlotDegradation(4);
    checkSlotDegradation(1);
    checkSlotDegradation(2);
    checkStaticProtocolFinalization(false, false);
    checkStaticProtocolFinalization(true, false);
    checkStaticProtocolFinalization(true, true);
    checkH1ReverseBracketing(1, 4, true, false, "lexical forward reverse suppressed degrade");
    checkH1ReverseBracketing(4, 1, false, false, "non-compensating reverse suppressed degrade");
    checkH1ReverseBracketing(4, 3, true, false, "non-bracketing static reverse suppressed degrade");
    checkH1ReverseBracketing(4, 1, true, true, "compensating bracketing static reverse failed to cover");
    checkM1OrderIndependentDegrade(false);
    checkM1OrderIndependentDegrade(true);
    checkM2PartiallyPrimedRelease(false);
    checkM2PartiallyPrimedRelease(true);
    checkM3BracketAndRevert();
    checkStaticPrimeDrainRequiresForwardAck();
    checkFullyPrimedDynamicAndBarrierAck();
    checkOracleSelectorDecoder();
    checkOraclePlacement(false);
    checkOraclePlacement(true);
    checkOracleBoundaryFamily(false);
    checkOracleBoundaryFamily(true);
    checkOracleBoundaryMutations();
    checkUnprimedOracleFamily(false, ForeignOracleKind::STATIC_PAIR, ForeignOracleMap::PARTIAL);
    checkUnprimedOracleFamily(false, ForeignOracleKind::STATIC_REVERSED, ForeignOracleMap::PARTIAL);
    checkUnprimedOracleFamily(false, ForeignOracleKind::DYNAMIC_PAIR, ForeignOracleMap::PARTIAL);
    checkUnprimedOracleFamily(true, ForeignOracleKind::STATIC_PAIR, ForeignOracleMap::PARTIAL);
    checkUnprimedOracleFamily(true, ForeignOracleKind::DYNAMIC_SET, ForeignOracleMap::PARTIAL);
    checkUnprimedOracleFamily(true, ForeignOracleKind::DYNAMIC_WAIT, ForeignOracleMap::PARTIAL);
    checkUnprimedOracleFamily(true, ForeignOracleKind::DYNAMIC_SET, ForeignOracleMap::SAME);
    checkUnprimedOracleFamily(true, ForeignOracleKind::DYNAMIC_WAIT, ForeignOracleMap::SAME);
    checkUnprimedOracleFamily(true, ForeignOracleKind::DYNAMIC_PAIR, ForeignOracleMap::DISJOINT);
    checkSiblingUnprimedFamilies();
    checkFrozenRecordOwnership();
    checkOracleNonCanonicalAndUnsignedOwner();
    checkCodegenFailure();
    checkCodegenSignature(
        "different selectors", [](auto& sync, auto& fixture) { sync.slotSSAExpr = fixture.function.getArgument(1); });
    checkCodegenSignature("mask presence", [](auto& sync, auto&) { sync.slotBoundaryMasks.reset(); });
    checkCodegenSignature("prime mask", [](auto& sync, auto&) { sync.slotBoundaryMasks->prime = 1; });
    checkCodegenSignature("drain mask", [](auto& sync, auto&) { sync.slotBoundaryMasks->drain = 1; });
    checkCodegenSignature("identical signatures", [](auto&, auto&) {}, 1);
    checkSlotWidening(true);
    checkSlotWidening(false);
}

} // namespace

int main()
{
    accept(false, false);
    accept(true, false);
    accept(true, true);
    accept(true, false, 3);
    rejectLifetimeMismatches();
    rejectDependencyMismatches();
    rejectSpecialEventStates();
    rejectAttachmentMismatches();
    rejectUnprovedRotations();
    acceptWithUnrelatedPair(true, false, false);
    acceptWithUnrelatedPair(false, true, false);
    acceptWithUnrelatedPair(false, false, true);
    checkSlotContracts();
    if (failures) {
        llvm::errs() << failures << " failure(s) in " << cases << " slot protocol cases\n";
        return 1;
    }
    llvm::outs() << "PASS: " << cases << " slot protocol cases\n";
    llvm::outs() << "PASS: slot sync contract checks\n";
    return 0;
}
