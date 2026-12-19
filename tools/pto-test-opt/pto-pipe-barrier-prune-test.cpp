// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "PTO/Transforms/InsertSync/RemoveRedundantSync.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
using namespace mlir::pto;

namespace {

enum class Case {
    Covered,
    RetainedBarrierCovers,
    MissingReturn,
    InterveningProducer,
    BackEdge,
    Tail,
    Slot,
    TailCannotCover,
    CarriedEdge,
};

bool run(Case kind, StringRef name, bool enabled)
{
    MLIRContext context;
    context.loadDialect<arith::ArithDialect, func::FuncDialect>();
    auto module = parseSourceString<ModuleOp>(
        R"mlir(
        module {
          func.func @fixture(%slot: index) {
            %p = arith.constant 0 : index
            %q = arith.constant 1 : index
            %r = arith.constant 2 : index
            %s = arith.constant 3 : index
            return
          }
        }
    )mlir",
        &context);
    if (!module) {
        return false;
    }
    auto fixture = module->lookupSymbol<func::FuncOp>("fixture");
    SyncIRs ir;
    SyncOperations sync;
    constexpr unsigned kProducerIdx = 0;
    constexpr unsigned kMidIdx = 1;
    constexpr unsigned kInterveningIdx = 2;
    constexpr unsigned kConsumerIdx = 3;
    auto p = PipelineType::PIPE_MTE1;
    auto q = PipelineType::PIPE_MTE2;
    for (auto& op : fixture.getBody().front().without_terminator()) {
        unsigned i = static_cast<unsigned>(ir.size());
        auto pipe =
            (i == kProducerIdx || i == kConsumerIdx || (i == kInterveningIdx && kind == Case::InterveningProducer)) ?
                p :
                q;
        auto compound = std::make_unique<CompoundInstanceElement>(
            i, SmallVector<const BaseMemInfo*>{}, SmallVector<const BaseMemInfo*>{}, pipe, op.getName());
        compound->elementOp = &op;
        ir.push_back(std::move(compound));
    }

    auto edge = [&](unsigned from, unsigned to, PipelineType src, PipelineType dst,
                    std::optional<int> forEnd = std::nullopt) {
        const auto key = static_cast<unsigned>(sync.size());
        auto set = std::make_unique<SyncOperation>(SyncOperation::TYPE::SET_EVENT, src, dst, key, from, forEnd);
        if (kind == Case::Slot && from == kProducerIdx) {
            set->eventIdNum = 2;
            set->slotCount = 2;
            set->slotSSAExpr = fixture.getArgument(0);
        }
        auto wait = set->GetMatchSync(to);
        ir[from]->pipeAfter.push_back(set.get());
        ir[to]->pipeBefore.push_back(wait.get());
        SmallVector<std::unique_ptr<SyncOperation>> pair;
        pair.push_back(std::move(set));
        pair.push_back(std::move(wait));
        sync.push_back(std::move(pair));
    };

    if (kind == Case::RetainedBarrierCovers || kind == Case::TailCannotCover) {
        auto full = std::make_unique<SyncOperation>(
            SyncOperation::TYPE::PIPE_BARRIER, PipelineType::PIPE_ALL, PipelineType::PIPE_ALL,
            static_cast<unsigned>(sync.size()), kMidIdx, std::nullopt);
        if (kind == Case::TailCannotCover) {
            full->MarkAutoSyncTailBarrier();
        }
        ir[kMidIdx]->pipeBefore.push_back(full.get());
        SmallVector<std::unique_ptr<SyncOperation>> group;
        group.push_back(std::move(full));
        sync.push_back(std::move(group));
    } else {
        std::optional<int> carriedForEnd;
        if (kind == Case::CarriedEdge) {
            carriedForEnd = static_cast<int>(kConsumerIdx);
        }
        edge(kProducerIdx, kMidIdx, p, q, carriedForEnd);
        if (kind != Case::MissingReturn) {
            edge(kMidIdx, kConsumerIdx, q, p);
        }
    }

    std::optional<int> backEdge;
    if (kind == Case::BackEdge) {
        backEdge = static_cast<int>(kConsumerIdx);
    }
    auto barrier = std::make_unique<SyncOperation>(
        SyncOperation::TYPE::PIPE_BARRIER, p, p, static_cast<unsigned>(sync.size()), kConsumerIdx, backEdge);
    if (kind == Case::Tail) {
        barrier->MarkAutoSyncTailBarrier();
    }
    barrier->SetDepSyncIRIndex(kProducerIdx);
    auto* raw = barrier.get();
    ir[kConsumerIdx]->pipeBefore.push_back(raw);
    SmallVector<std::unique_ptr<SyncOperation>> group;
    group.push_back(std::move(barrier));
    sync.push_back(std::move(group));

    RemoveRedundantSync(ir, sync).Run();
    const bool expectedRemoved = (kind == Case::Covered || kind == Case::RetainedBarrierCovers) && enabled;
    if (raw->uselessSync != expectedRemoved ||
        llvm::is_contained(ir[kConsumerIdx]->pipeBefore, raw) == expectedRemoved) {
        llvm::errs() << "unexpected barrier result for " << name << "\n";
        return false;
    }
    llvm::outs() << name << (expectedRemoved ? " removed\n" : " kept\n");
    return true;
}

} // namespace

int main()
{
    const bool enabled = llvm::sys::Process::GetEnv("PTOAS_SYNC_PRUNE_PIPE_BARRIERS").value_or("0") == "1";
    const bool ok =
        run(Case::Covered, "round trip", enabled) && run(Case::RetainedBarrierCovers, "retained barrier", enabled) &&
        run(Case::MissingReturn, "one way", enabled) &&
        run(Case::InterveningProducer, "intervening producer", enabled) && run(Case::BackEdge, "back edge", enabled) &&
        run(Case::Tail, "tail", enabled) && run(Case::Slot, "slot-scoped", enabled) &&
        run(Case::TailCannotCover, "tail barrier cover", enabled) && run(Case::CarriedEdge, "carried edge", enabled);
    return ok ? 0 : 1;
}
