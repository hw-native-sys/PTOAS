// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Propagate matching C++ tile roles without mutating IR.
#include "PTO/Analysis/TCore/TCoreTileRoleAnalysis.h"
#include "PTO/IR/TCore/TCoreDialect.h"
#include "PTO/IR/TCore/TCoreMatrix.h"
#include "llvm/ADT/TypeSwitch.h"

namespace mlir::pto::tcore {

LogicalResult TCoreTileRoleAnalysis::require(Value value, TileRole role, Operation* origin)
{
    SmallVector<Value> pending{value};
    while (!pending.empty()) {
        Value current = pending.pop_back_val();
        auto [entry, inserted] = requirements.try_emplace(current, Requirement{role, origin});
        if (!inserted) {
            if (entry->second.role == role) {
                continue;
            }
            auto diagnostic = origin->emitError("conflicting TCore C++ tile roles for the same allocation");
            diagnostic.attachNote(entry->second.origin->getLoc()) << "previous role required here";
            return failure();
        }
        if (auto finish = current.getDefiningOp<WriterFinishOp>()) {
            pending.push_back(finish.getWriter());
        }
        for (Operation* user : current.getUsers()) {
            if (auto finish = dyn_cast<WriterFinishOp>(user)) {
                pending.push_back(finish.getTile());
            }
            if (isa<TMovOp>(user)) {
                // Local moves and Shared publications require matching Local C++ types.
                pending.append(user->operand_begin(), user->operand_end());
            }
        }
    }
    return success();
}

LogicalResult TCoreTileRoleAnalysis::run(ModuleOp module)
{
    requirements.clear();
    WalkResult result = module.walk([&](Operation* op) {
        if (isMatrixOp(op)) {
            auto matrix = getMatrixOperands(op);
            if (failed(require(matrix.lhs, TileRole::Left, op))) {
                return WalkResult::interrupt();
            }
            return failed(require(matrix.rhs, TileRole::Right, op)) ? WalkResult::interrupt() : WalkResult::advance();
        }
        return llvm::TypeSwitch<Operation*, WalkResult>(op)
            .Case<TCIOp>([&](auto sequence) {
                return failed(require(sequence.getDst(), TileRole::Vec, op)) ? WalkResult::interrupt() :
                                                                               WalkResult::advance();
            })
            .Case<GMovOp>([&](GMovOp move) {
                if (failed(require(move.getSrc(), TileRole::Vec, op))) {
                    return WalkResult::interrupt();
                }
                return failed(require(move.getDst(), TileRole::Vec, op)) ? WalkResult::interrupt() :
                                                                          WalkResult::advance();
            })
            .Default([](Operation*) { return WalkResult::advance(); });
    });
    return failure(result.wasInterrupted());
}

LogicalResult TCoreTileRoleAnalysis::verify(ModuleOp module)
{
    if (failed(verifyModule(module))) {
        return failure();
    }
    return run(module);
}

TileRole TCoreTileRoleAnalysis::getRole(Value value) const
{
    auto found = requirements.find(value);
    return found == requirements.end() ? TileRole::Vec : found->second.role;
}

} // namespace mlir::pto::tcore
