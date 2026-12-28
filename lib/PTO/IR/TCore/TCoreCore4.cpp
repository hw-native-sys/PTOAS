// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "PTO/IR/TCore/TCoreDialect.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseSet.h"
#include <array>
#include <optional>

namespace mlir::pto::tcore {
namespace {
constexpr unsigned kParticipants = 4;
constexpr unsigned kFirstPe = 8;
constexpr unsigned kAllPes = 15;
constexpr int64_t kCellBytes = 128;

struct SharedCoverage {
    llvm::BitVector cells;
    unsigned mask = 0;
    unsigned closed = 0;
    uint64_t submittedCells = 0;
    unsigned started = 0;
    bool hasFirst = false;
    bool hasLast = false;
    llvm::DenseSet<Value> dynamicOffsets;
};

static std::optional<int64_t> regularOffset(Operation* descriptor)
{
    llvm::APInt literal;
    if (matchPattern(descriptor->getOperand(1), m_ConstantInt(&literal))) {
        return literal.getSExtValue();
    }
    return std::nullopt;
}

static StringRef regularStage(Operation* descriptor)
{
    if (isa<WriterFirstOp>(descriptor)) {
        return "first";
    }
    if (isa<WriterMiddleOp>(descriptor)) {
        return "middle";
    }
    return isa<WriterLastOp>(descriptor) ? "last" : "single";
}

static LogicalResult submitCells(Operation& consumer, SharedCoverage& coverage, std::optional<int64_t> offset,
                                 int64_t length)
{
    coverage.submittedCells += length;
    if (!offset) {
        return success();
    }
    int64_t begin = *offset;
    int64_t capacity = coverage.cells.size();
    if (begin < 0 || length > capacity || begin > capacity - length) {
        return consumer.emitOpError("Core4 writer CELL interval exceeds its parent");
    }
    if (0 <= coverage.cells.find_first_in(begin, begin + length)) {
        return consumer.emitOpError("overlapping Core4 writer CELL ranges");
    }
    coverage.cells.set(begin, begin + length);
    return success();
}

static LogicalResult submitGeneration(Operation& consumer, Value view, SharedCoverage& coverage)
{
    auto* descriptor = view.getDefiningOp();
    auto core4 = dyn_cast<WriterCore4Op>(descriptor);
    auto attr = consumer.getAttrOfType<IntegerAttr>("pe_mask");
    auto mask = attr ? static_cast<unsigned>(attr.getInt()) : kAllPes;
    // A disabled transfer does not consume a writer descriptor in the SDK.
    bool maskChanged = coverage.mask && mask != coverage.mask;
    if (!mask || maskChanged || (coverage.closed & mask)) {
        return consumer.emitOpError("Core4 writer requires a stable active mask and open participants");
    }
    coverage.mask = mask;
    coverage.started |= mask;
    int64_t length = getTileCapacity(getTileType(view.getType())) / kCellBytes;
    bool dynamic = !core4 && !regularOffset(descriptor);
    if (dynamic && !coverage.dynamicOffsets.insert(descriptor->getOperand(1)).second) {
        return consumer.emitOpError("reused dynamic CELL offset overlaps a previous Core4 writer submission");
    }
    for (unsigned pe = 0; pe < kParticipants; ++pe) {
        unsigned bit = kFirstPe >> pe;
        if (!(mask & bit)) {
            continue;
        }
        auto stage = core4 ? cast<StringAttr>(core4.getStages()[pe]).getValue() : regularStage(descriptor);
        auto offset = core4 ? std::optional<int64_t>(core4.getCellOffsets()[pe]) : regularOffset(descriptor);
        if (failed(submitCells(consumer, coverage, offset, length))) {
            return failure();
        }
        coverage.hasFirst |= stage == "first" || stage == "single";
        if (stage == "last" || stage == "single") {
            coverage.hasLast = true;
            coverage.closed |= bit;
        }
    }
    return success();
}
} // namespace

bool usesCore4Writer(Value writer)
{
    return llvm::any_of(writer.getUsers(), [](Operation* user) { return isa<WriterCore4Op>(user); });
}

LogicalResult verifyCore4WriterState(TileWriterOp create)
{
    auto writer = create.getWriter();
    SharedCoverage coverage;
    auto parent = getTileType(writer.getType().getParent());
    coverage.cells.resize(getTileCapacity(parent) / kCellBytes);
    for (Operation* op = create->getNextNode(); op; op = op->getNextNode()) {
        if (auto finish = dyn_cast<WriterFinishOp>(op)) {
            if (writer != finish.getWriter()) {
                continue;
            }
            bool complete = coverage.hasFirst && coverage.hasLast && coverage.started == coverage.mask;
            bool missing = coverage.dynamicOffsets.empty() && !coverage.cells.all();
            if (!complete || missing || coverage.submittedCells != coverage.cells.size()) {
                return finish.emitOpError("incomplete Core4 Shared generation at finish");
            }
            return success();
        }
        for (Value value : op->getOperands()) {
            bool matches = isa<WriteViewType>(value.getType()) && value.getDefiningOp()->getOperand(0) == writer;
            if (matches && failed(submitGeneration(*op, value, coverage))) {
                return failure();
            }
        }
    }
    return create.emitOpError("Core4 Shared generation requires writer_finish");
}
} // namespace mlir::pto::tcore
