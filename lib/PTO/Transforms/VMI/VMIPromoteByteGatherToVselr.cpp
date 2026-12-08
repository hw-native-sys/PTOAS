// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

//===- VMIPromoteByteGatherToVselr.cpp - Byte LUT gather promotion -------===//
//
// Converts full-width A5 byte-table lookups with ui8 indices from a widening
// gather sequence to a vector table load and register select.
//
//===----------------------------------------------------------------------===//

#include "PTO/Analysis/PTOAddressAnalysis.h"
#include "PTO/IR/PTO.h"
#include "PTO/IR/VMIUtils.h"
#include "PTO/Transforms/Passes.h"
#include "PTO/Transforms/VMIPATPatterns.h"
#include "VMIIndexUtils.h"
#include "VMIStride2Access.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"

#include <optional>

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::pto {
#define GEN_PASS_DEF_VMIPROMOTEBYTEGATHERTOVSELR
#include "PTO/Transforms/Passes.h.inc"
} // namespace mlir::pto

using namespace mlir;
using namespace mlir::pto;

namespace {

constexpr unsigned kTableLanes = 256;
constexpr int64_t kTableBytes = kTableLanes;

struct ByteGatherMatch {
    VMICvtOp widenIndices;
    VMICvtOp narrowResult;
    VMIVRegType resultType;
};

std::optional<ByteGatherMatch> matchByteGather(VMIVgatherOp gather)
{
    auto pointer = dyn_cast<PtrType>(gather.getSource().getType());
    auto gatherType = cast<VMIVRegType>(gather.getResult().getType());
    auto offsetsType = cast<VMIVRegType>(gather.getOffsets().getType());
    bool supportedGatherShape = pointer && pointer.getElementType().isUnsignedInteger(8) &&
                                gatherType.getElementCount() == kTableLanes &&
                                gatherType.getElementType().isUnsignedInteger(16) && !gatherType.getLayoutAttr() &&
                                offsetsType.getElementType().isUnsignedInteger(16) && gather.getResult().hasOneUse() &&
                                isVMIPATAllActiveMask(gather.getMask());
    if (!supportedGatherShape) {
        return std::nullopt;
    }

    auto widen = gather.getOffsets().getDefiningOp<VMICvtOp>();
    auto narrow = dyn_cast<VMICvtOp>(*gather.getResult().getUsers().begin());
    bool hasExpectedConversions = widen && !widen.getMask() && !widen.getRounding() && !widen.getSaturate() &&
                                  !widen.getPmode() && narrow && !narrow.getMask() && !narrow.getRounding() &&
                                  narrow.getSaturate().value_or("") == "NOSAT" && !narrow.getPmode();
    if (!hasExpectedConversions) {
        return std::nullopt;
    }
    auto indexType = cast<VMIVRegType>(widen.getSource().getType());
    auto resultType = cast<VMIVRegType>(narrow.getResult().getType());
    bool hasCompatibleVectorTypes = indexType.getElementCount() == kTableLanes && !indexType.getLayoutAttr() &&
                                    indexType.getElementType().isUnsignedInteger(8) && !resultType.getLayoutAttr() &&
                                    resultType.getElementCount() == kTableLanes &&
                                    resultType.getElementType() == pointer.getElementType();
    if (!hasCompatibleVectorTypes || !isUBRangeInBounds(gather.getSource(), 0, kTableBytes, gather)) {
        return std::nullopt;
    }

    return ByteGatherMatch{widen, narrow, resultType};
}

bool loopDoesNotModifyTable(scf::ForOp loop, Value table)
{
    WalkResult result = loop.getBody()->walk<WalkOrder::PreOrder>([&](Operation* op) {
        bool hasRecursiveMemoryEffects =
            op->hasTrait<OpTrait::HasRecursiveMemoryEffects>() && !isa<MemoryEffectOpInterface>(op);
        if (hasRecursiveMemoryEffects) {
            return WalkResult::advance();
        }
        constexpr bool includeReads = false;
        bool mayWriteTable = mayAccessUBRange(op, table, 0, kTableBytes, includeReads);
        if (mayWriteTable) {
            return WalkResult::interrupt();
        }
        return WalkResult::advance();
    });
    return !result.wasInterrupted();
}

// Collect only the table's pointer calculations and constants, operands first.
bool collectTableAddressOps(Value value, scf::ForOp loop, llvm::SmallSetVector<Operation*, 4>& addressOps)
{
    if (loop.isDefinedOutsideOfLoop(value)) {
        return true;
    }
    Operation* definition = value.getDefiningOp();
    if (!definition || definition->getBlock() != loop.getBody() ||
        !isa<AddPtrOp, CastPtrOp, arith::ConstantOp, pto::ConstantOp>(definition)) {
        return false;
    }
    if (addressOps.contains(definition)) {
        return true;
    }
    if (!llvm::all_of(definition->getOperands(), [&](Value operand) {
            return collectTableAddressOps(operand, loop, addressOps);
        })) {
        return false;
    }
    addressOps.insert(definition);
    return true;
}

Operation* getTableLoadInsertionPoint(VMIVgatherOp gather)
{
    Operation* insertionPoint = gather;
    Value table = gather.getSource();
    // Only cross loops that execute the original load unconditionally.
    while (auto loop = dyn_cast<scf::ForOp>(insertionPoint->getParentOp())) {
        auto lower = getConstantIndexValue(loop.getLowerBound());
        auto upper = getConstantIndexValue(loop.getUpperBound());
        auto step = getConstantIndexValue(loop.getStep());
        bool hasNonemptyStaticRange = lower && upper && step && *step > 0 && *lower < *upper;
        llvm::SmallSetVector<Operation*, 4> addressOps;
        if (!hasNonemptyStaticRange || !collectTableAddressOps(table, loop, addressOps) ||
            !loopDoesNotModifyTable(loop, table)) {
            break;
        }
        for (Operation* op : addressOps) {
            loop.moveOutOfLoop(op);
        }
        insertionPoint = loop;
    }
    return insertionPoint;
}

void promoteByteGather(VMIVgatherOp gather, ByteGatherMatch match)
{
    OpBuilder loadBuilder(gather);
    Location loc = gather.getLoc();
    auto zeroOffset = loadBuilder.create<arith::ConstantIndexOp>(loc, 0);
    // Unaligned vloads can read a rounded stream footprint.
    constexpr bool assumeABIAlignment = false;
    bool tableIsAligned = isKnownAddressAligned(
        gather.getSource(), zeroOffset, match.resultType.getElementType(), kVMIVCGBlockBytes, assumeABIAlignment);
    if (!tableIsAligned) {
        zeroOffset.erase();
        return;
    }
    Operation* insertionPoint = getTableLoadInsertionPoint(gather);
    if (insertionPoint != gather.getOperation()) {
        zeroOffset->moveBefore(insertionPoint);
        loadBuilder.setInsertionPoint(insertionPoint);
    }
    Value table = loadBuilder.create<VMIvLoadOp>(
        loc, match.resultType, gather.getSource(), zeroOffset, Value(), Value(), IntegerAttr(), StringAttr());

    OpBuilder selectBuilder(gather);
    Value selected =
        selectBuilder.create<VMIVselrOp>(loc, match.resultType, table, match.widenIndices.getSource()).getResult();
    match.narrowResult.getResult().replaceAllUsesWith(selected);
    match.narrowResult.erase();
    gather.erase();
    if (match.widenIndices.getResult().use_empty()) {
        match.widenIndices.erase();
    }
}

struct VMIPromoteByteGatherToVselrPass : pto::impl::VMIPromoteByteGatherToVselrBase<VMIPromoteByteGatherToVselrPass> {
    void runOnOperation() override
    {
        bool isA5Target = getTargetArch(getOperation()) == PTOArch::A5;
        if (!isA5Target) {
            return;
        }

        SmallVector<VMIVgatherOp> gathers;
        getOperation().walk([&](VMIVgatherOp gather) { gathers.push_back(gather); });
        for (VMIVgatherOp gather : gathers) {
            if (auto match = matchByteGather(gather)) {
                promoteByteGather(gather, *match);
            }
        }
    }
};

} // namespace

std::unique_ptr<Pass> mlir::pto::createVMIPromoteByteGatherToVselrPass()
{
    return std::make_unique<VMIPromoteByteGatherToVselrPass>();
}
