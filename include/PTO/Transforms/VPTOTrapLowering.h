// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

//===- VPTOTrapLowering.h - Shared pto.trap/pto.assert lowering -----------===//
//===----------------------------------------------------------------------===//
//
// Traps are context-sensitive in the VPTO CANN 900 emitter:
//   * scalar code calls the scalar AICore intrinsic llvm.hivm.TRAP;
//   * SIMT code lowers to the same GM byte store that CANN's
//     __asc_simt_vf::__trap() helper produces, because Bisheng crashes when
//     llvm.hivm.TRAP appears inside a simt_entry function.
//
// pto.trap and pto.assert both route through emitTrap so their context
// selection stays identical. The SIMT sequence is emitted directly as LLVM
// dialect rather than as a string-named intrinsic.
//
//===----------------------------------------------------------------------===//

#ifndef PTO_TRANSFORMS_VPTOTRAPLOWERING_H
#define PTO_TRANSFORMS_VPTOTRAPLOWERING_H

#include "PTO/IR/PTO.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir::pto {

inline bool isInsideSimtScope(Operation* op)
{
    auto funcOp = op->getParentOfType<func::FuncOp>();
    return (funcOp && funcOp->hasAttr(pto::kPTOSimtEntryAttrName)) || op->getParentOfType<pto::SectionSimtOp>();
}

template <typename LoweringState>
LogicalResult emitSimtTrap(Operation* op, ConversionPatternRewriter& rewriter, LoweringState&)
{
    if (!isTargetArchA5(op)) {
        return op->emitError("SIMT trap lowering is unsupported for non-A5 target architectures");
    }

    // CANN's __asc_simt_vf::__trap() writes one zero byte to GM address -1.
    // Emission is kept in LLVM dialect so the store lowers to the SIMT GM
    // store sequence without naming a target intrinsic.
    constexpr int64_t kTrapAddress = -1;
    constexpr int8_t kTrapStoreValue = 0;
    constexpr unsigned kTrapStoreAlignment = 1;

    MLIRContext* context = rewriter.getContext();
    Location loc = op->getLoc();
    Type gmPtrType = LLVM::LLVMPointerType::get(context, static_cast<unsigned>(pto::AddressSpace::GM));
    Value allOnes =
        rewriter.create<LLVM::ConstantOp>(loc, rewriter.getI64Type(), rewriter.getI64IntegerAttr(kTrapAddress));
    Value trapPtr = rewriter.create<LLVM::IntToPtrOp>(loc, gmPtrType, allOnes);
    Value zero =
        rewriter.create<LLVM::ConstantOp>(loc, rewriter.getI8Type(), rewriter.getI8IntegerAttr(kTrapStoreValue));
    rewriter.create<LLVM::StoreOp>(loc, zero, trapPtr, kTrapStoreAlignment);
    return success();
}

template <typename LoweringState>
LogicalResult emitTrap(Operation* op, ConversionPatternRewriter& rewriter, LoweringState& state)
{
    if (isInsideSimtScope(op)) {
        return emitSimtTrap(op, rewriter, state);
    }

    constexpr StringLiteral calleeName = "llvm.hivm.TRAP";
    rewriter.create<func::CallOp>(op->getLoc(), calleeName, TypeRange{}, ValueRange{});
    state.plannedDecls.push_back({calleeName.str(), rewriter.getFunctionType({}, {})});
    return success();
}

template <typename LoweringState>
class LowerTrapOpPattern final : public OpConversionPattern<pto::TrapOp> {
public:
    explicit LowerTrapOpPattern(const TypeConverter& typeConverter, MLIRContext* context, LoweringState& state)
        : OpConversionPattern<pto::TrapOp>(typeConverter, context), state(state)
    {}

    LogicalResult matchAndRewrite(
        pto::TrapOp op, pto::TrapOp::Adaptor, ConversionPatternRewriter& rewriter) const override
    {
        if (failed(emitTrap(op.getOperation(), rewriter, state))) {
            return failure();
        }
        rewriter.eraseOp(op);
        return success();
    }

private:
    LoweringState& state;
};

template <typename LoweringState>
class LowerAssertOpPattern final : public OpConversionPattern<pto::AssertOp> {
public:
    explicit LowerAssertOpPattern(const TypeConverter& typeConverter, MLIRContext* context, LoweringState& state)
        : OpConversionPattern<pto::AssertOp>(typeConverter, context), state(state)
    {}

    LogicalResult matchAndRewrite(
        pto::AssertOp op, pto::AssertOp::Adaptor adaptor, ConversionPatternRewriter& rewriter) const override
    {
        Location loc = op.getLoc();
        Value trueVal = rewriter.create<arith::ConstantOp>(loc, rewriter.getI1Type(), rewriter.getBoolAttr(true));
        Value failedCond = rewriter.create<arith::XOrIOp>(loc, adaptor.getCondition(), trueVal);
        auto ifOp = rewriter.create<scf::IfOp>(loc, failedCond, false);
        {
            OpBuilder::InsertionGuard guard(rewriter);
            rewriter.setInsertionPointToStart(ifOp.thenBlock());
            if (failed(emitTrap(op.getOperation(), rewriter, state))) {
                return failure();
            }
        }
        rewriter.eraseOp(op);
        return success();
    }

private:
    LoweringState& state;
};

} // namespace mlir::pto

#endif // PTO_TRANSFORMS_VPTOTRAPLOWERING_H
