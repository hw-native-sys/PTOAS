// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

//===- VMIVRegArraySROA.cpp - Scalarize a function-local vreg array --------===//
//
// A function-local array of logical vregs is a *pre-lowering* construct: the
// C++ toolchain produces one only while the array is still a stack object, and
// its own later stages (register promotion) remove it before any vector op is
// materialised.  The IR emitted by this dialect sits after that point -- vector
// operations are already explicit `pto.vmi.*` / `llvm.hivm.*` operations -- so a
// stack array with a runtime-variable element address is a construct that no
// later stage expects: the device backend has no 2048-bit access at a dynamic
// address, on the stack ("Unsupported Inst must be hoisted") or in UB ("Cannot
// select v64f32 ... addrspace 6").  The C++ front end fails on the same
// construct, so this is a property of the target rather than of this dialect.
//
// The supported form is the promoted one: every element access carries a
// compile-time constant index, so the array degenerates into independent SSA
// values.  This pass performs that promotion -- a straight-line scalarization
// over one block -- and reports the constructs it cannot scalarize instead of
// letting them reach the backend.
//
// Because the array disappears here, no later pass has to reason about array
// element layouts: each element is an ordinary vreg value, and layout
// assignment solves it with the same relations it uses for every other value.
//===----------------------------------------------------------------------===//

#include "PTO/IR/PTO.h"
#include "PTO/Transforms/LoopUnrollUtils.h"
#include "PTO/Transforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir {
namespace pto {
#define GEN_PASS_DEF_VMIVREGARRAYSROA
#include "PTO/Transforms/Passes.h.inc"
} // namespace pto
} // namespace mlir

using namespace mlir;
using namespace mlir::pto;

namespace {

/// The literal an index value spells, when it is one.  `pto.constant` carries no
/// ConstantLike trait, so the generic matcher cannot see it; this dialect spells
/// every literal that way.
std::optional<int64_t> readLiteralIndex(Value value)
{
    APInt constant;
    if (matchPattern(value, m_ConstantInt(&constant))) {
        return constant.getSExtValue();
    }
    if (auto ptoConstant = value.getDefiningOp<pto::ConstantOp>()) {
        if (auto intAttr = dyn_cast<IntegerAttr>(ptoConstant.getValue())) {
            return intAttr.getInt();
        }
    }
    return std::nullopt;
}

/// Fold one binary integer operation over two constant operands.  Index
/// arithmetic wraps the way the IR does, so this folds in APInt: a signed
/// overflow (or INT64_MIN / -1) in native int64_t would be undefined behaviour.
std::optional<int64_t> foldBinaryIndex(Operation* op, int64_t lhs, int64_t rhs)
{
    // An index is 64 bits wide, so the bit pattern of the operand is the same
    // whether it is reinterpreted as signed or not.
    APInt left(64, static_cast<uint64_t>(lhs));
    APInt right(64, static_cast<uint64_t>(rhs));
    if (isa<arith::AddIOp>(op) || isa<pto::AddIOp>(op)) {
        return (left + right).getSExtValue();
    }
    if (isa<arith::SubIOp>(op) || isa<pto::SubIOp>(op)) {
        return (left - right).getSExtValue();
    }
    if (isa<arith::MulIOp>(op) || isa<pto::MulIOp>(op)) {
        return (left * right).getSExtValue();
    }
    if (right.isZero()) {
        return std::nullopt;
    }
    if (isa<arith::DivSIOp>(op) || isa<pto::DivIOp>(op)) {
        if (left.isMinSignedValue() && right.isAllOnes()) {
            return std::nullopt;
        }
        return left.sdiv(right).getSExtValue();
    }
    if (isa<arith::RemSIOp>(op) || isa<pto::RemIOp>(op)) {
        return left.srem(right).getSExtValue();
    }
    return std::nullopt;
}

/// The compile-time value of @p value, when it is a constant index.  The
/// arithmetic this dialect emits for an index has no constant folder, so an
/// expression such as `Q - 1 - q` keeps its shape after the loop that defined
/// `q` unrolls; evaluate that shape here, because without it an unrolled loop
/// would still look like a run-time index.
std::optional<int64_t> getConstantIndex(Value value, unsigned depth = 0)
{
    if (auto literal = readLiteralIndex(value)) {
        return literal;
    }
    if (depth >= 8) {
        return std::nullopt;
    }
    Operation* def = value.getDefiningOp();
    if (!def || def->getNumOperands() != 2) {
        return std::nullopt;
    }
    std::optional<int64_t> lhs = getConstantIndex(def->getOperand(0), depth + 1);
    std::optional<int64_t> rhs = getConstantIndex(def->getOperand(1), depth + 1);
    if (!lhs || !rhs) {
        return std::nullopt;
    }
    return foldBinaryIndex(def, *lhs, *rhs);
}

/// Largest array this pass promotes.  Every element becomes one SSA value, so an
/// unchecked length would let a legal but huge array exhaust the compiler.
constexpr int64_t kMaxPromotedElements = 1024;

/// One array element's current SSA value while walking the block.
struct SlotState {
    Value value;
    bool written = false;
};

class VMIVRegArraySROA
    : public mlir::pto::impl::VMIVRegArraySROABase<VMIVRegArraySROA> {
public:
    void runOnOperation() override;
};

/// Diagnose why @p declare cannot be promoted and return failure.
LogicalResult diagnose(DeclareLocalArrayOp declare, const Twine& reason)
{
    declare.emitError() << "function-local vreg array cannot be promoted to SSA values: " << reason;
    return failure();
}

/// Diagnose one access that keeps a dynamic address.
LogicalResult diagnoseDynamicIndex(Operation* access, Value index)
{
    access->emitError()
        << "function-local vreg array index must be a compile-time constant here, but it is "
        << index
        << "; this target has no 2048-bit access at a dynamic address (the C++ toolchain rejects the "
           "same construct). Use a constant index, or unroll the enclosing loop so the index folds";
    return failure();
}

/// The element indices of @p op, or an empty range when it is not an element access.
ValueRange accessIndices(Operation* op)
{
    if (auto store = dyn_cast<LocalArraySetOp>(op)) {
        return store.getIndices();
    }
    if (auto load = dyn_cast<LocalArrayGetOp>(op)) {
        return load.getIndices();
    }
    return {};
}

//===----------------------------------------------------------------------===//
// Folding a run-time index (phase 1)
//===----------------------------------------------------------------------===//

/// Collect the loops that feed a run-time value into @p index.  Every leaf of
/// the expression must be a constant or the induction variable of one of those
/// loops; anything else (a load, a function argument, a value carried across a
/// loop) cannot be folded by unrolling and is left for the diagnostic.
bool collectIndexLoops(Value index, SmallVectorImpl<scf::ForOp>& loops)
{
    SmallVector<Value> worklist{index};
    SmallPtrSet<Value, 16> seen;
    while (!worklist.empty()) {
        Value value = worklist.pop_back_val();
        if (!seen.insert(value).second) {
            continue;
        }
        if (getConstantIndex(value)) {
            continue;
        }
        if (auto blockArg = dyn_cast<BlockArgument>(value)) {
            auto loop = dyn_cast_or_null<scf::ForOp>(blockArg.getOwner()->getParentOp());
            if (!loop || blockArg.getArgNumber() != 0) {
                return false;
            }
            if (llvm::none_of(loops, [&](scf::ForOp other) { return other == loop; })) {
                loops.push_back(loop);
            }
            continue;
        }
        Operation* def = value.getDefiningOp();
        if (!def || def->getNumRegions() != 0 || def->getNumResults() != 1) {
            return false;
        }
        worklist.append(def->getOperands().begin(), def->getOperands().end());
    }
    return true;
}

/// True when @p access reads or writes an element of a rank-1 vreg array, which
/// is the only kind this pass promotes.
bool isVRegArrayAccess(Operation* access)
{
    Value array;
    if (auto store = dyn_cast<LocalArraySetOp>(access)) {
        array = store.getArray();
    } else if (auto load = dyn_cast<LocalArrayGetOp>(access)) {
        array = load.getArray();
    } else {
        return false;
    }
    auto arrayType = dyn_cast<LocalArrayType>(array.getType());
    return arrayType && arrayType.getRank() == 1 && arrayType.hasVRegElement();
}

/// Append the loops that feed a run-time value into an index of @p access.
/// A scalar array is left alone: its stack access is supported by the target, so
/// unrolling its loops would only inflate code that already compiles.
void collectLoopsForAccess(Operation* access, SmallVectorImpl<scf::ForOp>& loops)
{
    if (!isVRegArrayAccess(access)) {
        return;
    }
    for (Value index : accessIndices(access)) {
        if (getConstantIndex(index)) {
            continue;
        }
        SmallVector<scf::ForOp, 4> indexLoops;
        if (!collectIndexLoops(index, indexLoops)) {
            continue;
        }
        loops.append(indexLoops.begin(), indexLoops.end());
    }
}

/// Unroll @p loop when every index it feeds can fold.  A loop with a large or
/// run-time trip count, or with a non-index induction variable, is left in place
/// for the diagnostic; so is a loop that already carries an unroll hint, which
/// `pto-unroll-loops` owns.
bool unrollOneIndexLoop(scf::ForOp loop, int64_t maxAutoUnroll, RewriterBase& rewriter)
{
    if (!loop->getBlock() || loop->hasAttr(pto::kUnrollAttrName) ||
        loop->hasAttr(pto::kUnrollFactorAttrName)) {
        return false;
    }
    if (!loop.getInductionVar().getType().isIndex()) {
        return false;
    }
    pto::materializeConstantBounds(loop, rewriter);
    std::optional<int64_t> tripCount = pto::getStaticTripCount(loop);
    if (!tripCount || *tripCount <= 0) {
        return false;
    }
    if (maxAutoUnroll >= 0 && *tripCount > maxAutoUnroll) {
        return false;
    }
    return succeeded(loopUnrollByFactor(loop, static_cast<uint64_t>(*tripCount)));
}

/// Unroll the first index loop that folds and fold the constant arithmetic the
/// unroll left behind.  Returns true when the function changed, so the caller
/// rescans: the CFG is different now.
FailureOr<bool> unrollFirstIndexLoop(func::FuncOp func, int64_t maxAutoUnroll)
{
    SmallVector<scf::ForOp> loops;
    func.walk([&](Operation* access) { collectLoopsForAccess(access, loops); });
    IRRewriter rewriter(func.getContext());
    for (scf::ForOp loop : loops) {
        if (!unrollOneIndexLoop(loop, maxAutoUnroll, rewriter)) {
            continue;
        }
        RewritePatternSet patterns(func.getContext());
        if (failed(applyPatternsAndFoldGreedily(func, std::move(patterns)))) {
            return failure();
        }
        return true;
    }
    return false;
}

/// Unroll the loops that feed a run-time value into an array element index, so
/// the index folds to a constant.
LogicalResult unrollIndexLoops(func::FuncOp func, int64_t maxAutoUnroll)
{
    bool changed = true;
    while (changed) {
        FailureOr<bool> unrolled = unrollFirstIndexLoop(func, maxAutoUnroll);
        if (failed(unrolled)) {
            return failure();
        }
        changed = *unrolled;
    }
    return success();
}

//===----------------------------------------------------------------------===//
// Promotion (phase 2)
//===----------------------------------------------------------------------===//

/// Check that @p declare can be promoted and return its element count.
LogicalResult verifyArrayDeclare(DeclareLocalArrayOp declare, LocalArrayType arrayType,
                                 int64_t& elementCount)
{
    if (arrayType.getRank() != 1) {
        return diagnose(declare, "only a rank-1 array of vregs is supported");
    }
    elementCount = arrayType.getShape().front();
    if (elementCount <= 0 || elementCount > kMaxPromotedElements) {
        return diagnose(declare, Twine("the array length is ") + Twine(elementCount) +
                                     ", but promotion supports a positive length of at most " +
                                     Twine(kMaxPromotedElements));
    }
    func::FuncOp func = declare->getParentOfType<func::FuncOp>();
    if (!func || !func.getBody().hasOneBlock() ||
        declare->getBlock() != &func.getBody().front()) {
        return diagnose(declare, "the declaration must live in the entry block of a single-block "
                                 "function; a declaration inside a loop is promotable only once "
                                 "that loop unrolls");
    }
    // Every use must be an element access: an array that escapes keeps a real
    // address, which is exactly the construct the backend cannot lower.
    for (Operation* user : declare.getArray().getUsers()) {
        if (!isa<LocalArrayGetOp, LocalArraySetOp>(user)) {
            return diagnose(declare, Twine("it is used by ") + user->getName().getStringRef() +
                                         ", but only element reads and writes keep it promotable");
        }
    }
    return success();
}

/// The constant slot an access denotes, or std::nullopt when the index is not a
/// constant at all.
std::optional<int64_t> constantSlot(ValueRange indices)
{
    if (indices.size() != 1) {
        return std::nullopt;
    }
    return getConstantIndex(indices.front());
}

/// Promote one element access of @p array.  An op that does not touch the array
/// is left alone, which keeps the caller a single straight-line walk.
LogicalResult promoteAccess(Operation* op, Value array, int64_t elementCount,
                            SmallVectorImpl<SlotState>& slots, SmallVectorImpl<Operation*>& toErase)
{
    auto store = dyn_cast<LocalArraySetOp>(op);
    auto load = dyn_cast<LocalArrayGetOp>(op);
    if (!store && !load) {
        return success();
    }
    Value accessed = store ? store.getArray() : load.getArray();
    if (accessed != array) {
        return success();
    }
    ValueRange indices = store ? ValueRange(store.getIndices()) : ValueRange(load.getIndices());
    std::optional<int64_t> slot = constantSlot(indices);
    if (!slot) {
        return diagnoseDynamicIndex(op, indices.front());
    }
    if (*slot < 0 || *slot >= elementCount) {
        return op->emitError() << "function-local vreg array index " << *slot
                               << " is out of range [0, " << elementCount << ")";
    }
    if (store) {
        slots[*slot].value = store.getValue();
        slots[*slot].written = true;
        toErase.push_back(op);
        return success();
    }
    if (!slots[*slot].written) {
        return op->emitError() << "function-local vreg array element " << *slot
                               << " is read before it is written";
    }
    load.getResult().replaceAllUsesWith(slots[*slot].value);
    toErase.push_back(op);
    return success();
}

/// Report why a use kept the array in memory.  An access in another block was not
/// seen by the straight-line walk, so the reason is either its index or that
/// control flow hid it.
LogicalResult diagnoseResidualUse(DeclareLocalArrayOp declare)
{
    for (Operation* user : declare.getArray().getUsers()) {
        ValueRange indices = accessIndices(user);
        if (!indices.empty() && !getConstantIndex(indices.front())) {
            return diagnoseDynamicIndex(user, indices.front());
        }
    }
    if (!declare.getArray().use_empty()) {
        return diagnose(declare, "an element access is not in the declaration's block; a write under "
                                 "control flow is only supported after the block is unrolled");
    }
    return success();
}

/// Scalarize one rank-1 vreg array declared in a single-block function.
LogicalResult sroaOne(DeclareLocalArrayOp declare)
{
    auto arrayType = dyn_cast<LocalArrayType>(declare.getArray().getType());
    if (!arrayType || !arrayType.hasVRegElement()) {
        return success();
    }
    int64_t elementCount = 1;
    if (failed(verifyArrayDeclare(declare, arrayType, elementCount))) {
        return failure();
    }
    SmallVector<SlotState> slots(static_cast<size_t>(elementCount));
    SmallVector<Operation*> toErase;
    for (Operation& op : *declare->getBlock()) {
        if (failed(promoteAccess(&op, declare.getArray(), elementCount, slots, toErase))) {
            return failure();
        }
    }
    for (Operation* op : toErase) {
        op->erase();
    }
    if (failed(diagnoseResidualUse(declare))) {
        return failure();
    }
    declare.erase();
    return success();
}

void VMIVRegArraySROA::runOnOperation()
{
    func::FuncOp func = getOperation();
    // Unroll first.  A declaration inside a loop only becomes promotable after
    // that loop is gone, and collecting the handles before the rewrite would
    // leave them pointing at erased operations.
    if (failed(unrollIndexLoops(func, maxAutoUnroll))) {
        signalPassFailure();
        return;
    }
    SmallVector<DeclareLocalArrayOp> declares;
    func.walk([&](DeclareLocalArrayOp declare) {
        if (auto arrayType = dyn_cast<LocalArrayType>(declare.getArray().getType());
            arrayType && arrayType.hasVRegElement()) {
            declares.push_back(declare);
        }
    });
    for (DeclareLocalArrayOp declare : declares) {
        if (failed(sroaOne(declare))) {
            signalPassFailure();
            return;
        }
    }
}

} // namespace

std::unique_ptr<Pass> mlir::pto::createVMIVRegArraySROAPass()
{
    return std::make_unique<VMIVRegArraySROA>();
}
