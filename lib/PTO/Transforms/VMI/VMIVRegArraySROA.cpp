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
// values.  This pass performs that promotion through the structured regions
// that contain the accesses (`scf.for`, `pto.vecscope`) and reports the
// constructs it cannot scalarize instead of letting them reach the backend.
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
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"

#include <algorithm>
#include <limits>
#include <string>
#include <utility>

namespace mlir {
namespace pto {
#define GEN_PASS_DEF_VMIVREGARRAYSROA
#include "PTO/Transforms/Passes.h.inc"
} // namespace pto
} // namespace mlir

using namespace mlir;
using namespace mlir::pto;

namespace {

/// The index an integer attribute spells, or `std::nullopt` when its type cannot
/// be an element index or its literal is wider than the 64-bit index.
std::optional<int64_t> indexFromAttr(IntegerAttr attr)
{
    if (!attr) {
        return std::nullopt;
    }
    // `IntegerAttr::getInt` asserts on a non-signless type, and an element index
    // is either `index` or a signless integer.
    if (!attr.getType().isIndex() && !attr.getType().isSignlessInteger()) {
        return std::nullopt;
    }
    if (attr.getValue().getBitWidth() > 64) {
        return std::nullopt;
    }
    return attr.getValue().getSExtValue();
}

/// The literal an index value spells, when it is one.  `pto.constant` carries no
/// ConstantLike trait, so the generic matcher cannot see it; this dialect spells
/// every literal that way.
std::optional<int64_t> readLiteralIndex(Value value)
{
    Attribute constant;
    if (matchPattern(value, m_Constant(&constant))) {
        return indexFromAttr(dyn_cast<IntegerAttr>(constant));
    }
    auto ptoConstant = value.getDefiningOp<pto::ConstantOp>();
    if (!ptoConstant) {
        return std::nullopt;
    }
    return indexFromAttr(dyn_cast<IntegerAttr>(ptoConstant.getValue()));
}

/// True when @p op is one of the binary integer operations the index folder
/// evaluates.  Checked before recursing, so the operand of an unrelated
/// two-operand operation is never evaluated as an index expression.
bool isFoldableIndexOp(Operation* op)
{
    return isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::DivSIOp, arith::DivUIOp,
               arith::RemSIOp, arith::RemUIOp, arith::FloorDivSIOp, arith::CeilDivSIOp,
               arith::CeilDivUIOp, pto::AddIOp, pto::SubIOp, pto::MulIOp, pto::DivIOp,
               pto::RemIOp, pto::FloorDivOp, pto::CeilDivOp>(op);
}

/// Whether @p op is a division or remainder this folder evaluates as unsigned;
/// `std::nullopt` for every other operation.  `arith` spells the two semantics
/// with separate operations, while the PTO generic form carries `signedness`.
std::optional<bool> isUnsignedDivision(Operation* op)
{
    if (auto div = dyn_cast<pto::DivIOp>(op)) {
        return div.getSignedness().getValue() == pto::Signedness::Unsigned;
    }
    if (auto rem = dyn_cast<pto::RemIOp>(op)) {
        return rem.getSignedness().getValue() == pto::Signedness::Unsigned;
    }
    if (auto floor = dyn_cast<pto::FloorDivOp>(op)) {
        return floor.getSignedness().getValue() == pto::Signedness::Unsigned;
    }
    if (auto ceil = dyn_cast<pto::CeilDivOp>(op)) {
        return ceil.getSignedness().getValue() == pto::Signedness::Unsigned;
    }
    if (isa<arith::DivUIOp, arith::RemUIOp, arith::CeilDivUIOp>(op)) {
        return true;
    }
    if (isa<arith::DivSIOp, arith::RemSIOp, arith::FloorDivSIOp, arith::CeilDivSIOp>(op)) {
        return false;
    }
    return std::nullopt;
}

/// Fold a signed division, remainder, floor division or ceiling division.
/// `INT64_MIN / -1` (and the matching remainder) is undefined in the IR, so it is
/// left unfolded instead of naming a slot the source never designates.
std::optional<int64_t> foldSignedDivision(Operation* op, const APInt& left, const APInt& right)
{
    if (left.isMinSignedValue() && right.isAllOnes()) {
        return std::nullopt;
    }
    if (isa<pto::DivIOp, arith::DivSIOp>(op)) {
        return left.sdiv(right).getSExtValue();
    }
    if (isa<pto::RemIOp, arith::RemSIOp>(op)) {
        return left.srem(right).getSExtValue();
    }
    APInt quotient = left.sdiv(right);
    APInt remainder = left.srem(right);
    if (remainder.isZero()) {
        return quotient.getSExtValue();
    }
    // Truncating division rounds toward zero, so the remainder carries the sign
    // of the dividend.  Floor rounds down, ceiling rounds up.
    const bool sameSign = remainder.isNegative() == right.isNegative();
    if (isa<pto::FloorDivOp, arith::FloorDivSIOp>(op)) {
        return (sameSign ? quotient : quotient - 1).getSExtValue();
    }
    return (sameSign ? quotient + 1 : quotient).getSExtValue();
}

/// Fold an unsigned division, remainder or ceiling division.  Unsigned floor
/// division is the truncating quotient; ceiling division adds one when the
/// remainder is non-zero.
std::optional<int64_t> foldUnsignedDivision(Operation* op, const APInt& left, const APInt& right)
{
    if (isa<pto::DivIOp, pto::FloorDivOp, arith::DivUIOp>(op)) {
        return left.udiv(right).getSExtValue();
    }
    if (isa<pto::RemIOp, arith::RemUIOp>(op)) {
        return left.urem(right).getSExtValue();
    }
    APInt quotient = left.udiv(right);
    if (!left.urem(right).isZero()) {
        quotient += 1;
    }
    return quotient.getSExtValue();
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
    if (isa<arith::AddIOp, pto::AddIOp>(op)) {
        return (left + right).getSExtValue();
    }
    if (isa<arith::SubIOp, pto::SubIOp>(op)) {
        return (left - right).getSExtValue();
    }
    if (isa<arith::MulIOp, pto::MulIOp>(op)) {
        return (left * right).getSExtValue();
    }
    if (right.isZero()) {
        return std::nullopt;
    }
    // Division and remainder are the only folded operations whose value depends
    // on signedness.  Reading the wrong semantics silently names another slot:
    // `UINT64_MAX / (UINT64_MAX - 1)` is 1 while `-1 / -2` is 0, and both slots
    // are inside the array, so no range check can notice the substitution.
    std::optional<bool> unsignedDivision = isUnsignedDivision(op);
    if (!unsignedDivision) {
        return std::nullopt;
    }
    return *unsignedDivision ? foldUnsignedDivision(op, left, right)
                             : foldSignedDivision(op, left, right);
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
    // Only an operation this folder evaluates is walked into, and only when its
    // result is an index: recursing first and rejecting afterwards would still
    // evaluate unrelated operands, whose constants may be wider than an index.
    if (!def || def->getNumOperands() != 2 || !isFoldableIndexOp(def) ||
        !def->getResult(0).getType().isIndex()) {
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

/// Largest trip count an explicit `pto.unroll = "full"` hint may fold here.  This
/// is a hard resource limit, matched to the largest array the pass promotes: the
/// hint can ask for the loop to disappear, but an arbitrary trip count would let
/// one mistaken annotation clone the body until the compiler runs out of memory.
/// A larger trip count can still name valid slots (`a[q % 4]`), so the refusal is
/// reported with the limit rather than as an invalid index.
constexpr int64_t kMaxFoldableFullUnrollTripCount = kMaxPromotedElements;

/// One array element's current SSA value while walking the block.
struct SlotState {
    Value value;
    bool written = false;
    /// The value was produced during the current iteration of the innermost
    /// promoted loop.  Only a live-in value (`written` but not this flag) can be
    /// confused with a write a `pto.vecscope` would have to hand back to the loop.
    bool currentIteration = false;
};

/// One slot state per array element, carried through the structured regions that
/// contain the element accesses.
using SlotStates = SmallVector<SlotState>;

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

/// The unroll hint @p index depends on that this pass deliberately leaves to
/// `pto-unroll-loops`, spelled as one sentence, or empty when no such hint is in
/// the way.  Defined next to the loop collector, declared here so the diagnostic
/// below can name it instead of guessing.
std::string unconsumedIndexHint(Value index);

/// Diagnose one access that keeps a dynamic address.
LogicalResult diagnoseDynamicIndex(Operation* access, Value index)
{
    InFlightDiagnostic diagnostic =
        access->emitError()
        << "function-local vreg array index must be a compile-time constant here, but it is " << index
        << "; this target has no 2048-bit access at a dynamic address (the C++ toolchain rejects the "
           "same construct). Use a constant index, or unroll the enclosing loop so the index folds";
    std::string hintReason = unconsumedIndexHint(index);
    if (!hintReason.empty()) {
        diagnostic << hintReason;
    }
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

/// The constant trip count of @p loop, or std::nullopt when a bound is not a
/// folded constant, the step is not positive, the loop never executes, or the
/// count does not fit in int64_t.  Computed without rewriting the loop, so a loop
/// this pass decides to leave alone stays untouched.
std::optional<int64_t> foldedTripCount(scf::ForOp loop)
{
    std::optional<int64_t> lower = getConstantIndex(loop.getLowerBound());
    std::optional<int64_t> upper = getConstantIndex(loop.getUpperBound());
    std::optional<int64_t> step = getConstantIndex(loop.getStep());
    if (!lower || !upper || !step || *step <= 0 || *upper <= *lower) {
        return std::nullopt;
    }
    uint64_t span = static_cast<uint64_t>(*upper) - static_cast<uint64_t>(*lower);
    uint64_t stride = static_cast<uint64_t>(*step);
    uint64_t count = span / stride + ((span % stride) != 0 ? 1 : 0);
    if (count > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        return std::nullopt;
    }
    return static_cast<int64_t>(count);
}

/// True when @p value is a bound MLIR's unroll utility can read as a constant:
/// already a constant, or a `pto.constant` that `materializeConstantBounds` can
/// restate.
bool isMaterializableBound(Value value)
{
    if (getConstantIntValue(value)) {
        return true;
    }
    auto ptoConstant = value.getDefiningOp<pto::ConstantOp>();
    if (!ptoConstant) {
        return false;
    }
    auto attr = dyn_cast<TypedAttr>(ptoConstant.getValue());
    return attr && attr.getType() == value.getType();
}

/// True when every bound of @p loop can be restated as an arith constant, which
/// is what `loopUnrollByFactor` needs after `materializeConstantBounds`.
bool hasMaterializableBounds(scf::ForOp loop)
{
    return isMaterializableBound(loop.getLowerBound()) &&
           isMaterializableBound(loop.getUpperBound()) && isMaterializableBound(loop.getStep());
}

/// Why the explicit `pto.unroll = "full"` hint on @p loop was not applied here,
/// as a sentence that follows the index diagnostic.
std::string fullUnrollHintReason(scf::ForOp loop)
{
    if (!loop.getInductionVar().getType().isIndex()) {
        return ". The loop that defines the index asks for '" + pto::kUnrollAttrName.str() +
               " = \"full\"', but its induction variable is not an index, so the index cannot fold.";
    }
    std::optional<int64_t> lower = getConstantIndex(loop.getLowerBound());
    std::optional<int64_t> upper = getConstantIndex(loop.getUpperBound());
    std::optional<int64_t> step = getConstantIndex(loop.getStep());
    if (lower && upper && step && *step <= 0) {
        return ". The loop that defines the index asks for '" + pto::kUnrollAttrName.str() +
               " = \"full\"', but its step is not positive, so it never executes.";
    }
    if (lower && upper && *upper <= *lower) {
        return ". The loop that defines the index asks for '" + pto::kUnrollAttrName.str() +
               " = \"full\"', but its trip count is zero, so there is nothing to unroll.";
    }
    std::optional<int64_t> tripCount = foldedTripCount(loop);
    if (!tripCount) {
        return ". The loop that defines the index asks for '" + pto::kUnrollAttrName.str() +
               " = \"full\"', but its trip count is not a compile-time constant, so it cannot be "
               "unrolled.";
    }
    if (!hasMaterializableBounds(loop)) {
        return ". The loop that defines the index asks for '" + pto::kUnrollAttrName.str() +
               " = \"full\"', but its bounds are not literal constants this pass can restate.";
    }
    if (*tripCount > kMaxFoldableFullUnrollTripCount) {
        return ". The loop that defines the index asks for '" + pto::kUnrollAttrName.str() +
               " = \"full\"', but its trip count " + std::to_string(*tripCount) +
               " exceeds this pass's full-unroll limit of " +
               std::to_string(kMaxFoldableFullUnrollTripCount) +
               "; folding it would only grow the IR.";
    }
    return {};
}

/// The reason a loop that feeds @p index keeps its run-time value.  A
/// `pto.unroll = "full"` hint is consumed below, so a full hint that is still in
/// the way names the reason it could not be applied.
std::string unconsumedIndexHint(Value index)
{
    SmallVector<scf::ForOp, 4> loops;
    if (!collectIndexLoops(index, loops)) {
        return {};
    }
    for (scf::ForOp loop : loops) {
        if (auto factor = loop->getAttrOfType<IntegerAttr>(pto::kUnrollFactorAttrName)) {
            return ". The loop that defines the index carries '" + pto::kUnrollFactorAttrName.str() +
                   "' = " + std::to_string(factor.getInt()) +
                   "; a partial unroll cannot fold the index, and this pass does not consume that "
                   "hint.";
        }
        auto unroll = loop->getAttrOfType<StringAttr>(pto::kUnrollAttrName);
        if (!unroll) {
            if (!loop.getInductionVar().getType().isIndex()) {
                return ". The loop that defines the index has an induction variable that is not an "
                       "index type, so the index cannot fold.";
            }
            continue;
        }
        if (unroll.getValue() != pto::kUnrollFullValue) {
            return ". The loop that defines the index carries '" + pto::kUnrollAttrName.str() +
                   " = \"" + unroll.getValue().str() +
                   "\"', which only reaches the compiler's cost model and does not fold the index.";
        }
        std::string reason = fullUnrollHintReason(loop);
        if (!reason.empty()) {
            return reason;
        }
    }
    return {};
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

/// How one candidate loop's unroll hint relates to this pass.
enum class IndexLoopHint {
    /// No hint, so this pass decides, bounded by `max-auto-unroll`.
    None,
    /// `pto.unroll = "full"`, which asks for the loop to disappear.  That is
    /// exactly what an element index needs, so this pass consumes the hint.
    Full,
    /// `pto.unroll_factor` or `pto.unroll = "enable"`.  A partial unroll leaves
    /// the index a loop variable, and `enable` only speaks to the cost model, so
    /// both stay with `pto-unroll-loops`.
    LeftToUnrollLoops,
};

/// Read the validated unroll hint of @p loop.  A malformed hint fails the pass,
/// matching `pto-unroll-loops`: garbage must not read as "no hint" here either.
FailureOr<IndexLoopHint> readIndexLoopHint(scf::ForOp loop)
{
    if (failed(pto::validateLoopUnrollHint(loop))) {
        return failure();
    }
    if (loop->hasAttr(pto::kUnrollFactorAttrName)) {
        return IndexLoopHint::LeftToUnrollLoops;
    }
    auto unroll = loop->getAttrOfType<StringAttr>(pto::kUnrollAttrName);
    if (!unroll) {
        return IndexLoopHint::None;
    }
    return unroll.getValue() == pto::kUnrollFullValue ? IndexLoopHint::Full : IndexLoopHint::LeftToUnrollLoops;
}

/// Unroll @p loop when every index it feeds can fold.  A loop with a large or
/// run-time trip count, or with a non-index induction variable, is left in place
/// for the diagnostic, and `pto.unroll_factor` / `unroll = "enable"` stay with
/// `pto-unroll-loops`.  An explicit `pto.unroll = "full"` is consumed here: the
/// hint asks for the loop to be gone, this pass runs before the pass that owns
/// hints in general, and an element index cannot fold while the loop is still a
/// loop.  Nothing is rewritten before the decision, so a skipped loop keeps the
/// shape the diagnostic describes.
FailureOr<bool> unrollOneIndexLoop(scf::ForOp loop, int64_t maxAutoUnroll, RewriterBase& rewriter)
{
    if (!loop->getBlock()) {
        return false;
    }
    // Validate the hint before anything else: a malformed annotation must fail
    // the pass, not read as "no hint" because the loop is not a candidate.
    FailureOr<IndexLoopHint> hint = readIndexLoopHint(loop);
    if (failed(hint)) {
        return failure();
    }
    if (*hint == IndexLoopHint::LeftToUnrollLoops) {
        return false;
    }
    if (!loop.getInductionVar().getType().isIndex()) {
        return false;
    }
    std::optional<int64_t> tripCount = foldedTripCount(loop);
    if (!tripCount || *tripCount <= 0 || !hasMaterializableBounds(loop)) {
        return false;
    }
    // `max-auto-unroll` bounds what this pass decides to unroll on its own.  An
    // explicit "full" is a request from the caller, so it is not subject to that
    // cap; the array length still bounds how many iterations can name a slot.
    if (*hint == IndexLoopHint::Full && *tripCount > kMaxFoldableFullUnrollTripCount) {
        return false;
    }
    if (*hint == IndexLoopHint::None && maxAutoUnroll >= 0 && *tripCount > maxAutoUnroll) {
        return false;
    }
    pto::materializeConstantBounds(loop, rewriter);
    if (pto::getStaticTripCount(loop) != tripCount) {
        return false; // the unroll utility sees a different count; keep the loop
    }
    return succeeded(loopUnrollByFactor(loop, static_cast<uint64_t>(*tripCount)));
}

/// Unroll the first index loop that folds and fold the constant arithmetic the
/// unroll left behind.  Returns true when the function changed, so the caller
/// rescans: the CFG is different now.
FailureOr<bool> unrollFirstIndexLoop(func::FuncOp func, int64_t maxAutoUnroll)
{
    // One loop can feed many indices, and a function can hold many accesses, so
    // collect once into a set: a duplicate would only re-run the same failing
    // candidate before reaching the one that actually folds.
    llvm::SmallSetVector<scf::ForOp, 8> loops;
    func.walk([&](Operation* access) {
        SmallVector<scf::ForOp, 4> found;
        collectLoopsForAccess(access, found);
        loops.insert(found.begin(), found.end());
    });
    IRRewriter rewriter(func.getContext());
    for (scf::ForOp loop : loops) {
        FailureOr<bool> unrolled = unrollOneIndexLoop(loop, maxAutoUnroll, rewriter);
        if (failed(unrolled)) {
            return failure();
        }
        if (!*unrolled) {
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

/// One array whose every access has been validated, together with the length the
/// rewrite needs.  Structural rejections happen before any access is replaced;
/// rejections that depend on the walked state (a read before its first write, a
/// carried slot without an initial value, a scope that would have to hand a write
/// to the next iteration) are reported by the rewrite, which then fails the pass,
/// so no IR is emitted.
struct ArrayPlan {
    DeclareLocalArrayOp declare;
    int64_t elementCount = 0;
};

/// The array an element access reads or writes, or a null value when @p op is not
/// an element access.
Value accessArray(Operation* op)
{
    if (auto store = dyn_cast<LocalArraySetOp>(op)) {
        return store.getArray();
    }
    if (auto load = dyn_cast<LocalArrayGetOp>(op)) {
        return load.getArray();
    }
    return {};
}

/// True when @p op owns a region that contains an element access of @p array.
bool regionUsesArray(Operation* op, Value array)
{
    WalkResult result = op->walk([&](Operation* inner) {
        return accessArray(inner) == array ? WalkResult::interrupt() : WalkResult::advance();
    });
    return result.wasInterrupted();
}

/// `pto.vecscope` executes exactly once per parent execution and captures
/// implicitly, so a slot value flows into it freely.  Nothing flows back out --
/// the op has no results -- which is why a slot written inside one is only
/// readable inside it.
bool isTransparentRegion(Operation* op)
{
    return isa<pto::VecScopeOp>(op);
}

/// The only region op whose SSA interface this pass rewrites.
bool isCarriedLoop(Operation* op)
{
    return isa<scf::ForOp>(op);
}

/// Check that @p access is reachable from the declaration's block through
/// single-block regions whose state this pass can carry.
LogicalResult verifyAccessChain(Operation* access, DeclareLocalArrayOp declare)
{
    Block* block = access->getBlock();
    while (block != declare->getBlock()) {
        Operation* owner = block ? block->getParentOp() : nullptr;
        if (!owner) {
            return access->emitError()
                   << "function-local vreg array: an element access is not in the declaration's "
                      "region";
        }
        if (!isTransparentRegion(owner) && !isCarriedLoop(owner)) {
            return access->emitError()
                   << "function-local vreg array: an element access inside '" << owner->getName()
                   << "' is not supported yet; only pto.vecscope and scf.for can carry one";
        }
        if (!owner->getRegion(0).hasOneBlock()) {
            return access->emitError()
                   << "function-local vreg array: '" << owner->getName()
                   << "' must have a single block to carry an element access";
        }
        block = owner->getBlock();
    }
    return success();
}

/// The `pto.vecscope`s between @p access and the declaration's block, outermost
/// first.  A value written inside one of them does not survive the innermost
/// scope that encloses the write: `pto.vecscope` has no results.
SmallVector<Operation*, 4> scopeChain(Operation* access, DeclareLocalArrayOp declare)
{
    SmallVector<Operation*, 4> scopes;
    for (Block* block = access->getBlock(); block && block != declare->getBlock();) {
        Operation* owner = block->getParentOp();
        if (!owner) {
            break;
        }
        if (isTransparentRegion(owner)) {
            scopes.push_back(owner);
        }
        block = owner->getBlock();
    }
    std::reverse(scopes.begin(), scopes.end());
    return scopes;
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

/// The statement of @p block that contains @p op, or null when @p op is not nested
/// in @p block at all.  @p op itself is returned when it already is one.
Operation* statementIn(Block* block, Operation* op)
{
    for (Operation* current = op; current;) {
        if (current->getBlock() == block) {
            return current;
        }
        Block* currentBlock = current->getBlock();
        current = currentBlock ? currentBlock->getParentOp() : nullptr;
    }
    return nullptr;
}

/// True when @p first runs before @p second on the path the two share.
/// `verifyAccessChain` admits only single-block regions, so the two are ordered by
/// their position in the block that contains them both.  A write that comes later
/// could only reach the read through a loop back edge, and a value crossing that
/// edge would first have to leave the `pto.vecscope` that produced it -- the very
/// transfer the caller rejects -- so a later write is not a witness for it either.
bool runsBefore(Operation* first, Operation* second)
{
    Operation* left = statementIn(second->getBlock(), first);
    Operation* right = second;
    if (!left) {
        // `second` is the one nested deeper: compare from `first`'s block instead.
        left = first;
        right = statementIn(first->getBlock(), second);
        if (!right) {
            return false; // unrelated blocks, which the access chain already rejected
        }
    }
    for (Operation& op : *left->getBlock()) {
        if (&op == left) {
            return true;
        }
        if (&op == right) {
            return false;
        }
    }
    return false;
}

/// A slot's value lives in one scope: a write inside a `pto.vecscope` cannot be
/// observed after that scope ends (the op has no results), so the read it defines
/// must sit inside the same scope or a scope nested in it.  Only the write that
/// runs last before the read defines its value: a write the read cannot reach, and
/// a write that a later reachable write supersedes, are both irrelevant.  A write
/// outside every scope is reachable from every read, and a read before the first
/// write is reported when the rewrite reaches it.
LogicalResult verifySlotScopes(DeclareLocalArrayOp declare)
{
    struct ScopedAccess {
        Operation* access;
        int64_t slot;
        SmallVector<Operation*, 4> scopes;
    };
    SmallVector<ScopedAccess, 16> accesses;
    for (Operation* user : declare.getArray().getUsers()) {
        std::optional<int64_t> slot = constantSlot(accessIndices(user));
        if (!slot) {
            continue; // reported by the caller
        }
        accesses.push_back({user, *slot, scopeChain(user, declare)});
    }
    for (const ScopedAccess& read : accesses) {
        if (isa<LocalArraySetOp>(read.access)) {
            continue;
        }
        const ScopedAccess* defining = nullptr;
        for (const ScopedAccess& write : accesses) {
            if (!isa<LocalArraySetOp>(write.access) || write.slot != read.slot) {
                continue;
            }
            if (!runsBefore(write.access, read.access)) {
                continue; // this write cannot reach the read, so it does not define it
            }
            if (!defining || runsBefore(defining->access, write.access)) {
                defining = &write;
            }
        }
        if (!defining) {
            continue; // an undefined read, reported by the rewrite
        }
        const SmallVector<Operation*, 4>& writtenIn = defining->scopes;
        const SmallVector<Operation*, 4>& readIn = read.scopes;
        if (writtenIn.size() <= readIn.size() && std::equal(writtenIn.begin(), writtenIn.end(), readIn.begin())) {
            continue;
        }
        return read.access->emitError()
               << "function-local vreg array element " << read.slot
               << " is written inside a pto.vecscope that does not contain this read; a vector "
                  "scope has no results, so the value cannot leave it";
    }
    return success();
}

/// Validate @p declare and record what the rewrite needs.  Nothing is changed
/// here, so a rejection leaves the function untouched.
LogicalResult buildArrayPlan(DeclareLocalArrayOp declare, ArrayPlan& plan)
{
    auto arrayType = dyn_cast<LocalArrayType>(declare.getArray().getType());
    if (!arrayType || !arrayType.hasVRegElement()) {
        return success();   // a scalar array keeps its stack form
    }
    if (arrayType.getRank() != 1) {
        return diagnose(declare, "only a rank-1 array of vregs is supported");
    }
    const int64_t elementCount = arrayType.getShape().front();
    if (elementCount <= 0 || elementCount > kMaxPromotedElements) {
        return diagnose(declare, Twine("the array length is ") + Twine(elementCount) +
                                     ", but promotion supports a positive length of at most " +
                                     Twine(kMaxPromotedElements));
    }
    // Every use must be an element access: an array that escapes keeps a real
    // address, which is exactly the construct the backend cannot lower.  The
    // declaration itself needs no block restriction -- a value can only be used
    // where it dominates -- so a declaration inside a loop body is fine as long
    // as its accesses are reachable through the regions checked below.
    for (Operation* user : declare.getArray().getUsers()) {
        if (!isa<LocalArrayGetOp, LocalArraySetOp>(user)) {
            return diagnose(declare, Twine("it is used by ") + user->getName().getStringRef() +
                                         ", but only element reads and writes keep it promotable");
        }
    }
    for (Operation* user : declare.getArray().getUsers()) {
        if (failed(verifyAccessChain(user, declare))) {
            return failure();
        }
        ValueRange indices = accessIndices(user);
        if (indices.size() != 1) {
            return diagnose(declare, "a rank-1 array access must carry exactly one index");
        }
        std::optional<int64_t> slot = constantSlot(indices);
        if (!slot) {
            return diagnoseDynamicIndex(user, indices.front());
        }
        if (*slot < 0 || *slot >= elementCount) {
            return user->emitError() << "function-local vreg array index " << *slot
                                     << " is out of range [0, " << elementCount << ")";
        }
    }
    if (failed(verifySlotScopes(declare))) {
        return failure();
    }
    plan.declare = declare;
    plan.elementCount = elementCount;
    return success();
}

//===----------------------------------------------------------------------===//
// Rewrite (phase 2b)
//===----------------------------------------------------------------------===//

LogicalResult promoteAccess(Operation* op, Value array, int64_t elementCount, SlotStates& state,
                            SmallVectorImpl<Operation*>& toErase);

LogicalResult promoteBlock(Block& block, Value array, int64_t elementCount, SlotStates& state,
                           SmallVectorImpl<Operation*>& toErase, RewriterBase& rewriter);

/// True when @p op sits inside a `pto.vecscope` that is itself inside
/// @p regionOwner.  Such a write cannot reach @p regionOwner's yield: the scope
/// drops it when it ends, so the loop must not thread it.
bool isScopedWithin(Operation* op, Operation* regionOwner)
{
    for (Operation* parent = op->getParentOp(); parent && parent != regionOwner;
         parent = parent->getParentOp()) {
        if (isTransparentRegion(parent)) {
            return true;
        }
    }
    return false;
}

/// Slots @p loop writes anywhere inside its body, ascending so the iter_arg
/// order is stable.  A slot the body only reads needs no interface change: its
/// value already lives outside the loop.  A write inside a `pto.vecscope` nested
/// in the loop is not carried either: that write only exists inside the scope, so
/// the loop body promotes it from the scope's own state.
SmallVector<int64_t, 8> collectCarriedSlots(scf::ForOp loop, Value array)
{
    SmallVector<int64_t, 8> carried;
    Operation* loopOp = loop.getOperation();
    loop.getBody()->walk([&](Operation* inner) {
        auto store = dyn_cast<LocalArraySetOp>(inner);
        if (!store || store.getArray() != array || isScopedWithin(store, loopOp)) {
            return;
        }
        std::optional<int64_t> slot = constantSlot(store.getIndices());
        if (!slot || llvm::is_contained(carried, *slot)) {
            return;
        }
        carried.push_back(*slot);
    });
    llvm::sort(carried);
    return carried;
}

/// A carried slot is produced inside the loop, so it can only leave through an
/// iter_arg, and that iter_arg needs a value from before the loop -- the same
/// value a zero-trip loop returns.
LogicalResult requireCarriedSlotsInitialized(scf::ForOp loop, llvm::ArrayRef<int64_t> carried,
                                             const SlotStates& state)
{
    for (int64_t slot : carried) {
        if (!state[slot].written) {
            return loop.emitError()
                   << "function-local vreg array element " << slot
                   << " is written inside a loop but not before it; carrying it across iterations "
                      "needs a value for the zero-trip case, so write it before the loop";
        }
    }
    return success();
}

/// Move @p loop's body into @p newLoop, whose region iter_args already carry the
/// slots, and hand the moved body the arguments it expects.
Block* moveLoopBody(scf::ForOp newLoop, scf::ForOp loop, int64_t existing, RewriterBase& rewriter)
{
    Block* newBody = newLoop.getBody();
    // The builder only adds a terminator when the loop carries no iter_args, and
    // this one carries ours, so the body can legitimately be empty here.
    if (newBody->mightHaveTerminator()) {
        rewriter.eraseOp(newBody->getTerminator());
    }
    SmallVector<Value, 4> bodyArguments;
    bodyArguments.push_back(newLoop.getInductionVar());
    llvm::append_range(bodyArguments, newLoop.getRegionIterArgs().take_front(existing));
    rewriter.mergeBlocks(loop.getBody(), newBody, bodyArguments);
    return newBody;
}

/// Thread the slots @p loop touches through its SSA interface, then promote its
/// body.  A slot written in the body is produced inside the region, so it can
/// only reach the next iteration -- and the code after the loop -- through an
/// iter_arg.  The initial value is the one the slot held before the loop, which
/// is also what a zero-trip loop returns, so no lane is conjured out of an
/// unspecified value.
LogicalResult promoteLoop(scf::ForOp loop, Value array, int64_t elementCount, SlotStates& state,
                          SmallVectorImpl<Operation*>& toErase, RewriterBase& rewriter)
{
    SmallVector<int64_t, 8> carried = collectCarriedSlots(loop, array);
    if (carried.empty()) {
        // No slot has to leave the loop, but entering the body still starts a new
        // iteration: values from before the loop are not current-iteration values.
        SlotStates bodyState(state);
        for (SlotState& slotState : bodyState) {
            slotState.currentIteration = false;
        }
        return promoteBlock(*loop.getBody(), array, elementCount, bodyState, toErase, rewriter);
    }
    if (failed(requireCarriedSlotsInitialized(loop, carried, state))) {
        return failure();
    }

    const int64_t existing = loop.getNumRegionIterArgs();
    SmallVector<Value> initArgs(loop.getInitArgs());
    for (int64_t slot : carried) {
        initArgs.push_back(state[slot].value);
    }
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(loop);
    auto newLoop = rewriter.create<scf::ForOp>(loop.getLoc(), loop.getLowerBound(),
                                               loop.getUpperBound(), loop.getStep(), initArgs);
    newLoop->setAttrs(loop->getAttrs());
    Block* newBody = moveLoopBody(newLoop, loop, existing, rewriter);

    SlotStates bodyState(state);
    // Every value in the body starts out as one that predates this iteration;
    // only a write inside the body (or a nested loop's result) makes it current.
    for (SlotState& slotState : bodyState) {
        slotState.currentIteration = false;
    }
    for (auto [index, slot] : llvm::enumerate(carried)) {
        bodyState[slot] = SlotState{newLoop.getRegionIterArgs()[existing + index], true, false};
    }
    if (failed(promoteBlock(*newBody, array, elementCount, bodyState, toErase, rewriter))) {
        return failure();
    }
    auto yield = cast<scf::YieldOp>(newBody->getTerminator());
    SmallVector<Value> yielded(yield.getOperands());
    for (int64_t slot : carried) {
        yielded.push_back(bodyState[slot].value);
    }
    rewriter.setInsertionPoint(yield);
    rewriter.replaceOpWithNewOp<scf::YieldOp>(yield, yielded);
    rewriter.replaceOp(loop, newLoop.getResults().take_front(existing));
    for (auto [index, slot] : llvm::enumerate(carried)) {
        // A zero-trip loop returns its init_arg, so the result does not prove the
        // value was produced in this iteration.  Keep the flag the slot had before
        // the loop: promoting it would hide a live-in read in a later scope.
        state[slot] = SlotState{newLoop.getResults()[existing + index], true,
                                state[slot].currentIteration};
    }
    return success();
}

/// True when @p op sits inside a loop, i.e. a write it performs would have to
/// survive a back edge to be visible to the next iteration.
bool hasLoopAncestor(Operation* op)
{
    for (Operation* parent = op->getParentOp(); parent; parent = parent->getParentOp()) {
        if (isa<scf::ForOp>(parent)) {
            return true;
        }
    }
    return false;
}

/// True when @p op, or anything nested in it, accesses element @p slot.
bool touchesSlot(Operation* op, Value array, int64_t slot)
{
    bool found = false;
    op->walk([&](Operation* inner) {
        if (accessArray(inner) != array) {
            return WalkResult::advance();
        }
        std::optional<int64_t> innerSlot = constantSlot(accessIndices(inner));
        if (innerSlot != slot) {
            return WalkResult::advance();
        }
        found = true;
        return WalkResult::interrupt();
    });
    return found;
}

/// The read of @p slot that a `pto.vecscope` would answer with the value it
/// received on entry, or null when this statement writes the slot before any read
/// or never reads it.
Operation* findLiveInRead(Block& block, Value array, int64_t slot);

/// The same question for one statement.  @p writesSlot reports that @p op always
/// writes @p slot, which retires the live-in value for what follows it.
Operation* findLiveInRead(Operation* op, Value array, int64_t slot, bool& writesSlot)
{
    writesSlot = false;
    if (accessArray(op) == array && constantSlot(accessIndices(op)) == slot) {
        if (isa<LocalArraySetOp>(op)) {
            writesSlot = true;
            return nullptr;
        }
        return op; // this path reads the slot before writing it
    }
    if (op->getNumRegions() == 0) {
        return nullptr;
    }
    if (isTransparentRegion(op)) {
        // The scope reads the state of its parent and drops its own writes when it
        // ends, so it can read the live-in value and never covers the slot.
        return findLiveInRead(op->getRegion(0).front(), array, slot);
    }
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
        // The first iteration starts from the value the loop receives, so a read
        // ahead of the body's own write sees the live-in value.  A zero-trip loop
        // yields that value, so the loop does not cover the slot for what follows
        // it either.
        return findLiveInRead(*loop.getBody(), array, slot);
    }
    // `verifyAccessChain` rejects every other region before the rewrite runs, so
    // anything left here is reported rather than silently promoted.
    return touchesSlot(op, array, slot) ? op : nullptr;
}

Operation* findLiveInRead(Block& block, Value array, int64_t slot)
{
    for (Operation& op : block) {
        bool writesSlot = false;
        if (Operation* read = findLiveInRead(&op, array, slot, writesSlot)) {
            return read;
        }
        if (writesSlot) {
            return nullptr; // the statements after this write cannot see the live-in value
        }
    }
    return nullptr;
}

/// A `pto.vecscope` inside a loop can only hand values to the next iteration
/// through the loop's SSA interface, but the scope has no results, so a write it
/// performs is gone before the back edge.  When the slot is already live at scope
/// entry, only a write that runs before every read on its own path can make the
/// live-in value irrelevant: a nested loop may run zero times (its result is then
/// the live-in value) and a nested scope drops its own writes when it ends.  Any
/// path that reads before being covered would see the stale value instead of the
/// previous iteration's write, so the shape is rejected instead of silently
/// dropping the write.
LogicalResult verifyScopeLiveInWrites(Operation* scope, Value array, const SlotStates& state)
{
    if (scope->getNumRegions() == 0 || scope->getRegion(0).empty()) {
        return success();
    }
    Block& body = scope->getRegion(0).front();
    SmallVector<int64_t, 8> written;
    for (Operation& op : body) {
        op.walk([&](Operation* inner) {
            auto store = dyn_cast<LocalArraySetOp>(inner);
            if (!store || store.getArray() != array) {
                return WalkResult::advance();
            }
            std::optional<int64_t> slot = constantSlot(store.getIndices());
            if (slot && !llvm::is_contained(written, *slot)) {
                written.push_back(*slot);
            }
            return WalkResult::advance();
        });
    }
    for (int64_t slot : written) {
        if (!state[slot].written || state[slot].currentIteration) {
            continue;
        }
        Operation* read = findLiveInRead(body, array, slot);
        if (!read) {
            continue;
        }
        return read->emitError() << "function-local vreg array element " << slot
                                 << " is used before this pto.vecscope writes it, and the scope sits inside a "
                                    "loop: the live-in value only holds on the first iteration, because a "
                                    "vector scope has no results and a nested loop may run zero times";
    }
    return success();
}

/// Promote every access of @p array reachable from @p block, carrying the slot
/// state through the structured regions on the way.
LogicalResult promoteBlock(Block& block, Value array, int64_t elementCount, SlotStates& state,
                           SmallVectorImpl<Operation*>& toErase, RewriterBase& rewriter)
{
    // `make_early_inc_range` keeps the iterator valid when the current operation
    // is replaced (a loop gains iter_args) or will be erased (an element access).
    for (Operation& op : llvm::make_early_inc_range(block)) {
        if (accessArray(&op) == array) {
            if (failed(promoteAccess(&op, array, elementCount, state, toErase))) {
                return failure();
            }
            continue;
        }
        if (op.getNumRegions() == 0 || !regionUsesArray(&op, array)) {
            continue;
        }
        if (isTransparentRegion(&op)) {
            if (hasLoopAncestor(&op) && failed(verifyScopeLiveInWrites(&op, array, state))) {
                return failure();
            }
            // `pto.vecscope` has no results, so a write inside it is dropped when
            // the scope ends: promote the body against a copy and let the state
            // outside stay as it was.  Values flow in, never out.
            SlotStates scopeState(state);
            if (failed(promoteBlock(op.getRegion(0).front(), array, elementCount, scopeState,
                                    toErase, rewriter))) {
                return failure();
            }
            continue;
        }
        if (auto loop = dyn_cast<scf::ForOp>(&op)) {
            if (failed(promoteLoop(loop, array, elementCount, state, toErase, rewriter))) {
                return failure();
            }
            continue;
        }
        return op.emitError() << "function-local vreg array: an element access inside '"
                              << op.getName() << "' is not supported yet";
    }
    return success();
}

/// Promote one planned array: replace every element access with SSA values, then
/// drop the declaration.
LogicalResult promoteArray(ArrayPlan& plan, RewriterBase& rewriter)
{
    const Value array = plan.declare.getArray();
    SlotStates state(static_cast<size_t>(plan.elementCount));
    SmallVector<Operation*> toErase;
    if (failed(promoteBlock(*plan.declare->getBlock(), array, plan.elementCount, state, toErase,
                            rewriter))) {
        return failure();
    }
    for (Operation* op : toErase) {
        op->erase();
    }
    if (!array.use_empty()) {
        return diagnose(plan.declare, "an element access survived promotion");
    }
    plan.declare.erase();
    return success();
}

/// Replace one element access of @p array.  An op that does not touch the array
/// is left alone, so the caller can hand every operation in a block to it.
LogicalResult promoteAccess(Operation* op, Value array, int64_t elementCount, SlotStates& state,
                            SmallVectorImpl<Operation*>& toErase)
{
    if (accessArray(op) != array) {
        return success();
    }
    auto store = dyn_cast<LocalArraySetOp>(op);
    ValueRange indices = accessIndices(op);
    std::optional<int64_t> slot = constantSlot(indices);
    if (!slot) {
        return diagnoseDynamicIndex(op, indices.front());
    }
    if (*slot < 0 || *slot >= elementCount) {
        return op->emitError() << "function-local vreg array index " << *slot
                               << " is out of range [0, " << elementCount << ")";
    }
    if (store) {
        state[*slot] = SlotState{store.getValue(), true, true};
        toErase.push_back(op);
        return success();
    }
    if (!state[*slot].written) {
        return op->emitError() << "function-local vreg array element " << *slot
                               << " is read before it is written";
    }
    cast<LocalArrayGetOp>(op).getResult().replaceAllUsesWith(state[*slot].value);
    toErase.push_back(op);
    return success();
}

void VMIVRegArraySROA::runOnOperation()
{
    func::FuncOp func = getOperation();
    // Unroll first: an element index only folds once the loop that defines it is
    // gone.  A declaration inside a loop does not need that loop to disappear:
    // promotion starts every iteration from the unwritten state.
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
    // Analyse every array before rewriting any of them: a construct this pass
    // cannot express must not leave the function half promoted.
    SmallVector<ArrayPlan> plans;
    plans.reserve(declares.size());
    for (DeclareLocalArrayOp declare : declares) {
        ArrayPlan plan;
        if (failed(buildArrayPlan(declare, plan))) {
            signalPassFailure();
            return;
        }
        if (plan.declare) {
            plans.push_back(std::move(plan));
        }
    }
    IRRewriter rewriter(func.getContext());
    for (ArrayPlan& plan : plans) {
        if (failed(promoteArray(plan, rewriter))) {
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
