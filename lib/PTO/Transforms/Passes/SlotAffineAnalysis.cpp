// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

//===- SlotAffineAnalysis.cpp ----------------------------------*- C++ -*-===//

#include "PTO/Transforms/SlotAffineAnalysis.h"

#include "PTO/Support/CodeConstants.h"
#include "PTO/IR/PTO.h"
#include "PTO/IR/PTOMultiBuffer.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Operation.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;

namespace mlir {
namespace pto {

pto::MultiTileGetOp findMultiTileGetOp(Value v)
{
    int hops = 0;
    while (v && hops++ < mlir::pto::kValue32) {
        Operation* op = v.getDefiningOp();
        if (!op) {
            return {};
        }
        if (auto get = dyn_cast<pto::MultiTileGetOp>(op)) {
            return get;
        }
        if (auto subview = dyn_cast<pto::SubViewOp>(op)) {
            v = subview.getSource();
            continue;
        }
        if (auto reshape = dyn_cast<pto::TReshapeOp>(op)) {
            v = reshape.getSrc();
            continue;
        }
        if (auto bitcast = dyn_cast<pto::BitcastOp>(op)) {
            v = bitcast.getSrc();
            continue;
        }
        return {};
    }
    return {};
}

Value findMultiTileSlotExpr(Value v)
{
    auto get = findMultiTileGetOp(v);
    return get ? get.getSlot() : Value();
}

namespace {

constexpr int kMaxAddSubPeelCount = 4;

// Canonical form `(innerSym + innerOffset) mod N`. `innerSym` may be null
// when the input is a pure constant -- then the canonical form is just
// `innerOffset mod N` with `innerSym == nullptr`.
struct SlotForm {
  Value innerSym;        // null = constant-only form
  int64_t innerOffset{0};
  uint32_t N{0};
};

static bool tryGetConstantInt(Value v, int64_t &out) {
  IntegerAttr attr;
  if (!matchPattern(v, m_Constant(&attr))) {
    return false;
  }
  out = attr.getValue().getSExtValue();
  return true;
}

// Peel `arith.addi`/`arith.subi` with one constant side off `v` into
// `(remaining, offsetDelta)`. Returns false if `v` is not such an op or
// neither side is a constant.
static bool peelAddSubConst(Value v, Value &remaining, int64_t &offset) {
  Operation *op = v.getDefiningOp();
  if (!op) {
    return false;
  }
  Value lhs, rhs;
  bool isSub = false;
  if (auto add = dyn_cast<arith::AddIOp>(op)) {
    lhs = add.getLhs();
    rhs = add.getRhs();
  } else if (auto sub = dyn_cast<arith::SubIOp>(op)) {
    lhs = sub.getLhs();
    rhs = sub.getRhs();
    isSub = true;
  } else {
    return false;
  }

  int64_t c;
  if (tryGetConstantInt(rhs, c)) {
    remaining = lhs;
    offset += isSub ? -c : c;
    return true;
  }
  if (!isSub && tryGetConstantInt(lhs, c)) {
    // commutativity only for add
    remaining = rhs;
    offset += c;
    return true;
  }
  return false;
}

// Express `slot` as `(innerSym + innerOffset) mod N` where N is taken from a
// surrounding `arith.remui slot, %const_N`. If `slot` is a pure constant
// without a `remui`, treat N as the caller-supplied `expectN` and reduce.
// Returns false if the form is not representable.
static bool extractSlotForm(Value slot, uint32_t expectN, SlotForm &out) {
  if (!slot) {
    return false;
  }

  out.innerSym = Value();
  out.innerOffset = 0;
  out.N = expectN;

  Operation *def = slot.getDefiningOp();

  // Case 1: `arith.remui inner, %const_N`.
  if (auto remOp = dyn_cast_if_present<arith::RemUIOp>(def)) {
    int64_t n;
    if (!tryGetConstantInt(remOp.getRhs(), n) || n <= 0) {
      return false;
    }
    out.N = static_cast<uint32_t>(n);
    Value inner = remOp.getLhs();
    int64_t offset = 0;
    // Peel at most one add/sub of a constant.
    Value rem = inner;
    int peeled = 0;
    while (peeled++ < kMaxAddSubPeelCount) {
      Value next;
      if (!peelAddSubConst(rem, next, offset)) {
        break;
      }
      rem = next;
    }
    int64_t cst;
    if (tryGetConstantInt(rem, cst)) {
      out.innerSym = Value();
      out.innerOffset = cst + offset;
    } else {
      out.innerSym = rem;
      out.innerOffset = offset;
    }
    return true;
  }

  // Case 2: pure constant (no remui wrapper).
  int64_t cst;
  if (tryGetConstantInt(slot, cst)) {
    out.innerSym = Value();
    out.innerOffset = cst;
    return true;
  }

  // Case 3: bare symbol (`iv` with no remui). Compare equality of bare
  // symbols still works (kEqual when same SSA), but we cannot guarantee
  // the underlying value is in `[0, N)` so disjointness is unsafe.
  out.innerSym = slot;
  out.innerOffset = 0;
  return true;
}

static int64_t pyMod(int64_t a, int64_t n) {
  int64_t r = a % n;
  if (r < 0) {
    r += n;
  }
  return r;
}

} // namespace

SlotRelation compareSlotSSA(Value a, Value b, uint32_t N) {
  if (!a || !b || N == 0) {
    return SlotRelation::kUnknown;
  }

  // Shortcut: same SSA value -> always equal regardless of N.
  if (a == b) {
    return SlotRelation::kEqual;
  }

  SlotForm fa, fb;
  if (!extractSlotForm(a, N, fa) || !extractSlotForm(b, N, fb)) {
    return SlotRelation::kUnknown;
  }

  // Only compare slot forms that share the canonical `mod N` window the
  // caller asked about. The shared utility leaves slots that were not
  // wrapped in `arith.remui` (or were wrapped with a different modulus)
  // to fall through as kUnknown for symbolic forms.
  if (fa.N != N || fb.N != N) {
    // Both pure-constant fallthrough still works: project both onto N.
    if (!fa.innerSym && !fb.innerSym) {
      int64_t da = pyMod(fa.innerOffset, N);
      int64_t db = pyMod(fb.innerOffset, N);
      return da == db ? SlotRelation::kEqual : SlotRelation::kDisjoint;
    }
    return SlotRelation::kUnknown;
  }

  // Pure constants on both sides: project mod N.
  if (!fa.innerSym && !fb.innerSym) {
    int64_t da = pyMod(fa.innerOffset, N);
    int64_t db = pyMod(fb.innerOffset, N);
    return da == db ? SlotRelation::kEqual : SlotRelation::kDisjoint;
  }

  // One side const, other symbolic: cannot prove disjoint without
  // assuming a value range on the symbol. Equality also unprovable.
  if (!fa.innerSym || !fb.innerSym) {
    return SlotRelation::kUnknown;
  }

  // Both symbolic. Need same symbol to reason about (a - b) mod N.
  if (fa.innerSym != fb.innerSym) {
    return SlotRelation::kUnknown;
  }

  int64_t diff = pyMod(fa.innerOffset - fb.innerOffset, N);
  return diff == 0 ? SlotRelation::kEqual : SlotRelation::kDisjoint;
}

namespace {

struct SlotRemainder {
    Value dividend;
    unsigned modulus;
    bool isSigned;
};

static std::optional<SlotRemainder> getSlotRemainder(Value slot, unsigned count)
{
    Value dividend;
    Value divisor;
    bool isSigned = false;
    if (auto rem = slot.getDefiningOp<arith::RemUIOp>()) {
        dividend = rem.getLhs();
        divisor = rem.getRhs();
    } else if (auto rem = slot.getDefiningOp<arith::RemSIOp>()) {
        dividend = rem.getLhs();
        divisor = rem.getRhs();
        isSigned = true;
    } else {
        return std::nullopt;
    }
    APInt modulus;
    const bool valid = matchPattern(divisor, m_ConstantInt(&modulus)) && modulus.isStrictlyPositive() &&
                       modulus.ule(count);
    if (!valid) {
        return std::nullopt;
    }
    return SlotRemainder{dividend, static_cast<unsigned>(modulus.getLimitedValue(count)), isSigned};
}

static std::optional<APInt> getIVOffset(Value value, Value iv)
{
    if (value == iv) {
        return APInt(IndexType::kInternalStorageBitWidth, 0);
    }
    APInt offset;
    if (auto sub = value.getDefiningOp<arith::SubIOp>()) {
        const bool plainSub = sub.getOverflowFlags() == arith::IntegerOverflowFlags::none;
        const bool valid = plainSub && sub.getLhs() == iv && matchPattern(sub.getRhs(), m_ConstantInt(&offset));
        return valid ? std::optional<APInt>(-offset) : std::nullopt;
    }
    auto add = value.getDefiningOp<arith::AddIOp>();
    const bool plainAdd = add && add.getOverflowFlags() == arith::IntegerOverflowFlags::none;
    if (!plainAdd) {
        return std::nullopt;
    }
    Value nonIV = add.getLhs() == iv ? add.getRhs() : add.getLhs();
    const bool hasIV = add.getLhs() == iv || add.getRhs() == iv;
    const bool hasOffset = hasIV && matchPattern(nonIV, m_ConstantInt(&offset));
    if (hasOffset) {
        return offset;
    }
    return std::nullopt;
}

static bool hasNonnegativeDividend(Value value, scf::ForOp loop)
{
    APInt constant;
    if (matchPattern(value, m_ConstantInt(&constant))) {
        return !constant.isNegative();
    }
    auto offset = getIVOffset(value, loop.getInductionVar());
    APInt lower;
    const bool nonnegativeIV = loop.getInductionVar().getType().isIndex() && !loop->hasAttr("unsignedCmp") &&
                               matchPattern(loop.getLowerBound(), m_ConstantInt(&lower)) && !lower.isNegative();
    if (!offset || !nonnegativeIV) {
        return false;
    }
    if (offset->isZero()) {
        return true;
    }
    // With step one the last possible IV is no larger than signed UB minus one.
    if (!matchPattern(loop.getStep(), m_One())) {
        return false;
    }
    APInt upper = APInt::getSignedMaxValue(lower.getBitWidth());
    if (APInt bound; matchPattern(loop.getUpperBound(), m_ConstantInt(&bound))) {
        upper = bound;
    }
    if (upper.sle(lower)) {
        return true;
    }
    bool lowOverflow = false;
    bool highOverflow = false;
    APInt low = lower.sadd_ov(*offset, lowOverflow);
    (void)(upper - 1).sadd_ov(*offset, highOverflow);
    return !lowOverflow && !highOverflow && !low.isNegative();
}

static std::optional<SlotRotation> proveSlotRotation(
    const SlotRemainder& producer, const SlotRemainder& consumer, scf::ForOp loop, unsigned count)
{
    APInt lower;
    const bool canonicalLoop = loop.getInductionVar().getType().isIndex() && !loop->hasAttr("unsignedCmp") &&
                               matchPattern(loop.getStep(), m_One()) &&
                               matchPattern(loop.getLowerBound(), m_ConstantInt(&lower)) && !lower.isNegative();
    const bool compatible = canonicalLoop && producer.modulus == count && consumer.modulus == count;
    if (!compatible) {
        return std::nullopt;
    }
    const bool powerOfTwo = llvm::isPowerOf2_32(count);
    if (!powerOfTwo) {
        APInt upper;
        const bool bounded = matchPattern(loop.getUpperBound(), m_ConstantInt(&upper));
        const bool nonnegative = bounded && hasNonnegativeDividend(producer.dividend, loop) &&
                                 hasNonnegativeDividend(consumer.dividend, loop);
        if (!nonnegative) {
            return std::nullopt;
        }
    }
    auto producerOffset = getIVOffset(producer.dividend, loop.getInductionVar());
    auto consumerOffset = getIVOffset(consumer.dividend, loop.getInductionVar());
    if (!producerOffset || !consumerOffset) {
        return std::nullopt;
    }
    auto phase = [count](const APInt& value) {
        APInt modulus(value.getBitWidth(), count);
        APInt remainder = value.srem(modulus);
        if (remainder.isNegative()) {
            remainder += modulus;
        }
        return static_cast<unsigned>(remainder.getLimitedValue(count));
    };
    return SlotRotation{phase(*producerOffset), phase(*consumerOffset), phase(lower)};
}

} // namespace

std::optional<EventSlotSelectorProof> proveEventSlotSelectors(
    Value producer, Value consumer, scf::ForOp loop, unsigned count)
{
    if (!producer || !consumer || !loop || count < kPtoMultiBufferMinNum || count > kPtoMultiBufferMaxNum) {
        return std::nullopt;
    }
    auto set = getSlotRemainder(producer, count);
    auto wait = getSlotRemainder(consumer, count);
    const bool validSet = set && (!set->isSigned || hasNonnegativeDividend(set->dividend, loop));
    const bool validWait = wait && (!wait->isSigned || hasNonnegativeDividend(wait->dividend, loop));
    if (!validSet || !validWait) {
        return std::nullopt;
    }
    if (auto rotation = proveSlotRotation(*set, *wait, loop, count)) {
        return EventSlotSelectorProof{rotation};
    }
    if (set->modulus == wait->modulus && set->dividend == wait->dividend) {
        return EventSlotSelectorProof{};
    }
    return std::nullopt;
}

} // namespace pto
} // namespace mlir
