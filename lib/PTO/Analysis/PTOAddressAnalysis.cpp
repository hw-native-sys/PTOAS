// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

//===- PTOAddressAnalysis.cpp - Typed VPTO address analysis --------------===//

#include "PTO/Analysis/PTOAddressAnalysis.h"
#include "PTO/Analysis/PTOScalarOps.h"
#include "PTO/IR/PTO.h"
#include "PTO/IR/PTOTypeUtils.h"
#include "PTO/Support/CodeConstants.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/AnalysisManager.h"
#include "llvm/Support/MathExtras.h"

#include <limits>
#include <numeric>

using namespace mlir;
using namespace mlir::pto;

namespace {

constexpr unsigned kPointerTraceMaxDepth = 8;
constexpr int64_t kBitsPerByte = 8;
constexpr unsigned kSignExtendedIntBitWidth = 64;

static std::optional<int64_t> getElementBytes(Value pointer) {
  Type elementType;
  if (auto pointerType = dyn_cast<PtrType>(pointer.getType())) {
    elementType = pointerType.getElementType();
  } else if (auto memrefType = dyn_cast<BaseMemRefType>(pointer.getType())) {
    elementType = memrefType.getElementType();
  } else {
    return std::nullopt;
  }
  unsigned bitWidth = getPTOStorageElemBitWidth(elementType);
  if (bitWidth == 0 || bitWidth % mlir::pto::kValue8 != 0) {
    return std::nullopt;
  }
  return static_cast<int64_t>(bitWidth / mlir::pto::kValue8);
}

static PTOAnalysisResult<PTOTypedExprRef>
scaleExpression(const PTOTypedExprRef &expression, int64_t numerator,
                int64_t denominator) {
  if (numerator <= 0 || denominator <= 0) {
    return PTOAnalysisResult<PTOTypedExprRef>::unknown(
        PTOAnalysisUnknownReason::UnknownUnitSize);
  }
  PTOTypedExprRef scaled = expression;
  if (numerator != 1) {
    scaled = makePTOMulExpr(
        scaled, makePTOConstantExpr(numerator, scaled ? scaled->type : Type()),
        scaled ? scaled->type : Type());
  }
  if (denominator == 1) {
    return PTOAnalysisResult<PTOTypedExprRef>::known(std::move(scaled));
  }
  auto linear = normalizePTOLinearExpr(scaled);
  if (!linear || !dividePTOLinearExprExact(*linear, denominator)) {
    return PTOAnalysisResult<PTOTypedExprRef>::unknown(
        PTOAnalysisUnknownReason::InexactUnitConversion);
  }
  return PTOAnalysisResult<PTOTypedExprRef>::known(
      buildPTOTypedExpr(*linear, scaled ? scaled->type : Type()));
}

static bool isZero(const PTOTypedExprRef &expression) {
  if (auto linear = normalizePTOLinearExpr(expression)) {
    return isZeroPTOLinearExpr(*linear);
  }
  auto constant = foldPTOConstant(expression);
  return constant && *constant == 0;
}

static std::optional<int64_t> getConstantIndexValue(Value value) {
    IntegerAttr attr;
    // Frontend PTO IR spells constants with `pto.constant`, which has no
    // ConstantLike trait, so `m_Constant` does not see it. Read its integer
    // attribute directly instead of depending on the transforms-only helper.
    if (auto literal = value.getDefiningOp<pto::ConstantOp>()) {
        attr = dyn_cast<IntegerAttr>(literal.getValue());
        if (!attr) {
            return std::nullopt;
        }
    } else if (!matchPattern(value, m_Constant(&attr))) {
        return std::nullopt;
    }
    if (!attr.getValue().isSignedIntN(kSignExtendedIntBitWidth)) {
        return std::nullopt;
    }
    return attr.getValue().getSExtValue();
}

static int64_t normalizeRemainder(int64_t value, int64_t modulus) {
  int64_t remainder = value % modulus;
  return remainder < 0 ? remainder + modulus : remainder;
}

// Defined with the pointer rules below; the index rules call it too because
// pto.assume_divisible is value-attached and works on integer address values.
static std::optional<int64_t> getDeclaredDivisibleRemainder(
    AssumeDivisibleOp assume, int64_t modulus);

// The recursive index-remainder query. The public entry point rejects a
// non-positive modulus and starts the recursion at depth 0; internal callers
// pass the shared budget so an external caller cannot bypass it.
static std::optional<int64_t> getKnownIndexRemainderImpl(Value value, int64_t modulus, unsigned depth);

// Width of a scalar integer/index value for the remainder rules. An index value
// is modeled with the 64-bit target width used by VMI offsets.
static unsigned getIndexValueBitWidth(Type type)
{
    if (auto integer = dyn_cast<IntegerType>(type)) {
        return integer.getWidth();
    }
    if (isa<IndexType>(type)) {
        return 64;
    }
    return 0;
}

// A residue modulo `modulus` only depends on the low bits of a value when
// `modulus` is a power of two; the value must be wide enough to hold those low
// bits. Wrapping integer arithmetic also requires `modulus` to divide
// 2^bitWidth, which for a power-of-two modulus is exactly this width check.
static bool modulusFitsBitWidth(int64_t modulus, unsigned bitWidth)
{
    if (modulus <= 0 || bitWidth == 0) {
        return false;
    }
    auto value = static_cast<uint64_t>(modulus);
    return llvm::isPowerOf2_64(value) && bitWidth >= llvm::Log2_64(value);
}

// A cast, extension or truncation preserves the low bits needed for a
// power-of-two modulus only when both source and destination widths cover those
// bits. The sign/zero choice is then irrelevant because the residue only reads
// the low bits. Unsupported types and non-power-of-two moduli stay unknown.
static bool castPreservesRemainder(Type sourceType, Type targetType, int64_t modulus)
{
    unsigned sourceWidth = getIndexValueBitWidth(sourceType);
    unsigned targetWidth = getIndexValueBitWidth(targetType);
    return modulusFitsBitWidth(modulus, sourceWidth) &&
           modulusFitsBitWidth(modulus, targetWidth);
}

// A ForOp induction variable is congruent to its lower bound modulo `modulus`
// only when the step is a multiple of the modulus (remainder 0).
static std::optional<int64_t> indexRemainderFromInductionVar(
    BlockArgument blockArgument, Value value, int64_t modulus, unsigned depth)
{
    auto forOp = dyn_cast_or_null<scf::ForOp>(blockArgument.getOwner()->getParentOp());
    if (!forOp || forOp.getInductionVar() != value) {
        return std::nullopt;
    }
    auto lower = getKnownIndexRemainderImpl(forOp.getLowerBound(), modulus, depth + 1);
    auto step = getKnownIndexRemainderImpl(forOp.getStep(), modulus, depth + 1);
    if (lower && step && *step == 0) {
        return lower;
    }
    return std::nullopt;
}

// Forward the remainder query through width/index-preserving casts. Returns
// true when `value` is such a cast; the forwarded result is written to `out`.
// A cast is only forwarded when both of its types preserve the low bits the
// modulus needs; otherwise the result is unknown rather than reinterpreted
// through a narrower source (e.g. an i1 constant read as a sign-extended -1).
static bool tryIndexRemainderThroughCast(Value value, int64_t modulus, unsigned depth, std::optional<int64_t>& out)
{
    Operation* op = value.getDefiningOp();
    if (isScalarIndexCastOp(op) || isScalarExtOp(op) || isScalarTruncOp(op)) {
        Value input = op->getOperand(0);
        out = std::nullopt;
        if (castPreservesRemainder(input.getType(), value.getType(), modulus)) {
            out = getKnownIndexRemainderImpl(input, modulus, depth + 1);
        }
        return true;
    }
    if (auto cast = value.getDefiningOp<UnrealizedConversionCastOp>()) {
        bool isSingleCast = cast->getNumOperands() == 1 && cast->getNumResults() == 1;
        if (isSingleCast) {
            Value input = cast.getOperand(0);
            out = std::nullopt;
            if (castPreservesRemainder(input.getType(), value.getType(), modulus)) {
                out = getKnownIndexRemainderImpl(input, modulus, depth + 1);
            }
            return true;
        }
    }
    return false;
}

// Any scalar spelling of a wrapping integer binary operation.
static bool isScalarArithmeticOp(Operation* operation)
{
    return isScalarAddOp(operation) || isScalarSubOp(operation) ||
           isScalarMulOp(operation);
}

// Combine remainders of arithmetic add/sub/mul operands. Returns true when
// `value` is such a binary op; the combined result is written to `out`.
static bool tryIndexRemainderThroughBinaryOp(Value value, int64_t modulus,
                                             unsigned depth,
                                             std::optional<int64_t> &out) {
    // Both spellings (`arith` and PTO) wrap modulo 2^bitWidth, so the residue
    // combination is the same for either; the scalar-op predicates accept both.
    Operation *operation = value.getDefiningOp();
    if (!isScalarArithmeticOp(operation)) {
        return false;
    }
    // Combining residues through a wrapping integer operation is only sound
    // when `modulus` is a power of two dividing 2^bitWidth; otherwise the
    // wrapped result is not congruent to the mathematical sum/difference/product
    // modulo `modulus` (e.g. (INT_MAX + 1) mod 3).
    if (!modulusFitsBitWidth(modulus, getIndexValueBitWidth(value.getType()))) {
        out = std::nullopt;
        return true;
    }
    if (isScalarAddOp(operation)) {
        auto lhs = getKnownIndexRemainderImpl(getScalarLhs(operation), modulus, depth + 1);
        auto rhs = getKnownIndexRemainderImpl(getScalarRhs(operation), modulus, depth + 1);
        if (lhs && rhs) {
            out = normalizeRemainder(*lhs + *rhs, modulus);
        } else {
            out = std::nullopt;
        }
        return true;
    }
    if (isScalarSubOp(operation)) {
        auto lhs = getKnownIndexRemainderImpl(getScalarLhs(operation), modulus, depth + 1);
        auto rhs = getKnownIndexRemainderImpl(getScalarRhs(operation), modulus, depth + 1);
        if (lhs && rhs) {
            out = normalizeRemainder(*lhs - *rhs, modulus);
        } else {
            out = std::nullopt;
        }
        return true;
    }
    auto lhs = getKnownIndexRemainderImpl(getScalarLhs(operation), modulus, depth + 1);
    auto rhs = getKnownIndexRemainderImpl(getScalarRhs(operation), modulus, depth + 1);
    if ((lhs && *lhs == 0) || (rhs && *rhs == 0)) {
        out = 0;
        return true;
    }
    if (lhs && rhs && modulus > 1) {
        // The residues are below the modulus, so the product can exceed
        // INT64_MAX for a large i64 modulus; keep the product exact and
        // only reduce after the multiply.
        __int128 product = static_cast<__int128>(*lhs) * static_cast<__int128>(*rhs);
        out = normalizeRemainder(static_cast<int64_t>(product % modulus), modulus);
    } else {
        out = std::nullopt;
    }
    return true;
}

// Join the remainders of an arith.select's two arms. This is the only value
// merge the index-remainder analysis implements: pointer selects, scf.if
// results and loop-carried iter_args are still unknown (see
// docs/designs/vmi-alignment-contract.md). A select yields a fact only when
// both arms prove the same remainder: a single predicate can choose either arm
// at run time, so an unknown arm or a disagreement between the arms makes the
// joined value unknown. Returns true when `value` is a select; the joined
// result is written to `out`.
static bool tryIndexRemainderThroughSelect(Value value, int64_t modulus, unsigned depth, std::optional<int64_t>& out)
{
    auto select = value.getDefiningOp<arith::SelectOp>();
    if (!select) {
        return false;
    }
    auto trueRemainder = getKnownIndexRemainderImpl(select.getTrueValue(), modulus, depth + 1);
    auto falseRemainder = getKnownIndexRemainderImpl(select.getFalseValue(), modulus, depth + 1);
    out = trueRemainder && falseRemainder && *trueRemainder == *falseRemainder ? trueRemainder : std::nullopt;
    return true;
}

static std::optional<int64_t> getKnownPointerRemainder(
    Value pointer, int64_t alignmentBytes, unsigned depth);

// `pto.assume_divisible` is the single explicit fact channel. It is
// value-attached, so it states the same thing for a pointer (its byte address is
// a multiple of the divisor) and for an integer address value (the integer is a
// multiple). It proves a request only when the declared divisor is a multiple of
// the requested boundary; a weaker (but truthful) assertion proves nothing for a
// wider boundary, and the caller then falls through to the operand. The
// assertion never changes the value, so anything the operand itself proves
// stays valid.
static std::optional<int64_t> getDeclaredDivisibleRemainder(
    AssumeDivisibleOp assume, int64_t modulus)
{
    // A zero request boundary would make the remainder below undefined, and a
    // negative one is not an alignment at all.  The op verifier rejects such a
    // divisor and callers only pass a positive boundary, but the analysis may
    // also run on unverified IR.
    if (modulus <= 0) {
        return std::nullopt;
    }
    // The generated I64Attr accessor is unsigned; read the signed value so a
    // negative divisor (rejected by the verifier, but possible on unverified
    // IR) cannot wrap into a huge positive bound.
    const int64_t divisor = assume.getDivisorAttr().getInt();
    if (divisor <= 0 || divisor % modulus != 0) {
        return std::nullopt;
    }
    return 0;
}

// Fold an AddPtr into the remainder of its base by scaling the element offset
// by the element size, using the gcd-reduced modulus for the offset query.
static std::optional<int64_t> pointerRemainderThroughAddPtr(
    AddPtrOp add, int64_t alignmentBytes, unsigned depth)
{
    auto base = getKnownPointerRemainder(add.getPtr(), alignmentBytes, depth + 1);
    auto pointerType = dyn_cast<PtrType>(add.getPtr().getType());
    if (!base || !pointerType) {
        return std::nullopt;
    }
    unsigned elementBits = getPTOStorageElemBitWidth(pointerType.getElementType());
    if (elementBits == 0 || elementBits % kBitsPerByte != 0) {
        return std::nullopt;
    }
    int64_t elementBytes = static_cast<int64_t>(elementBits / 8);
    int64_t offsetModulus = alignmentBytes / std::gcd(alignmentBytes, elementBytes);
    // The element offset is a separate query from the pointer base, so it
    // gets its own depth budget instead of inheriting the pointer chain's.
    auto offset = getKnownIndexRemainder(add.getOffset(), offsetModulus);
    if (!offset) {
        return std::nullopt;
    }
    return normalizeRemainder(*base + *offset * elementBytes, alignmentBytes);
}

// Descriptor-preserving views share the aligned allocation base.  Nothing is
// assumed about a block argument, including a memref: an address is proven
// aligned only when pto.assume_divisible states the fact on the value.  See
// docs/designs/vmi-alignment-contract.md.
static std::optional<int64_t> getMemRefBaseRemainder(
    Value value, int64_t alignmentBytes, unsigned depth)
{
    if (depth > kPointerTraceMaxDepth) {
        return std::nullopt;
    }
    if (auto assume = value.getDefiningOp<AssumeDivisibleOp>()) {
        if (auto declared = getDeclaredDivisibleRemainder(assume, alignmentBytes)) {
            return declared;
        }
        // A weaker assertion proves nothing for this boundary; the assertion
        // never changes the value, so fall through to what the operand proves.
        return getMemRefBaseRemainder(assume.getValue(), alignmentBytes, depth + 1);
    }
    if (isa<BlockArgument>(value)) {
        return std::nullopt;
    }
    if (auto view = value.getDefiningOp<memref::SubViewOp>()) {
        return getMemRefBaseRemainder(view.getSource(), alignmentBytes, depth + 1);
    }
    if (auto view = value.getDefiningOp<memref::ReinterpretCastOp>()) {
        return getMemRefBaseRemainder(view.getSource(), alignmentBytes, depth + 1);
    }
    if (auto cast = value.getDefiningOp<memref::CastOp>()) {
        return getMemRefBaseRemainder(cast.getSource(), alignmentBytes, depth + 1);
    }
    return std::nullopt;
}

static std::optional<int64_t> getMemRefFirstElementRemainder(
    Value value, int64_t alignmentBytes, unsigned depth)
{
    auto type = cast<MemRefType>(value.getType());
    SmallVector<int64_t> strides;
    int64_t offset = 0;
    auto bytes = getElementBytes(value);
    auto base = getMemRefBaseRemainder(value, alignmentBytes, depth);
    if (!base || !bytes || failed(getPTOMemRefStridesAndOffset(type, strides, offset)) ||
        ShapedType::isDynamic(offset)) {
        return std::nullopt;
    }
    int64_t displacement = 0;
    int64_t address = 0;
    if (llvm::MulOverflow(offset, *bytes, displacement) || llvm::AddOverflow(*base, displacement, address)) {
        return std::nullopt;
    }
    return normalizeRemainder(address, alignmentBytes);
}

static std::optional<int64_t> getKnownPointerRemainder(
    Value pointer, int64_t alignmentBytes, unsigned depth)
{
    // The public entry point rejects non-positive boundaries before calling in,
    // and the recursive calls forward the same value, so the boundary is always
    // positive here; the modulo below therefore cannot divide by zero.
    if (alignmentBytes <= 0) {
        return std::nullopt;
    }
    if (alignmentBytes == 1) {
        return 0;
    }
    if (depth > kPointerTraceMaxDepth) {
        return std::nullopt;
    }
    if (auto assume = pointer.getDefiningOp<AssumeDivisibleOp>()) {
        if (auto declared = getDeclaredDivisibleRemainder(assume, alignmentBytes)) {
            return declared;
        }
        // The declared divisor does not divide the request; fall through to what
        // the operand itself proves (the assertion never changes the value).
        return getKnownPointerRemainder(assume.getValue(), alignmentBytes, depth + 1);
    }
    if (isa<MemRefType>(pointer.getType())) {
        return getMemRefFirstElementRemainder(pointer, alignmentBytes, depth);
    }
    if (isa<BlockArgument>(pointer)) {
        // There is no implicit alignment bound for a function argument: the
        // runtime guarantees nothing about a kernel buffer, and a nested-region
        // block argument (scf.for iter_arg, scf.if / cf.br value) is a value
        // computed inside the function anyway. A fact must be stated explicitly
        // with pto.assume_divisible.
        return std::nullopt;
    }
    if (auto cast = pointer.getDefiningOp<CastPtrOp>()) {
        // castptr is address-preserving: the fact is whatever the input value
        // proves, whether that input is a pointer, a memref, or an integer
        // address. Following the input is also what lets a fact stated on a
        // memref value reach the pointer a lowering derives from it.
        Value input = cast.getInput();
        if (isa<PtrType>(input.getType())) {
            return getKnownPointerRemainder(input, alignmentBytes, depth + 1);
        }
        if (isa<IntegerType>(input.getType())) {
            // An integer address query starts its own depth budget; it is not part
            // of the pointer chain that reached the cast.
            return getKnownIndexRemainder(input, alignmentBytes);
        }
        // ODS castptr extracts the aligned base, not the view's first element.
        if (isa<MemRefType>(input.getType())) {
            return getMemRefBaseRemainder(input, alignmentBytes, depth + 1);
        }
        return std::nullopt;
    }
    if (auto cast = pointer.getDefiningOp<UnrealizedConversionCastOp>()) {
        bool isSingleCast = cast->getNumOperands() == 1 && cast->getNumResults() == 1;
        if (isSingleCast) {
            return getKnownPointerRemainder(cast.getOperand(0), alignmentBytes, depth + 1);
        }
        return std::nullopt;
    }
    auto add = pointer.getDefiningOp<AddPtrOp>();
    if (!add) {
        return std::nullopt;
    }
    return pointerRemainderThroughAddPtr(add, alignmentBytes, depth);
}

struct NormalizedPointer {
  Value root;
  PTOTypedExprRef offset;
  int64_t elementBytes = 0;
};

static std::optional<NormalizedPointer>
normalizePointer(Value pointer, PTOValueEvolutionAnalysis &valueEvolution) {
  auto elementBytes = getElementBytes(pointer);
  if (!elementBytes) {
    return std::nullopt;
  }
  NormalizedPointer result{pointer,
                           makePTOConstantExpr(0, pointer.getType()),
                           *elementBytes};
  while (true) {
    // `pto.assume_divisible` returns its operand unchanged, so it is a no-op
    // wrapper like the casts below. Strip it: two pointers that each state a
    // fact on the same base must still normalize to that base, otherwise their
    // known byte difference is lost.
    if (auto assume = result.root.getDefiningOp<AssumeDivisibleOp>()) {
        result.root = assume.getValue();
        continue;
    }
    if (auto add = result.root.getDefiningOp<AddPtrOp>()) {
      auto parentBytes = getElementBytes(add.getPtr());
      if (!parentBytes || *parentBytes != result.elementBytes) {
        break;
      }
      result.offset = makePTOAddExpr(
          result.offset, valueEvolution.getExpr(add.getOffset()),
          add.getOffset().getType());
      result.root = add.getPtr();
      continue;
    }
    if (auto cast = result.root.getDefiningOp<CastPtrOp>()) {
      auto inputBytes = getElementBytes(cast.getInput());
      if (!inputBytes || *inputBytes != result.elementBytes) {
        break;
      }
      result.root = cast.getInput();
      continue;
    }
    break;
  }
  return result;
}

// A finite-width affine combination of SSA atoms and a constant, used only for
// the congruence-style difference proof below. Two equal atoms cancel; the
// result is meaningful modulo 2^bitWidth because every add/sub/mul node is
// congruent to its mathematical expansion under wrapping integer arithmetic.
struct KnownIndexAffine {
    int64_t constant = 0;
    SmallVector<std::pair<Value, int64_t>, 4> terms;
};

static bool addKnownIndexConstant(KnownIndexAffine& sum, int64_t value)
{
    int64_t next;
    if (llvm::AddOverflow(sum.constant, value, next) != 0) {
        return false;
    }
    sum.constant = next;
    return true;
}

static bool addKnownIndexTerm(KnownIndexAffine& sum, Value value, int64_t coefficient)
{
    if (coefficient == 0) {
        return true;
    }
    for (auto& term : sum.terms) {
        if (term.first != value) {
            continue;
        }
        int64_t next;
        if (llvm::AddOverflow(term.second, coefficient, next) != 0) {
            return false;
        }
        term.second = next;
        return true;
    }
    sum.terms.push_back({value, coefficient});
    return true;
}

static bool accumulateKnownIndexAffine(Value value, int64_t scale, KnownIndexAffine& sum, unsigned depth)
{
    if (!value) {
        return false;
    }
    if (auto constant = getConstantIndexValue(value)) {
        int64_t scaled;
        if (llvm::MulOverflow(*constant, scale, scaled) != 0) {
            return false;
        }
        return addKnownIndexConstant(sum, scaled);
    }
    if (depth > kPointerTraceMaxDepth) {
        return addKnownIndexTerm(sum, value, scale);
    }
    Operation* definition = value.getDefiningOp();
    if (isScalarAddOp(definition)) {
        return accumulateKnownIndexAffine(getScalarLhs(definition), scale, sum, depth + 1) &&
               accumulateKnownIndexAffine(getScalarRhs(definition), scale, sum, depth + 1);
    }
    if (isScalarSubOp(definition)) {
        int64_t negated;
        if (llvm::SubOverflow(int64_t{0}, scale, negated) != 0) {
            return false;
        }
        return accumulateKnownIndexAffine(getScalarLhs(definition), scale, sum, depth + 1) &&
               accumulateKnownIndexAffine(getScalarRhs(definition), negated, sum, depth + 1);
    }
    if (isScalarMulOp(definition)) {
        Value lhs = getScalarLhs(definition);
        Value rhs = getScalarRhs(definition);
        if (auto lhsConstant = getConstantIndexValue(lhs)) {
            int64_t next;
            if (llvm::MulOverflow(scale, *lhsConstant, next) == 0) {
                return accumulateKnownIndexAffine(rhs, next, sum, depth + 1);
            }
        }
        if (auto rhsConstant = getConstantIndexValue(rhs)) {
            int64_t next;
            if (llvm::MulOverflow(scale, *rhsConstant, next) == 0) {
                return accumulateKnownIndexAffine(lhs, next, sum, depth + 1);
            }
        }
    }
    return addKnownIndexTerm(sum, value, scale);
}

// Return the proven value of high - low as a constant, normalized for the
// value's wrapping width. This is a symbolic difference only; the caller must
// separately prove the increment does not wrap.
static std::optional<int64_t> getKnownIndexDifference(Value low, Value high, unsigned bitWidth)
{
    KnownIndexAffine sum;
    if (!accumulateKnownIndexAffine(high, 1, sum, 0) || !accumulateKnownIndexAffine(low, -1, sum, 0)) {
        return std::nullopt;
    }
    for (const auto& term : sum.terms) {
        if (term.second != 0) {
            return std::nullopt;
        }
    }
    if (bitWidth == 32) {
        return normalizeRemainder(sum.constant, int64_t{1} << 32);
    }
    return sum.constant;
}

// Exact adjacency check for constant endpoints. The signed difference must be
// the increment and the addition must stay inside the unsigned range as well:
// i32/i64/index arithmetic wraps modulo 2^bitWidth, so e.g. -64 -> 0 is a
// signed-safe step but crosses the unsigned wrap boundary and is not proven.
static bool constantAdditionDoesNotWrap(int64_t low, int64_t high, int64_t increment, unsigned bitWidth)
{
    __int128 wideIncrement = increment;
    __int128 lowSigned = low;
    __int128 highSigned = high;
    if (highSigned - lowSigned != wideIncrement) {
        return false;
    }
    __int128 modulus = static_cast<__int128>(1) << bitWidth;
    __int128 lowUnsigned = lowSigned < 0 ? lowSigned + modulus : lowSigned;
    __int128 highUnsigned = highSigned < 0 ? highSigned + modulus : highSigned;
    __int128 maxUnsigned = modulus - 1;
    if (lowUnsigned < 0 || lowUnsigned > maxUnsigned || highUnsigned < 0 || highUnsigned > maxUnsigned) {
        return false;
    }
    __int128 sumUnsigned = lowUnsigned + wideIncrement;
    return sumUnsigned <= maxUnsigned && highUnsigned == sumUnsigned;
}

// An index value produced by extending a narrower integer stays within
// [-2^sourceWidth, 2^sourceWidth). Adding a non-negative increment cannot wrap
// the signed 64-bit index range when that bound plus the increment stays below
// 2^63, so the width-aware wrap proof is not needed for this offset.
static bool indexValueFitsNarrowSource(Value value, int64_t increment)
{
    Operation* definition = value.getDefiningOp();
    if (!isScalarIndexCastOp(definition) && !isScalarExtOp(definition)) {
        return false;
    }
    Type sourceType = definition->getOperand(0).getType();
    unsigned sourceWidth = getIndexValueBitWidth(sourceType);
    if (sourceWidth == 0 || sourceWidth >= 63) {
        return false;
    }
    __int128 reach = (static_cast<__int128>(1) << sourceWidth) + static_cast<__int128>(increment);
    return reach < (static_cast<__int128>(1) << 63);
}

// Core adjacency proof for two same-type i32/i64/index values. The caller has
// already peeled any matching offset casts and validated the types.
static bool isKnownAdjacentIntegerCore(Value low, Value high, int64_t increment)
{
    if (!low || !high || low.getType() != high.getType()) {
        return false;
    }
    unsigned bitWidth = getIndexValueBitWidth(low.getType());
    if (bitWidth != 32 && bitWidth != 64) {
        return false;
    }
    // Twice the increment is the modulus of the wrap proof below. It must fit
    // in int64_t and be a power of two whose signed and unsigned wrap
    // boundaries (2^(bitWidth-1) and 2^bitWidth) are multiples of it.
    if (increment <= 0 || !llvm::isPowerOf2_64(static_cast<uint64_t>(increment)) ||
        increment > std::numeric_limits<int64_t>::max() / 2 ||
        increment > (int64_t{1} << (bitWidth - 2))) {
        return false;
    }
    if (auto lowConstant = getConstantIndexValue(low)) {
        if (auto highConstant = getConstantIndexValue(high)) {
            // Explicit constants in the upper half of a 2*increment block are
            // safe when the exact addition does not wrap.
            if (constantAdditionDoesNotWrap(*lowConstant, *highConstant, increment, bitWidth)) {
                return true;
            }
        }
    }
    auto difference = getKnownIndexDifference(low, high, bitWidth);
    if (!difference || *difference != increment) {
        return false;
    }
    if (low.getType().isIndex() && indexValueFitsNarrowSource(low, increment)) {
        return true;
    }
    // Both signed and unsigned wrap boundaries are multiples of 2*increment.
    // Starting in the lower half of such a block leaves room for the addition.
    auto remainder = getKnownIndexRemainder(low, 2 * increment);
    return remainder && *remainder < increment;
}

static std::optional<int64_t> getKnownIndexRemainderImpl(Value value, int64_t modulus, unsigned depth)
{
    if (modulus <= 0) {
        return std::nullopt;
    }
    if (modulus == 1) {
        return 0;
    }
    if (depth > kPointerTraceMaxDepth) {
        return std::nullopt;
    }
    if (auto constant = getConstantIndexValue(value)) {
        return normalizeRemainder(*constant, modulus);
    }
    if (auto assume = value.getDefiningOp<AssumeDivisibleOp>()) {
        if (auto declared = getDeclaredDivisibleRemainder(assume, modulus)) {
            return declared;
        }
        // The declared divisor does not divide the request; the assertion proves
        // nothing stronger, so fall through to what the operand itself proves.
        return getKnownIndexRemainderImpl(assume.getValue(), modulus, depth + 1);
    }
    if (auto blockArgument = dyn_cast<BlockArgument>(value)) {
        return indexRemainderFromInductionVar(blockArgument, value, modulus, depth);
    }
    std::optional<int64_t> result;
    if (tryIndexRemainderThroughCast(value, modulus, depth, result)) {
        return result;
    }
    if (tryIndexRemainderThroughBinaryOp(value, modulus, depth, result)) {
        return result;
    }
    if (tryIndexRemainderThroughSelect(value, modulus, depth, result)) {
        return result;
    }
    return std::nullopt;
}

} // namespace

std::optional<int64_t> mlir::pto::getKnownIndexRemainder(Value value, int64_t modulus)
{
    // A non-positive modulus has no meaningful remainder. Rejecting it at the
    // entry keeps an invalid request from looking like a proven multiple.
    if (modulus <= 0) {
        return std::nullopt;
    }
    return getKnownIndexRemainderImpl(value, modulus, 0);
}

std::optional<int64_t> mlir::pto::getKnownAddressRemainderBytes(
    Value pointer, Value elementOffset, Type elementType, int64_t alignmentBytes, bool assumeAlignedBlockArguments)
{
    // `assumeAlignedBlockArguments` is accepted for source compatibility only
    // (the gather/scatter combine passes false when it introduces a stricter
    // boundary).  The analysis has no implicit block-argument alignment rule at
    // all, so the switch cannot re-enable one and is deliberately not threaded
    // through the rules below.  See docs/designs/vmi-alignment-contract.md.
    (void)assumeAlignedBlockArguments;
    if (alignmentBytes <= 0) {
        return std::nullopt;
    }
    auto base = getKnownPointerRemainder(pointer, alignmentBytes, 0);
    unsigned elementBits = getPTOStorageElemBitWidth(elementType);
    if (!base || elementBits == 0 || elementBits % kBitsPerByte != 0) {
        return std::nullopt;
    }
    int64_t elementBytes = static_cast<int64_t>(elementBits / 8);
    int64_t offsetModulus = alignmentBytes / std::gcd(alignmentBytes, elementBytes);
    // The element offset is a separate query from the pointer base, so it starts
    // its own depth budget at zero.
    auto offset = getKnownIndexRemainder(elementOffset, offsetModulus);
    if (!offset) {
        return std::nullopt;
    }
    return normalizeRemainder(*base + *offset * elementBytes, alignmentBytes);
}

bool mlir::pto::isKnownAddressAligned(
    Value pointer, Value elementOffset, Type elementType, int64_t alignmentBytes, bool assumeAlignedBlockArguments)
{
    std::optional<int64_t> remainder =
        getKnownAddressRemainderBytes(pointer, elementOffset, elementType, alignmentBytes, assumeAlignedBlockArguments);
    return remainder && *remainder == 0;
}

bool mlir::pto::isKnownAdjacentIndex(Value low, Value high, int64_t increment)
{
    if (!low || !high || low.getType() != high.getType()) {
        return false;
    }
    if (low.getType().isIndex()) {
        Operation* lowOp = low.getDefiningOp();
        Operation* highOp = high.getDefiningOp();
        bool lowIsCast = isScalarIndexCastOp(lowOp);
        bool highIsCast = isScalarIndexCastOp(highOp);
        if (lowIsCast && highIsCast) {
            // The cast-offset form of the addptr shape: matching signedness
            // preserves the offset mapping, so compare the integer sources and
            // run the wrap proof at their width instead of comparing only the
            // peeled bases.
            if (isUnsignedScalarIndexCastOp(lowOp) !=
                isUnsignedScalarIndexCastOp(highOp)) {
                return false;
            }
            Value lowSource = lowOp->getOperand(0);
            Value highSource = highOp->getOperand(0);
            if (lowSource.getType() != highSource.getType() ||
                !lowSource.getType().isInteger()) {
                return false;
            }
            return isKnownAdjacentIntegerCore(lowSource, highSource, increment);
        }
    }
    return isKnownAdjacentIntegerCore(low, high, increment);
}

std::optional<int64_t>
mlir::pto::getKnownAddressDifferenceBytes(Value from, Value to) {
  func::FuncOp func = from ? from.getParentRegion()->getParentOfType<func::FuncOp>()
                           : func::FuncOp();
  if (!func || !to ||
      to.getParentRegion()->getParentOfType<func::FuncOp>() != func) {
    return std::nullopt;
  }
  PTOValueEvolutionAnalysis valueEvolution(func);
  auto fromInfo = normalizePointer(from, valueEvolution);
  auto toInfo = normalizePointer(to, valueEvolution);
  if (!fromInfo || !toInfo || fromInfo->root != toInfo->root ||
      fromInfo->elementBytes != toInfo->elementBytes) {
    return std::nullopt;
  }
  auto fromPoint = valueEvolution.getPointExpression(fromInfo->offset);
  auto toPoint = valueEvolution.getPointExpression(toInfo->offset);
  if (!fromPoint || !toPoint) {
    return std::nullopt;
  }
  auto differenceExpr = makePTOSubExpr(*toPoint.value, *fromPoint.value);
  auto difference = normalizePTOLinearExpr(differenceExpr);
  if (!difference) {
    return std::nullopt;
  }
  if (!difference->terms.empty()) {
    return std::nullopt;
  }
  int64_t result;
  if (llvm::MulOverflow(difference->constant, fromInfo->elementBytes, result) != 0) {
    return std::nullopt;
  }
  return result;
}

PTOAddressAnalysis::PTOAddressAnalysis(func::FuncOp func,
                                       AnalysisManager &analysisManager)
    : func(func),
      valueEvolution(
          analysisManager
              .getAnalysis<PTOValueEvolutionAnalysis, func::FuncOp>()) {}

PTOAddressAnalysis::PTOAddressAnalysis(Operation *operation,
                                       AnalysisManager &analysisManager)
    : PTOAddressAnalysis(cast<func::FuncOp>(operation), analysisManager) {}

PTOAddressAnalysis::PTOAddressAnalysis(
    func::FuncOp func, PTOValueEvolutionAnalysis &valueEvolution)
    : func(func), valueEvolution(valueEvolution) {}

PTOAnalysisResult<SmallVector<PTOAddressExpr>>
PTOAddressAnalysis::getAddresses(Operation *operation) {
  auto semantics = dyn_cast<VPTOAddressSemanticsOpInterface>(operation);
  if (!semantics) {
    return PTOAnalysisResult<SmallVector<PTOAddressExpr>>::unknown(
        PTOAnalysisUnknownReason::UnsupportedOperation);
  }

  SmallVector<PTOAddressExpr> addresses;
  VPTOAddressSemantics contract = semantics.getVPTOAddressSemantics();
  for (const VPTOAddressAccess &access : contract.currentAccesses) {
    Value base = access.baseOperand->get();
    auto elementBytes = getVPTOAddressUnitBytes(
        operation, VPTOAddressUnit::Element, base);
    if (!elementBytes) {
      return PTOAnalysisResult<SmallVector<PTOAddressExpr>>::unknown(
          PTOAnalysisUnknownReason::UnknownElementSize);
    }

    PTOAddressExpr address;
    address.currentBase = base;
    address.rootOrBase = base;
    address.elementBytes = *elementBytes;
    address.elementOffset = makePTOConstantExpr(0);

    while (auto addPointer =
               address.rootOrBase.getDefiningOp<AddPtrOp>()) {
      auto parentElementBytes = getVPTOAddressUnitBytes(
          operation, VPTOAddressUnit::Element, addPointer.getPtr());
      if (!parentElementBytes || *parentElementBytes != *elementBytes) {
        break;
      }
      address.elementOffset = makePTOAddExpr(
          address.elementOffset,
          valueEvolution.getExpr(addPointer.getOffset()),
          addPointer.getOffset().getType());
      address.rootOrBase = addPointer.getPtr();
    }

    if (access.offset) {
      auto unitBytes = getVPTOAddressUnitBytes(
          operation, access.offset->unit, access.offset->elementTypeSource);
      Value offset = access.offset->operand->get();
      address.offset = PTOTypedAddressOffset{
          offset, valueEvolution.getExpr(offset), access.offset->unit,
          unitBytes};
    }
    addresses.push_back(std::move(address));
  }
  return PTOAnalysisResult<SmallVector<PTOAddressExpr>>::known(
      std::move(addresses));
}

PTOAnalysisResult<PTOTypedExprRef>
PTOAddressAnalysis::getPointerDelta(Value pointer, scf::ForOp loop) {
  if (loop.isDefinedOutsideOfLoop(pointer)) {
    return PTOAnalysisResult<PTOTypedExprRef>::known(
        makePTOConstantExpr(0));
  }

  if (auto addPointer = pointer.getDefiningOp<AddPtrOp>()) {
    auto baseDelta = getPointerDelta(addPointer.getPtr(), loop);
    auto offsetEvolution =
        valueEvolution.getEvolution(addPointer.getOffset(), loop);
    if (!baseDelta || !offsetEvolution) {
      return PTOAnalysisResult<PTOTypedExprRef>::unknown(
          !baseDelta ? baseDelta.reason : offsetEvolution.reason);
    }
    return PTOAnalysisResult<PTOTypedExprRef>::known(makePTOAddExpr(
        *baseDelta.value, offsetEvolution.value->step,
        offsetEvolution.value->step->type));
  }

  auto iterArg = dyn_cast<BlockArgument>(pointer);
  if (
      !iterArg || iterArg.getOwner() != loop.getBody() ||
      iterArg.getArgNumber() == 0) {
    return PTOAnalysisResult<PTOTypedExprRef>::unknown(
        PTOAnalysisUnknownReason::UnsupportedOperation);
  }

  unsigned index = iterArg.getArgNumber() - 1;
  auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
  Value yielded = yield.getOperand(index);
  PTOTypedExprRef increment = makePTOConstantExpr(0);
  while (auto addPointer = yielded.getDefiningOp<AddPtrOp>()) {
    increment = makePTOAddExpr(
        increment, valueEvolution.getExpr(addPointer.getOffset()),
        addPointer.getOffset().getType());
    yielded = addPointer.getPtr();
  }
  if (yielded != iterArg) {
    return PTOAnalysisResult<PTOTypedExprRef>::unknown(
        PTOAnalysisUnknownReason::NonAffineRecurrence);
  }
  return PTOAnalysisResult<PTOTypedExprRef>::known(std::move(increment));
}

PTOAnalysisResult<PTOTypedExprRef>
PTOAddressAnalysis::getOffsetEvolutionDeltaBytes(const PTOAddressExpr &address,
                                                 scf::ForOp loop) {
  if (!address.offset) {
    return PTOAnalysisResult<PTOTypedExprRef>::known(makePTOConstantExpr(0));
  }
  if (!address.offset->unitBytes) {
    return PTOAnalysisResult<PTOTypedExprRef>::unknown(
        PTOAnalysisUnknownReason::UnknownUnitSize);
  }
  auto offsetEvolution =
      valueEvolution.getEvolution(address.offset->sourceValue, loop);
  if (!offsetEvolution) {
    return PTOAnalysisResult<PTOTypedExprRef>::unknown(offsetEvolution.reason);
  }
  return scaleExpression(offsetEvolution.value->step,
                         *address.offset->unitBytes, 1);
}

PTOAnalysisResult<PTOTypedExprRef>
PTOAddressAnalysis::getDeltaBytes(const PTOAddressExpr &address,
                                  scf::ForOp loop) {
  auto rootDelta = getPointerDelta(address.rootOrBase, loop);
  PTOTypedExprRef elementDelta;
  if (isZero(address.elementOffset)) {
    elementDelta = makePTOConstantExpr(0);
  } else {
    auto evolution =
        valueEvolution.getEvolution(address.elementOffset, loop);
    if (!evolution) {
      return PTOAnalysisResult<PTOTypedExprRef>::unknown(evolution.reason);
    }
    elementDelta = evolution.value->step;
  }

  if (!rootDelta) {
    return rootDelta;
  }
  PTOTypedExprRef pointerElementDelta =
      makePTOAddExpr(*rootDelta.value, elementDelta,
                     elementDelta ? elementDelta->type : Type());
  auto pointerBytes =
      scaleExpression(pointerElementDelta, address.elementBytes, 1);
  if (!pointerBytes) {
    return pointerBytes;
  }

  auto offsetBytesResult = getOffsetEvolutionDeltaBytes(address, loop);
  if (!offsetBytesResult) {
    return offsetBytesResult;
  }
  PTOTypedExprRef offsetBytes = *offsetBytesResult.value;

  PTOTypedExprRef result =
      makePTOAddExpr(*pointerBytes.value, offsetBytes,
                     offsetBytes ? offsetBytes->type : Type());
  if (isZero(result)) {
    return PTOAnalysisResult<PTOTypedExprRef>::known(
        makePTOConstantExpr(0, result ? result->type : Type()));
  }
  return PTOAnalysisResult<PTOTypedExprRef>::known(std::move(result));
}

PTOAnalysisResult<PTOTypedExprRef>
PTOAddressAnalysis::convertDeltaToUnit(const PTOTypedExprRef &deltaBytes,
                                       int64_t targetUnitBytes) const {
  return scaleExpression(deltaBytes, 1, targetUnitBytes);
}

PTOAnalysisResult<PTOTypedExprRef>
PTOAddressAnalysis::getDeltaInUnit(const PTOAddressExpr &address,
                                   scf::ForOp loop,
                                   int64_t targetUnitBytes) {
  auto bytes = getDeltaBytes(address, loop);
  if (!bytes) {
    return bytes;
  }
  return convertDeltaToUnit(*bytes.value, targetUnitBytes);
}

PTOAnalysisResult<PTOTypedExprRef>
PTOAddressAnalysis::getPointerDifference(const PTOAddressExpr &from,
                                         const PTOAddressExpr &to, bool retainCastBoundaries) {
  if (from.rootOrBase != to.rootOrBase ||
      from.elementBytes != to.elementBytes) {
    return PTOAnalysisResult<PTOTypedExprRef>::unknown(
        PTOAnalysisUnknownReason::DifferentBase);
  }
    auto point = [this, retainCastBoundaries](const PTOTypedExprRef& expression) {
        return retainCastBoundaries
            ? PTOAnalysisResult<PTOTypedExprRef>::known(valueEvolution.getConservativePointExpression(expression))
            : valueEvolution.getPointExpression(expression);
    };
  auto fromOffset = point(from.elementOffset);
  auto toOffset = point(to.elementOffset);
  if (!fromOffset || !toOffset) {
    return PTOAnalysisResult<PTOTypedExprRef>::unknown(
        !fromOffset ? fromOffset.reason : toOffset.reason);
  }
  return PTOAnalysisResult<PTOTypedExprRef>::known(
      makePTOSubExpr(*toOffset.value, *fromOffset.value,
                     (*toOffset.value)->type));
}

PTOAnalysisResult<PTOTypedExprRef>
PTOAddressAnalysis::getOffsetPointBytes(
    const std::optional<PTOTypedAddressOffset> &offset, bool retainCastBoundaries) {
  if (!offset) {
    return PTOAnalysisResult<PTOTypedExprRef>::known(makePTOConstantExpr(0));
  }
  if (!offset->unitBytes) {
    return PTOAnalysisResult<PTOTypedExprRef>::unknown(
        PTOAnalysisUnknownReason::UnknownUnitSize);
  }
  auto pointValue = retainCastBoundaries
      ? PTOAnalysisResult<PTOTypedExprRef>::known(valueEvolution.getConservativePointExpression(offset->value))
      : valueEvolution.getPointExpression(offset->value);
  if (!pointValue) {
    return pointValue;
  }
  return scaleExpression(*pointValue.value, *offset->unitBytes, 1);
}

PTOAnalysisResult<PTOTypedExprRef>
PTOAddressAnalysis::getDifferenceBytes(const PTOAddressExpr &from,
                                       const PTOAddressExpr &to, bool retainCastBoundaries) {
  auto pointerDifference = getPointerDifference(from, to, retainCastBoundaries);
  if (!pointerDifference) {
    return pointerDifference;
  }
  auto pointerBytes =
      scaleExpression(*pointerDifference.value, to.elementBytes, 1);
  if (!pointerBytes) {
    return pointerBytes;
  }

  auto fromOffsetResult = getOffsetPointBytes(from.offset, retainCastBoundaries);
  if (!fromOffsetResult) {
    return fromOffsetResult;
  }
  PTOTypedExprRef fromOffsetBytes = *fromOffsetResult.value;

  auto toOffsetResult = getOffsetPointBytes(to.offset, retainCastBoundaries);
  if (!toOffsetResult) {
    return toOffsetResult;
  }
  PTOTypedExprRef toOffsetBytes = *toOffsetResult.value;

  PTOTypedExprRef offsetDifference =
      makePTOSubExpr(toOffsetBytes, fromOffsetBytes,
                     toOffsetBytes ? toOffsetBytes->type : Type());
  PTOTypedExprRef result =
      makePTOAddExpr(*pointerBytes.value, offsetDifference,
                     offsetDifference ? offsetDifference->type : Type());
  if (isZero(result)) {
    return PTOAnalysisResult<PTOTypedExprRef>::known(
        makePTOConstantExpr(0, result ? result->type : Type()));
  }
  return PTOAnalysisResult<PTOTypedExprRef>::known(std::move(result));
}

using ReadEnvelopeRange = std::pair<std::optional<int64_t>, std::optional<int64_t>>;

static std::optional<int64_t> getReadEnvelopeBound(const APInt& bits, bool isUnsigned)
{
    if (isUnsigned) {
        return bits.getActiveBits() <= 63 ? std::optional<int64_t>(bits.getZExtValue()) : std::nullopt;
    }
    return bits.isSignedIntN(kSignExtendedIntBitWidth) ? std::optional<int64_t>(bits.getSExtValue()) : std::nullopt;
}

static std::pair<std::optional<int64_t>, std::optional<int64_t>> getReadEnvelopeRange(
    Value value, PTOReadEnvelopeStrideInterpretation interpretation)
{
    using StrideInterpretation = PTOReadEnvelopeStrideInterpretation;
    std::optional<int64_t> minimum;
    std::optional<int64_t> maximum;
    IntegerAttr constant;
    if (matchPattern(value, m_Constant(&constant))) {
        auto bound = getReadEnvelopeBound(constant.getValue(), interpretation == StrideInterpretation::Unsigned);
        return {bound, bound};
    }
    Operation* anchor = value.getDefiningOp();
    if (!anchor) {
        anchor = value.getParentBlock()->getParentOp();
    }
    auto loop = dyn_cast_or_null<scf::ForOp>(anchor);
    if (!loop && anchor) {
        loop = anchor->getParentOfType<scf::ForOp>();
    }
    auto func = anchor ? anchor->getParentOfType<func::FuncOp>() : func::FuncOp();
    if (!loop || !func) {
        return std::make_pair(minimum, maximum);
    }
    PTOValueEvolutionAnalysis evolution(func);
    auto range = evolution.getRange(value, loop);
    if (!range) {
        return std::make_pair(minimum, maximum);
    }
    // An unsigned declaration must not reinterpret a signed range that can
    // reach below zero.  A nonnegative signed range is identical under both
    // interpretations, so it stays usable; a signed range below zero is
    // conservatively Unknown.
    if (interpretation == StrideInterpretation::Unsigned && !range.value->unsignedInterpretation) {
        const APInt& lower = range.value->lowerInclusive;
        const APInt& upper = range.value->upperInclusive;
        bool lowerNonNegative = lower.isSignedIntN(kSignExtendedIntBitWidth) && !lower.isNegative();
        bool upperNonNegative = upper.isSignedIntN(kSignExtendedIntBitWidth) && !upper.isNegative();
        if (!lowerNonNegative || !upperNonNegative) {
            return std::make_pair(minimum, maximum);
        }
    }
    minimum = getReadEnvelopeBound(range.value->lowerInclusive, range.value->unsignedInterpretation);
    maximum = getReadEnvelopeBound(range.value->upperInclusive, range.value->unsignedInterpretation);
    return std::make_pair(minimum, maximum);
}

static PTOReadEnvelopeProof unknownReadEnvelope(StringRef reason)
{
    return {PTOReadEnvelopeStatus::Unknown, reason.str()};
}

static std::optional<PTOReadEnvelopeProof> addReadEnvelopeStrideTerm(
    ReadEnvelopeRange& range, Value stride, int64_t multiplier, PTOReadEnvelopeStrideInterpretation interpretation)
{
    auto& [minimum, maximum] = range;
    if (!stride || multiplier == 0) {
        return std::nullopt;
    }
    auto [strideMin, strideMax] = getReadEnvelopeRange(stride, interpretation);
    if (!minimum || !maximum || !strideMin || !strideMax || *strideMax < *strideMin) {
        return unknownReadEnvelope("read envelope requires a proven row stride range");
    }
    int64_t lowerDelta;
    int64_t upperDelta;
    int64_t lower;
    int64_t upper;
    if (llvm::MulOverflow(*strideMin, multiplier, lowerDelta) ||
        llvm::MulOverflow(*strideMax, multiplier, upperDelta) || llvm::AddOverflow(*minimum, lowerDelta, lower) ||
        llvm::AddOverflow(*maximum, upperDelta, upper)) {
        return unknownReadEnvelope("read row offset overflows int64");
    }
    minimum = lower;
    maximum = upper;
    return std::nullopt;
}

static std::optional<PTOReadEnvelopeProof> checkReadEnvelopeView(
    Value source, MemRefType memref, int64_t readBytes, int64_t logicalBytes, int64_t blockBytes)
{
    using Status = PTOReadEnvelopeStatus;
    // An unrounded read entirely inside a static unit-stride view is safe
    // without treating the view as its underlying allocation. Rounded reads
    // still require base-address provenance and the existing alignment proof.
    bool contiguousView = false;
    if (memref && memref.hasStaticShape() && memref.getRank() == 1 && blockBytes == 0) {
        SmallVector<int64_t> strides;
        int64_t viewOffset = 0;
        contiguousView = succeeded(getPTOMemRefStridesAndOffset(memref, strides, viewOffset)) && strides.size() == 1 &&
                         strides.front() == 1;
    }
    if (!memref || !memref.hasStaticShape() || (!memref.getLayout().isIdentity() && !contiguousView)) {
        if (readBytes == logicalBytes && blockBytes == 0) {
            return PTOReadEnvelopeProof{Status::Proven, {}};
        }
        return unknownReadEnvelope("read envelope requires a static identity memref");
    }
    // Unrounded unit-stride reads use the view's own extent. Other view reads
    // require composing offsets/strides with allocation provenance; never use
    // a view's extent as the originating allocation for rounded accesses.
    // `pto.assume_divisible` is a value-only wrapper, so provenance must look
    // through it: the fact does not change the underlying view.
    Value provenance = source;
    while (auto assume = provenance.getDefiningOp<AssumeDivisibleOp>()) {
        provenance = assume.getValue();
    }
    if (Operation* definition = provenance.getDefiningOp()) {
        StringRef name = definition->getName().getStringRef();
        if (!contiguousView && name != "memref.alloc" && name != "memref.alloca" && name != "memref.get_global") {
            return unknownReadEnvelope("read envelope has unproven memref view provenance");
        }
    }
    return std::nullopt;
}

static std::optional<PTOReadEnvelopeProof> getRoundedReadFootprint(
    Value source, Value offset, MemRefType memref, Value stride, int64_t elementBytes, int64_t blockBytes,
    int64_t strideMultiplier, int64_t unsignedStrideMultiplier, int64_t readBytes, int64_t& remainder,
    int64_t& footprint)
{
    if (blockBytes == 0 || blockBytes < 0) {
        return unknownReadEnvelope("rounded read footprint requires a positive block size");
    }
    auto known = getKnownAddressRemainderBytes(source, offset, memref.getElementType(), blockBytes);
    if (!known) {
        return unknownReadEnvelope("read envelope requires a fixed address remainder");
    }
    remainder = *known;
    if (stride && (strideMultiplier != 0 || unsignedStrideMultiplier != 0)) {
        auto strideRemainder = getKnownIndexRemainder(stride, blockBytes / std::gcd(blockBytes, elementBytes));
        if (!strideRemainder) {
            return unknownReadEnvelope("read envelope requires a fixed row stride remainder");
        }
        // Reduce before multiplying: each term stays below blockBytes squared.
        int64_t delta = (*strideRemainder * (elementBytes % blockBytes)) % blockBytes;
        int64_t multiplierRemainder =
            (strideMultiplier % blockBytes + unsignedStrideMultiplier % blockBytes) % blockBytes;
        delta = (delta * multiplierRemainder) % blockBytes;
        remainder = normalizeRemainder(remainder + delta, blockBytes);
    }
    int64_t rounded;
    if (llvm::AddOverflow(readBytes, remainder, rounded) || llvm::AddOverflow(rounded, blockBytes - 1, rounded)) {
        return unknownReadEnvelope("rounded read extent overflows int64");
    }
    footprint = rounded / blockBytes * blockBytes;
    return std::nullopt;
}

static PTOReadEnvelopeProof checkReadEnvelopeBounds(
    Value source, Value offset, MemRefType memref, Value stride, int64_t elementBytes, int64_t minimum, int64_t maximum,
    int64_t readBytes, int64_t blockBytes, int64_t strideMultiplier, int64_t unsignedStrideMultiplier)
{
    using Status = PTOReadEnvelopeStatus;
    int64_t allocationBytes = elementBytes;
    for (int64_t dimension : memref.getShape()) {
        if (llvm::MulOverflow(allocationBytes, dimension, allocationBytes)) {
            return unknownReadEnvelope("read allocation extent overflows int64");
        }
    }
    int64_t begin;
    int64_t maximumBegin;
    if (llvm::MulOverflow(minimum, elementBytes, begin) || llvm::MulOverflow(maximum, elementBytes, maximumBegin)) {
        return unknownReadEnvelope("read offset overflows int64");
    }
    int64_t remainder = 0;
    int64_t footprint = readBytes;
    if (blockBytes) {
        if (auto proof = getRoundedReadFootprint(
            source, offset, memref, stride, elementBytes, blockBytes, strideMultiplier, unsignedStrideMultiplier,
            readBytes, remainder, footprint)) {
            return *proof;
        }
    }
    int64_t end;
    if (llvm::SubOverflow(begin, remainder, begin) || llvm::SubOverflow(maximumBegin, remainder, maximumBegin) ||
        llvm::AddOverflow(maximumBegin, footprint, end)) {
        return unknownReadEnvelope("read envelope overflows int64");
    }
    if (begin < 0 || end > allocationBytes) {
        return {Status::Disproven, "physical read envelope exceeds static memref extent"};
    }
    return {Status::Proven, {}};
}

static std::optional<PTOReadEnvelopeProof> validateReadEnvelope(
    Value stride, int64_t readBytes, int64_t logicalBytes, int64_t blockBytes, int64_t strideMultiplier,
    int64_t unsignedStrideMultiplier)
{
    if (readBytes <= 0 || logicalBytes <= 0 || readBytes < logicalBytes || (blockBytes != 0 && blockBytes != 32) ||
        strideMultiplier < 0 || unsignedStrideMultiplier < 0 ||
        (!stride && (strideMultiplier != 0 || unsignedStrideMultiplier != 0))) {
        return unknownReadEnvelope("invalid generated read envelope");
    }
    if (stride && !stride.getType().isIntOrIndex()) {
        return unknownReadEnvelope("read envelope requires an integer row stride");
    }
    // The second term models the raw 16-bit hardware block field. Its
    // signed/unsigned difference is a multiple of every supported byte alignment.
    if (unsignedStrideMultiplier && (!stride || !stride.getType().isSignlessInteger(16))) {
        return unknownReadEnvelope("mixed read envelope requires an i16 stride");
    }
    return std::nullopt;
}

PTOReadEnvelopeProof mlir::pto::proveReadEnvelope(
    Value source, Value offset, int64_t readBytes, int64_t logicalBytes, int64_t blockBytes, Value stride,
    int64_t strideMultiplier, PTOReadEnvelopeStrideInterpretation strideInterpretation,
    int64_t unsignedStrideMultiplier)
{
    using Status = PTOReadEnvelopeStatus;
    using StrideInterpretation = PTOReadEnvelopeStrideInterpretation;
    if (auto proof = validateReadEnvelope(
        stride, readBytes, logicalBytes, blockBytes, strideMultiplier, unsignedStrideMultiplier)) {
        return *proof;
    }
    auto memref = dyn_cast<MemRefType>(source.getType());
    if (auto proof = checkReadEnvelopeView(source, memref, readBytes, logicalBytes, blockBytes)) {
        return *proof;
    }
    auto elementBytes = getElementBytes(source);
    if (!elementBytes) {
        return unknownReadEnvelope("read envelope requires byte-addressable elements");
    }
    auto offsetRange = getReadEnvelopeRange(offset, StrideInterpretation::Signed);
    auto& [minimum, maximum] = offsetRange;
    if (auto failure = addReadEnvelopeStrideTerm(offsetRange, stride, strideMultiplier, strideInterpretation)) {
        return *failure;
    }
    if (auto failure =
            addReadEnvelopeStrideTerm(offsetRange, stride, unsignedStrideMultiplier, StrideInterpretation::Unsigned)) {
        return *failure;
    }
    if (!minimum || !maximum || *maximum < *minimum) {
        return unknownReadEnvelope("read envelope requires a proven offset range");
    }
    if (*minimum < 0) {
        return {Status::Disproven, "negative read offset"};
    }
    return checkReadEnvelopeBounds(
        source, offset, memref, stride, *elementBytes, *minimum, *maximum, readBytes, blockBytes, strideMultiplier,
        unsignedStrideMultiplier);
}
