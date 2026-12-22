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

static std::optional<int64_t> getKnownIndexRemainder(Value value,
                                                     int64_t modulus,
                                                     unsigned depth);

// Defined with the pointer rules below; the index rules call it too because
// pto.assume_divisible is value-attached and works on integer address values.
static std::optional<int64_t> getDeclaredDivisibleRemainder(
    AssumeDivisibleOp assume, int64_t modulus);

// A ForOp induction variable is congruent to its lower bound modulo `modulus`
// only when the step is a multiple of the modulus (remainder 0).
static std::optional<int64_t>
indexRemainderFromInductionVar(BlockArgument blockArgument, Value value,
                               int64_t modulus, unsigned depth) {
  auto forOp =
      dyn_cast_or_null<scf::ForOp>(blockArgument.getOwner()->getParentOp());
  if (!forOp || forOp.getInductionVar() != value) {
    return std::nullopt;
  }
  auto lower = getKnownIndexRemainder(forOp.getLowerBound(), modulus, depth + 1);
  auto step = getKnownIndexRemainder(forOp.getStep(), modulus, depth + 1);
  if (lower && step && *step == 0) {
    return lower;
  }
  return std::nullopt;
}

// Forward the remainder query through width/index-preserving casts. Returns
// true when `value` is such a cast; the forwarded result is written to `out`.
static bool tryIndexRemainderThroughCast(Value value, int64_t modulus, unsigned depth, std::optional<int64_t>& out)
{
    Operation* op = value.getDefiningOp();
    if (isScalarIndexCastOp(op) || isScalarExtOp(op)) {
        out = getKnownIndexRemainder(op->getOperand(0), modulus, depth + 1);
        return true;
    }
    if (isScalarTruncOp(op)) {
        // Truncation preserves the low bits used for power-of-two alignment.
        auto type = value.getType();
        bool preservesLowBits = llvm::isPowerOf2_64(modulus) && type.getIntOrFloatBitWidth() >= llvm::Log2_64(modulus);
        if (preservesLowBits) {
            out = getKnownIndexRemainder(op->getOperand(0), modulus, depth + 1);
        }
        return true;
    }
    if (auto cast = value.getDefiningOp<UnrealizedConversionCastOp>()) {
        bool isSingleCast = cast->getNumOperands() == 1 && cast->getNumResults() == 1;
        if (isSingleCast) {
            out = getKnownIndexRemainder(cast.getOperand(0), modulus, depth + 1);
            return true;
        }
    }
    return false;
}

// Combine remainders of arithmetic add/sub/mul operands. Returns true when
// `value` is such a binary op; the combined result is written to `out`.
static bool tryIndexRemainderThroughBinaryOp(Value value, int64_t modulus,
                                             unsigned depth,
                                             std::optional<int64_t> &out) {
    Operation* op = value.getDefiningOp();
    if (!isScalarAddOp(op) && !isScalarSubOp(op) && !isScalarMulOp(op)) {
        return false;
    }
    auto lhs = getKnownIndexRemainder(getScalarLhs(op), modulus, depth + 1);
    auto rhs = getKnownIndexRemainder(getScalarRhs(op), modulus, depth + 1);
    if (isScalarAddOp(op)) {
        out = lhs && rhs ? std::optional<int64_t>(normalizeRemainder(*lhs + *rhs, modulus)) : std::nullopt;
        return true;
    }
    if (isScalarSubOp(op)) {
        out = lhs && rhs ? std::optional<int64_t>(normalizeRemainder(*lhs - *rhs, modulus)) : std::nullopt;
        return true;
    }
    if ((lhs && *lhs == 0) || (rhs && *rhs == 0)) {
        out = 0;
        return true;
    }
    out = lhs && rhs ? std::optional<int64_t>(normalizeRemainder(*lhs * *rhs, modulus)) : std::nullopt;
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
    auto trueRemainder = getKnownIndexRemainder(select.getTrueValue(), modulus, depth + 1);
    auto falseRemainder = getKnownIndexRemainder(select.getFalseValue(), modulus, depth + 1);
    out = trueRemainder && falseRemainder && *trueRemainder == *falseRemainder ? trueRemainder : std::nullopt;
    return true;
}

static std::optional<int64_t> getKnownPointerRemainder(
    Value pointer, int64_t alignmentBytes, unsigned depth);

static std::optional<int64_t> getKnownIndexRemainder(Value value, int64_t modulus, unsigned depth = 0)
{
    if (modulus <= 1) {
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
        return getKnownIndexRemainder(assume.getValue(), modulus, depth + 1);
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
    // A CV helper captures the aligned owning address. Follow only a
    // borrowed tile with the exact typed-pointer / i64 round trip. Other
    // tile arguments, dynamic views and unplanned addresses remain unknown.
    if (auto addr = pointer.getDefiningOp<TileBufAddrOp>()) {
        auto tile = addr.getSrc().getDefiningOp<AllocTileOp>();
        if (!tile || !tile->hasAttr("pto.cv.borrowed") || !tile.getAddr()) {
            return std::nullopt;
        }
        auto cast = tile.getAddr().getDefiningOp<CastPtrOp>();
        if (cast && cast.getInput().getType() == pointer.getType()) {
            return getKnownPointerRemainder(cast.getInput(), alignmentBytes, depth + 1);
        }
        return std::nullopt;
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
            // Folding the captured tile address in a prepared helper can
            // leave ptr -> i64 -> ptr. Preserve an explicit divisibility
            // fact through that exact round trip, never through a truncation,
            // address arithmetic or a change of element/address space.
            if (input.getType().isInteger(64)) {
                auto source = input.getDefiningOp<CastPtrOp>();
                auto function = cast->getParentOfType<func::FuncOp>();
                if (source && function && function->hasAttr("pto.cv.prepared_vf") &&
                    source.getInput().getType() == pointer.getType()) {
                    return getKnownPointerRemainder(source.getInput(), alignmentBytes, depth + 1);
                }
            }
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

} // namespace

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
