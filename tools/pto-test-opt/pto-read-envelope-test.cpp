// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

//===- read_envelope_unsigned_test.cpp - Native affine-stride proof test -===//
//
// Directly exercises the native read-envelope proof.  This test is independent
// of the generated catalog: it constructs a static identity memref, a constant
// or dynamic i16 stride, and calls proveReadEnvelope through both the public
// API and the generated-descriptor parser in getVMIPATReadSafety.
//
// The positive/negative pair is the i16 bit pattern 0x8000:
//   * signed  -> -32768, so the affine row offset is negative and Disproven;
//   * unsigned -> 32768, so the same descriptor proves against a large memref.
// The 0x0000, 0x7fff, and 0xffff patterns cover the interval endpoints.
//
// Built as pto-read-envelope-test and run by the VMIPAT lit suite.
// Also tests the generic logical all-active mask operand fact independently of
// any consumer pattern, including bounded ensure-mask conversion provenance.
// Memref-port cases distinguish identity layouts from static rank-one views.
// The short-read catalog check also verifies both real load candidates and
// their shared costs without depending on generated pattern identifiers.
//
//===----------------------------------------------------------------------===//

#include "PTO/Analysis/PTOAddressAnalysis.h"
#include "PTO/IR/PTO.h"
#include "PTO/Transforms/VMIPATPatterns.h"
#include "PTO/Transforms/VMILayoutCostModel.h"

#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"

#include <cstdint>
#include <cstdio>
#include <string>

namespace {

using namespace mlir;
using namespace mlir::pto;

constexpr int64_t kReadBytes = 32;
constexpr int64_t kLogicalBytes = 32;
constexpr int64_t kBlockBytes = 32;
constexpr int64_t kMultiplier = 120;
constexpr int64_t kAllocationElements = 8000000;

int failures = 0;

void report(const std::string &name, const PTOReadEnvelopeProof &proof,
            PTOReadEnvelopeStatus expected, StringRef reasonNeedle = {}) {
  bool statusOk = proof.status == expected;
  bool reasonOk = reasonNeedle.empty() || StringRef(proof.reason).contains(reasonNeedle);
  if (!statusOk || !reasonOk) {
    ++failures;
  }
  const char *status = proof.status == PTOReadEnvelopeStatus::Proven
                           ? "Proven"
                           : proof.status == PTOReadEnvelopeStatus::Unknown
                                 ? "Unknown"
                                 : "Disproven";
  std::printf("%-42s %-10s %s%s\n", name.c_str(), status,
              proof.reason.empty() ? "-" : proof.reason.c_str(),
              (statusOk && reasonOk) ? "" : "  [EXPECTATION MISMATCH]");
}

Value makeI16(OpBuilder &builder, Location loc, uint16_t bits) {
  auto type = IntegerType::get(builder.getContext(), 16);
  auto attr = IntegerAttr::get(type, APInt(16, bits));
  return builder.create<arith::ConstantOp>(loc, attr);
}

Value makeI64(OpBuilder &builder, Location loc, uint64_t bits) {
  auto type = IntegerType::get(builder.getContext(), 64);
  auto attr = IntegerAttr::get(type, APInt(64, bits));
  return builder.create<arith::ConstantOp>(loc, attr);
}

Value makeF32(OpBuilder &builder, Location loc) {
  auto type = Float32Type::get(builder.getContext());
  return builder.create<arith::ConstantOp>(loc, FloatAttr::get(type, 1.0));
}

Operation *makeProbeOp(OpBuilder &builder, Location loc, Value source,
                       Value offset, Value stride) {
  OperationState state(loc, "test.read_envelope");
  state.addOperands({source, offset, stride});
  return builder.create(state);
}

void checkDirect(Value source, Value offset, Value stride, StringRef label,
                 PTOReadEnvelopeStrideInterpretation interpretation,
                 PTOReadEnvelopeStatus expected, StringRef reasonNeedle = {}) {
  PTOReadEnvelopeProof proof = proveReadEnvelope(
      source, offset, kReadBytes, kLogicalBytes, kBlockBytes, stride,
      kMultiplier, interpretation);
  std::string name = (Twine(label) + " " +
                      (interpretation == PTOReadEnvelopeStrideInterpretation::Unsigned
                           ? "unsigned"
                           : "signed"))
                         .str();
  report(name, proof, expected, reasonNeedle);
}

void checkDescriptor(Operation *op, StringRef condition, StringRef label,
                     PTOReadEnvelopeStatus expected,
                     StringRef reasonNeedle = {},
                     VMILoadSafetyPolicy policy = VMILoadSafetyPolicy::Policy) {
  PTOReadEnvelopeProof proof = getVMIPATReadSafety(op, condition, policy);
  report(label.str(), proof, expected, reasonNeedle);
}

void checkAlignmentDescriptor(Operation *op, StringRef condition, bool expected) {
  bool actual = matchesVMIPATOperandConditions(op, condition);
  if (actual != expected) {
    ++failures;
    std::fprintf(stderr, "alignment condition %s: got %d expected %d\n",
                 condition.str().c_str(), actual, expected);
  }
}

void checkContiguousMemRefPorts(MLIRContext &context) {
  struct Case {
    const char *type;
    bool contiguous;
    bool identity;
  };
  const Case cases[] = {
      {"memref<8xi32, #pto.address_space<vec>>", true, true},
      {"memref<?xi32, #pto.address_space<vec>>", true, true},
      {"memref<8xi32, strided<[1], offset: 3>, 6>", true, false},
      {"memref<8xi32, strided<[?], offset: 3>, #pto.address_space<vec>>", false, false},
      {"memref<*xi32, #pto.address_space<vec>>", false, false},
      {"memref<8xi32, strided<[1], offset: 3>, #pto.address_space<vec>>", true, false},
      {"memref<8xi32, strided<[2], offset: 3>, #pto.address_space<vec>>", false, false},
      {"memref<8xi32, strided<[1], offset: ?>, #pto.address_space<vec>>", false, false},
      {"memref<2x4xi32, #pto.address_space<vec>>", true, true},
      {"memref<8xi16, #pto.address_space<vec>>", false, false},
      {"memref<8xi32, #pto.address_space<gm>>", false, false}};
  for (const auto &item : cases) {
    Type type = parseType(item.type, &context);
    if (!type) {
      ++failures;
      std::fprintf(stderr, "cannot parse memref port test type: %s\n", item.type);
      continue;
    }
    bool contiguous = matchesVMIPATSourceType(
        type, "contiguous_memref:!pto.ptr<i32, ub>", &context);
    bool identity = matchesVMIPATSourceType(
        type, "identity_memref:!pto.ptr<i32, ub>", &context);
    if (contiguous != item.contiguous || identity != item.identity) {
      ++failures;
      std::fprintf(stderr, "memref port mismatch: %s\n", item.type);
    }
  }
}

void checkContiguousViewBounds(MLIRContext &context) {
  OpBuilder builder(&context);
  Block block;
  auto loc = builder.getUnknownLoc();
  auto type = MemRefType::get(
      {8}, builder.getI32Type(),
      StridedLayoutAttr::get(&context, 3, {1}));
  Value source = block.addArgument(type, loc);
  builder.setInsertionPointToEnd(&block);
  Value zero = builder.create<arith::ConstantIndexOp>(loc, 0);
  Value seven = builder.create<arith::ConstantIndexOp>(loc, 7);
  Value eight = builder.create<arith::ConstantIndexOp>(loc, 8);
  using Status = PTOReadEnvelopeStatus;
  report("view full extent", proveReadEnvelope(source, zero, 32, 32, 0),
         Status::Proven);
  report("view final element", proveReadEnvelope(source, seven, 4, 4, 0),
         Status::Proven);
  report("view exact read out of bounds", proveReadEnvelope(source, eight, 4, 4, 0),
         Status::Disproven, "exceeds static memref extent");
  report("view padded read out of bounds", proveReadEnvelope(source, seven, 8, 4, 0),
         Status::Disproven, "exceeds static memref extent");
  report("view rounded read needs provenance", proveReadEnvelope(source, zero, 32, 32, 32),
         Status::Unknown);
}

void checkViewAddressRemainders(MLIRContext &context) {
  const char *ir = R"mlir(
module {
  func.func @views(%base: memref<128xi32>, %boundary: memref<8xi32, strided<[1], offset: 3>>,
                   %dynamic: memref<8xi32, strided<[1], offset: ?>>,
                   %strided: memref<8xi32, strided<[2], offset: 8>>,
                   %negative: memref<8xi32, strided<[1], offset: -3>>,
                   %overflow: memref<8xi32, strided<[1], offset: 9223372036854775807>>) {
    %zero = arith.constant 0 : index
    %outer = memref.subview %base[3] [64] [1] : memref<128xi32> to memref<64xi32, strided<[1], offset: 3>>
    %nested = memref.subview %outer[5] [8] [1]
        : memref<64xi32, strided<[1], offset: 3>> to memref<8xi32, strided<[1], offset: 8>>
    %reset = memref.reinterpret_cast %outer to offset: [5], sizes: [8], strides: [1]
        : memref<64xi32, strided<[1], offset: 3>> to memref<8xi32, strided<[1], offset: 5>>
    %ptr = "pto.castptr"(%reset) : (memref<8xi32, strided<[1], offset: 5>>) -> !pto.ptr<i32, ub>
    %unknown = "probe.unknown"() : () -> memref<8xi32, strided<[1], offset: 3>>
    "probe.address"(%boundary, %zero) : (memref<8xi32, strided<[1], offset: 3>>, index) -> ()
    "probe.address"(%nested, %zero) : (memref<8xi32, strided<[1], offset: 8>>, index) -> ()
    "probe.address"(%reset, %zero) : (memref<8xi32, strided<[1], offset: 5>>, index) -> ()
    "probe.address"(%ptr, %zero) : (!pto.ptr<i32, ub>, index) -> ()
    "probe.address"(%unknown, %zero) : (memref<8xi32, strided<[1], offset: 3>>, index) -> ()
    "probe.address"(%dynamic, %zero) : (memref<8xi32, strided<[1], offset: ?>>, index) -> ()
    "probe.address"(%strided, %zero) : (memref<8xi32, strided<[2], offset: 8>>, index) -> ()
    "probe.address"(%negative, %zero) : (memref<8xi32, strided<[1], offset: -3>>, index) -> ()
    "probe.address"(%overflow, %zero)
        : (memref<8xi32, strided<[1], offset: 9223372036854775807>>, index) -> ()
    return
  }
})mlir";
  auto module = parseSourceString<ModuleOp>(ir, &context);
  if (!module) {
    ++failures;
    return;
  }
  const std::optional<int64_t> expected[] = {
      12, 0, 20, 0, std::nullopt, std::nullopt, 0, 20, std::nullopt};
  constexpr unsigned caseCount = 9;
  unsigned index = 0;
  module->walk([&index, &expected, &context](Operation *op) {
    if (op->getName().getStringRef() != "probe.address") {
      return;
    }
    auto actual = getKnownAddressRemainderBytes(
        op->getOperand(0), op->getOperand(1), IntegerType::get(&context, 32), 32);
    if (index >= caseCount || actual != expected[index]) {
      ++failures;
      std::fprintf(stderr, "view address remainder mismatch at case %u\n", index);
    }
    checkAlignmentDescriptor(op, "0,1=aligned32", index == 1 || index == 3);
    checkAlignmentDescriptor(op, "0,1=not_aligned32",
                             index == 0 || index == 2 || index == 4 || index == 7 || index == 8);
    ++index;
  });
  if (index != caseCount) {
    ++failures;
  }
}

void checkNaturalAlignment(MLIRContext &context) {
  const char *ir = R"mlir(
module {
  func.func @alignment(%unknown: i64) {
    %four = arith.constant 4 : i64
    %two = arith.constant 2 : i64
    %offset = arith.constant 0 : index
    %p4 = pto.castptr %four : i64 -> !pto.ptr<f32, ub>
    %p2 = pto.castptr %two : i64 -> !pto.ptr<f32, ub>
    %pu = pto.castptr %unknown : i64 -> !pto.ptr<f32, ub>
    "probe.address"(%p4, %offset) : (!pto.ptr<f32, ub>, index) -> ()
    "probe.address"(%p2, %offset) : (!pto.ptr<f32, ub>, index) -> ()
    "probe.address"(%pu, %offset) : (!pto.ptr<f32, ub>, index) -> ()
    return
  }
})mlir";
  auto module = parseSourceString<ModuleOp>(ir, &context);
  if (!module) {
    ++failures;
    return;
  }
  unsigned index = 0;
  module->walk([&index](Operation *op) {
    if (op->getName().getStringRef() != "probe.address") {
      return;
    }
    checkAlignmentDescriptor(op, "0,1=aligned2", index < 2);
    checkAlignmentDescriptor(op, "0,1=aligned4", index == 0);
    checkAlignmentDescriptor(op, "0,1=not_aligned32", true);
    checkAlignmentDescriptor(op, "0,1=aligned4;0,1=not_aligned32", index == 0);
    checkAlignmentDescriptor(op, "0,1=aligned3", false);
    ++index;
  });
  if (index != 3) {
    ++failures;
  }
}

void checkMaskFact(OpBuilder &builder, Value value, bool expected,
                   StringRef label) {
  OperationState state(builder.getUnknownLoc(), "test.mask_fact");
  state.addOperands(value);
  Operation *probe = builder.create(state);
  bool actual = matchesVMIPATOperandConditions(probe, "0=all_active_mask");
  bool malformed = matchesVMIPATOperandConditions(probe, "1=all_active_mask") ||
                   matchesVMIPATOperandConditions(probe, "0,0=all_active_mask") ||
                   matchesVMIPATOperandConditions(probe, "0=all_active_mask:1");
  if (actual != expected || malformed) {
    ++failures;
    std::fprintf(stderr, "all-active mask %s: got %d expected %d malformed %d\n",
                 label.str().c_str(), actual, expected, malformed);
  }
}

void checkAllActiveMasks(MLIRContext &context) {
  OpBuilder builder(&context);
  Location loc = builder.getUnknownLoc();
  auto contiguous = cast<VMIMaskType>(parseType(
      "!pto.vmi.mask<8xb8, #pto.vmi.layout<contiguous>>", &context));
  auto split = cast<VMIMaskType>(parseType(
      "!pto.vmi.mask<8xb8, #pto.vmi.layout<deinterleaved = 2>>", &context));
  auto wider = cast<VMIMaskType>(parseType(
      "!pto.vmi.mask<8xb16, #pto.vmi.layout<deinterleaved = 2>>", &context));
  auto wrongCount = cast<VMIMaskType>(parseType(
      "!pto.vmi.mask<64xb8, #pto.vmi.layout<contiguous>>", &context));
  auto unassigned = cast<VMIMaskType>(parseType("!pto.vmi.mask<8xb8>", &context));
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  auto function = func::FuncOp::create(
      loc, "mask_facts", builder.getFunctionType({builder.getIndexType(), contiguous}, {}));
  module->push_back(function);
  builder.setInsertionPointToStart(function.addEntryBlock());
  checkMaskFact(builder, function.getArgument(1), false, "dynamic mask");
  Value dynamicPrefix = builder.create<VMICreateMaskOp>(loc, contiguous, function.getArgument(0));
  checkMaskFact(builder, dynamicPrefix, false, "dynamic prefix");
  for (int64_t count : {-1, 0, 1, 7, 8, 9, 256}) {
    Value active = builder.create<arith::ConstantIndexOp>(loc, count);
    Value prefix = builder.create<VMICreateMaskOp>(loc, contiguous, active);
    checkMaskFact(builder, prefix, count >= 8, "constant prefix");
  }
  OperationState indexConstant(loc, "pto.constant");
  indexConstant.addTypes(builder.getIndexType());
  indexConstant.addAttribute("value", builder.getIndexAttr(8));
  Value indexEight = builder.create(indexConstant)->getResult(0);
  checkMaskFact(builder, builder.create<VMICreateMaskOp>(loc, contiguous, indexEight),
                true, "PTO index constant prefix");
  auto denseType = VectorType::get({8}, builder.getI1Type());
  SmallVector<APInt> bits(8, APInt(1, 1));
  auto full = DenseIntElementsAttr::get(denseType, bits);
  Value all = builder.create<VMIConstantMaskOp>(loc, contiguous, full);
  checkMaskFact(builder, all, true, "all logical lanes; padding unknown");
  checkMaskFact(builder, builder.create<VMIConstantMaskOp>(loc, split, full),
                true, "all logical lanes in another layout");
  if (matchesVMIPATType(split, contiguous)) {
    ++failures;
    std::fprintf(stderr, "all-active fact must not relax a pattern's layout constraint\n");
  }
  bits.back() = APInt(1, 0);
  auto partial = DenseIntElementsAttr::get(denseType, bits);
  checkMaskFact(builder, builder.create<VMIConstantMaskOp>(loc, contiguous, partial),
                false, "one inactive lane");
  bits.assign(8, APInt(1, 0));
  auto none = DenseIntElementsAttr::get(denseType, bits);
  checkMaskFact(builder, builder.create<VMIConstantMaskOp>(loc, contiguous, none),
                false, "zero mask");
  Value relaid = builder.create<VMIEnsureMaskLayoutOp>(loc, split, all);
  checkMaskFact(builder, relaid, true, "logical layout conversion");
  checkMaskFact(builder, builder.create<VMIEnsureMaskGranularityOp>(loc, wider, relaid),
                true, "logical granularity conversion");
  checkMaskFact(builder, builder.create<VMIEnsureMaskLayoutOp>(loc, split, dynamicPrefix),
                false, "ensure does not prove dynamic source");
  Value deep = all;
  for (unsigned depth = 1; depth <= 33; ++depth) {
    deep = builder.create<VMIEnsureMaskLayoutOp>(loc, contiguous, deep);
    checkMaskFact(builder, deep, depth <= 32, "bounded ensure chain");
  }
  // Deliberately malformed producers must fail the fact check without invoking
  // an op verifier or diagnosing speculatively during candidate matching.
  checkMaskFact(builder, builder.create<VMIEnsureMaskLayoutOp>(loc, wrongCount, all),
                false, "ensure changes logical count");
  checkMaskFact(builder, builder.create<VMIEnsureMaskLayoutOp>(loc, wider, all),
                false, "layout ensure changes granularity");
  checkMaskFact(builder, builder.create<VMIEnsureMaskLayoutOp>(loc, unassigned, all),
                false, "layout ensure missing assignment");
  checkMaskFact(builder, builder.create<VMIEnsureMaskGranularityOp>(loc, unassigned, all),
                false, "granularity ensure one missing assignment");
  checkMaskFact(builder, builder.create<VMIConstantMaskOp>(loc, wrongCount, full),
                false, "constant count mismatch");
  checkMaskFact(builder, function.getArgument(0), false, "non-mask operand");
  OperationState unknown(loc, "test.unknown_mask");
  unknown.addTypes(contiguous);
  checkMaskFact(builder, builder.create(unknown)->getResult(0), false, "unknown producer");
  OperationState physical(loc, "pto.pset_b8");
  physical.addTypes(parseType("!pto.mask<b8>", &context));
  physical.addAttribute("pattern", builder.getStringAttr("PAT_ALL"));
  checkMaskFact(builder, builder.create(physical)->getResult(0), false, "physical all bits set");
  std::printf("ALL_ACTIVE_MASK_NATIVE CHECKED\n");
}

void checkShortReadCandidates(Operation *op, VMILoadSafetyPolicy policy) {
  unsigned count = 0;
  for (const VMIPATPattern *pattern : getVMIPATPatternsForRoot("pto.vmi.load")) {
    if (!matchesVMIPATPattern(op, *pattern)) {
      continue;
    }
    auto proof = getVMIPATReadSafety(op, pattern->operandConditions, policy);
    if (!isVMIPATReadEligible(proof.status, policy)) {
      continue;
    }
    ++count;
    auto cost = getVMIPATFragmentCost(*pattern, op->getContext());
    if (failed(cost) || cost->total != 0 || cost->memoryTotal != 1) {
      ++failures;
      std::fprintf(stderr, "short-read candidate has unexpected charged cost\n");
    }
  }
  // Mainline uses dense over-read outside Error and the bounded recipe in
  // Error mode. They are mutually exclusive, not two same-cost candidates.
  unsigned expected = 1;
  if (count != expected) {
    ++failures;
    std::fprintf(stderr, "short-read candidates: got %u expected %u\n", count, expected);
  }
}

void checkShortReadCatalog(MLIRContext &context) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
module {
  func.func @short_read(%src: !pto.ptr<f16, ub>)
      -> !pto.vmi.vreg<64xf16, #pto.vmi.layout<contiguous>> {
    %zero = arith.constant 0 : index
    %v = pto.vmi.load %src[%zero] : !pto.ptr<f16, ub>, index
        -> !pto.vmi.vreg<64xf16, #pto.vmi.layout<contiguous>>
    return %v : !pto.vmi.vreg<64xf16, #pto.vmi.layout<contiguous>>
  }
})mlir", &context);
  if (!module) {
    ++failures;
    return;
  }
  module->walk([&](VMILoadOp op) {
    for (VMILoadSafetyPolicy policy : {VMILoadSafetyPolicy::Policy,
                                      VMILoadSafetyPolicy::Warn,
                                      VMILoadSafetyPolicy::Error}) {
      checkShortReadCandidates(op, policy);
    }
  });
}

} // namespace

int main() {
  MLIRContext context;
  context.allowUnregisteredDialects(true);
  context.loadDialect<func::FuncDialect, arith::ArithDialect,
                      memref::MemRefDialect, PTODialect>();

  checkViewAddressRemainders(context);
  checkNaturalAlignment(context);
  checkContiguousViewBounds(context);
  checkContiguousMemRefPorts(context);
  checkAllActiveMasks(context);
  checkShortReadCatalog(context);

  const char *ir = R"mlir(
module {
  func.func @probe(%src: memref<8000000xf32, #pto.address_space<vec>>, %dyn: i16,
                   %tight: memref<2xf32, #pto.address_space<vec>>,
                   %padded: memref<8xf32, #pto.address_space<vec>>,
                   %narrow: memref<64xi8, #pto.address_space<vec>>,
                   %narrowPtr: !pto.ptr<i8, ub>) {
    return
  }
}
)mlir";
  OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(ir, &context);
  if (!module) {
    std::fprintf(stderr, "failed to parse probe module\n");
    return 2;
  }
  func::FuncOp func = module->lookupSymbol<func::FuncOp>("probe");
  if (!func) {
    std::fprintf(stderr, "probe function not found\n");
    return 2;
  }
  Block &block = func.getBody().front();
  OpBuilder builder(&block, block.begin());
  Location loc = func.getLoc();
  Value source = func.getArgument(0);
  Value dynamicStride = func.getArgument(1);
  Value offset = builder.create<arith::ConstantIndexOp>(loc, 0);

  std::printf("allocation = %lld f32 elements, read=%lld logical=%lld "
              "block=%lld multiplier=%lld\n",
              static_cast<long long>(kAllocationElements),
              static_cast<long long>(kReadBytes),
              static_cast<long long>(kLogicalBytes),
              static_cast<long long>(kBlockBytes),
              static_cast<long long>(kMultiplier));

  // Clipping the mask does not make a full 32-byte tail read fit in an
  // eight-byte allocation. The identical footprint is valid with padding.
  report("tight tail allocation",
         proveReadEnvelope(func.getArgument(2), offset, 32, 8, 32),
         PTOReadEnvelopeStatus::Disproven);
  report("padded tail allocation",
         proveReadEnvelope(func.getArgument(3), offset, 32, 8, 32),
         PTOReadEnvelopeStatus::Proven);
  report("exact tight read",
         proveReadEnvelope(func.getArgument(2), offset, 8, 8, 0),
         PTOReadEnvelopeStatus::Proven);

  // Interval endpoints.  0x0000 and 0x7fff agree under both readings; the
  // sign bit is where the two readings diverge.
  Value s0 = makeI16(builder, loc, 0x0000);
  Value s32767 = makeI16(builder, loc, 0x7fff);
  Value s32768 = makeI16(builder, loc, 0x8000);
  Value s65535 = makeI16(builder, loc, 0xffff);
  checkDirect(source, offset, s0, "i16 0x0000", PTOReadEnvelopeStrideInterpretation::Signed,
              PTOReadEnvelopeStatus::Proven);
  checkDirect(source, offset, s0, "i16 0x0000", PTOReadEnvelopeStrideInterpretation::Unsigned,
              PTOReadEnvelopeStatus::Proven);
  checkDirect(source, offset, s32767, "i16 0x7fff", PTOReadEnvelopeStrideInterpretation::Signed,
              PTOReadEnvelopeStatus::Proven);
  checkDirect(source, offset, s32767, "i16 0x7fff", PTOReadEnvelopeStrideInterpretation::Unsigned,
              PTOReadEnvelopeStatus::Proven);
  checkDirect(source, offset, s32768, "i16 0x8000", PTOReadEnvelopeStrideInterpretation::Signed,
              PTOReadEnvelopeStatus::Disproven, "negative read offset");
  checkDirect(source, offset, s32768, "i16 0x8000", PTOReadEnvelopeStrideInterpretation::Unsigned,
              PTOReadEnvelopeStatus::Proven);
  checkDirect(source, offset, s65535, "i16 0xffff", PTOReadEnvelopeStrideInterpretation::Signed,
              PTOReadEnvelopeStatus::Disproven, "negative read offset");
  checkDirect(source, offset, s65535, "i16 0xffff", PTOReadEnvelopeStrideInterpretation::Unsigned,
              PTOReadEnvelopeStatus::Proven);

  // A dynamic stride has no proven range.  The unsigned declaration is
  // conservative and must not invent an upper bound.
  checkDirect(source, offset, dynamicStride, "dynamic i16", PTOReadEnvelopeStrideInterpretation::Signed,
              PTOReadEnvelopeStatus::Unknown, "row stride range");
  checkDirect(source, offset, dynamicStride, "dynamic i16", PTOReadEnvelopeStrideInterpretation::Unsigned,
              PTOReadEnvelopeStatus::Unknown, "row stride range");

  // A 64-bit unsigned field that needs bit 63 cannot be represented by the
  // int64 byte proof.  The signed reading still sees -1 and rejects the
  // negative offset.
  Value i64HighBit = makeI64(builder, loc, 0xffffffffffffffffULL);
  PTOReadEnvelopeProof i64Signed = proveReadEnvelope(
      source, offset, kReadBytes, kLogicalBytes, kBlockBytes, i64HighBit, 1,
      PTOReadEnvelopeStrideInterpretation::Signed);
  report("i64 0xffff...ffff signed", i64Signed,
         PTOReadEnvelopeStatus::Disproven, "negative read offset");
  PTOReadEnvelopeProof i64Unsigned = proveReadEnvelope(
      source, offset, kReadBytes, kLogicalBytes, kBlockBytes, i64HighBit, 1,
      PTOReadEnvelopeStrideInterpretation::Unsigned);
  report("i64 0xffff...ffff unsigned", i64Unsigned,
         PTOReadEnvelopeStatus::Unknown, "row stride range");

  // Multiplication overflow is Unknown, never a wrapped address.
  PTOReadEnvelopeProof overflow = proveReadEnvelope(
      source, offset, kReadBytes, kLogicalBytes, kBlockBytes, s65535,
      int64_t{1} << 62, PTOReadEnvelopeStrideInterpretation::Unsigned);
  report("unsigned product overflow", overflow, PTOReadEnvelopeStatus::Unknown,
         "overflows int64");

  // A non-integer stride is rejected by the type guard.
  Value floatStride = makeF32(builder, loc);
  PTOReadEnvelopeProof notInteger = proveReadEnvelope(
      source, offset, kReadBytes, kLogicalBytes, kBlockBytes, floatStride, 1,
      PTOReadEnvelopeStrideInterpretation::Unsigned);
  report("non-integer stride", notInteger, PTOReadEnvelopeStatus::Unknown,
         "integer row stride");

  // Descriptor parsing.  The dummy op carries (source, offset, stride) so the
  // generated-index path is exercised exactly like a catalog condition.
  Operation *probe = makeProbeOp(builder, loc, source, offset, s32768);
  for (VMILoadSafetyPolicy policy : {VMILoadSafetyPolicy::Policy,
                                    VMILoadSafetyPolicy::Warn,
                                    VMILoadSafetyPolicy::Error}) {
    const bool exact = policy == VMILoadSafetyPolicy::Error;
    checkDescriptor(probe, "0,1=load_policy:non_error", "non-error recipe policy",
                    exact ? PTOReadEnvelopeStatus::Disproven
                          : PTOReadEnvelopeStatus::Proven,
                    {}, policy);
    checkDescriptor(probe, "0,1=load_policy:error", "exact recipe policy",
                    exact ? PTOReadEnvelopeStatus::Proven
                          : PTOReadEnvelopeStatus::Disproven,
                    {}, policy);
  }
  checkDescriptor(probe, "0,1=load_policy:invalid", "unknown recipe policy",
                  PTOReadEnvelopeStatus::Disproven, "load-safety policy");
  checkDescriptor(probe, "0,1,2=read_envelope:32:32:32:120",
                  "descriptor legacy 5-field", PTOReadEnvelopeStatus::Disproven,
                  "negative read offset");
  checkDescriptor(probe, "0,1,2=read_envelope:32:32:32:120:unsigned",
                  "descriptor 6-field unsigned", PTOReadEnvelopeStatus::Proven);
  checkDescriptor(probe, "0,1,2=read_envelope:32:32:32:120:signed",
                  "descriptor 6-field signed", PTOReadEnvelopeStatus::Disproven,
                  "negative read offset");
  checkDescriptor(probe, "0,1,2=read_envelope:32:32:32:120:maybe",
                  "descriptor bad interpretation", PTOReadEnvelopeStatus::Disproven,
                  "stride interpretation");
  checkDescriptor(probe, "0,1,2=read_envelope:32:32:32:120:unsigned:extra",
                  "descriptor invalid unsigned term", PTOReadEnvelopeStatus::Disproven,
                  "malformed generated unsigned stride term");
  checkDescriptor(probe, "0,1=read_envelope:32:32:32:120:unsigned",
                  "descriptor wrong operand arity", PTOReadEnvelopeStatus::Disproven,
                  "operands");
  checkDescriptor(probe, "0,1,2=read_envelope:32:32:32:-1",
                  "descriptor negative multiplier", PTOReadEnvelopeStatus::Disproven,
                  "read envelope stride");
  checkDescriptor(probe, "0,1,2=read_envelope:32:32:32:4611686018427387904:unsigned",
                  "descriptor unsigned overflow", PTOReadEnvelopeStatus::Unknown,
                  "overflows int64");
  checkDescriptor(probe, "0,1,2=read_envelope:32:32:32:0:unsigned",
                  "descriptor zero multiplier unsigned", PTOReadEnvelopeStatus::Proven);

  // Check each physical block against an independently calculated address.
  // The compiler advances carriers with signed i16, while the hardware block
  // field is unsigned. An origin inside the allocation allows both signs.
  Value mixedOrigin = builder.create<arith::ConstantIndexOp>(loc, 3000000);
  for (uint16_t bits : {uint16_t(0x7fff), uint16_t(0x8000), uint16_t(0xffff)}) {
    Value mixedStride = makeI16(builder, loc, bits);
    for (int64_t part : {int64_t(0), int64_t(1)}) {
      for (int64_t hardwareBlock : {int64_t(0), int64_t(7)}) {
        int64_t signedStride = bits < 0x8000 ? bits : int64_t(bits) - 65536;
        int64_t address = 3000000 + signedStride * part * 64 +
                          int64_t(bits) * hardwareBlock * 8;
        auto expected = address >= 0 && address + 8 <= kAllocationElements
                            ? PTOReadEnvelopeStatus::Proven
                            : PTOReadEnvelopeStatus::Disproven;
        report("mixed stride block address",
               proveReadEnvelope(source, mixedOrigin, 32, 32, 0, mixedStride,
                                 part * 64, PTOReadEnvelopeStrideInterpretation::Signed,
                                 hardwareBlock * 8), expected);
      }
    }
  }

  Value highBit = makeI16(builder, loc, 0x8000);
  report("mixed negative carrier base",
         proveReadEnvelope(source, offset, 32, 32, 0, highBit, 64,
                           PTOReadEnvelopeStrideInterpretation::Signed, 56),
         PTOReadEnvelopeStatus::Disproven, "negative read offset");
  Value largeOrigin = builder.create<arith::ConstantIndexOp>(loc, 7000000);
  Value maxPositive = makeI16(builder, loc, 0x7fff);
  report("mixed upper allocation boundary",
         proveReadEnvelope(source, largeOrigin, 32, 32, 0, maxPositive, 64,
                           PTOReadEnvelopeStrideInterpretation::Signed, 56),
         PTOReadEnvelopeStatus::Disproven, "exceeds static memref extent");
  report("mixed coefficient overflow",
         proveReadEnvelope(source, offset, 32, 32, 0, maxPositive, 0,
                           PTOReadEnvelopeStrideInterpretation::Signed,
                           INT64_MAX),
         PTOReadEnvelopeStatus::Unknown, "overflows int64");

  // Narrow 8-bit block-strided gather: N=64, block_elems=32, raw u16
  // block_stride=5.  The live addresses are [0, 32) and [160, 192), but the
  // old byte-count envelope only claims [0, 64).  A 64-byte static memref
  // therefore demonstrates the unsafe early "readBytes == logicalBytes"
  // shortcut: the byte count is not a sparse-address envelope.
  Value narrow = func.getArgument(4);
  Value narrowPtr = func.getArgument(5);
  Value stride5 = makeI16(builder, loc, 5);
  Value strideHigh = makeI16(builder, loc, 0x8000);
  report("narrow old byte envelope in-bounds",
         proveReadEnvelope(narrow, offset, 64, 64, 0),
         PTOReadEnvelopeStatus::Proven);
  // The stride-aware form binds the last 32-byte block, whose base is
  // (64/32 - 1) * 5 * 32 = 160 elements, so the same 64-byte memref is
  // rejected.  The unsigned reading is required for the raw u16 field.
  report("narrow sparse u16 stride 5",
         proveReadEnvelope(narrow, offset, 32, 32, 32, stride5, 32,
                           PTOReadEnvelopeStrideInterpretation::Unsigned),
         PTOReadEnvelopeStatus::Disproven,
         "exceeds static memref extent");
  report("narrow sparse u16 stride 0x8000",
         proveReadEnvelope(narrow, offset, 32, 32, 32, strideHigh, 32,
                           PTOReadEnvelopeStrideInterpretation::Unsigned),
         PTOReadEnvelopeStatus::Disproven,
         "exceeds static memref extent");
  // Audit of the early Proven shortcut: for a pointer there is no static
  // allocation, so readBytes == logicalBytes and blockBytes == 0 returns
  // Proven without any address bound.  A block-rounded envelope does not take
  // that shortcut and conservatively stays Unknown for an unbounded pointer.
  report("pointer byte envelope shortcut",
         proveReadEnvelope(narrowPtr, offset, 64, 64, 0),
         PTOReadEnvelopeStatus::Proven);
  report("pointer block envelope needs allocation",
         proveReadEnvelope(narrowPtr, offset, 32, 32, 32, stride5, 32,
                           PTOReadEnvelopeStrideInterpretation::Unsigned),
         PTOReadEnvelopeStatus::Unknown,
         "static identity memref");

  if (failures != 0) {
    std::fprintf(stderr, "read-envelope native proof failures: %d\n", failures);
    return 1;
  }
  std::printf("READ_ENVELOPE_UNSIGNED_NATIVE OK\n");
  return 0;
}
