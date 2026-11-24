// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under
// the terms and conditions of CANN Open Software License Agreement Version 2.0
// (the "License"). Please refer to the License for details. You may not use
// this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
// AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
// FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
// for the full text of the License.

// Matching, read safety and fragment decoding for the public VMIPAT contract.
// Pattern records remain declared in VMIPATPatterns.h for source navigation.

#include "PTO/Transforms/VMIPATPatterns.h"
#include "PTO/Analysis/PTOAddressAnalysis.h"
#include "PTO/IR/PTO.h"
#include "PTO/IR/PTOTypeUtils.h"
#include "PTO/Transforms/VMIFastmathState.h"
#include "PTO/Transforms/VMIPATAttributePredicates.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Matchers.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Base64.h"
#include "llvm/Support/Compression.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"
#include <cstdint>
#include <string>
#include <vector>

namespace mlir::pto {

// Resolve bindings on the private parsed fragment before touching source IR.
static FailureOr<Attribute> resolveVMIPATAttrElement(Operation *root,
                                                    DictionaryAttr binding) {
  auto source = binding.getAs<StringAttr>("source");
  auto index = binding.getAs<IntegerAttr>("index");
  auto carrier = binding.getAs<TypeAttr>("type");
  if (!source || !index || !carrier || index.getInt() < 0) {
    return failure();
  }
  Attribute value;
  if (auto array = root->getAttrOfType<DenseI64ArrayAttr>(source.getValue())) {
    if (index.getInt() >= array.size()) {
      return failure();
    }
    value = IntegerAttr::get(IntegerType::get(root->getContext(), 64),
                             array.asArrayRef()[index.getInt()]);
  } else {
    auto dense = root->getAttrOfType<DenseElementsAttr>(source.getValue());
    if (!dense || index.getInt() >= dense.getNumElements()) {
      return failure();
    }
    value = dense.getValues<Attribute>()[index.getInt()];
  }
  if (auto integer = dyn_cast<IntegerAttr>(value)) {
    auto target = dyn_cast<IntegerType>(carrier.getValue());
    if (!target || target.getWidth() < integer.getValue().getBitWidth()) {
      return failure();
    }
    return Attribute(IntegerAttr::get(
        target, integer.getValue().zext(target.getWidth())));
  }
  if (auto floating = dyn_cast<FloatAttr>(value)) {
    if (floating.getType() == carrier.getValue()) {
      return value;
    }
    auto target = dyn_cast<IntegerType>(carrier.getValue());
    APInt bits = floating.getValue().bitcastToAPInt();
    if (target && target.getWidth() == bits.getBitWidth()) {
      return Attribute(IntegerAttr::get(target, bits));
    }
  }
  return failure();
}

LogicalResult bindVMIPATAttributes(Operation *root, Block &block) {
  if (block.empty() || !block.back().hasTrait<OpTrait::IsTerminator>()) {
    return failure();
  }
  for (Operation &node : block.without_terminator()) {
    auto bindings = node.getAttrOfType<ArrayAttr>("pto.vmipat.attr_elements");
    if (!bindings) {
      if (node.hasAttr("pto.vmipat.attr_elements")) {
        return failure();
      }
      continue;
    }
    if (!bindings.empty() && !root) {
      return failure();
    }
    for (Attribute item : bindings) {
      auto binding = dyn_cast<DictionaryAttr>(item);
      if (!binding) {
        return failure();
      }
      auto target = binding.getAs<StringAttr>("target");
      auto value = resolveVMIPATAttrElement(root, binding);
      if (!target || !node.hasAttr(target.getValue()) || failed(value)) {
        return failure();
      }
      node.setAttr(target.getValue(), *value);
    }
    node.removeAttr("pto.vmipat.attr_elements");
  }
  return specializeVMIPATDenseRuns(root, block);
}


bool hasVMIPATReadOrWriteMemoryEffect(Operation *op) {
  if (!op) {
    return false;
  }
  auto interface = dyn_cast<MemoryEffectOpInterface>(op);
  if (!interface) {
    return false;
  }
  SmallVector<MemoryEffects::EffectInstance> effects;
  interface.getEffects(effects);
  return llvm::any_of(effects, [](const MemoryEffects::EffectInstance &effect) {
    return isa<MemoryEffects::Read>(effect.getEffect()) ||
           isa<MemoryEffects::Write>(effect.getEffect());
  });
}

bool isVMIPATMemoryBoundaryComposition(Operation *op,
                                       const VMIPATPattern &pattern) {
  const bool memoryRow = pattern.memoryReads > 0 || pattern.memoryWrites > 0;
  return memoryRow && hasVMIPATReadOrWriteMemoryEffect(op);
}

static llvm::Expected<std::string>
decodeVMIPATFragment(llvm::StringRef compressed, uint32_t uncompressedSize,
                     bool rawPayload) {
  if (compressed.empty()) {
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "empty VMIPAT compressed fragment");
  }
  if (uncompressedSize == 0) {
    return llvm::createStringError(
        llvm::inconvertibleErrorCode(),
        "VMIPAT compressed fragment has zero uncompressed size");
  }
  if (!llvm::compression::zlib::isAvailable()) {
    return llvm::createStringError(
        llvm::inconvertibleErrorCode(),
        "VMIPAT compressed fragments require LLVM built with "
        "LLVM_ENABLE_ZLIB=1");
  }
  std::vector<char> encoded;
  if (!rawPayload) {
    if (llvm::Error error = llvm::decodeBase64(compressed, encoded)) {
      return std::move(error);
    }
    compressed = llvm::StringRef(encoded.data(), encoded.size());
  }
  if (compressed.empty()) {
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "empty VMIPAT compressed payload");
  }
  const size_t expectedSize = static_cast<size_t>(uncompressedSize);
  llvm::SmallVector<uint8_t, 0> decoded;
  if (llvm::Error error = llvm::compression::zlib::decompress(
          llvm::ArrayRef<uint8_t>(
              reinterpret_cast<const uint8_t *>(compressed.data()),
              compressed.size()),
          decoded, expectedSize)) {
    return std::move(error);
  }
  const size_t decodedSize = decoded.size();
  if (decodedSize != expectedSize) {
    return llvm::createStringError(
        llvm::inconvertibleErrorCode(),
        "VMIPAT compressed fragment decoded to " + std::to_string(decodedSize) +
            " bytes, expected " + std::to_string(expectedSize));
  }
  return std::string(reinterpret_cast<const char *>(decoded.data()),
                     decodedSize);
}

llvm::Expected<std::string>
getVMIPATFragmentText(const VMIPATPattern &pattern) {
  if (!pattern.compressedFragment.empty()) {
#ifdef PTO_VMIPAT_BINARY_DATA
    constexpr bool rawPayload = true;
#else
    constexpr bool rawPayload = false;
#endif
    return decodeVMIPATFragment(pattern.compressedFragment,
                                pattern.fragmentSize, rawPayload);
  }
  return std::string(pattern.fragment);
}

bool hasVMIPATMaskedReadContract(const VMIPATPattern &pattern) {
  StringRef conditions(pattern.operandConditions);
  return pattern.memoryReads > 0 &&
         (conditions.contains("=exact_masked_read") ||
          conditions.contains("=root_masked_read"));
}

bool matchesVMIPATType(VMIVRegType actual, VMIVRegType expected,
                       bool matchLayouts) {
  return actual && expected &&
         actual.getElementCount() == expected.getElementCount() &&
         actual.getElementType() == expected.getElementType() &&
         (!matchLayouts || !actual.getLayoutAttr() ||
          actual.getLayoutAttr() == expected.getLayoutAttr());
}

bool matchesVMIPATType(VMIMaskType actual, VMIMaskType expected,
                       bool matchLayouts) {
  return actual && expected &&
         actual.getElementCount() == expected.getElementCount() &&
         actual.getGranularity() == expected.getGranularity() &&
         (!matchLayouts || !actual.getLayoutAttr() ||
          actual.getLayoutAttr() == expected.getLayoutAttr());
}

bool matchesVMIPATType(Type actual, Type expected, bool matchLayouts) {
  if (auto data = dyn_cast<VMIVRegType>(actual)) {
    return matchesVMIPATType(data, dyn_cast<VMIVRegType>(expected),
                             matchLayouts);
  }
  if (auto mask = dyn_cast<VMIMaskType>(actual)) {
    return matchesVMIPATType(mask, dyn_cast<VMIMaskType>(expected),
                             matchLayouts);
  }
  return actual == expected;
}

PTOReadEnvelopeProof getVMIPATReadSafety(Operation *op, StringRef conditions,
                                        VMILoadSafetyPolicy policy) {
  using Status = PTOReadEnvelopeStatus;
  PTOReadEnvelopeProof result{Status::Proven, {}};
  bool exactMaskedRead = false;
  bool rootMaskedRead = false;
  bool sawEnvelope = false;
  SmallVector<StringRef> items;
  conditions.split(items, ';', -1, /*KeepEmpty=*/false);
  for (StringRef item : items) {
    auto [indices, condition] = item.split('=');
    if (condition.starts_with("load_policy:")) {
      StringRef mode = condition.drop_front(12);
      const bool exact = policy == VMILoadSafetyPolicy::Error;
      if ((mode != "error" && mode != "non_error") ||
          (mode == "error") != exact) {
        return {Status::Disproven,
                "generated recipe is unavailable under the selected load-safety policy"};
      }
      continue;
    }
    if (condition == "root_masked_read") {
      rootMaskedRead = true;
      continue;
    }
    if (condition == "exact_masked_read") {
      exactMaskedRead = true;
      continue;
    }
    if (!condition.starts_with("read_envelope:")) {
      continue;
    }
    sawEnvelope = true;
    SmallVector<StringRef> fields;
    condition.split(fields, ':');
    SmallVector<StringRef> operands;
    indices.split(operands, ',');
    // Four fields are a non-affine (source, offset) envelope.  Five fields add
    // the affine stride multiplier and keep the historical signed/index
    // reading.  A sixth field is the explicit stride interpretation:
    // `signed` (equivalent to five fields) or `unsigned`. A seventh field
    // adds an independent unsigned multiplier for the same i16 operand.
    const auto fieldCount = fields.size();
    const bool knownFieldCount =
        fieldCount == 4 || fieldCount == 5 || fieldCount == 6 || fieldCount == 7;
    if (!knownFieldCount) {
      return {Status::Disproven, "malformed generated read envelope"};
    }
    const bool affine = fieldCount != 4;
    const auto operandCount = operands.size();
    const auto expectedOperands = affine ? 3u : 2u;
    if (operandCount != expectedOperands) {
      return {Status::Disproven, "malformed generated read envelope operands"};
    }
    StringRef sourceText = operands[0];
    StringRef offsetText = operands[1];
    unsigned source = 0;
    unsigned offset = 0;
    int64_t bytes = 0;
    int64_t logical = 0;
    int64_t block = 0;
    const bool sourceInvalid = sourceText.getAsInteger(10, source);
    const bool offsetInvalid = offsetText.getAsInteger(10, offset);
    const bool operandOutOfRange =
        source >= op->getNumOperands() || offset >= op->getNumOperands();
    const bool extentInvalid = fields[1].getAsInteger(10, bytes) ||
                               fields[2].getAsInteger(10, logical) ||
                               fields[3].getAsInteger(10, block);
    if (sourceInvalid || offsetInvalid || operandOutOfRange || extentInvalid) {
      return {Status::Disproven, "malformed generated read envelope"};
    }
    unsigned strideIndex = 0;
    int64_t multiplier = 0;
    int64_t unsignedMultiplier = 0;
    PTOReadEnvelopeStrideInterpretation strideInterpretation =
        PTOReadEnvelopeStrideInterpretation::Signed;
    if (affine) {
      const bool strideInvalid = operands[2].getAsInteger(10, strideIndex) ||
                                 strideIndex >= op->getNumOperands() ||
                                 fields[4].getAsInteger(10, multiplier) ||
                                 multiplier < 0;
      if (strideInvalid) {
        return {Status::Disproven, "malformed generated read envelope stride"};
      }
      if (fieldCount >= 6) {
        if (fields[5] == "unsigned") {
          strideInterpretation = PTOReadEnvelopeStrideInterpretation::Unsigned;
        } else if (fields[5] != "signed") {
          return {Status::Disproven,
                  "malformed generated read envelope stride interpretation"};
        }
      }
    }
    if (fieldCount == 7 &&
        (fields[6].getAsInteger(10, unsignedMultiplier) || unsignedMultiplier < 0)) {
      return {Status::Disproven, "malformed generated unsigned stride term"};
    }
    auto proof = proveReadEnvelope(
        op->getOperand(source), op->getOperand(offset), bytes, logical, block,
        affine ? op->getOperand(strideIndex) : Value{}, multiplier,
        strideInterpretation, unsignedMultiplier);
    if (proof.status == Status::Disproven) {
      return proof;
    }
    if (proof.status == Status::Unknown) {
      result = proof;
    }
  }
  if (rootMaskedRead && !sawEnvelope) {
    return {Status::Proven, "indexed read uses the supplied physical root mask"};
  }
  if (exactMaskedRead || rootMaskedRead) {
    if (sawEnvelope) {
      return {Status::Disproven,
              "exact masked indexed read cannot be mixed with a byte envelope"};
    }
    return {Status::Proven,
            "exact mask-bounded indexed read has no padding-lane or hidden "
            "memory access"};
  }
  return result;
}

static bool isVMIPATAllActiveMaskProducer(Value mask, VMIMaskType type) {
  const int64_t count = type.getElementCount();
  if (auto constant = mask.getDefiningOp<VMIConstantMaskOp>()) {
    auto bits = dyn_cast<DenseIntElementsAttr>(constant.getValue());
    if (!bits || !bits.getElementType().isInteger(1) ||
        bits.getNumElements() != count) {
      return false;
    }
    for (bool active : bits.getValues<bool>()) {
      if (!active) {
        return false;
      }
    }
    return true;
  }
  auto prefix = mask.getDefiningOp<VMICreateMaskOp>();
  if (!prefix || !prefix.getActiveLanes().getType().isIndex()) {
    return false;
  }
  Value active = prefix.getActiveLanes();
  IntegerAttr value;
  if (auto constant = active.getDefiningOp<arith::ConstantOp>()) {
    value = dyn_cast<IntegerAttr>(constant.getValue());
  } else if (auto constant = active.getDefiningOp<pto::ConstantOp>()) {
    value = dyn_cast<IntegerAttr>(constant.getValue());
  }
  return value && !value.getValue().isNegative() &&
         value.getValue().getLimitedValue() >= static_cast<uint64_t>(count);
}

static Value getVMIPATAllActiveMaskSource(Value mask, VMIMaskType type) {
  Value source;
  if (auto ensure = mask.getDefiningOp<VMIEnsureMaskLayoutOp>()) {
    source = ensure.getSource();
    auto sourceType = dyn_cast<VMIMaskType>(source.getType());
    if (!sourceType || !sourceType.getLayoutAttr() || !type.getLayoutAttr() ||
        sourceType.getGranularity() != type.getGranularity()) {
      return {};
    }
  } else if (auto ensure = mask.getDefiningOp<VMIEnsureMaskGranularityOp>()) {
    source = ensure.getSource();
    auto sourceType = dyn_cast<VMIMaskType>(source.getType());
    if (!sourceType || sourceType.isPred() || type.isPred() ||
        static_cast<bool>(sourceType.getLayoutAttr()) !=
            static_cast<bool>(type.getLayoutAttr())) {
      return {};
    }
  } else {
    return {};
  }
  if (cast<VMIMaskType>(source.getType()).getElementCount() !=
      type.getElementCount()) {
    return {};
  }
  return source;
}

bool isVMIPATAllActiveMask(Value mask) {
  constexpr unsigned maxConversions = 32;
  for (unsigned depth = 0; mask && depth <= maxConversions; ++depth) {
    auto type = dyn_cast<VMIMaskType>(mask.getType());
    if (!type || type.getElementCount() <= 0) {
      return false;
    }
    if (isVMIPATAllActiveMaskProducer(mask, type)) {
      return true;
    }
    mask = getVMIPATAllActiveMaskSource(mask, type);
  }
  return false;
}

// Unlike policy-dependent ReadEnvelope, this is a mandatory admission check.
// Keep it independent of root op names so query and emission share the contract.
static bool matchesStaticReadExtent(Operation *op, StringRef indices,
                                    StringRef extentText) {
  auto [sourceText, offsetText] = indices.split(',');
  unsigned sourceIndex = 0;
  unsigned offsetIndex = 0;
  int64_t extent = 0;
  if (sourceText.getAsInteger(10, sourceIndex) ||
      offsetText.getAsInteger(10, offsetIndex) ||
      sourceIndex >= op->getNumOperands() || offsetIndex >= op->getNumOperands() ||
      extentText.getAsInteger(10, extent) || extent <= 0) {
    return false;
  }
  auto memref = dyn_cast<MemRefType>(op->getOperand(sourceIndex).getType());
  IntegerAttr offset;
  if (!memref || !memref.hasStaticShape() ||
      !matchPattern(op->getOperand(offsetIndex), m_Constant(&offset)) ||
      !offset.getValue().isSignedIntN(64)) {
    return false;
  }
  int64_t elements = 1;
  for (int64_t dimension : memref.getShape()) {
    if (llvm::MulOverflow(elements, dimension, elements)) {
      return false;
    }
  }
  int64_t start = offset.getValue().getSExtValue();
  return start >= 0 && extent <= elements && start <= elements - extent;
}

bool matchesVMIPATOperandConditions(
    Operation *op, llvm::StringRef conditions,
    llvm::function_ref<bool(Value)> knownAllActive) {
  if (conditions.empty()) {
    return true;
  }
  SmallVector<StringRef> items;
  conditions.split(items, ';', -1, /*KeepEmpty=*/false);
  for (StringRef item : items) {
    auto [indexText, condition] = item.split('=');
    if (condition == "root_masked_read" || condition == "exact_masked_read" ||
        condition.starts_with("exact_masked_read:")) {
      // The generator validates the runtime footprint; matching only needs to
      // keep the candidate selectable.
      continue;
    }
    if (condition.starts_with("read_envelope:") ||
        condition.starts_with("load_policy:")) {
      // Safety is policy-dependent; do not remove unknown candidates here.
      continue;
    }
    if (condition.consume_front("static_read_extent:")) {
      if (!matchesStaticReadExtent(op, indexText, condition)) {
        return false;
      }
      continue;
    }
    bool negateAlignment = condition.starts_with("not_aligned");
    StringRef alignmentText = negateAlignment ? condition.drop_front(11)
                              : condition.starts_with("aligned")
                                  ? condition.drop_front(7)
                                  : StringRef{};
    if (!alignmentText.empty()) {
      unsigned alignment = 0;
      if (alignmentText.getAsInteger(10, alignment) ||
          (alignment != 2 && alignment != 4 && alignment != 16 && alignment != 32 &&
           alignment != 64 && alignment != 128)) {
        return false;
      }
      auto [pointerText, offsetText] = indexText.split(',');
      unsigned pointerIndex = 0;
      unsigned offsetIndex = 0;
      bool invalidAddressOperands =
          pointerText.getAsInteger(10, pointerIndex) ||
          offsetText.getAsInteger(10, offsetIndex) ||
          pointerIndex >= op->getNumOperands() ||
          offsetIndex >= op->getNumOperands();
      if (invalidAddressOperands) {
        return false;
      }
      Value pointer = op->getOperand(pointerIndex);
      Value offset = op->getOperand(offsetIndex);
      Type elementType;
      if (auto pointerType = dyn_cast<PtrType>(pointer.getType())) {
        elementType = pointerType.getElementType();
      } else if (auto memref = dyn_cast<MemRefType>(pointer.getType())) {
        if (!memref.getLayout().isIdentity()) {
          SmallVector<int64_t> strides;
          int64_t descriptorOffset = 0;
          if (memref.getRank() != 1 ||
              failed(getPTOMemRefStridesAndOffset(memref, strides,
                                                  descriptorOffset)) ||
              strides.size() != 1 || strides.front() != 1 ||
              ShapedType::isDynamic(descriptorOffset)) {
            return false;
          }
        }
        elementType = memref.getElementType();
      } else {
        return false;
      }
      bool aligned =
          isKnownAddressAligned(pointer, offset, elementType, alignment);
      if (aligned == negateAlignment) {
        return false;
      }
      continue;
    }
    unsigned index = 0;
    bool invalidIndex =
        indexText.getAsInteger(10, index) || index >= op->getNumOperands();
    if (invalidIndex) {
      return false;
    }
    Value operand = op->getOperand(index);
    if (condition == "all_active_mask" ||
        condition == "not_proven_all_active_mask") {
      // Complement the same proof query, including propagated assignment facts.
      // Unknown masks take the fallback; they are not proven partially active.
      bool proven = isVMIPATAllActiveMask(operand) ||
                    (knownAllActive && knownAllActive(operand));
      if (proven != (condition == "all_active_mask")) {
        return false;
      }
      continue;
    }
    if (condition == "zero_splat" || condition == "not_proven_zero_splat") {
      bool proven = false;
      if (auto value = operand.getDefiningOp<VMIConstantOp>()) {
        auto dense = dyn_cast<DenseElementsAttr>(value.getValue());
        if (dense && dense.isSplat()) {
          Attribute splat = dense.getSplatValue<Attribute>();
          if (auto integer = dyn_cast<IntegerAttr>(splat)) {
            proven = integer.getValue().isZero();
          } else if (auto floating = dyn_cast<FloatAttr>(splat)) {
            proven = floating.getValue().isPosZero();
          }
        }
      }
      if (proven != (condition == "zero_splat")) {
        return false;
      }
      continue;
    }
    std::optional<int64_t> constant;
    if (auto value = operand.getDefiningOp<arith::ConstantIndexOp>()) {
      constant = value.value();
    } else if (auto value = operand.getDefiningOp<arith::ConstantOp>()) {
      if (auto integer = dyn_cast<IntegerAttr>(value.getValue())) {
        constant = integer.getInt();
      }
    } else if (auto value = operand.getDefiningOp<pto::ConstantOp>()) {
      if (auto integer = dyn_cast<IntegerAttr>(value.getValue())) {
        constant = integer.getInt();
      }
    }
    if (condition == "nonconstant") {
      if (constant) {
        return false;
      }
      continue;
    }
    if (condition == "positive_if_constant") {
      if (constant && *constant <= 0) {
        return false;
      }
      continue;
    }
    bool optionalRange = condition.starts_with("range_if_constant:");
    if (!constant && optionalRange) {
      continue;
    }
    if (!constant) {
      return false;
    }
    bool rangeCondition = condition.starts_with("range:") || optionalRange;
    if (rangeCondition) {
      SmallVector<StringRef> fields;
      condition.split(fields, ':');
      int64_t minimum = 0;
      int64_t maximum = 0;
      int64_t step = 0;
      bool invalidRange =
          fields.size() != 4 || fields[1].getAsInteger(10, minimum) ||
          fields[2].getAsInteger(10, maximum) ||
          fields[3].getAsInteger(10, step) || maximum < minimum || step <= 0;
      if (invalidRange) {
        return false;
      }
      if (*constant < minimum || *constant > maximum || *constant % step != 0) {
        return false;
      }
      continue;
    }
    if (condition == "positive") {
      if (*constant <= 0) {
        return false;
      }
      continue;
    }
    int64_t expected = 0;
    bool invalidExpected =
        condition.getAsInteger(10, expected) || *constant != expected;
    if (invalidExpected) {
      return false;
    }
  }
  return true;
}

VMILayoutAttr getVMIPatternPortLayout(Type type) {
  if (auto data = dyn_cast<VMIVRegType>(type)) {
    return data.getLayoutAttr();
  }
  if (auto mask = dyn_cast<VMIMaskType>(type)) {
    return mask.getLayoutAttr();
  }
  return {};
}

bool matchesVMIPATSourceType(Type actual, StringRef specification,
                             MLIRContext *context, bool matchLayouts) {
  bool contiguous = specification.consume_front("contiguous_memref:");
  if (!contiguous && !specification.consume_front("identity_memref:")) {
    return matchesVMIPATType(actual, parseType(specification, context),
                             matchLayouts);
  }
  auto pointer = dyn_cast_or_null<PtrType>(parseType(specification, context));
  auto memref = dyn_cast<MemRefType>(actual);
  if (!pointer || !memref ||
      memref.getElementType() != pointer.getElementType()) {
    return false;
  }
  if (contiguous && !memref.getLayout().isIdentity()) {
    SmallVector<int64_t> strides;
    int64_t offset = 0;
    if (memref.getRank() != 1 ||
        failed(getPTOMemRefStridesAndOffset(memref, strides, offset)) ||
        strides.size() != 1 || strides.front() != 1 ||
        ShapedType::isDynamic(offset)) {
      return false;
    }
  } else if (!contiguous && !memref.getLayout().isIdentity()) {
    return false;
  }
  Attribute memorySpace = memref.getMemorySpace();
  if (memorySpace == pointer.getMemorySpace()) {
    return true;
  }
  // VMI accepts both the PTO enum and its integer address-space spelling.
  // Compare without narrowing an arbitrary-width integer attribute.
  if (auto integerSpace = dyn_cast_or_null<IntegerAttr>(memorySpace)) {
    const APInt &value = integerSpace.getValue();
    return value.isIntN(64) &&
           value.getZExtValue() ==
               static_cast<uint64_t>(
                   pointer.getMemorySpace().getAddressSpace());
  }
  return false;
}

static bool matchesVMIPATStateCondition(Operation *op,
                                        llvm::StringRef condition) {
  if (!op) {
    return false;
  }
  auto [name, value] = condition.split('=');
  bool invalidCondition = name.empty() || value.empty();
  if (invalidCondition) {
    return false;
  }
  if (name == "vmi_fastmath") {
    bool enabled = getVMIFastmathState(op);
    if (value == "true") {
      return enabled;
    }
    if (value == "false") {
      return !enabled;
    }
    return false;
  }
  return false;
}

bool matchesVMIPATStateConditions(Operation *op, llvm::StringRef conditions) {
  if (conditions.empty()) {
    return true;
  }
  SmallVector<StringRef> items;
  conditions.split(items, ';', -1, /*KeepEmpty=*/true);
  for (StringRef item : items) {
    if (!matchesVMIPATStateCondition(op, item)) {
      return false;
    }
  }
  return true;
}

StringRef getVMIPATSemanticRoot(Operation *op) {
  if (!op) {
    return {};
  }
  StringRef name = op->getName().getStringRef();
  if (isa<VMIVinterpretCastOp>(op)) {
    return "pto.vmi.bitcast";
  }
  if (isa<VMIVandOp, VMIVorOp, VMIVxorOp, VMIVnotOp>(op)) {
    bool mask = op->getNumOperands() > 0 &&
                isa<VMIMaskType>(op->getOperand(0).getType());
    if (isa<VMIVandOp>(op)) {
      return mask ? "pto.vmi.mask_and" : "pto.vmi.andi";
    }
    if (isa<VMIVorOp>(op)) {
      return mask ? "pto.vmi.mask_or" : "pto.vmi.ori";
    }
    if (isa<VMIVxorOp>(op)) {
      return mask ? "pto.vmi.mask_xor" : "pto.vmi.xori";
    }
    return mask ? "pto.vmi.mask_not" : "pto.vmi.not";
  }
  if (isa<VMIvcaddOp, VMIvcmaxOp, VMIvcminOp>(op) &&
      op->getNumOperands() > 0) {
    auto source = dyn_cast<VMIVRegType>(op->getOperand(0).getType());
    if (!source) {
      return name;
    }
    bool floating = isa<FloatType>(source.getElementType());
    bool grouped = op->hasAttr("group");
    if (isa<VMIvcaddOp>(op)) {
      return grouped ? (floating ? "pto.vmi.group_reduce_addf" : "pto.vmi.group_reduce_addi")
                     : (floating ? "pto.vmi.reduce_addf" : "pto.vmi.reduce_addi");
    }
    if (isa<VMIvcmaxOp>(op)) {
      return grouped ? (floating ? "pto.vmi.group_reduce_maxf" : "pto.vmi.group_reduce_maxi")
                     : (floating ? "pto.vmi.reduce_maxf" : "pto.vmi.reduce_maxi");
    }
    return grouped ? (floating ? "pto.vmi.group_reduce_minf" : "pto.vmi.group_reduce_mini")
                   : (floating ? "pto.vmi.reduce_minf" : "pto.vmi.reduce_mini");
  }
  return name;
}

bool matchesVMIPATPattern(Operation *op, const VMIPATPattern &pattern,
                          llvm::function_ref<bool(Value)> knownAllActive,
                          bool matchLayouts) {
  if (!op) {
    return false;
  }
  bool invalidShape = pattern.opName != getVMIPATSemanticRoot(op) ||
                      op->getNumResults() != pattern.resultCount;
  if (invalidShape) {
    return false;
  }
  // Reject scalar/attribute mismatches before parsing candidate MLIR types.
  if (!matchesVMIPATOperandConditions(op, pattern.operandConditions,
                                      knownAllActive)) {
    return false;
  }
  if (!matchesVMIPATStateConditions(op, pattern.stateConditions)) {
    return false;
  }
  auto matchesAttr = [op](StringRef name, StringRef expected) {
    auto actual = op->getAttrOfType<StringAttr>(name);
    if (expected.empty()) {
      // VMI elementwise ops define an absent pmode as the same zeroing mode
      // as an explicit pmode="zero".  Keep one generated graph for both
      // spellings so explicit zero mode matches the same generated candidate.
      return !actual || (name == "pmode" && actual.getValue() == "zero");
    }
    return actual && actual.getValue() == expected;
  };
  bool numGroupsMatch = true;
  if (pattern.numGroups >= 0) {
    auto groups = op->getAttrOfType<IntegerAttr>(
        isa<VMIvcaddOp, VMIvcmaxOp, VMIvcminOp>(op) ? "group" : "num_groups");
    numGroupsMatch = groups && groups.getInt() == pattern.numGroups;
  }
  bool groupMatch = true;
  if (pattern.group >= 0) {
    auto group = op->getAttrOfType<IntegerAttr>("group");
    groupMatch = group && group.getInt() == pattern.group;
  }
  bool matchesAttributes =
      groupMatch && numGroupsMatch &&
      matchesAttr("rounding", pattern.rounding) &&
      matchesAttr("saturate", pattern.saturate) &&
      matchesAttr("pmode", pattern.pmode) &&
      matchesAttr("predicate", pattern.predicate) &&
      matchesAttr("order", pattern.order) &&
      matchesVMIPATAttributeConditions(op, pattern.attributeConditions);
  if (matchesAttributes && !pattern.attributeConstraints.empty()) {
    SmallVector<StringRef> constraints;
    StringRef(pattern.attributeConstraints)
        .split(constraints, ';', -1,
               /*KeepEmpty=*/false);
    for (StringRef constraint : constraints) {
      auto pair = constraint.split('=');
      if (pair.second.empty()) {
        matchesAttributes = false;
        break;
      }
      Attribute actual = op->getAttr(pair.first);
      std::string printed;
      llvm::raw_string_ostream stream(printed);
      if (!actual) {
        matchesAttributes = false;
        break;
      }
      actual.print(stream);
      stream.flush();
      if (printed != pair.second) {
        matchesAttributes = false;
        break;
      }
    }
  }
  if (!matchesAttributes) {
    return false;
  }

  SmallVector<StringRef> sourceTypeNames;
  StringRef(pattern.sourceTypes)
      .split(sourceTypeNames, ';', -1,
             /*KeepEmpty=*/false);
  SmallVector<StringRef> resultTypeNames;
  StringRef(pattern.resultTypes)
      .split(resultTypeNames, ';', -1,
             /*KeepEmpty=*/false);
  bool invalidPortCount = sourceTypeNames.size() != op->getNumOperands() ||
                          resultTypeNames.size() != op->getNumResults();
  if (invalidPortCount) {
    return false;
  }
  // Every operand consumed by a generated fragment must be declared.  A
  // pattern that needs a mask or scalar must declare such a port explicitly;
  // silently dropping it would change the VMI operation's semantics.
  for (auto [index, operand] : llvm::enumerate(op->getOperands())) {
    if (!matchesVMIPATSourceType(operand.getType(), sourceTypeNames[index],
                                 op->getContext(), matchLayouts)) {
      return false;
    }
  }
  for (auto [index, result] : llvm::enumerate(op->getResults())) {
    auto expected = parseType(resultTypeNames[index], op->getContext());
    if (!matchesVMIPATType(result.getType(), expected, matchLayouts)) {
      return false;
    }
  }
  return true;
}

bool useVMIPATPatterns(Operation *op) {
  if (!op) {
    return false;
  }
  llvm::StringRef opName = op->getName().getStringRef();
  return isVMIPATOwnedRoot(opName);
}

} // namespace mlir::pto
