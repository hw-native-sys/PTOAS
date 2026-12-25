// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

//===- VMIUtils.h - PTO VMI shared helpers ----------------------*- C++ -*-===//
//===----------------------------------------------------------------------===//

#ifndef PTO_IR_VMIUTILS_H
#define PTO_IR_VMIUTILS_H

#include "PTO/IR/PTO.h"
#include "PTO/IR/PTOTypeUtils.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::pto {

inline bool containsNestedVMIType(Type type)
{
    if (isa<VMIVRegType, VMIMaskType>(type)) {
        return true;
    }
    if (auto functionType = dyn_cast<FunctionType>(type)) {
        return llvm::any_of(functionType.getInputs(), containsNestedVMIType) ||
               llvm::any_of(functionType.getResults(), containsNestedVMIType);
    }
    if (auto shapedType = dyn_cast<ShapedType>(type)) {
        return containsNestedVMIType(shapedType.getElementType());
    }
    return false;
}

/// Inspect type-bearing attributes and their array/dictionary containers.
/// The caller supplies the type traversal policy; arbitrary attribute subelements
/// are intentionally not walked.
inline bool attributeContainsTypeMatching(Attribute attr, llvm::function_ref<bool(Type)> matches)
{
    if (!attr) {
        return false;
    }
    if (auto typeAttr = dyn_cast<TypeAttr>(attr)) {
        if (matches(typeAttr.getValue())) {
            return true;
        }
    }
    if (auto typedAttr = dyn_cast<TypedAttr>(attr)) {
        if (matches(typedAttr.getType())) {
            return true;
        }
    }
    if (auto arrayAttr = dyn_cast<ArrayAttr>(attr)) {
        return llvm::any_of(arrayAttr, [matches](Attribute element) {
            return attributeContainsTypeMatching(element, matches);
        });
    }
    if (auto dictAttr = dyn_cast<DictionaryAttr>(attr)) {
        return llvm::any_of(dictAttr, [matches](NamedAttribute element) {
            return attributeContainsTypeMatching(element.getValue(), matches);
        });
    }
    return false;
}

inline bool isVMIUnspecifiedValue(Operation* op)
{
    auto unspecifiedValue = dyn_cast_or_null<PTOUnspecifiedValueOp>(op);
    return unspecifiedValue && isa<VMIVRegType, VMIMaskType>(unspecifiedValue.getResult().getType());
}
bool isLegalVMILogicalLaneCount(int64_t count);

/// Return the source of a lane-preserving integer bitcast before layout assignment.
inline Value getIntegerBitcastSource(Value value)
{
    auto bitcast = value.getDefiningOp<VMIBitcastOp>();
    if (!bitcast) {
        return {};
    }
    auto src = cast<VMIVRegType>(bitcast.getSource().getType());
    auto dst = cast<VMIVRegType>(value.getType());
    auto srcElem = dyn_cast<IntegerType>(src.getElementType());
    auto dstElem = dyn_cast<IntegerType>(dst.getElementType());
    if (!srcElem || !dstElem || srcElem.getWidth() != dstElem.getWidth() ||
        src.getElementCount() != dst.getElementCount() || src.getLayoutAttr() || dst.getLayoutAttr()) {
        return {};
    }
    return bitcast.getSource();
}

inline Value stripIntegerBitcasts(Value value)
{
    while (Value source = getIntegerBitcastSource(value)) {
        value = source;
    }
    return value;
}

inline bool isZeroPassthru(Value passthru)
{
    auto constant = passthru.getDefiningOp<VMIConstantOp>();
    if (!constant) {
        return false;
    }
    auto dense = dyn_cast<DenseElementsAttr>(constant.getValue());
    if (!dense || !dense.isSplat()) {
        return false;
    }
    Attribute splat = dense.getSplatValue<Attribute>();
    if (auto integer = dyn_cast<IntegerAttr>(splat)) {
        return integer.getValue().isZero();
    }
    auto floating = dyn_cast<FloatAttr>(splat);
    return floating && floating.getValue().isPosZero();
}

inline constexpr StringLiteral kVMIDiagUnsupported = "VMI-UNSUPPORTED";
inline constexpr StringLiteral kVMIDiagLayoutContract = "VMI-LAYOUT-CONTRACT";
inline constexpr StringLiteral kVMIDiagPassInvariant = "VMI-PASS-INVARIANT";
inline constexpr StringLiteral kVMIDiagResidualOp = "VMI-RESIDUAL-OP";

inline constexpr StringLiteral kVMIDiagUnsupportedPrefix = "VMI-UNSUPPORTED: ";
inline constexpr StringLiteral kVMIDiagLayoutContractPrefix =
    "VMI-LAYOUT-CONTRACT: ";
inline constexpr StringLiteral kVMIDiagPassInvariantPrefix =
    "VMI-PASS-INVARIANT: ";
inline constexpr StringLiteral kVMIDiagResidualOpPrefix = "VMI-RESIDUAL-OP: ";

/// Layout explicitly attached to a VMI data or predicate type.
inline VMILayoutAttr getVMIExplicitLayout(Type type)
{
    if (auto vreg = dyn_cast<VMIVRegType>(type)) {
        return vreg.getLayoutAttr();
    }
    if (auto mask = dyn_cast<VMIMaskType>(type)) {
        return mask.getLayoutAttr();
    }
    return {};
}

/// A predicate carrier retains lane order and drops the logical lane stride.
inline VMILayoutAttr getVMIMaskCarrierLayout(VMILayoutAttr layout)
{
    if (!layout) {
        return {};
    }
    MLIRContext* ctx = layout.getContext();
    if (layout.isContiguous()) {
        return VMILayoutAttr::getContiguous(ctx);
    }
    if (layout.isDeinterleaved()) {
        return VMILayoutAttr::getDeinterleaved(ctx, layout.getFactor());
    }
    if (layout.isBlockDeinterleaved()) {
        return VMILayoutAttr::getBlockDeinterleaved(ctx, layout.getFactor());
    }
    if (layout.isGroupSlots()) {
        return VMILayoutAttr::getGroupSlots(ctx, layout.getNumGroups(), layout.getSlots());
    }
    return {};
}

struct VMIPhysicalLane {
  int64_t part = 0;
  int64_t chunk = 0;
  int64_t lane = 0;
};

// VMI lane layouts never change the data element type of a physical part.
// Wider values used by pack/unpack or memory distributions are
// instruction-local carriers rather than the type of the VMI SSA value.
Type getVMIPhysicalDataElementType(VMIVRegType type);
FailureOr<int64_t> getDataLanesPerPart(Type elementType);
FailureOr<int64_t> getMaskLanesPerPart(StringRef granularity);
FailureOr<int64_t> getVMILayoutBlockElems(Type type);
FailureOr<int64_t> getVMIPhysicalArity(Type type);
FailureOr<int64_t> getVMIMaskPhysicalBitWidth(VMIMaskType type);
FailureOr<int64_t> getVMIMaskResidualLaneStride(VMIMaskType type);
FailureOr<VMIPhysicalLane> mapLogicalLaneToPhysical(Type type, int64_t logicalLane);
FailureOr<int64_t> mapPhysicalLaneToLogical(Type type, int64_t part, int64_t chunk, int64_t lane);
FailureOr<bool> isPaddingLane(Type type, int64_t part, int64_t chunk,
                              int64_t lane);

/// Bytes in one VCG block: the granule `pto.vsldb` addresses and masks, and the
/// granule a 2048-bit physical carrier is divided into eight of.
inline constexpr int64_t kVMIVCGBlockBytes = 32;

/// A 2048-bit physical carrier is divided into exactly eight VCG blocks; loads
/// spanning more than this many blocks use a different lowering strategy.
inline constexpr int64_t kVMIMaxContiguousLoadBlocks = 8;

/// Number of 32-byte blocks in a bounded contiguous load, or zero if the
/// shape needs another load strategy. Preserve the existing single-block
/// short-read footprint; larger partial carriers must occupy whole blocks.
/// Full carriers keep their existing VLD(S) lowering.
/// Bits in one byte; element payloads must be byte-addressable.
inline constexpr int64_t kVMIBitsPerByte = 8;

inline int64_t getVMIContiguousLoadBlockCount(VMIVRegType type) {
  VMILayoutAttr layout = type.getLayoutAttr();
  if (!layout || !layout.isContiguous() || layout.getLaneStride() != 1) {
    return 0;
  }
  FailureOr<int64_t> arity = getVMIPhysicalArity(type);
  if (failed(arity) || *arity != 1) {
    return 0;
  }
  unsigned elementBits = getPTOStorageElemBitWidth(type.getElementType());
  if (elementBits == 0 || elementBits % kVMIBitsPerByte != 0) {
    return 0;
  }
  int64_t payloadBytes = 0;
  if (type.getElementCount() <= 0 ||
      llvm::MulOverflow(type.getElementCount(),
                        static_cast<int64_t>(elementBits / kVMIBitsPerByte),
                        payloadBytes)) {
    return 0;
  }
  if (payloadBytes <= kVMIVCGBlockBytes) {
    return 1;
  }
  if (payloadBytes >= kVMIMaxContiguousLoadBlocks * kVMIVCGBlockBytes ||
      payloadBytes % kVMIVCGBlockBytes != 0) {
    return 0;
  }
  return payloadBytes / kVMIVCGBlockBytes;
}

// ---------------------------------------------------------------------------
// VMI FpToSi hardware contract (mirrored from VPTO lookupVcvtContract).
// Used by VMI verifiers and VMIToVPTO lowering to agree on requiresSat /
// requiresPart without duplicating the logic.
// ---------------------------------------------------------------------------

struct VMIFpToSiContract {
  bool requiresSat = false;
  bool requiresPart = false;
};

/// Returns the FpToSi contract for the given src→dst element type pair,
/// or nullopt if this float→signed-int path is not supported by the hardware.
std::optional<VMIFpToSiContract> lookupVMIFpToSiContract(Type srcElem, Type dstElem);

// ---------------------------------------------------------------------------
// VMI FpToUi hardware contract (mirrors VPTO lookupVcvtContract).
// Symmetric to FpToSi but for float→unsigned-int paths.
// ---------------------------------------------------------------------------

struct VMIFpToUiContract {
  bool requiresSat = false;
  bool requiresPart = false;
};

/// Returns the FpToUi contract for the given src→dst element type pair,
/// or nullopt if this float→unsigned-int path is not supported by the hardware.
std::optional<VMIFpToUiContract> lookupVMIFpToUIContract(Type srcElem, Type dstElem);

// ---------------------------------------------------------------------------
// VMI FpToFp hardware contract (VMI-owned; may diverge from VPTO).
// Enumerates same-width fp->fp whitelist pairs plus the fp->fp narrow paths
// whose sat semantics differ from the truncf default (e.g. bf16x2->f4x2).
// ---------------------------------------------------------------------------

struct VMIFpToFpContract {
  bool requiresRnd = false;
  bool requiresSat = false;
  bool requiresPart = false;
  StringRef allowedRndModes = StringRef();
};

/// Returns the FpToFp contract for the given src->dst element type pair,
/// or nullopt if this fp-to-fp path is not supported by the VMI contract.
std::optional<VMIFpToFpContract> lookupVMIFpToFpContract(Type srcElem, Type dstElem);

} // namespace mlir::pto

#endif // PTO_IR_VMIUTILS_H
