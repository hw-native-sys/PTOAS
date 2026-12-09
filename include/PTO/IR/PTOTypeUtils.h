// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#ifndef PTO_IR_PTOTYPEUTILS_H
#define PTO_IR_PTOTYPEUTILS_H

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/SmallVector.h"

#include <optional>

namespace mlir::pto {

class MultiTileBufType;
enum class PTOArch;

namespace detail {
template <typename MemRefT>
inline auto getPTOMemRefStridesAndOffsetImpl(MemRefT memTy, SmallVectorImpl<int64_t>& strides, int64_t& offset, int)
    -> decltype(memTy.getStridesAndOffset(strides, offset))
{
    return memTy.getStridesAndOffset(strides, offset);
}

template <typename MemRefT>
inline LogicalResult getPTOMemRefStridesAndOffsetImpl(
    MemRefT memTy, SmallVectorImpl<int64_t> &strides, int64_t &offset, long) {
  return getStridesAndOffset(memTy, strides, offset);
}
} // namespace detail

inline LogicalResult getPTOMemRefStridesAndOffset(
    MemRefType memTy, SmallVectorImpl<int64_t> &strides, int64_t &offset) {
  return detail::getPTOMemRefStridesAndOffsetImpl(memTy, strides, offset, 0);
}

inline bool isSemanticSignCompatible(IntegerType semanticInt,
                                     IntegerType scalarInt) {
  if (semanticInt.isSigned()) {
    return scalarInt.isSigned() || scalarInt.isSignless();
  }
  if (semanticInt.isUnsigned()) {
    return scalarInt.isUnsigned() || scalarInt.isSignless();
  }
  return scalarInt.isSignless();
}

bool isPTOFloat8Type(Type t);
bool isPTOFloat8E4M3LikeType(Type t);
bool isPTOFloat8E5M2LikeType(Type t);
bool isPTOHiFloat8Type(Type t);
bool isPTOF8E8M0Type(Type t);
bool isPTOHiFloat8x2Type(Type t);
bool isPTOBF16x2Type(Type t);
bool isPTOFloat4PackedType(Type t);
bool isPTOPackedLdgStgVectorType(Type t);
bool isPTOLowPrecisionType(Type t);
bool isSupportedPTOPointerElementType(Type t);

unsigned getPTOStorageElemBitWidth(Type t);
unsigned getPTOStorageElemByteSize(Type t);
unsigned getPTOPackedLdgStgTotalBits(Type t);

/// Target-specific byte offsets from the explicit base of a level3 multi-tile allocation.
FailureOr<SmallVector<int64_t>> getExplicitMultiTileSlotOffsets(MultiTileBufType type, PTOArch arch);

// The conv tile minor-dim size c0 = 32 / elemBytes, by lookup rather than
// division: G.EXP.22-CPP flags any division whose divisor comes from a
// function call, guard or not. Returns nullopt for storage widths the
// runtime cannot hold.
std::optional<int64_t> convC0ForElemBytes(int64_t elemBytes);
// Generic shape attributes (domain terms, not per-type names).  The emitter
// asks these instead of branching on a concrete type.
// packedOf(T): sub-elements per storage lane; 1 for a plain type, the packing
//              factor for a packed type (bf16x2/hif8x2/f4x2 -> 2).
// elementOf(T): the packed scalar element when one exists (bf16x2 -> bf16,
//               hif8x2 -> hif8); empty for a packed type with no scalar
//               element (FP4 is only ever a packed pair) and for a plain type.
// storageBits(T): the storage bit width, = getPTOStorageElemBitWidth.
// viewOf(T): the unpacked scalar view, defined exactly when elementOf(T) is.
unsigned packedOf(Type t);
std::optional<Type> elementOf(Type t);
unsigned storageBits(Type t);
std::optional<Type> viewOf(Type t);

} // namespace mlir::pto

#endif // PTO_IR_PTOTYPEUTILS_H
