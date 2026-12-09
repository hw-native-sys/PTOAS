// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "PTO/Support/CodeConstants.h"
#include "PTO/IR/PTOTypeUtils.h"

#include "PTO/IR/PTO.h"
#include "PTO/IR/PTOTileStorage.h"
#include "PTO/IR/TileProvenance.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <limits>

using namespace mlir;
using namespace mlir::pto;

namespace {
constexpr unsigned kBitsPerByte = 8;
constexpr unsigned kPackedLdgStgBitWidth16 = 16;
constexpr unsigned kPackedLdgStgBitWidth32 = 32;
constexpr unsigned kPackedLdgStgBitWidth64 = 64;
} // namespace

static uint64_t getTileAddressAlignmentBytes(TileBufType type)
{
    constexpr uint64_t cubeAlignment = 512;
    constexpr uint64_t localAlignment = 32;
    auto addrSpace = dyn_cast_or_null<AddressSpaceAttr>(type.getMemorySpace());
    if (!addrSpace) {
        return 1;
    }
    switch (addrSpace.getAddressSpace()) {
        case AddressSpace::LEFT:
        case AddressSpace::RIGHT:
        case AddressSpace::ACC:
            return cubeAlignment;
        case AddressSpace::VEC:
        case AddressSpace::MAT:
        case AddressSpace::BIAS:
        case AddressSpace::SCALING:
            return localAlignment;
        case AddressSpace::GM:
        case AddressSpace::Zero:
            return 1;
    }
    return 1;
}

unsigned mlir::pto::getPTOTilePhysicalElemBitWidth(TileBufType type)
{
    const Type element = type.getElementType();
    auto space = dyn_cast_if_present<AddressSpaceAttr>(type.getMemorySpace());
    const bool cubePayload = space && (space.getAddressSpace() == AddressSpace::LEFT ||
                                       space.getAddressSpace() == AddressSpace::RIGHT);
    return cubePayload && isPTOFloat4PackedType(element) ? kValue4 : getPTOStorageElemByteSize(element) * kBitsPerByte;
}

static FailureOr<uint64_t> getTileStorageElementCount(TileBufType type)
{
    const auto shape = type.getShape();
    constexpr uint64_t max = std::numeric_limits<uint64_t>::max();
    const bool rowPlusOne = type.getCompactModeI32() == static_cast<int32_t>(CompactMode::RowPlusOne);
    if (rowPlusOne) {
        const bool staticMatrix = shape.size() == kValue2 && shape[0] >= 0 && shape[1] >= 0;
        if (!staticMatrix) {
            return failure();
        }
        const bool rowMajor = type.getBLayoutValueI32() == static_cast<int32_t>(BLayout::RowMajor);
        const auto major = static_cast<uint64_t>(shape[rowMajor ? 0 : 1]);
        const auto minor = static_cast<uint64_t>(shape[rowMajor ? 1 : 0]);
        if (major == 0 || minor == 0) {
            return uint64_t{0};
        }
        const uint64_t stride = minor + 1;
        const bool overflow = major - 1 > (max - minor) / stride;
        if (overflow) {
            return failure();
        }
        return (major - 1) * stride + minor;
    }

    uint64_t elements = 1;
    for (int64_t dim : shape) {
        const auto extent = static_cast<uint64_t>(dim);
        const bool invalid = dim < 0 || (extent != 0 && elements > max / extent);
        if (invalid) {
            return failure();
        }
        elements *= extent;
    }
    return elements;
}

FailureOr<uint64_t> mlir::pto::getPTOTileStorageBytes(TileBufType type)
{
    auto elements = getTileStorageElementCount(type);
    const unsigned elementBits = getPTOTilePhysicalElemBitWidth(type);
    const bool invalid = failed(elements) || elementBits == 0;
    if (invalid) {
        return failure();
    }
    if (elementBits == kValue4) {
        return llvm::divideCeil(*elements, uint64_t{kValue2});
    }
    const unsigned elementBytes = elementBits / kBitsPerByte;
    constexpr uint64_t max = std::numeric_limits<uint64_t>::max();
    if (*elements > max / elementBytes) {
        return failure();
    }
    return *elements * elementBytes;
}

FailureOr<uint64_t> mlir::pto::getA5MxScaleSlotFootprint(TileBufType type, MxScaleBank bank)
{
    auto footprint = getPTOTileStorageBytes(type);
    auto shape = llvm::to_vector<kValue2>(type.getShape());
    const bool invalid = failed(footprint) || *footprint == 0 || shape.size() != kValue2;
    if (invalid) {
        return failure();
    }
    // Right GEMV reads whole pairs of K scale groups.
    const bool roundGroups = bank == MxScaleBank::Right && shape[0] % kValue2 != 0;
    if (roundGroups) {
        if (shape[0] == std::numeric_limits<int64_t>::max()) {
            return failure();
        }
        ++shape[0];
    }

    // A slot reserves room for a transfer across its full shape, even if
    // its current valid extents describe a smaller copy.
    auto fullSlot = TileBufType::get(
        type.getContext(), shape, type.getElementType(), type.getMemorySpace(), shape, type.getConfigAttr());
    const uint64_t transferBytes = getMxScaleTransferSizeBytes(fullSlot, bank, 0);
    if (transferBytes == 0) {
        return failure();
    }
    return std::max(*footprint, transferBytes);
}

FailureOr<uint64_t> mlir::pto::getPTOTileAllocationFootprint(TileBufType type, PTOArch arch)
{
    const auto bank = arch == PTOArch::A5 ? getPotentialMxScaleStorageBank(type) : std::nullopt;
    if (bank) {
        return getA5MxScaleSlotFootprint(type, *bank);
    }
    return getPTOTileStorageBytes(type);
}

FailureOr<SmallVector<int64_t>> mlir::pto::getExplicitMultiTileSlotOffsets(MultiTileBufType type, PTOArch arch)
{
    const TileBufType slotType = type.getSlotType();
    auto footprint = getPTOTileAllocationFootprint(slotType, arch);
    const bool invalid = failed(footprint) || *footprint == 0;
    if (invalid) {
        return failure();
    }
    const uint64_t alignment = getTileAddressAlignmentBytes(slotType);
    const uint64_t maxBytes = static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) - (alignment - 1);
    if (*footprint > maxBytes) {
        return failure();
    }
    const auto stride = static_cast<int64_t>(llvm::alignTo(*footprint, alignment));
    const int64_t count = type.getCount();
    if (count == 0) {
        return failure();
    }
    SmallVector<int64_t> offsets;
    for (int64_t slot = 0; slot < count; ++slot) {
        int64_t offset = 0;
        const bool offsetOverflow = llvm::MulOverflow(stride, slot, offset);
        if (offsetOverflow) {
            return failure();
        }
        offsets.push_back(offset);
    }
    return offsets;
}

bool mlir::pto::isPTOFloat8Type(Type t) {
  return isPTOFloat8E4M3LikeType(t) || isPTOFloat8E5M2LikeType(t);
}

bool mlir::pto::isPTOFloat8E4M3LikeType(Type t) {
  return isa<Float8E4M3Type, Float8E4M3FNType, Float8E4M3FNUZType,
             Float8E4M3B11FNUZType>(t);
}

bool mlir::pto::isPTOFloat8E5M2LikeType(Type t) {
  return isa<Float8E5M2Type, Float8E5M2FNUZType>(t);
}

bool mlir::pto::isPTOHiFloat8Type(Type t) { return isa<HiF8Type>(t); }

bool mlir::pto::isPTOF8E8M0Type(Type t) { return isa<F8E8M0Type>(t); }

bool mlir::pto::isPTOHiFloat8x2Type(Type t) { return isa<HiF8x2Type>(t); }

bool mlir::pto::isPTOBF16x2Type(Type t) { return isa<BF16x2Type>(t); }

bool mlir::pto::isPTOFloat4PackedType(Type t) {
  return isa<F4E1M2x2Type, F4E2M1x2Type>(t);
}

unsigned mlir::pto::packedOf(Type t)
{
    if (isPTOBF16x2Type(t) || isPTOHiFloat8x2Type(t) || isPTOFloat4PackedType(t)) {
        return 2;
    }
    return 1;
}

std::optional<Type> mlir::pto::elementOf(Type t)
{
    if (isPTOBF16x2Type(t)) {
        return BFloat16Type::get(t.getContext());
    }
    if (isPTOHiFloat8x2Type(t)) {
        return HiF8Type::get(t.getContext());
    }
    // FP4 is only ever a packed pair: there is no scalar element to name.
    return std::nullopt;
}

unsigned mlir::pto::storageBits(Type t) { return getPTOStorageElemBitWidth(t); }

std::optional<Type> mlir::pto::viewOf(Type t)
{
    if (packedOf(t) <= 1) {
        return std::nullopt;
    }
    return elementOf(t);
}

bool mlir::pto::isPTOPackedLdgStgVectorType(Type t) {
  // !pto.hif8x2 is a 2-byte packed hif8 value type (not a VectorType).
  if (isPTOHiFloat8x2Type(t)) {
    return true;
  }
  auto vecType = dyn_cast<VectorType>(t);
  if (!vecType || vecType.isScalable() || vecType.getRank() != 1) {
    return false;
  }
  int64_t lanes = vecType.getDimSize(0);
  Type elemType = vecType.getElementType();
  bool validElem = false;
  if (isPTOFloat8Type(elemType)) {
    validElem = lanes == mlir::pto::kValue2 || lanes == mlir::pto::kValue4 ||
                lanes == mlir::pto::kValue8;
  } else {
    validElem =
        lanes == mlir::pto::kValue2 &&
        (elemType.isF16() || elemType.isBF16() || elemType.isF32());
  }
  if (!validElem) {
    if (auto intTy = dyn_cast<IntegerType>(elemType)) {
      unsigned w = intTy.getWidth();
      validElem = lanes == mlir::pto::kValue2 &&
                  (w == mlir::pto::kValue8 || w == mlir::pto::kValue16 ||
                   w == mlir::pto::kValue32);
    }
  }
  if (!validElem) {
    return false;
  }
  unsigned totalBits =
      vecType.getDimSize(0) * getPTOStorageElemBitWidth(elemType);
  return totalBits == kPackedLdgStgBitWidth16 ||
         totalBits == kPackedLdgStgBitWidth32 ||
         totalBits == kPackedLdgStgBitWidth64;
}

unsigned mlir::pto::getPTOPackedLdgStgTotalBits(Type t) {
  if (isPTOHiFloat8x2Type(t)) {
    return getPTOStorageElemBitWidth(t); // 16
  }
  auto vecType = cast<VectorType>(t);
  return vecType.getDimSize(0) *
         getPTOStorageElemBitWidth(vecType.getElementType());
}

bool mlir::pto::isPTOLowPrecisionType(Type t) {
  return isPTOFloat8Type(t) || isPTOHiFloat8Type(t) || isPTOF8E8M0Type(t) ||
         isPTOHiFloat8x2Type(t) || isPTOFloat4PackedType(t) ||
         isPTOBF16x2Type(t);
}

static bool isSupportedPTOPointerScalarElementType(Type t) {
    bool isSupportedFloat = t.isF16() || t.isBF16() || t.isTF32() || t.isF32() || t.isF64();
    if (isSupportedFloat || isPTOLowPrecisionType(t)) {
        return true;
  }
  auto integer = dyn_cast<IntegerType>(t);
  if (!integer) {
    return false;
  }
  unsigned width = integer.getWidth();
  return width == mlir::pto::kValue8 || width == mlir::pto::kValue16 ||
         width == mlir::pto::kValue32 || width == mlir::pto::kValue64;
}

bool mlir::pto::isSupportedPTOPointerElementType(Type t) {
  if (!t) {
    return false;
  }
  if (isSupportedPTOPointerScalarElementType(t)) {
    return true;
  }
  auto vector = dyn_cast<VectorType>(t);
  return vector && !vector.isScalable() && vector.getRank() == 1 &&
         vector.getDimSize(0) > 0 &&
         isSupportedPTOPointerScalarElementType(vector.getElementType());
}

unsigned mlir::pto::getPTOStorageElemBitWidth(Type t) {
  if (isPTOHiFloat8x2Type(t)) {
    return mlir::pto::kValue16;
  }
  // bf16x2 is a 4-byte packed pair; special-case it before the generic
  // low-precision branch (which would otherwise report 8 bits).
  if (isPTOBF16x2Type(t)) {
    return mlir::pto::kValue32;
  }
  if (isPTOLowPrecisionType(t)) {
    return kBitsPerByte;
}
  if (auto floatTy = dyn_cast<FloatType>(t)) {
    return floatTy.getWidth();
}
  if (auto intTy = dyn_cast<IntegerType>(t)) {
    return intTy.getWidth();
}
  return 0;
}

unsigned mlir::pto::getPTOStorageElemByteSize(Type t) {
  unsigned bitWidth = getPTOStorageElemBitWidth(t);
  return bitWidth == 0 ? 0 : bitWidth / kBitsPerByte;
}

std::optional<int64_t> mlir::pto::convC0ForElemBytes(int64_t elemBytes)
{
    switch (elemBytes) {
        case 1:
            return mlir::pto::kValue32;
        case mlir::pto::kValue2:
            return mlir::pto::kValue16;
        case mlir::pto::kValue4:
            return mlir::pto::kValue8;
        case mlir::pto::kValue8:
            return mlir::pto::kValue4;
        default:
            return std::nullopt;
    }
}
