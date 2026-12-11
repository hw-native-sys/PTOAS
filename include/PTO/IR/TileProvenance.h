// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#ifndef PTO_IR_TILEPROVENANCE_H
#define PTO_IR_TILEPROVENANCE_H

#include "PTO/Support/CodeConstants.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/SmallVector.h"
#include <cstdint>
#include <optional>

namespace mlir::pto {

class TileBufConfigAttr;
class TileBufType;

bool isScalingTile(Value tile);

enum class MxScaleBank { Left, Right };
std::optional<MxScaleBank> getMxScaleBank(Type elementType, TileBufConfigAttr config);
std::optional<MxScaleBank> getMxScaleBank(Value tile);
/// Bank that this byte-addressed allocation could back through an E8M0 bitcast.
std::optional<MxScaleBank> getPotentialMxScaleStorageBank(TileBufType type);

// The A5 MX scale address is derived from the L0 payload byte address.
inline constexpr unsigned kMxScaleAddressShift = 4;
inline constexpr uint64_t kA5MxScaleBankBytes = 4096;
inline constexpr uint64_t kA5MxPayloadAlignBytes = 512;
inline constexpr uint64_t kA5MxScaleAlignBytes = 32;

// Returns a conservative copy size for dynamic valid extents, or zero if
// the physical write cannot be bounded. A supplied footprint is used for
// noncompact tiles, which otherwise use their full physical extents.
uint64_t getMxScaleTransferSizeBytes(TileBufType type, MxScaleBank bank, uint64_t footprint);

// A source edge describes payload aliasing, never descriptor identity. View
// offsets must still be interpreted by the consumer's layout/range model.
struct TileSourceEdge {
    Value source;
    Value condition;
    bool whenTrue = true;
};

enum class TileSourceKind { LocalRoot, View, Selection, Loop, Unknown };

struct TileSources {
    TileSourceKind kind = TileSourceKind::Unknown;
    llvm::SmallVector<TileSourceEdge, mlir::pto::kValue2> edges;
};

TileSources getTileSources(Value tile);
Value getTileViewSource(Value tile);

inline constexpr char kStridedTileSubviewAttrName[] = "pto.strided_subview";
/// Checks for a subview in the tile's provenance that cannot be treated as a
/// contiguous plain window, including addressed subviews after resolution.
bool hasStridedTileSubview(Value tile);

inline constexpr uint64_t kVecTileBaseAlignmentBytes = 32;

struct VecTileStorage {
    bool contiguous;
    std::optional<uint64_t> contiguousBytes;
    uint64_t baseAlignmentBytes;
};

/// Analyze the workspace window and the guaranteed alignment of its address.
/// Opaque tile descriptors use the vec tile calling convention.
VecTileStorage getVecTileStorage(Value tile);

struct TileOrigins {
    llvm::SmallVector<Value, mlir::pto::kValue2> roots;
    bool complete = true;
};

// Unknown producers remain explicit. In particular an incomplete/empty answer
// must not be interpreted as NoAlias by a synchronization consumer.
TileOrigins getTileOrigins(Value tile, bool followLoops = true);
bool isLocallyBoundTile(Value tile);

} // namespace mlir::pto
#endif
