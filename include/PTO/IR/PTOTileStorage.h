// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#ifndef PTO_IR_PTOTILESTORAGE_H
#define PTO_IR_PTOTILESTORAGE_H

#include "mlir/Support/LogicalResult.h"
#include <cstdint>

namespace mlir::pto {

class SubViewOp;
class TileBufType;
enum class MxScaleBank;
enum class PTOArch;

/// Storage bits per shape element. Packed FP4 LEFT/RIGHT shapes count nibbles.
unsigned getPTOTilePhysicalElemBitWidth(TileBufType type);

/// Whether the subview can offset along an incomplete A5 fractal=32 stride.
bool hasPartialA5SubviewStride(SubViewOp subview, TileBufType parentType);

/// Size of a static tile allocation, including RowPlusOne layout padding.
FailureOr<uint64_t> getPTOTileStorageBytes(TileBufType type);

/// Full-slot storage for a known MX bank, including transfer and Cube read padding.
FailureOr<uint64_t> getA5MxScaleSlotFootprint(TileBufType type, MxScaleBank bank);

/// Physical allocation footprint, including A5 padding for storage that can back MX scales.
FailureOr<uint64_t> getPTOTileAllocationFootprint(TileBufType type, PTOArch arch);

} // namespace mlir::pto

#endif // PTO_IR_PTOTILESTORAGE_H
