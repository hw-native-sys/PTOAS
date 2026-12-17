// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "PTO/Analysis/PTOIntegerRange.h"
#include "mlir/IR/Value.h"

#include <cstdint>
#include <optional>

namespace mlir {

class Location;
class OpBuilder;
class Operation;
class Type;

namespace pto {

class VMIVRegType;

enum class Stride2CombineShape { FullWidth, HalfWidth, ShortGather, ByteGather };

struct Stride2CombinePlan {
    Stride2CombineShape shape;
    int64_t rowLanes;
};

struct UBByteRange {
    int64_t begin;
    int64_t end;
};

struct Stride2Access {
    // The first index is outerOffset + 2 * base + start. Null values contribute zero.
    Value base;
    Value outerOffset;
    int64_t start;
    int64_t minStart;
    int64_t maxStart;
    unsigned activeLanes;
    Value activeCount;
};

// Analysis can bound a ramp for a single-register data vector, including B8
// data with B16 indices spread over two registers. These queries select the
// narrower set of shapes that each combine can lower.
std::optional<Stride2CombinePlan> planStride2Gather(VMIVRegType resultType, Type memoryElement);
std::optional<Stride2CombinePlan> planStride2Scatter(VMIVRegType valueType);

std::optional<int64_t> getStride2ScalarConstant(Value value);
std::optional<unsigned> getStride2ActiveLanes(Value mask);
std::optional<integer_range::AddressRange> getLoopOffsetRange(Value offset, Operation* context);
bool isPackingLaneWise(Operation* op);
bool onlyLowLanesUsed(Value value, Value mask, unsigned lanes);
std::optional<UBByteRange> getUBByteRange(Value ptr, int64_t begin, int64_t end, Operation* context);
std::optional<Stride2Access> matchStride2Access(Value indices, Value mask, Value data);
Value materializeStride2Start(OpBuilder& builder, Location loc, const Stride2Access& access);
bool isStride2AddressAligned(Value pointer, Value offset);
bool mayAccessUBRange(Operation* op, Value base, int64_t begin, int64_t end, bool includeReads);
bool isUBRangeInBounds(Value pointer, int64_t begin, int64_t end, Operation* context);

} // namespace pto
} // namespace mlir
