// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "mlir/IR/Value.h"

namespace mlir {
class ConstantIntRanges;
class DenseIntElementsAttr;
class IntegerType;
class ModuleOp;

namespace pto {
class VMIBroadcastOp;
class VMICvtOp;

class LosslessIntegerConversionFolder {
public:
    static void run(ModuleOp module);

private:
    class Analysis;
    class BitcastChains;
    struct IntegerLaneFacts;

    static ConstantIntRanges inferConstantLaneRange(DenseIntElementsAttr elements);
    static ConstantIntRanges inferIntegerBroadcastRange(VMIBroadcastOp broadcast, unsigned operandDepth);
    static IntegerLaneFacts inferPredicatedIntegerLanes(
        IntegerLaneFacts active, Value mask, unsigned operandDepth, Value passthru = {});
    static IntegerLaneFacts inferIntegerConversionLanes(VMICvtOp cvt, IntegerType elementType, unsigned operandDepth);
    static bool fitsIntegerType(const ConstantIntRanges& range, IntegerType source, IntegerType target);
    static void foldConversion(VMICvtOp outer, BitcastChains& bitcasts);
};

} // namespace pto
} // namespace mlir
