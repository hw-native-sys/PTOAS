// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#ifndef PTO_IR_INTEGER_VCVT_CONTRACT_H
#define PTO_IR_INTEGER_VCVT_CONTRACT_H

#include "mlir/IR/BuiltinTypes.h"

#include <optional>

namespace mlir::pto {

/// Return whether a VMI integer vcvt belongs to the directly lowered
/// 8/16/32-bit width-changing family. Other conversions retain the existing
/// unified-to-legacy lowering path.
inline bool isDirectIntegerVcvtWidthChange(Type sourceType, Type resultType)
{
    auto sourceInteger = dyn_cast<IntegerType>(sourceType);
    auto resultInteger = dyn_cast<IntegerType>(resultType);
    auto supportedWidth = [](unsigned width) { return width == 8 || width == 16 || width == 32; };
    return sourceInteger && resultInteger && supportedWidth(sourceInteger.getWidth()) &&
           supportedWidth(resultInteger.getWidth()) && sourceInteger.getWidth() != resultInteger.getWidth();
}

enum class IntegerVcvtPartFamily {
    EvenOdd,
    Packed4,
};

struct IntegerVcvtContract {
    bool requiresSaturate;
    bool requiresPart;
    IntegerVcvtPartFamily partFamily;
    bool saturatesNegativeToZero = false;
};

struct IntegerVcvtContractEntry {
    unsigned sourceBits;
    bool sourceSigned;
    unsigned resultBits;
    bool resultSigned;
    IntegerVcvtContract contract;
};

/// Return the A5 VCVTII contract for one native integer type pair.
inline std::optional<IntegerVcvtContract> lookupIntegerVcvtContract(
    unsigned sourceBits, bool sourceSigned, unsigned resultBits, bool resultSigned)
{
    static constexpr IntegerVcvtContractEntry kContracts[] = {
        {8, false, 16, false, {false, true, IntegerVcvtPartFamily::EvenOdd}},
        {8, true, 16, true, {false, true, IntegerVcvtPartFamily::EvenOdd}},
        {8, false, 32, false, {false, true, IntegerVcvtPartFamily::Packed4}},
        {8, true, 32, true, {false, true, IntegerVcvtPartFamily::Packed4}},
        {16, false, 32, false, {false, true, IntegerVcvtPartFamily::EvenOdd}},
        {16, true, 32, false, {false, true, IntegerVcvtPartFamily::EvenOdd, true}},
        {16, true, 32, true, {false, true, IntegerVcvtPartFamily::EvenOdd}},
        {16, false, 8, false, {true, true, IntegerVcvtPartFamily::EvenOdd}},
        {16, true, 8, false, {true, true, IntegerVcvtPartFamily::EvenOdd}},
        {32, false, 16, false, {true, true, IntegerVcvtPartFamily::EvenOdd}},
        {32, false, 16, true, {true, true, IntegerVcvtPartFamily::EvenOdd}},
        {32, true, 16, false, {true, true, IntegerVcvtPartFamily::EvenOdd}},
        {32, true, 16, true, {true, true, IntegerVcvtPartFamily::EvenOdd}},
        {32, false, 8, false, {true, true, IntegerVcvtPartFamily::Packed4}},
        {32, true, 8, false, {true, true, IntegerVcvtPartFamily::Packed4}},
        {32, true, 64, true, {false, true, IntegerVcvtPartFamily::EvenOdd}},
        {64, true, 32, true, {true, true, IntegerVcvtPartFamily::EvenOdd}},
    };
    for (const auto& entry : kContracts) {
        if (entry.sourceBits == sourceBits && entry.sourceSigned == sourceSigned &&
            entry.resultBits == resultBits && entry.resultSigned == resultSigned) {
            return entry.contract;
        }
    }
    return std::nullopt;
}

/// Signed 8-bit destinations without a native VCVTII form can use an
/// equivalent bit-preserving NOSAT truncation followed by a type reinterpret.
inline bool isIntegerVcvtSignedByteAlias(unsigned sourceBits, unsigned resultBits, bool resultSigned)
{
    return (sourceBits == 16 || sourceBits == 32) && resultBits == 8 && resultSigned;
}

} // namespace mlir::pto

#endif // PTO_IR_INTEGER_VCVT_CONTRACT_H
