// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "tci.cpp"
#include "ttri.cpp"
#include "../matrix-and-tci/Grid.h"

#include <cstdint>
#include <iostream>
#include <limits>
#include <string_view>

namespace {

using tcore_test::Grid;

template <typename T, typename Kernel>
bool checkSequence(Kernel kernel, int cols, int gap, T start, int direction, std::string_view name)
{
    Grid<T> out(1, cols, gap);
    kernel(out.data(), out.rowStride());
    return out.check(1, cols, [=](int, int col) {
        return static_cast<T>(static_cast<int64_t>(start) + static_cast<int64_t>(direction) * col);
    }, name);
}

bool checkSigned(int gap)
{
    constexpr int kShort = 9;
    constexpr int kLong = 256;
    constexpr int kMedium = 64;
    constexpr int16_t kI16Start = -3;
    constexpr int32_t kI32Start = -5;
    constexpr int32_t kI32DescStart = 3;
    return checkSequence(sequence_i32, kShort, gap, kI32Start, 1, "sequence_i32") &&
           checkSequence(
               [](int16_t* p, int stride) { sequence_i16(p, stride, kI16Start); },
               kShort, gap, kI16Start, -1, "sequence_i16") &&
           checkSequence(
               [](int32_t* p, int stride) { sequence_i32_desc(p, stride, kI32DescStart); },
               kLong, gap, kI32DescStart, -1, "sequence_i32_desc") &&
           checkSequence(sequence_i16_asc, kMedium, gap, kI16Start, 1, "sequence_i16_asc");
}

bool checkUnsigned(int gap)
{
    constexpr int kShort = 9;
    constexpr int kLong = 256;
    constexpr int kFull = 32768;
    constexpr uint16_t kU16AscStart = std::numeric_limits<uint16_t>::max() - 3;
    constexpr uint16_t kU16DescStart = 3;
    constexpr uint32_t kU32AscStart = std::numeric_limits<uint32_t>::max() - 3;
    constexpr uint32_t kU32DescStart = 3;
    auto descendingU32 = [](uint32_t* p, int stride) { sequence_ui32(p, stride, kU32DescStart); };
    auto ascendingU32 = [](uint32_t* p, int stride) { sequence_ui32_asc(p, stride, kU32AscStart); };
    auto ascendingU16 = [](uint16_t* p, int stride) { sequence_ui16(p, stride, kU16AscStart); };
    auto descendingU16 = [](uint16_t* p, int stride) { sequence_ui16_full(p, stride, kU16DescStart); };
    return checkSequence(descendingU32, kShort, gap, kU32DescStart, -1, "sequence_ui32") &&
           checkSequence(ascendingU32, kLong, gap, kU32AscStart, 1, "sequence_ui32_asc") &&
           checkSequence(ascendingU16, kShort, gap, kU16AscStart, 1, "sequence_ui16") &&
           checkSequence(descendingU16, kFull, gap, kU16DescStart, -1, "sequence_ui16_full");
}

bool checkWideSequences(int gap)
{
    constexpr int kCols = 9;
    constexpr uint64_t kStart = 3;
    Grid<int64_t> ascending(1, kCols, gap);
    Grid<uint64_t> descending(1, kCols, gap);
    auto signedGolden = ascending;
    auto unsignedGolden = descending;
    for (int col = 0; col < kCols; ++col) {
        signedGolden.data()[col] = std::numeric_limits<int64_t>::min() + col;
        unsignedGolden.data()[col] = kStart - static_cast<uint64_t>(col);
    }
    sequence_i64(ascending.data(), ascending.rowStride());
    sequence_ui64(descending.data(), descending.rowStride(), kStart);
    // Comparing through double would lose the low bits of these sequences.
    return ascending.unchanged(signedGolden) && descending.unchanged(unsignedGolden);
}

bool checkSequenceFragments(int gap)
{
    constexpr int kRows = 3;
    constexpr int kCols = 32;
    Grid<int32_t> assembled(kRows, kCols, gap);
    Grid<int32_t> doubled(kRows, kCols, 2 * gap);
    sequence_fragments(assembled.data(), assembled.rowStride(), doubled.data(), doubled.rowStride());
    auto sequence = [](int r, int c) {
        constexpr int starts[] = {-2, 41, -19};
        constexpr int steps[] = {1, -1, 1};
        return starts[r] + steps[r] * c;
    };
    return assembled.check(kRows, kCols, sequence, "sequence_fragments") &&
           doubled.check(kRows, kCols, [&](int r, int c) { return 2 * sequence(r, c); }, "sequence_fragments_tadd");
}

bool checkIndexed(int gap)
{
    constexpr int kExtent = 9;
    Grid<int32_t> input(kExtent, kExtent, gap);
    Grid<int32_t> picked(1, kExtent, 2 * gap);
    Grid<int32_t> placed(kExtent, kExtent, 3 * gap);
    auto cell = [](int r, int c) { return 1 + r * kExtent + c; };
    for (int r = 0; r < kExtent; ++r) {
        for (int c = 0; c < kExtent; ++c) {
            input.set(r, c, cell(r, c));
        }
    }
    auto baseline = input;
    sequence_indexed(input.data(), input.rowStride(), picked.data(), picked.rowStride(),
                     placed.data(), placed.rowStride());
    auto index = [](int c) { return kExtent - 1 - c; };
    return input.unchanged(baseline) &&
           picked.check(1, kExtent, [&](int, int c) { return cell(index(c), c); }, "tci_tgather") &&
           placed.check(kExtent, kExtent, [&](int r, int c) { return r == index(c) ? cell(r, c) : 0; },
                        "tci_tscatter");
}

template <typename T, typename Kernel>
bool checkTriangle(Kernel kernel, int rows, int cols, int gap, std::string_view name)
{
    Grid<T> result(rows, cols, gap);
    kernel(result.data(), result.rowStride());
    return result.check(rows, cols, [](int r, int c) { return c <= r ? 1 : 0; }, name);
}

bool checkTriangles(int gap)
{
    constexpr int kTallRows = 6;
    constexpr int kTallCols = 3;
    constexpr int kRowCols = 19;
    constexpr int kColumnRows = 13;
    constexpr int kLargeRows = 32;
    constexpr int kLargeCols = 17;
    return checkTriangle<int64_t>(triangle_i64, kTallRows, kTallCols, gap, "triangle_i64") &&
           checkTriangle<uint64_t>(triangle_ui64, kTallRows, kTallCols, gap, "triangle_ui64") &&
           checkTriangle<double>(triangle_f64, kTallRows, kTallCols, gap, "triangle_f64") &&
           checkTriangle<int32_t>(triangle_i32_tall, kTallRows, kTallCols, gap, "triangle_i32_tall") &&
           checkTriangle<int16_t>(triangle_i16_row, 1, kRowCols, gap, "triangle_i16_row") &&
           checkTriangle<uint32_t>(triangle_ui32_column, kColumnRows, 1, gap, "triangle_ui32_column") &&
           checkTriangle<uint16_t>(triangle_ui16_large, kLargeRows, kLargeCols, gap, "triangle_ui16_large") &&
           checkTriangle<uint32_t>(triangle_ui32_single, 1, 1, gap, "triangle_ui32_single");
}

bool checkTriangleFragments(int gap)
{
    constexpr int kRows = 4;
    constexpr int kCols = 32;
    Grid<int32_t> result(kRows, kCols, gap);
    triangle_fragments(result.data(), result.rowStride());
    return result.check(kRows, kCols, [](int r, int c) { return c == 0 || (r == kRows - 1 && c == 1) ? 1 : 0; },
                        "triangle_fragments");
}

} // namespace

int main()
{
    constexpr int kPaddedGap = 7;
    for (int gap : {0, kPaddedGap}) {
        const bool passed = checkSigned(gap) && checkUnsigned(gap) && checkWideSequences(gap) &&
                            checkSequenceFragments(gap) &&
                            checkIndexed(gap) && checkTriangles(gap) && checkTriangleFragments(gap);
        if (!passed) {
            return 1;
        }
    }
    std::cout << "TCore TCI and TTRI Golden, guards and inputs match\n";
    return 0;
}
