// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "generated.cpp"
#include "../matrix-and-tci/Grid.h"

#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <string_view>

namespace {

using tcore_test::Grid;

constexpr int kRows = 3, kCols = 5;
constexpr std::array<uint8_t, 5> kBytePatterns{0x00, 0x7f, 0x81, 0xfe, 0x01};
constexpr std::array<uint16_t, 5> kHalfPatterns{0x3c00, 0x8000, 0x7e01, 0x0001, 0x7fc3};
constexpr std::array<uint32_t, 5> kWordPatterns{0x3f800000U, 0x80000000U, 0x7fc01234U, 0x00000001U, 0x7f800000U};
constexpr std::array<uint64_t, 5> kLongPatterns{
    0x3ff0000000000000ULL, 0x8000000000000000ULL, 0x7ff8000000001234ULL, 0x0000000000000001ULL, 0x7ff0000000000000ULL
};

template <typename S, typename D, typename U, typename Kernel>
bool checkBits(Kernel kernel, const std::array<U, kCols>& patterns, int gap, std::string_view name)
{
    Grid<S> source(kRows, kCols, gap);
    Grid<D> output(kRows, kCols, 2 * gap);
    auto expected = output;
    for (int r = 0; r < kRows; ++r) {
        for (int c = 0; c < kCols; ++c) {
            const auto bits = patterns[(c + r) % kCols];
            source.data()[r * source.rowStride() + c] = std::bit_cast<S>(bits);
            expected.data()[r * expected.rowStride() + c] = std::bit_cast<D>(bits);
        }
    }
    const auto original = source;
    kernel(source.data(), source.rowStride(), output.data(), output.rowStride());
    bool passed = source.unchanged(original) && output.unchanged(expected);
    if (!passed) {
        std::cerr << name << " changed its payload or guards\n";
    }
    return passed;
}

bool checkPackedBits(int gap)
{
    constexpr int kLogicalCols = 6;
    Grid<__fp4_e2m1x2> input(kRows, kLogicalCols, gap);
    Grid<__fp4_e1m2x2> output(kRows, kLogicalCols, 2 * gap);
    auto golden = output;
    for (int row = 0; row < kRows; ++row) {
        for (int byte = 0; byte < kLogicalCols / 2; ++byte) {
            const auto pattern = kBytePatterns[row + byte];
            input.data()[row * ((input.rowStride() + 1) / 2) + byte].data = pattern;
            golden.data()[row * ((output.rowStride() + 1) / 2) + byte].data = pattern;
        }
    }
    const auto original = input;
    bits_packed(input.data(), input.rowStride(), output.data(), output.rowStride());
    return input.unchanged(original) && output.unchanged(golden);
}

bool checkSubview(int gap)
{
    constexpr int kParentRows = 4;
    constexpr int kPartRows = 2;
    constexpr int kCols = 8;
    Grid<int32_t> source(kParentRows, kCols, gap);
    Grid<float> out(kPartRows, kCols, 2 * gap);
    auto expected = out;
    for (int r = 0; r < kParentRows; ++r) {
        for (int c = 0; c < kCols; ++c) {
            constexpr auto kNan = 0x7fc00000U;
            const auto bits = kNan | static_cast<uint32_t>(1 + r * kCols + c);
            source.data()[r * source.rowStride() + c] = std::bit_cast<int32_t>(bits);
            if (r >= kPartRows) {
                expected.data()[(r - kPartRows) * expected.rowStride() + c] = std::bit_cast<float>(bits);
            }
        }
    }
    const auto original = source;
    bits_subview(source.data(), source.rowStride(), out.data(), out.rowStride());
    return source.unchanged(original) && out.unchanged(expected);
}

bool checkConsumers(int gap)
{
    constexpr int kRows = 4;
    constexpr int kCols = 8;
    constexpr int kElementBytes = 8;
    Grid<int32_t> values(kRows, kCols, gap);
    Grid<int64_t> out(kRows, kCols, 2 * gap);
    auto expected = out;
    for (int r = 0; r < kRows; ++r) {
        for (int c = 0; c < kCols; ++c) {
            const float value = static_cast<float>(r - c) * .125f;
            values.data()[r * values.rowStride() + c] = std::bit_cast<int32_t>(value);
            expected.data()[r * expected.rowStride() + c] =
                static_cast<int64_t>(std::bit_cast<int32_t>(2.f * value)) * kElementBytes;
        }
    }
    const auto original = values;
    bits_consumers(values.data(), values.rowStride(), out.data(), out.rowStride());
    return values.unchanged(original) && out.unchanged(expected);
}

bool checkWidths(int gap)
{
    return checkBits<int32_t, float>(bits_f32, kWordPatterns, gap, "i32 to f32") &&
           checkBits<float, uint32_t>(bits_u32, kWordPatterns, gap, "f32 to ui32") &&
           checkBits<uint16_t, __half>(bits_f16, kHalfPatterns, gap, "ui16 to f16") &&
           checkBits<uint16_t, __bf16>(bits_bf16, kHalfPatterns, gap, "ui16 to bf16") &&
           checkBits<uint8_t, int8_t>(bits_i8, kBytePatterns, gap, "ui8 to i8") &&
           checkBits<uint8_t, __fp8_e4m3>(bits_e4m3, kBytePatterns, gap, "ui8 to e4m3") &&
           checkBits<uint8_t, __fp8_e8m0>(bits_e8m0, kBytePatterns, gap, "ui8 to e8m0") &&
           checkBits<int64_t, uint64_t>(bits_u64, kLongPatterns, gap, "i64 to ui64") &&
           checkBits<int64_t, double>(bits_f64, kLongPatterns, gap, "i64 to f64");
}

} // namespace

int main()
{
    constexpr int kPadding = 7;
    for (int gap : {0, kPadding}) {
        const bool passed = checkWidths(gap) && checkPackedBits(gap) && checkSubview(gap) && checkConsumers(gap);
        if (!passed) {
            std::cerr << "TCore reinterpret tile payload, input or guard mismatch\n";
            return 1;
        }
    }
    std::cout << "TCore reinterpret tile preserved all tested bits and guards\n";
    return 0;
}
