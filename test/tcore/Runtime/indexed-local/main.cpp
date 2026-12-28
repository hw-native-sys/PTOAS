// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "tlea.cpp"
#include "tgather.cpp"
#include "tscatter.cpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <iostream>
#include <limits>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {

template <typename T>
struct Buffer {
    static constexpr int kGuard = 8;
    static constexpr int kSentinel = 91;

    Buffer(int rows, int cols, int gap)
        : stride(cols + gap), data(rows * stride + 2 * kGuard, std::bit_cast<T>(sentinel()))
    {
    }

    T* base() { return data.data() + kGuard; }
    T& at(int r, int c) { return base()[r * stride + c]; }

    bool matches(const Buffer& other, std::string_view name) const
    {
        if (std::ranges::equal(std::as_bytes(std::span(data)), std::as_bytes(std::span(other.data)))) {
            return true;
        }
        std::cerr << name << " differs from its guarded GM reference\n";
        return false;
    }

    int stride;
    std::vector<T> data;

private:
    static auto sentinel()
    {
        if constexpr (sizeof(T) == sizeof(uint8_t)) {
            return uint8_t{kSentinel};
        } else {
            return static_cast<T>(kSentinel);
        }
    }
};

template <typename T>
T sample(int r, int c)
{
    constexpr int kRowWeight = 13;
    constexpr int kColWeight = 3;
    constexpr int kBias = 1;
    const int value = kBias + r * kRowWeight + c * kColWeight;
    if constexpr (sizeof(T) == sizeof(uint8_t)) {
        return std::bit_cast<T>(static_cast<uint8_t>(value));
    } else if constexpr (std::is_integral_v<T> && sizeof(T) == sizeof(uint64_t)) {
        constexpr uint64_t kHigh = 0xa1b2c3d4e5f60000ULL;
        return std::bit_cast<T>(kHigh ^ (static_cast<uint64_t>(value) << 17) ^ static_cast<uint64_t>(c));
    } else if constexpr (std::is_integral_v<T>) {
        return static_cast<T>(value);
    } else {
        return static_cast<T>(static_cast<float>(value) * .125f);
    }
}

template <typename T, typename Index, typename Kernel>
bool checkGather(Kernel kernel, int gap, std::string_view name)
{
    constexpr int kInputRows = 2;
    constexpr int kInputCols = 5;
    constexpr int kRows = 6;
    constexpr int kCols = 3;
    Buffer<T> input(kInputRows, kInputCols, gap);
    Buffer<Index> indices(kRows, kCols, 2 * gap);
    Buffer<T> output(kRows, kCols, 3 * gap);
    auto expected = output;
    for (int r = 0; r < kInputRows; ++r) {
        for (int c = 0; c < kInputCols; ++c) {
            input.at(r, c) = sample<T>(r, c);
        }
    }
    for (int r = 0; r < kRows; ++r) {
        for (int c = 0; c < kCols; ++c) {
            const int selected = c == 0 ? 0 : c == 1 ? 1 : (r & 1);
            indices.at(r, c) = static_cast<Index>(selected);
            expected.at(r, c) = input.at(selected, c);
        }
    }
    const auto original = input;
    const auto offsets = indices;
    kernel(input.base(), input.stride, indices.base(), indices.stride, output.base(), output.stride);
    return input.matches(original, "gather input") && indices.matches(offsets, "gather indices") &&
           output.matches(expected, name);
}

int scatterRow(int inRow, int col, int rows)
{
    constexpr int kPermutationRows = 4;
    constexpr int kWideRows = 16;
    constexpr unsigned kWideRowMask = 31;
    constexpr int kShortOrder[] = {5, 0, 2};
    if (rows == kPermutationRows) {
        return kPermutationRows - 1 - inRow;
    }
    if (rows == kWideRows) {
        return (inRow * 7 + col * 3) & kWideRowMask;
    }
    return kShortOrder[inRow];
}

template <typename T, typename Index, typename Kernel>
bool checkScatter(Kernel kernel, int rows, int cols, int resultRows, int gap, std::string_view name)
{
    Buffer<T> input(rows, cols, gap);
    Buffer<Index> indices(rows, cols, 2 * gap);
    Buffer<T> output(resultRows, cols, 3 * gap);
    auto expected = output;
    for (int r = 0; r < resultRows; ++r) {
        for (int c = 0; c < cols; ++c) {
            expected.at(r, c) = T{};
        }
    }
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const int selected = scatterRow(r, c, rows);
            input.at(r, c) = sample<T>(r, c);
            indices.at(r, c) = static_cast<Index>(selected);
            expected.at(selected, c) = input.at(r, c);
        }
    }
    const auto original = input;
    const auto offsets = indices;
    kernel(input.base(), input.stride, indices.base(), indices.stride, output.base(), output.stride);
    return input.matches(original, "scatter input") && indices.matches(offsets, "scatter indices") &&
           output.matches(expected, name);
}

template <typename Kernel>
bool checkRollback(Kernel kernel, int rows, int resultRows, int gap, int invalid, std::string_view message)
{
    constexpr int kCols = 5;
    Buffer<int16_t> input(rows, kCols, gap);
    Buffer<int16_t> index(rows, kCols, 2 * gap);
    Buffer<int16_t> output(resultRows, kCols, 3 * gap);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < kCols; ++c) {
            input.at(r, c) = sample<int16_t>(r, c);
            index.at(r, c) = static_cast<int16_t>(r == rows - 1 && c == kCols - 1 ? invalid : r % resultRows);
        }
    }
    const auto original = input;
    const auto offsets = index;
    const auto initial = output;
    try {
        kernel(input.base(), input.stride, index.base(), index.stride, output.base(), output.stride);
    } catch (const std::invalid_argument& error) {
        return std::string_view(error.what()) == message && input.matches(original, "rejected scatter input") &&
               index.matches(offsets, "rejected scatter indices") && output.matches(initial, "scatter rollback");
    }
    std::cerr << "TSCATTER accepted invalid destination indices\n";
    return false;
}

template <bool Scatter, typename Kernel>
bool checkFragments(Kernel kernel, int gap)
{
    constexpr int kRows = 4;
    constexpr int kSrcPartRows = 2;
    constexpr int kCols = 8;
    constexpr int kDstPartRows = Scatter ? 4 : 2;
    constexpr int kInputCols = Scatter ? 8 : 12;
    Buffer<int32_t> input(kRows, kInputCols, gap);
    Buffer<int64_t> index(kRows, kCols, 2 * gap);
    Buffer<int32_t> output(2 * kDstPartRows, kCols, 3 * gap);
    auto expected = output;
    for (int r = 0; r < kRows; ++r) {
        for (int c = 0; c < kInputCols; ++c) {
            input.at(r, c) = sample<int32_t>(r, c);
        }
        for (int c = 0; c < kCols; ++c) {
            index.at(r, c) = r < kSrcPartRows ? 0 : (r + c) & 1;
        }
    }
    for (int c = 0; c < kCols; ++c) {
        for (int r = 0; r < kDstPartRows; ++r) {
            expected.at(r, c) = 0;
            expected.at(kDstPartRows + r, c) = 0;
        }
        for (int r = 0; r < kSrcPartRows; ++r) {
            const int row = static_cast<int>(index.at(r + kSrcPartRows, c));
            const int source = Scatter ? r : row;
            const int dest = Scatter ? row : r;
            expected.at(dest, c) = input.at(source + kSrcPartRows, c);
            expected.at(dest + kDstPartRows, c) = input.at(source, c);
        }
    }
    const auto original = input;
    const auto offsets = index;
    kernel(input.base(), input.stride, index.base(), index.stride, output.base(), output.stride);
    return input.matches(original, "fragment input") && index.matches(offsets, "fragment indices") &&
           output.matches(expected, Scatter ? "scatter fragments" : "gather fragments");
}

bool checkGathers(int gap)
{
    return checkGather<float, int16_t>(gather_m16, gap, "gather m16") &&
           checkGather<float, int16_t>(gather_m32, gap, "gather m32") &&
           checkGather<int8_t, uint16_t>(gather_i8, gap, "gather i8") &&
           checkGather<uint8_t, int32_t>(gather_u8, gap, "gather ui8") &&
           checkGather<__fp8_e8m0, uint32_t>(gather_e8m0, gap, "gather e8m0") &&
           checkGather<__fp8_e4m3, int64_t>(gather_e4m3, gap, "gather e4m3") &&
           checkGather<__half, uint64_t>(gather_f16, gap, "gather f16") &&
           checkGather<__bf16, int16_t>(gather_bf16, gap, "gather bf16") &&
           checkGather<int16_t, int32_t>(gather_i16, gap, "gather i16") &&
           checkGather<int64_t, uint32_t>(gather_i64, gap, "gather i64") &&
           checkGather<uint64_t, int64_t>(gather_u64, gap, "gather ui64") &&
           checkGather<double, uint64_t>(gather_f64, gap, "gather f64") &&
           checkFragments<false>(gather_fragments, gap);
}

bool checkScatters(int gap)
{
    constexpr int kRows = 3;
    constexpr int kCols = 5;
    constexpr int kOutputRows = 6;
    constexpr int kPermuted = 4;
    constexpr int kWide = 16;
    constexpr int kWideOutput = 32;
    return checkScatter<__half, uint16_t>(scatter_f16, kRows, kCols, kOutputRows, gap, "scatter f16") &&
           checkScatter<__bf16, int32_t>(scatter_bf16, kRows, kCols, kOutputRows, gap, "scatter bf16") &&
           checkScatter<int16_t, uint32_t>(scatter_i16, kRows, kCols, kOutputRows, gap, "scatter i16") &&
           checkScatter<uint16_t, int64_t>(scatter_u16, kRows, kCols, kOutputRows, gap, "scatter ui16") &&
           checkScatter<int64_t, int64_t>(scatter_i64, kPermuted, kCols, kPermuted, gap, "scatter i64 permutation") &&
           checkScatter<uint64_t, uint32_t>(scatter_u64, kWide, kWide, kWideOutput, gap, "scatter ui64 wide") &&
           checkScatter<double, int32_t>(scatter_f64, kRows, kCols, kOutputRows, gap, "scatter f64") &&
           checkFragments<true>(scatter_fragments, gap);
}

bool checkInvalidScatters(int gap)
{
    constexpr auto kBadRow = "Local row index exceeds valid shape";
    constexpr auto kDuplicate = "TSCATTER duplicate destination";
    return checkRollback(scatter_invalid_i16, 3, 6, gap, -1, kBadRow) &&
           checkRollback(scatter_invalid_i16, 3, 6, gap, 6, kBadRow) &&
           checkRollback(scatter_invalid_i16, 3, 6, gap, 0, kDuplicate);
}

template <typename In>
In indexValue(int r, int c)
{
    constexpr int kBoundaryLanes = 2;
    if (r == 0 && c < kBoundaryLanes) {
        return c == 0 ? std::numeric_limits<In>::min() : std::numeric_limits<In>::max();
    }
    constexpr uint64_t kHigh = uint64_t{1} << (std::numeric_limits<In>::digits - 1);
    const uint64_t magnitude = kHigh + static_cast<uint64_t>(r * 37 + c);
    if constexpr (std::is_unsigned_v<In>) {
        return static_cast<In>(magnitude);
    } else {
        const auto value = static_cast<In>(magnitude);
        return (r + c) & 1 ? -value : value;
    }
}

template <typename In, typename Out, typename Kernel>
bool checkOffsets(Kernel kernel, int rows, int cols, int gap, Out multiplier, std::string_view name)
{
    Buffer<In> indices(rows, cols, gap);
    Buffer<Out> offsets(rows, cols, 2 * gap);
    auto expected = offsets;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const auto index = indexValue<In>(r, c);
            indices.at(r, c) = index;
            expected.at(r, c) = static_cast<Out>(index) * multiplier;
        }
    }
    const auto original = indices;
    kernel(indices.base(), indices.stride, offsets.base(), offsets.stride);
    return indices.matches(original, "TLEA input") && offsets.matches(expected, name);
}

bool checkDynamicOffsets(int gap)
{
    constexpr int kRows = 3;
    constexpr int kCols = 7;
    constexpr int kWidths[] = {8, 16, 32, 64};
    constexpr int kByteShift = 3;
    for (int bits : kWidths) {
        auto kernel = [=](uint32_t* input, int inputStride, uint64_t* output, int outputStride) {
            lea_dynamic(input, inputStride, output, outputStride, bits);
        };
        if (!checkOffsets<uint32_t, uint64_t>(kernel, kRows, kCols, gap, bits >> kByteShift, "TLEA dynamic")) {
            return false;
        }
    }
    constexpr int kInvalidWidth = 24;
    Buffer<uint32_t> input(kRows, kCols, gap);
    Buffer<uint64_t> output(kRows, kCols, gap);
    const auto original = input;
    const auto expected = output;
    try {
        lea_dynamic(input.base(), input.stride, output.base(), output.stride, kInvalidWidth);
    } catch (const std::invalid_argument& err) {
        return std::string_view(err.what()) == "invalid TLEA element width" &&
               input.matches(original, "rejected TLEA input") && output.matches(expected, "rejected TLEA output");
    }
    return false;
}

bool checkLea(int gap)
{
    constexpr int kRows = 3;
    constexpr int kCols = 7;
    constexpr int kCubeRows = 5;
    constexpr int kCubeCols = 9;
    constexpr int kWideMultiplier = 8;
    constexpr auto kM32Label = "TLEA M32 zero extension";
    return checkOffsets<int32_t, int64_t>(lea_signed_64, kRows, kCols, gap, kWideMultiplier, "TLEA signed extension") &&
           checkOffsets<uint64_t, uint64_t>(lea_unsigned_8, kRows, kCols, gap, 1, "TLEA UI64 identity") &&
           checkOffsets<uint32_t, uint64_t>(lea_unsigned_m32, kCubeRows, kCubeCols, gap, kWideMultiplier, kM32Label) &&
           checkDynamicOffsets(gap);
}

} // namespace

int main()
{
    constexpr int kPaddedGap = 7;
    for (int gap : {0, kPaddedGap}) {
        const bool passed = checkGathers(gap) && checkScatters(gap) && checkInvalidScatters(gap) && checkLea(gap);
        if (!passed) {
            return 1;
        }
    }
    std::cout << "TCore local Gather and Scatter Golden, guards and rollback match\n";
    return 0;
}
