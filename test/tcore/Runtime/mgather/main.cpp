// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "generated.cpp"
#include "../matrix-and-tci/Grid.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <string_view>
#include <vector>
#include <tuple>
#include <type_traits>
#include <utility>

namespace {

using tcore_test::Grid;
using StrideGaps = std::tuple<int, int, int>;

constexpr int kRows = 2;
constexpr int kCols = 5;
constexpr int kCubeRows = 32;
constexpr int kMemoryRows = 5;
constexpr int kMemoryCols = 7;
constexpr int kBaseRow = 2;
constexpr int kParityPeriod = 2;
constexpr auto kTargets = std::to_array<std::pair<int, int>>({
    {-2, 0}, {0, 1}, {2, 2}, {2, 2}, {-1, 4}, {1, 5}, {0, 6}, {-2, 3},
});

constexpr auto kU32 = std::to_array<std::pair<uint32_t, uint32_t>>({
    {0xf1234560u, 0x80f0c33du}, {0x7a119bc3u, 0xb00004e7u},
    {0x9134b111u, 0x00f0c33du}, {0x60100304u, 0x1040ff03u},
});

constexpr auto kU64 = std::to_array<std::pair<uint64_t, uint64_t>>({
    {0xf1234560789a4321ULL, 0x80f0c33d123def01ULL},
    {0x7ffffffffffffffeULL, 0x8000000000000001ULL},
    {0x8000000000000002ULL, 0x8000000000000001ULL},
    {0x601003040a0b0001ULL, 0x1040ff030c0dffffULL},
});

template <typename T>
T& cell(Grid<T>& grid, int row, int col)
{
    return grid.data()[row * grid.rowStride() + col];
}

template <typename I>
std::pair<int, int> targetFor(std::size_t lane)
{
    auto [delta, col] = kTargets[lane % kTargets.size()];
    if constexpr (std::is_unsigned_v<I>) {
        delta = delta < 0 ? -delta : delta;
    }
    return {kBaseRow + delta, col};
}

template <typename I, typename T>
I byteOffset(const Grid<T>& memory, int row, int col)
{
    std::ptrdiff_t elements = (row - kBaseRow) * memory.rowStride() + col;
    return static_cast<I>(elements * static_cast<std::ptrdiff_t>(sizeof(T)));
}

template <typename T, typename Seed>
Grid<T> makeMemory(int gap, Seed seed)
{
    Grid<T> memory(kMemoryRows, kMemoryCols, gap);
    for (int row = 0; row < kMemoryRows; ++row) {
        for (int col = 0; col < kMemoryCols; ++col) {
            cell(memory, row, col) = seed(row, col);
        }
    }
    return memory;
}

bool checkResult(bool passed, std::string_view name, StrideGaps gaps)
{
    if (!passed) {
        auto [base, input, output] = gaps;
        std::cerr << name << " mismatch in values, input, padding or guards (row gaps "
                  << base << ", " << input << ", " << output << ")\n";
    }
    return passed;
}

template <typename I, bool Masked, typename T = float, bool SignedBits = false, typename Kernel>
bool checkGather(Kernel kernel, std::string_view name, StrideGaps gaps, T pad = T{})
{
    auto [baseGap, inputGap, outputGap] = gaps;
    auto memory = makeMemory<T>(baseGap, [](int row, int col) {
        const auto lane = static_cast<unsigned>(row * kMemoryCols + col + 1);
        constexpr uint64_t kHighPayload = 0x1a2b3c4d00000000ULL;
        if constexpr (std::is_same_v<T, __fp8_e4m3>) {
            return std::bit_cast<T>(static_cast<uint8_t>(lane));
        } else if constexpr (sizeof(T) == sizeof(uint64_t) && std::is_integral_v<T>) {
            return static_cast<T>(kHighPayload | lane);
        } else {
            return static_cast<T>(lane);
        }
    });
    auto original = memory;
    Grid<I> indices(kRows, kCols, inputGap);
    Grid<T> result(kRows, kCols, outputGap);
    auto golden = result;
    std::optional<Grid<uint8_t>> mask;
    if constexpr (Masked) {
        mask.emplace(kRows, kCols, outputGap);
    }
    for (int row = 0; row < kRows; ++row) {
        for (int col = 0; col < kCols; ++col) {
            int lane = row * kCols + col;
            auto [targetRow, targetCol] = targetFor<std::conditional_t<SignedBits, int64_t, I>>(lane);
            bool active = !Masked || lane % kParityPeriod != 0;
            // Inactive lanes deliberately carry offsets outside the buffer.
            cell(indices, row, col) =
                active ? byteOffset<I>(memory, targetRow, targetCol) :
                         (std::is_unsigned_v<I> ? std::numeric_limits<I>::max() : std::numeric_limits<I>::min());
            cell(golden, row, col) = active ? cell(memory, targetRow, targetCol) : pad;
            if constexpr (Masked) {
                cell(*mask, row, col) = active;
            }
        }
    }
    const auto originalIndices = indices;
    auto* base = &cell(memory, kBaseRow, 0);
    bool maskPreserved = true;
    if constexpr (Masked) {
        const auto originalMask = *mask;
        kernel(base, memory.rowStride(), indices.data(), indices.rowStride(), mask->data(), mask->rowStride(),
               result.data(), result.rowStride());
        maskPreserved = mask->unchanged(originalMask);
    } else {
        kernel(base, memory.rowStride(), indices.data(), indices.rowStride(), result.data(), result.rowStride());
    }
    bool passed = maskPreserved && indices.unchanged(originalIndices) && memory.unchanged(original) &&
                  result.unchanged(golden);
    return checkResult(passed, name, gaps);
}

template <bool Cas, typename I, typename T, std::size_t N, typename Update>
void prepareRmw(Grid<T>& memory, Grid<I>& indices, Grid<T>& operand, Grid<T>& observed,
                std::optional<Grid<T>>& comparisons, int rows,
                const std::array<std::pair<T, T>, N>& cases, Update update)
{
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < kCols; ++col) {
            int lane = row * kCols + col;
            auto [targetRow, targetCol] = targetFor<I>(lane);
            cell(indices, row, col) = byteOffset<I>(memory, targetRow, targetCol);
            T value = cases[(targetCol + row) % N].second;
            cell(operand, row, col) = value;
            T& old = cell(memory, targetRow, targetCol);
            cell(observed, row, col) = old;
            if constexpr (Cas) {
                T expected = lane % kParityPeriod == 0 ? old : static_cast<T>(old ^ T{1});
                cell(*comparisons, row, col) = expected;
                old = old == expected ? value : old;
            } else {
                old = update(old, value);
            }
        }
    }
}

template <typename I, bool Cas = false, typename T, std::size_t N, typename Kernel, typename Update>
bool checkRmw(Kernel kernel, std::string_view name, int rows, StrideGaps gaps,
              const std::array<std::pair<T, T>, N>& cases, Update update)
{
    auto [baseGap, inputGap, outputGap] = gaps;
    auto memory = makeMemory<T>(baseGap, [&](int, int col) { return cases[col % N].first; });
    auto goldenMemory = memory;
    Grid<T> operand(rows, kCols, inputGap);
    Grid<T> observed(rows, kCols, outputGap);
    auto goldenObserved = observed;
    Grid<I> indices(rows, kCols, inputGap);
    std::optional<Grid<T>> comparisons;
    if constexpr (Cas) {
        comparisons.emplace(rows, kCols, outputGap);
    }
    prepareRmw<Cas>(goldenMemory, indices, operand, goldenObserved, comparisons, rows, cases, update);
    const auto originalIndices = indices;
    const auto originalOperand = operand;
    auto* base = &cell(memory, kBaseRow, 0);
    bool comparisonsPreserved = true;
    if constexpr (Cas) {
        const auto originalComparisons = *comparisons;
        kernel(base, memory.rowStride(), indices.data(), indices.rowStride(),
               comparisons->data(), comparisons->rowStride(), operand.data(), operand.rowStride(),
               observed.data(), observed.rowStride());
        comparisonsPreserved = comparisons->unchanged(originalComparisons);
    } else {
        kernel(base, memory.rowStride(), indices.data(), indices.rowStride(), operand.data(), operand.rowStride(),
               observed.data(), observed.rowStride());
    }
    bool passed = comparisonsPreserved && indices.unchanged(originalIndices) && operand.unchanged(originalOperand) &&
                  memory.unchanged(goldenMemory) && observed.unchanged(goldenObserved);
    return checkResult(passed, name, gaps);
}

template <typename T, typename I, typename Kernel>
bool checkFloatAdd(Kernel kernel, std::string_view name, int rows, StrideGaps gaps)
{
    constexpr int kHalfDigits = 11;
    constexpr int kBFloatDigits = 8;
    constexpr int kDigits = std::is_same_v<T, __half> ? kHalfDigits :
                            std::is_same_v<T, __bf16> ? kBFloatDigits : std::numeric_limits<T>::digits;
    const auto halfUlp = static_cast<T>(std::ldexp(1.0, -kDigits));
    const auto aboveHalfUlp = static_cast<T>(1.5 * std::ldexp(1.0, -kDigits));
    const auto cases = std::to_array<std::pair<T, T>>({
        {static_cast<T>(1), halfUlp}, {static_cast<T>(1), aboveHalfUlp},
        {static_cast<T>(-1), static_cast<T>(-aboveHalfUlp)}, {static_cast<T>(3.5f), static_cast<T>(0.25f)},
    });
    auto plus = [](T old, T value) { return static_cast<T>(static_cast<double>(old) + static_cast<double>(value)); };
    return checkRmw<I>(kernel, name, rows, gaps, cases, plus);
}

bool checkCasAndExchange(StrideGaps gaps)
{
    constexpr auto kU16 = std::to_array<std::pair<uint16_t, uint16_t>>({
        {0xf124, 0xc001}, {0x7002, 0x8003}, {0x9004, 0x1805},
    });
    auto replace = [](auto, auto value) { return value; };
    return checkRmw<int32_t, true>(indexed_cas_ui16, "cas ui16", kRows, gaps, kU16, replace) &&
           checkRmw<int32_t, true>(indexed_cas_fragment, "cas fragment", kRows, gaps, kU16, replace) &&
           checkRmw<uint32_t, true>(indexed_cas_ui32, "cas ui32", kRows, gaps, kU32, replace) &&
           checkRmw<int64_t, true>(indexed_cas_ui64, "cas ui64", kCubeRows, gaps, kU64, replace) &&
           checkRmw<uint64_t>(indexed_exch_ui32, "exch ui32", kRows, gaps, kU32, replace) &&
           checkRmw<int32_t>(indexed_exch_ui64, "exch ui64", kCubeRows, gaps, kU64, replace);
}

bool checkAdds(StrideGaps gaps)
{
    constexpr auto kI32 = std::to_array<std::pair<int32_t, int32_t>>({
        {INT32_MAX, 1}, {INT32_MIN, -1}, {-21, -7}, {6, 2}
    });
    constexpr auto kWrapU32 = std::to_array<std::pair<uint32_t, uint32_t>>({
        {UINT32_MAX, 1}, {UINT32_MAX - 1, 3}, {0x80000000, 0x80000001}, {41, 3}
    });
    constexpr auto kWrapU64 = std::to_array<std::pair<uint64_t, uint64_t>>({
        {UINT64_MAX, 1}, {UINT64_MAX - 1, 3}, {0x8000000000000000ULL, 0x8000000000000001ULL}, {41, 3}
    });
    auto wrapSigned = [](int32_t old, int32_t value) {
        return std::bit_cast<int32_t>(static_cast<uint32_t>(old) + static_cast<uint32_t>(value));
    };
    return checkFloatAdd<__half, int32_t>(indexed_add_f16, "add f16", kRows, gaps) &&
           checkFloatAdd<__bf16, int32_t>(indexed_add_bf16, "add bf16", kRows, gaps) &&
           checkFloatAdd<float, int32_t>(indexed_add_f32, "add f32 (mixed GM uses)", kRows, gaps) &&
           checkFloatAdd<double, int64_t>(indexed_add_f64, "add f64", kCubeRows, gaps) &&
           checkRmw<uint32_t>(indexed_add_i32, "add i32", kRows, gaps, kI32, wrapSigned) &&
           checkRmw<int32_t>(indexed_add_ui32, "add ui32", kRows, gaps, kWrapU32, std::plus<>{}) &&
           checkRmw<uint64_t>(indexed_add_ui64, "add ui64", kCubeRows, gaps, kWrapU64, std::plus<>{});
}

bool checkComparisons(StrideGaps gaps)
{
    constexpr auto kI32 = std::to_array<std::pair<int32_t, int32_t>>({{-10, -3}, {5, -2}, {-3, -10}, {-2, 5}});
    constexpr auto kI64 = std::to_array<std::pair<int64_t, int64_t>>({
        {-10, -3}, {5, -2},
        {-0x4000000000000001LL, -0x4000000000000000LL}, {0x4000000000000000LL, 0x4000000000000001LL},
    });
    auto minimum = [](auto old, auto value) { return std::min(old, value); };
    auto maximum = [](auto old, auto value) { return std::max(old, value); };
    return checkRmw<int32_t>(indexed_min_i32, "min i32", kRows, gaps, kI32, minimum) &&
           checkRmw<int64_t>(indexed_min_i64, "min i64", kRows, gaps, kI64, minimum) &&
           checkRmw<int32_t>(indexed_min_ui32, "min ui32", kRows, gaps, kU32, minimum) &&
           checkRmw<uint32_t>(indexed_min_ui64, "min ui64", kRows, gaps, kU64, minimum) &&
           checkRmw<int32_t>(indexed_max_i32, "max i32", kRows, gaps, kI32, maximum) &&
           checkRmw<int64_t>(indexed_max_i64, "max i64", kCubeRows, gaps, kI64, maximum) &&
           checkRmw<int32_t>(indexed_max_ui32, "max ui32", kRows, gaps, kU32, maximum) &&
           checkRmw<int32_t>(indexed_max_ui64, "max ui64", kRows, gaps, kU64, maximum);
}

bool checkBitwise(StrideGaps gaps)
{
    return checkRmw<int32_t>(indexed_and_ui32, "and ui32", kRows, gaps, kU32, std::bit_and<>{}) &&
           checkRmw<uint64_t>(indexed_and_ui64, "and ui64", kRows, gaps, kU64, std::bit_and<>{}) &&
           checkRmw<uint32_t>(indexed_or_ui32, "or ui32", kRows, gaps, kU32, std::bit_or<>{}) &&
           checkRmw<int32_t>(indexed_or_ui64, "or ui64", kRows, gaps, kU64, std::bit_or<>{}) &&
           checkRmw<int32_t>(indexed_xor_ui32, "xor ui32", kRows, gaps, kU32, std::bit_xor<>{}) &&
           checkRmw<int64_t>(indexed_xor_ui64, "xor ui64", kRows, gaps, kU64, std::bit_xor<>{});
}

bool checkCounters(StrideGaps gaps)
{
    constexpr uint32_t kLimit = 5;
    constexpr uint32_t kMax = std::numeric_limits<uint32_t>::max();
    // Columns 5 and 6 are reached from the second lane row, which takes the next entry's limit.
    constexpr auto kCases = std::to_array<std::pair<uint32_t, uint32_t>>({
        {kLimit - 1, kLimit}, {kLimit, kLimit}, {kLimit + 1, kLimit}, {1, kLimit},
        {0, kLimit}, {0, kMax}, {kMax, 0}, {0, kMax},
    });
    auto increment = [](uint32_t old, uint32_t limit) { return old < limit ? old + 1u : 0u; };
    auto decrement = [](uint32_t old, uint32_t limit) { return old == 0 || old > limit ? limit : old - 1u; };
    return checkRmw<int32_t>(indexed_inc_ui32, "inc ui32", kRows, gaps, kCases, increment) &&
           checkRmw<int32_t>(indexed_dec_ui32, "dec ui32", kRows, gaps, kCases, decrement);
}

template <typename T, typename Kernel>
bool checkPackedGather(Kernel kernel, StrideGaps gaps)
{
    constexpr int kInputBytes = 7;
    constexpr int kOutputBytes = 5;
    constexpr int kGuard = 8;
    constexpr int kBaseByte = 2;
    auto [baseGap, inputGap, outputGap] = gaps;
    const int inputBytes = kInputBytes + baseGap;
    const int outputBytes = kOutputBytes + outputGap;
    const auto guard = std::bit_cast<T>(uint8_t{0xd7});
    std::vector<T> input(inputBytes + 2 * kGuard, guard);
    std::vector<T> output(kRows * outputBytes + 2 * kGuard, guard);
    auto expected = output;
    Grid<int32_t> indices(kRows, kOutputBytes, inputGap);
    constexpr int kPicks[] = {6, 1, 1, 3, 4, 2, 0, 5, 2, 4};
    for (int i = 0; i < kInputBytes; ++i) {
        input[kGuard + i] = std::bit_cast<T>(static_cast<uint8_t>(0xaf - 13 * i));
    }
    for (int r = 0; r < kRows; ++r) {
        for (int c = 0; c < kOutputBytes; ++c) {
            const int byte = kPicks[r * kOutputBytes + c];
            indices.set(r, c, byte - kBaseByte);
            expected[kGuard + r * outputBytes + c] = input[kGuard + byte];
        }
    }
    const auto savedInput = input;
    const auto savedIndices = indices;
    kernel(input.data() + kGuard + kBaseByte, 2 * inputBytes, indices.data(), indices.rowStride(),
           output.data() + kGuard, 2 * outputBytes);
    auto equal = [](const auto& a, const auto& b) {
        return std::ranges::equal(std::as_bytes(std::span(a)), std::as_bytes(std::span(b)));
    };
    bool passed = equal(input, savedInput) && equal(output, expected) && indices.unchanged(savedIndices);
    return checkResult(passed, "packed MGATHER", gaps);
}

bool checkGatherCarriers(StrideGaps gaps)
{
    return checkGather<uint64_t, false, __fp8_e4m3>(indexed_gather_f8E4M3FN, "E4M3 gather", gaps) &&
           checkGather<uint32_t, false, __half>(indexed_gather_f16, "f16 M16 gather", gaps) &&
           checkGather<int64_t, false, __bf16>(indexed_gather_bf16, "bf16 M32 gather", gaps) &&
           checkGather<uint64_t, false, int16_t>(indexed_gather_i16, "i16 gather", gaps) &&
           checkGather<uint32_t, false, uint16_t>(indexed_gather_u16, "ui16 gather", gaps) &&
           checkGather<int64_t, false, int64_t>(indexed_gather_i64, "i64 gather", gaps) &&
           checkGather<uint64_t, false, uint64_t>(indexed_gather_u64, "ui64 gather", gaps) &&
           checkGather<int64_t, false, double>(indexed_gather_f64, "f64 gather", gaps) &&
           checkGather<uint64_t, false, float, true>(indexed_gather_fragment, "fragment gather", gaps) &&
           checkPackedGather<__fp4_e2m1x2>(indexed_gather_packed_e2m1, gaps) &&
           checkPackedGather<__fp4_e1m2x2>(indexed_gather_packed_e1m2, gaps) &&
           checkPackedGather<__int4x2>(indexed_gather_packed_s4, gaps) &&
           checkPackedGather<__uint4x2>(indexed_gather_packed_u4, gaps);
}

bool checkMaskedCarriers(StrideGaps gaps)
{
    constexpr uint16_t kHalfMinBits = 0xfbff;
    constexpr uint16_t kBFloatMaxBits = 0x7f7f;
    constexpr int32_t kI32Min = std::numeric_limits<int32_t>::min();
    constexpr int32_t kI32Max = std::numeric_limits<int32_t>::max();
    constexpr int64_t kI64Min = std::numeric_limits<int64_t>::min();
    constexpr uint32_t kU32Max = std::numeric_limits<uint32_t>::max();
    constexpr uint64_t kU64Max = std::numeric_limits<uint64_t>::max();
    const auto bf16Max = std::bit_cast<__bf16>(kBFloatMaxBits);
    return checkGather<int32_t, true, int32_t>(indexed_mask_si32, "i32 min", gaps, kI32Min) &&
           checkGather<int32_t, true, int32_t>(indexed_mask_si32_max, "i32 max", gaps, kI32Max) &&
           checkGather<uint32_t, true, uint32_t>(indexed_mask_ui32, "ui32 min", gaps, 0) &&
           checkGather<uint32_t, true, uint32_t>(indexed_mask_ui32_max, "ui32 max", gaps, kU32Max) &&
           checkGather<int64_t, true, int64_t>(indexed_mask_si64, "i64 min", gaps, kI64Min) &&
           checkGather<uint64_t, true, uint64_t>(indexed_mask_ui64, "ui64 max", gaps, kU64Max) &&
           checkGather<int32_t, true, __half>(indexed_mask_f16, "f16 min", gaps, std::bit_cast<__half>(kHalfMinBits)) &&
           checkGather<uint32_t, true, __bf16>(indexed_mask_bf16, "bf16 max", gaps, bf16Max) &&
           checkGather<int32_t, true, int8_t>(indexed_mask_i8, "i8 zero", gaps) &&
           checkGather<uint64_t, true, __fp8_e4m3>(indexed_mask_fp8, "E4M3 zero", gaps);
}

} // namespace

int main()
{
    constexpr StrideGaps kContiguous{0, 0, 0};
    constexpr StrideGaps kPadded{5, 7, 9};
    for (auto gaps : {kContiguous, kPadded}) {
        bool passed = checkGather<int32_t, false>(indexed_gather_f32, "gather", gaps) &&
                      checkGather<int64_t, true>(indexed_mask_f32, "masked gather", gaps) &&
                      checkGatherCarriers(gaps) && checkMaskedCarriers(gaps) && checkCasAndExchange(gaps) &&
                      checkAdds(gaps) && checkComparisons(gaps) && checkBitwise(gaps) && checkCounters(gaps);
        if (!passed) {
            return 1;
        }
    }
    std::cout << "PASS: TCore MGATHER and indexed atomics, old/updated values, strides, guards and inputs\n";
    return 0;
}
