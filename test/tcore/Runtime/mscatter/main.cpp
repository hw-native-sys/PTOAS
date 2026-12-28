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
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>

namespace {

using tcore_test::Grid;

struct StrideGaps {
    int memory;
    int indices;
    int values;
    int mask;
};

constexpr int kRows = 2;
constexpr int kCols = 5;
constexpr int kCubeRows = 32;
constexpr int kMemoryRows = 5;
constexpr int kMemoryCols = 7;
constexpr int kBaseRow = 2;
constexpr int kBaseCol = 0;
constexpr unsigned kMaskPeriod = 2;
constexpr uint8_t kNoncanonicalMask = 2;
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

template <typename I, typename Visitor>
void forEachTarget(int rows, Visitor visit)
{
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < kCols; ++col) {
            auto lane = static_cast<unsigned>(row * kCols + col);
            auto [delta, dstCol] = kTargets[lane % kTargets.size()];
            if constexpr (std::is_unsigned_v<I>) {
                delta = delta < 0 ? -delta : delta;
            }
            visit(row, col, kBaseRow + delta, dstCol);
        }
    }
}

template <typename I, typename T>
I offset(const Grid<T>& memory, int row, int col)
{
    std::ptrdiff_t elements = (row - kBaseRow) * memory.rowStride() + (col - kBaseCol);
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

bool report(bool passed, std::string_view name, StrideGaps gaps)
{
    if (!passed) {
        std::cerr << name << " mismatch in GM, guards, padding or inputs (row gaps "
                  << gaps.memory << ", " << gaps.indices << ", " << gaps.values << ", " << gaps.mask << ")\n";
    }
    return passed;
}

template <typename T, typename I, typename Kernel>
bool checkMaskedFailure(Kernel kernel, Grid<T>& memory, Grid<T>& values, Grid<I>& indices, Grid<uint8_t>& mask)
{
    // The last active lane is invalid. CPU-sim validates the full mask before committing writes.
    cell(mask, kRows - 1, kCols - 1) = kNoncanonicalMask;
    const auto before = memory;
    const auto oldMask = mask;
    const auto oldValues = values;
    const auto oldIndices = indices;
    try {
        kernel(&cell(memory, kBaseRow, kBaseCol), memory.rowStride(), values.data(), values.rowStride(),
               indices.data(), indices.rowStride(), mask.data(), mask.rowStride());
    } catch (const std::invalid_argument& error) {
        return std::string_view(error.what()).find("indexed mask byte must be 0 or 1") != std::string_view::npos &&
               memory.unchanged(before) && mask.unchanged(oldMask) && values.unchanged(oldValues) &&
               indices.unchanged(oldIndices);
    }
    return false;
}

template <typename I, bool Masked, typename T = float, bool UnsignedBits = false, typename Kernel>
bool checkScatter(Kernel kernel, std::string_view name, StrideGaps gaps)
{
    auto encode = [](int lane) {
        if constexpr (sizeof(T) == sizeof(uint8_t)) {
            return std::bit_cast<T>(static_cast<uint8_t>(lane));
        } else if constexpr (sizeof(T) == sizeof(uint64_t) && std::is_integral_v<T>) {
            constexpr uint64_t kHighWord = 0x4000100000000000ULL;
            return static_cast<T>(kHighWord | static_cast<uint32_t>(lane));
        } else {
            return static_cast<T>(lane);
        }
    };
    auto memory = makeMemory<T>(gaps.memory, [&](int row, int col) { return encode(row * kMemoryCols + col); });
    auto golden = memory;
    Grid<I> indices(kRows, kCols, gaps.indices);
    Grid<T> values(kRows, kCols, gaps.values);
    Grid<uint8_t> mask(kRows, kCols, gaps.mask);
    forEachTarget<std::conditional_t<UnsignedBits, uint64_t, I>>(kRows, [&](int row, int col, int dstRow, int dstCol) {
        auto lane = static_cast<unsigned>(row * kCols + col);
        bool active = !Masked || lane % kMaskPeriod != 0;
        cell(mask, row, col) = active;
        cell(values, row, col) = encode(-static_cast<int>(lane + 1));
        cell(indices, row, col) =
            active ? offset<I>(memory, dstRow, dstCol) :
                     (std::is_unsigned_v<I> ? std::numeric_limits<I>::max() : std::numeric_limits<I>::min());
        if (active) {
            cell(golden, dstRow, dstCol) = cell(values, row, col);
        }
    });
    const auto oldIndices = indices;
    const auto oldValues = values;
    const auto oldMask = mask;
    auto* base = &cell(memory, kBaseRow, kBaseCol);
    bool maskPassed = true;
    if constexpr (Masked) {
        auto rejectedMemory = memory;
        kernel(base, memory.rowStride(), values.data(), values.rowStride(), indices.data(), indices.rowStride(),
               mask.data(), mask.rowStride());
        maskPassed = mask.unchanged(oldMask) && checkMaskedFailure(kernel, rejectedMemory, values, indices, mask);
    } else {
        kernel(base, memory.rowStride(), values.data(), values.rowStride(), indices.data(), indices.rowStride());
    }
    bool passed = maskPassed && memory.unchanged(golden) && values.unchanged(oldValues) &&
                  indices.unchanged(oldIndices);
    return report(passed, name, gaps);
}

template <typename I, bool WriteFirst = false, typename T, std::size_t N, typename Kernel, typename Update>
bool checkReduction(Kernel kernel, std::string_view name, int rows, StrideGaps gaps,
                    const std::array<std::pair<T, T>, N>& cases, Update update)
{
    auto memory = makeMemory<T>(gaps.memory, [&](int, int col) { return cases[col % N].first; });
    auto golden = memory;
    Grid<I> indices(rows, kCols, gaps.indices);
    Grid<T> values(rows, kCols, gaps.values);
    forEachTarget<I>(rows, [&](int row, int col, int dstRow, int dstCol) {
        cell(indices, row, col) = offset<I>(memory, dstRow, dstCol);
        T value = cases[dstCol % N].second;
        cell(values, row, col) = value;
        if constexpr (WriteFirst) {
            cell(golden, dstRow, dstCol) = value;
        }
    });
    forEachTarget<I>(rows, [&](int row, int col, int dstRow, int dstCol) {
        T& old = cell(golden, dstRow, dstCol);
        old = update(old, cell(values, row, col));
    });
    const auto oldIndices = indices;
    const auto oldValues = values;
    kernel(&cell(memory, kBaseRow, kBaseCol), memory.rowStride(), indices.data(), indices.rowStride(),
           values.data(), values.rowStride());
    bool passed = memory.unchanged(golden) && indices.unchanged(oldIndices) && values.unchanged(oldValues);
    return report(passed, name, gaps);
}

template <typename T, typename I, bool WriteFirst = false, typename Kernel>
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
    return checkReduction<I, WriteFirst>(kernel, name, rows, gaps, cases, plus);
}

bool checkAdds(StrideGaps gaps)
{
    constexpr auto kI32 = std::to_array<std::pair<int32_t, int32_t>>({{-10, 3}, {5, -2}, {-21, -7}, {6, 2}});
    return checkFloatAdd<__half, int32_t>(scatter_add_f16, "add f16", kRows, gaps) &&
           checkFloatAdd<__bf16, int32_t>(scatter_add_bf16, "add bf16", kRows, gaps) &&
           checkFloatAdd<float, int32_t, true>(scatter_add_f32, "scatter and add f32", kRows, gaps) &&
           checkFloatAdd<float, int32_t>(scatter_rounded_f32, "add f32 rounding", kRows, gaps) &&
           checkFloatAdd<double, int64_t>(scatter_add_f64, "add f64", kCubeRows, gaps) &&
           checkReduction<uint32_t>(scatter_add_i32, "add i32", kRows, gaps, kI32, std::plus<>{}) &&
           checkReduction<int32_t>(scatter_add_ui32, "add ui32", kRows, gaps, kU32, std::plus<>{}) &&
           checkReduction<uint64_t>(scatter_add_ui64, "add ui64", kCubeRows, gaps, kU64, std::plus<>{});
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
    return checkReduction<int32_t>(scatter_min_i32, "min i32", kRows, gaps, kI32, minimum) &&
           checkReduction<int64_t>(scatter_min_i64, "min i64", kRows, gaps, kI64, minimum) &&
           checkReduction<int32_t>(scatter_min_ui32, "min ui32", kRows, gaps, kU32, minimum) &&
           checkReduction<uint32_t>(scatter_min_ui64, "min ui64", kRows, gaps, kU64, minimum) &&
           checkReduction<int32_t>(scatter_max_i32, "max i32", kRows, gaps, kI32, maximum) &&
           checkReduction<int64_t>(scatter_max_i64, "max i64", kCubeRows, gaps, kI64, maximum) &&
           checkReduction<int32_t>(scatter_max_ui32, "max ui32", kRows, gaps, kU32, maximum) &&
           checkReduction<int32_t>(scatter_max_ui64, "max ui64", kRows, gaps, kU64, maximum);
}

bool checkBitwise(StrideGaps gaps)
{
    return checkReduction<int32_t>(scatter_and_ui32, "and ui32", kRows, gaps, kU32, std::bit_and<>{}) &&
           checkReduction<uint64_t>(scatter_and_ui64, "and ui64", kCubeRows, gaps, kU64, std::bit_and<>{}) &&
           checkReduction<uint32_t>(scatter_or_ui32, "or ui32", kRows, gaps, kU32, std::bit_or<>{}) &&
           checkReduction<int32_t>(scatter_or_ui64, "or ui64", kRows, gaps, kU64, std::bit_or<>{}) &&
           checkReduction<int32_t>(scatter_xor_ui32, "xor ui32", kRows, gaps, kU32, std::bit_xor<>{}) &&
           checkReduction<int64_t>(scatter_xor_ui64, "xor ui64", kRows, gaps, kU64, std::bit_xor<>{});
}

bool checkCounters(StrideGaps gaps)
{
    constexpr uint32_t kLimit = 5;
    constexpr uint32_t kMax = std::numeric_limits<uint32_t>::max();
    constexpr auto kCases = std::to_array<std::pair<uint32_t, uint32_t>>({
        {kLimit - 1, kLimit}, {kLimit, kLimit}, {kLimit + 1, kLimit}, {1, kLimit},
        {0, kLimit}, {0, 0}, {kMax, kMax},
    });
    auto increment = [](uint32_t old, uint32_t limit) { return old < limit ? old + 1u : 0u; };
    auto decrement = [](uint32_t old, uint32_t limit) { return old == 0 || old > limit ? limit : old - 1u; };

    const bool cube = checkReduction<int32_t>(scatter_inc_m16, "inc m16", kRows, gaps, kCases, increment) &&
                      checkReduction<int64_t>(scatter_inc_m32, "inc m32", kRows, gaps, kCases, increment) &&
                      checkReduction<uint32_t>(scatter_dec_m16, "dec m16", kRows, gaps, kCases, decrement) &&
                      checkReduction<uint64_t>(scatter_dec_m32, "dec m32", kRows, gaps, kCases, decrement);
    return cube && checkReduction<int32_t>(scatter_inc_ui32, "inc ui32", kRows, gaps, kCases, increment) &&
           checkReduction<int32_t>(scatter_dec_ui32, "dec ui32", kRows, gaps, kCases, decrement);
}

template <typename I, typename T, typename Kernel, typename Apply>
bool checkIndexOnly(Kernel kernel, std::string_view name, int rows, StrideGaps gaps, Apply apply)
{
    auto memory = makeMemory<T>(gaps.memory, [](int row, int col) {
        return col == 0 ? std::numeric_limits<T>::max() : static_cast<T>(row * kMemoryCols + col);
    });
    auto golden = memory;
    Grid<I> indices(rows, kCols, gaps.indices);
    forEachTarget<I>(rows, [&](int row, int col, int dstRow, int dstCol) {
        I value = offset<I>(memory, dstRow, dstCol);
        cell(indices, row, col) = value;
        apply(cell(golden, dstRow, dstCol), value);
    });
    const auto oldIndices = indices;
    kernel(&cell(memory, kBaseRow, kBaseCol), memory.rowStride(), indices.data(), indices.rowStride());
    return report(memory.unchanged(golden) && indices.unchanged(oldIndices), name, gaps);
}

bool checkIndexOnlyOps(StrideGaps gaps)
{
    auto assign = [](int32_t& dst, int32_t value) { dst = value; };
    auto add = [](uint32_t& dst, uint32_t value) { dst += value; };
    auto count = [](uint32_t& dst, auto) { ++dst; };
    return checkIndexOnly<int32_t, int32_t>(scatter_self_i32, "self scatter", kRows, gaps, assign) &&
           checkIndexOnly<uint32_t, uint32_t>(scatter_self_add_ui32, "self scatter add", kRows, gaps, add) &&
           checkIndexOnly<int32_t, uint32_t>(scatter_popc_i32, "popc i32", kRows, gaps, count) &&
           checkIndexOnly<int32_t, uint32_t>(scatter_popc_fragment, "popc fragment", kRows, gaps, count) &&
           checkIndexOnly<uint32_t, uint32_t>(scatter_popc_ui32, "popc ui32", kRows, gaps, count) &&
           checkIndexOnly<int64_t, uint32_t>(scatter_popc_i64, "popc i64", kCubeRows, gaps, count) &&
           checkIndexOnly<uint64_t, uint32_t>(scatter_popc_ui64, "popc ui64", kRows, gaps, count);
}

bool checkPayloads(StrideGaps gaps)
{
    return checkScatter<int32_t, false>(scatter_plain_f32, "f32", gaps) &&
           checkScatter<int64_t, false, double>(scatter_plain_f64, "f64", gaps) &&
           checkScatter<int32_t, false, __half>(scatter_plain_f16, "f16", gaps) &&
           checkScatter<int32_t, false, __bf16>(scatter_plain_bf16, "bf16", gaps) &&
           checkScatter<uint32_t, false, int8_t>(scatter_plain_i8, "i8", gaps) &&
           checkScatter<uint64_t, false, uint8_t>(scatter_plain_ui8, "ui8", gaps) &&
           checkScatter<int32_t, false, int16_t>(scatter_plain_i16, "i16", gaps) &&
           checkScatter<int32_t, false, uint16_t>(scatter_plain_ui16, "ui16", gaps) &&
           checkScatter<int32_t, false, int32_t>(scatter_plain_i32, "i32", gaps) &&
           checkScatter<uint32_t, false, uint32_t>(scatter_plain_ui32, "ui32", gaps) &&
           checkScatter<int64_t, false, int64_t>(scatter_plain_i64, "i64", gaps) &&
           checkScatter<uint64_t, false, uint64_t>(scatter_plain_ui64, "ui64", gaps) &&
           checkScatter<int32_t, false, __fp8_e4m3>(scatter_plain_f8e4m3fn, "E4M3", gaps) &&
           checkScatter<uint32_t, false, __fp8_e5m2>(scatter_plain_f8e5m2, "E5M2", gaps) &&
           checkScatter<int32_t, false, __hif8>(scatter_plain_hif8, "HiF8", gaps) &&
           checkScatter<uint64_t, false, __fp8_e8m0>(scatter_plain_f8e8m0, "E8M0", gaps) &&
           checkScatter<int64_t, false, uint64_t, true>(scatter_m32_fragments, "M32 read and reinterpret", gaps);
}

bool checkMixedAtomics(StrideGaps gaps)
{
    constexpr auto kSeed = 0xe3f12300u;
    auto memory = makeMemory<uint32_t>(gaps.memory, [](int row, int c) { return kSeed + row * 17 + c; });
    Grid<int32_t> indices(kRows, kCols, gaps.indices);
    Grid<uint32_t> values(kRows, kCols, gaps.values);
    Grid<uint32_t> old(kRows, kCols, gaps.mask);
    auto expectedMemory = memory;
    auto expectedOld = old;
    forEachTarget<int32_t>(kRows, [&](int r, int c, int dstRow, int dstCol) {
        const auto increment = static_cast<uint32_t>(7 * (r * kCols + c + 1));
        cell(indices, r, c) = offset<int32_t>(memory, dstRow, dstCol);
        cell(values, r, c) = increment;
        cell(expectedMemory, dstRow, dstCol) += increment;
    });
    forEachTarget<int32_t>(kRows, [&](int r, int c, int dstRow, int dstCol) {
        auto& value = cell(expectedMemory, dstRow, dstCol);
        cell(expectedOld, r, c) = value;
        value += cell(values, r, c);
    });
    const auto oldIndices = indices;
    const auto oldValues = values;
    scatter_gather_same_base(&cell(memory, kBaseRow, kBaseCol), memory.rowStride(),
                             indices.data(), indices.rowStride(), values.data(), values.rowStride(),
                             old.data(), old.rowStride());
    return report(memory.unchanged(expectedMemory) && old.unchanged(expectedOld) &&
                  indices.unchanged(oldIndices) && values.unchanged(oldValues), "mixed GM atomics", gaps);
}

bool checkMasks(StrideGaps gaps)
{
    return checkScatter<int64_t, true>(scatter_mask_f32, "masked scatter", gaps) &&
           checkScatter<uint32_t, true, uint8_t>(scatter_mask_m32_ui8, "M32 ui8 mask", gaps) &&
           checkScatter<uint64_t, true, __fp8_e8m0>(scatter_mask_m32_e8m0, "M32 E8M0 mask", gaps) &&
           checkScatter<int32_t, true, __half>(scatter_mask_m32_f16, "M32 f16 mask", gaps) &&
           checkScatter<uint32_t, true, __bf16>(scatter_mask_m32_bf16, "M32 bf16 mask", gaps) &&
           checkScatter<int32_t, true, int32_t>(scatter_mask_m32_i32, "M32 i32 mask", gaps) &&
           checkScatter<uint64_t, true, uint64_t>(scatter_mask_m32_ui64, "M32 ui64 mask", gaps) &&
           checkScatter<int64_t, true, double>(scatter_mask_m32_f64, "M32 f64 mask", gaps);
}

} // namespace

int main()
{
    constexpr StrideGaps kContiguous{0, 0, 0, 0};
    constexpr StrideGaps kPadded{5, 7, 9, 11};
    for (auto gaps : {kContiguous, kPadded}) {
        bool passed = checkPayloads(gaps) &&
                      checkMasks(gaps) &&
                      checkAdds(gaps) && checkComparisons(gaps) && checkBitwise(gaps) &&
                      checkCounters(gaps) && checkIndexOnlyOps(gaps) && checkMixedAtomics(gaps);
        if (!passed) {
            return 1;
        }
    }
    std::cout << "PASS: TCore MSCATTER, masked scatter, indexed atomic reductions and POPC\n";
    return 0;
}
