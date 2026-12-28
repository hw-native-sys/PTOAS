// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "../matrix-and-tci/Grid.h"

#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {

struct PrefetchDescriptor {
    const void* base;
    int columns;
    size_t strideBytes;
    uint32_t validCols;
    uint32_t validRows;
};

std::vector<PrefetchDescriptor> prefetchCalls;

template <typename View>
void observePrefetch(const View& view, uint32_t validCols, uint32_t validRows)
{
    constexpr int kRowDimension = 3;
    prefetchCalls.push_back({view.data(), View::Cols, view.GetStrideBytes(kRowDimension), validCols, validRows});
    pto::TPREFETCH(view, validCols, validRows);
}

} // namespace

// CPU-SIM does not touch GM for TPREFETCH. Capture the descriptor at the generated call.
#define TPREFETCH observePrefetch
#include "generated.cpp"
#undef TPREFETCH

namespace {

using tcore_test::Grid;

constexpr int kInputRows = 4;
constexpr int kCols = 5;
constexpr int kIndexRows = 3;
constexpr int kScatterRows = 6;
constexpr int kPaddedGap = 4;

template <typename T>
T& cell(Grid<T>& grid, int row, int col)
{
    return grid.data()[row * grid.rowStride() + col];
}

bool checked(bool passed, std::string_view name)
{
    if (!passed) {
        std::cerr << name << " differs from the reference bytes or changed guards, padding or inputs\n";
    }
    return passed;
}

struct PrefetchRegion {
    int firstRow;
    int firstCol;
    int rows;
    int cols;
    int physicalCols = 0;
};

template <typename T, typename Kernel>
bool checkPrefetch(Kernel kernel, int rows, int cols, int gap, std::initializer_list<PrefetchRegion> regions)
{
    constexpr int kElementsPerCarrier = std::is_same_v<T, __fp4_e2m1x2> ? 2 : 1;
    Grid<T> input(rows, cols, gap);
    const auto old = input;
    size_t pitch = (input.rowStride() + kElementsPerCarrier - 1) / kElementsPerCarrier;
    prefetchCalls.clear();
    kernel(input.data(), input.rowStride());
    bool rightCount = prefetchCalls.size() == regions.size();
    if (!checked(rightCount, "TPREFETCH call count")) {
        return false;
    }
    auto call = prefetchCalls.begin();
    for (const auto& part : regions) {
        const T* base = input.data() + part.firstRow * pitch + part.firstCol / kElementsPerCarrier;
        const int physicalCols = part.physicalCols ? part.physicalCols : part.cols;
        bool matches = call->base == base && call->columns == physicalCols && call->strideBytes == pitch * sizeof(T) &&
                       call->validCols == static_cast<uint32_t>(part.cols) &&
                       call->validRows == static_cast<uint32_t>(part.rows);
        if (!checked(matches, "TPREFETCH descriptor")) {
            return false;
        }
        ++call;
    }
    return checked(input.unchanged(old), "TPREFETCH input");
}

bool checkPrefetchDescriptors(int gap)
{
    constexpr int kStripe = 32768;
    constexpr int kHeight = 65535;
    constexpr int kByteCols = 4 * kStripe;
    Grid<float> input(kInputRows, 8, gap);
    auto original = input;
    prefetchCalls.clear();
    prefetch_rect(input.data(), input.rowStride(), kCols, kInputRows - 1);
    if (prefetchCalls.size() != 1 || prefetchCalls.front().columns != 8 ||
        prefetchCalls.front().validCols != kCols || prefetchCalls.front().validRows != kInputRows - 1 ||
        prefetchCalls.front().strideBytes != input.rowStride() * sizeof(float) || !input.unchanged(original)) {
        return false;
    }
    const bool narrow = checkPrefetch<float>(
        prefetch_only, kInputRows, kCols, gap, {{0, 0, kInputRows, 4}, {0, 4, kInputRows, 1}});
    const bool wide = checkPrefetch<uint8_t>(
        prefetch_wide, 1, kByteCols, gap,
        {{0, 0, 1, kStripe}, {0, kStripe, 1, kStripe}, {0, 2 * kStripe, 1, kStripe}, {0, 3 * kStripe, 1, kStripe}});
    constexpr int kFullCols = 8;
    constexpr int kWideRows = 2;
    constexpr int kTailCols = 5;
    constexpr int kOneRow = 1;
    const bool half =
        checkPrefetch<__half>(prefetch_full_f16, kInputRows, kFullCols, gap, {{0, 0, kInputRows, kFullCols}});
    const bool wideType =
        checkPrefetch<double>(prefetch_f64, kWideRows, kCols, gap, {{0, 0, kWideRows, 4}, {0, 4, kWideRows, 1}});
    const bool partialWide = checkPrefetch<uint8_t>(
        [](uint8_t* ptr, int pitch) { prefetch_wide_partial(ptr, pitch, kStripe + kTailCols, kOneRow); },
        kWideRows, kByteCols, gap, {{0, 0, kOneRow, kStripe}, {0, kStripe, kOneRow, kTailCols, kStripe}});
    return narrow && wide && half && wideType && partialWide &&
           checkPrefetch<uint8_t>(prefetch_tall, kHeight + 1, 4, gap, {{0, 0, kHeight, 4}, {kHeight, 0, 1, 4}});
}

void fillInput(Grid<float>& input)
{
    for (int row = 0; row < kInputRows; ++row) {
        for (int col = 0; col < kCols; ++col) {
            cell(input, row, col) = static_cast<float>(row * kCols - col);
        }
    }
}

bool checkCopyAndTriangle(int gap)
{
    Grid<float> input(kInputRows, kCols, gap);
    Grid<float> copy(kInputRows, kCols, gap);
    Grid<float> triangle(kInputRows, kCols, gap + gap);
    auto goldenTriangle = triangle;
    fillInput(input);
    const auto oldInput = input;
    for (int row = 0; row < kInputRows; ++row) {
        for (int col = 0; col < kCols; ++col) {
            goldenTriangle.set(row, col, col <= row ? 1 : 0);
        }
    }
    local_copy_and_triangle(input.data(), input.rowStride(), copy.data(), copy.rowStride(),
                            triangle.data(), triangle.rowStride());
    bool passed = input.unchanged(oldInput) && copy.unchanged(oldInput) && triangle.unchanged(goldenTriangle);
    return checked(passed, "TPREFETCH, TMOV and TTRI");
}

bool checkHalfTriangle(int gap)
{
    Grid<__half> triangle(kInputRows, kCols, gap);
    auto golden = triangle;
    for (int row = 0; row < kInputRows; ++row) {
        for (int col = 0; col < kCols; ++col) {
            golden.set(row, col, col <= row ? 1 : 0);
        }
    }
    triangle_half(triangle.data(), triangle.rowStride());
    return checked(triangle.unchanged(golden), "TTRI f16");
}

bool checkMatrixCopy(int gap)
{
    constexpr int kRows = 2;
    constexpr int kReduction = 3;
    constexpr int kOutputCols = 4;
    Grid<float> lhs(kRows, kReduction, gap);
    Grid<float> rhs(kReduction, kOutputCols, gap + gap);
    Grid<float> output(kRows, kOutputCols, gap);
    auto golden = output;
    for (int k = 0; k < kReduction; ++k) {
        for (int row = 0; row < kRows; ++row) {
            lhs.set(row, k, row + k);
        }
        for (int col = 0; col < kOutputCols; ++col) {
            rhs.set(k, col, col - k);
        }
    }
    const auto oldLhs = lhs;
    const auto oldRhs = rhs;
    for (int row = 0; row < kRows; ++row) {
        for (int col = 0; col < kOutputCols; ++col) {
            float sum = 0;
            for (int k = 0; k < kReduction; ++k) {
                sum += cell(lhs, row, k) * cell(rhs, k, col);
            }
            cell(golden, row, col) = sum;
        }
    }
    move_into_matmul(lhs.data(), lhs.rowStride(), rhs.data(), rhs.rowStride(), output.data(), output.rowStride());
    return checked(output.unchanged(golden) && lhs.unchanged(oldLhs) && rhs.unchanged(oldRhs), "TMOV into TMATMUL");
}

bool checkIndexed(int gap)
{
    constexpr int kFirstScatterRow = 2;
    constexpr int kScatterSpan = kIndexRows;
    Grid<float> input(kInputRows, kCols, gap);
    Grid<int16_t> picks(kIndexRows, kCols, gap + gap);
    Grid<uint64_t> places(kIndexRows, kCols, gap);
    Grid<float> gathered(kIndexRows, kCols, gap);
    Grid<float> scattered(kScatterRows, kCols, gap + gap);
    auto expectedGathered = gathered;
    auto expectedScattered = scattered;
    fillInput(input);
    for (int row = 0; row < kScatterRows; ++row) {
        for (int col = 0; col < kCols; ++col) {
            expectedScattered.set(row, col, 0);
        }
    }
    for (int row = 0; row < kIndexRows; ++row) {
        for (int col = 0; col < kCols; ++col) {
            int pick = (row + col) % kInputRows;
            int place = kFirstScatterRow + (row + col) % kScatterSpan;
            picks.set(row, col, pick);
            places.set(row, col, place);
            float value = cell(input, pick, col);
            cell(expectedGathered, row, col) = value;
            cell(expectedScattered, place, col) = value;
        }
    }
    const auto oldInput = input;
    const auto oldPicks = picks;
    const auto oldPlaces = places;
    local_indexed(input.data(), input.rowStride(), picks.data(), picks.rowStride(), places.data(), places.rowStride(),
                  gathered.data(), gathered.rowStride(), scattered.data(), scattered.rowStride());
    bool preserved = input.unchanged(oldInput) && picks.unchanged(oldPicks) && places.unchanged(oldPlaces);
    return checked(gathered.unchanged(expectedGathered) && scattered.unchanged(expectedScattered) && preserved,
                   "TGATHER and TSCATTER");
}

template <typename Kernel>
bool rejectsArgument(Kernel kernel, std::string_view expected)
{
    try {
        kernel();
    } catch (const std::invalid_argument& error) {
        return expected == error.what();
    }
    return false;
}

bool checkInvalidStrides()
{
    constexpr int kPackedCols = 6;
    constexpr int kShort = kPackedCols - 1;
    constexpr auto kBadStride = "GM row stride is smaller than the logical column count";
    constexpr auto kBadPrefetch = "invalid prefetch rectangle or row stride";
    Grid<__fp4_e2m1x2> input(kIndexRows, kPackedCols, 0);
    Grid<__fp4_e2m1x2> out(kIndexRows, kPackedCols, 0);
    Grid<float> data(kInputRows, kCols, 0);
    Grid<float> copy(kInputRows, kCols, 0);
    Grid<float> triangle(kInputRows, kCols, 0);
    const auto oldCopy = copy;
    const auto oldTriangle = triangle;
    const auto original = input;
    const auto oldOut = out;
    // Five and six FP4 elements both occupy three bytes, but the stride is in elements.
    auto badInput = [&] { copy_packed(input.data(), kShort, out.data(), kPackedCols); };
    auto badOutput = [&] { copy_packed(input.data(), kPackedCols, out.data(), kShort); };
    // Even the last output must be checked before the first transfer.
    auto shortLastOutput = [&] {
        local_copy_and_triangle(data.data(), kCols, copy.data(), kCols, triangle.data(), kCols - 1);
    };
    auto direct = [&] { prefetch_rect(data.data(), -1, kCols, kInputRows); };
    auto split = [&] { prefetch_only(data.data(), kCols - 1); };
    prefetchCalls.clear();
    return checked(rejectsArgument(badInput, kBadStride) && rejectsArgument(badOutput, kBadStride) &&
                       rejectsArgument(shortLastOutput, kBadStride) && copy.unchanged(oldCopy) &&
                       triangle.unchanged(oldTriangle) && rejectsArgument(direct, kBadPrefetch) &&
                       rejectsArgument(split, kBadPrefetch) && prefetchCalls.empty() &&
                       input.unchanged(original) && out.unchanged(oldOut),
                   "invalid strides");
}

bool checkPackedCopy(int gap)
{
    constexpr int kRows = 3;
    constexpr int kPackedCols = 6;
    constexpr int kPatternSize = 3;
    Grid<__fp4_e2m1x2> input(kRows, kPackedCols, gap);
    Grid<__fp4_e2m1x2> output(kRows, kPackedCols, gap + gap);
    auto golden = output;
    for (int row = 0; row < kRows; ++row) {
        for (int col = 0; col < kPackedCols; ++col) {
            int value = (row + col) % kPatternSize - 1;
            input.set(row, col, value);
            golden.set(row, col, value);
        }
    }
    const auto oldInput = input;
    copy_packed(input.data(), input.rowStride(), output.data(), output.rowStride());
    return checked(output.unchanged(golden) && input.unchanged(oldInput), "TMOV packed FP4");
}

bool checkScatterE8M0(int gap)
{
    constexpr int kFirstExponent = 125;
    constexpr int kSelectedRow = 3;
    Grid<__fp8_e8m0> input(kIndexRows, kCols, gap);
    Grid<int16_t> indices(kIndexRows, kCols, gap + gap);
    Grid<__fp8_e8m0> output(kScatterRows, kCols, gap);
    auto golden = output;
    for (int col = 0; col < kCols; ++col) {
        for (int row = 0; row < kIndexRows; ++row) {
            input.set(row, col, kFirstExponent + row * kCols + col);
            indices.set(row, col, kSelectedRow + row);
        }
        for (int row = 0; row < kScatterRows; ++row) {
            int bits = row >= kSelectedRow ? kFirstExponent + (row - kSelectedRow) * kCols + col : 0;
            golden.set(row, col, bits);
        }
    }
    const auto oldInput = input;
    const auto oldIndices = indices;
    scatter_e8m0(input.data(), input.rowStride(), indices.data(), indices.rowStride(), output.data(),
                 output.rowStride());
    bool passed = output.unchanged(golden) && input.unchanged(oldInput) && indices.unchanged(oldIndices);
    if (!passed) {
        return checked(false, "TSCATTER E8M0 raw payload");
    }
    indices.set(1, 0, kSelectedRow);
    try {
        scatter_e8m0(input.data(), input.rowStride(), indices.data(), indices.rowStride(), output.data(),
                     output.rowStride());
    } catch (const std::invalid_argument&) {
        return checked(output.unchanged(golden) && input.unchanged(oldInput), "TSCATTER duplicate rollback");
    }
    return checked(false, "TSCATTER accepted duplicate destination");
}

template <typename T, typename Kernel>
bool checkTileRoundTrip(Kernel kernel, int rows, int cols, int gap, std::string_view name)
{
    constexpr int kRawPayloadStep = 7;
    Grid<T> input(rows, cols, gap);
    Grid<T> output(rows, cols, gap + gap);
    auto golden = output;
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            const int position = row * cols + col + 1;
            const int value = std::is_floating_point_v<T> || std::is_same_v<T, __half> ? -position :
                              position * kRawPayloadStep;
            input.set(row, col, value);
            golden.set(row, col, value);
        }
    }
    const auto original = input;
    kernel(input.data(), input.rowStride(), output.data(), output.rowStride());
    return checked(input.unchanged(original) && output.unchanged(golden), name);
}

bool checkWideMove(int gap)
{
    constexpr int kRows = 32;
    constexpr int kCols = 8;
    constexpr int kWordBits = 32;
    constexpr int64_t kLowWordBase = 0x98765400;
    Grid<int64_t> input(kRows, kCols, gap);
    Grid<int64_t> output(kRows, kCols, gap + gap);
    auto golden = output;
    for (int row = 0; row < kRows; ++row) {
        for (int col = 0; col < kCols; ++col) {
            const int64_t position = row * kCols + col + 1;
            const int64_t value = (position << kWordBits) | (kLowWordBase + position);
            cell(input, row, col) = value;
            cell(golden, row, col) = value;
        }
    }
    const auto original = input;
    m32_i64_copy(input.data(), input.rowStride(), output.data(), output.rowStride());
    return checked(input.unchanged(original) && output.unchanged(golden), "64-bit M32 TMOV");
}

bool checkCapacityCopies(int gap)
{
    constexpr int kFullTileSide = 128;
    constexpr int kEncodedColumns = 32;
    constexpr int kN8Rows = 9;
    constexpr int kN8Cols = 10;
    constexpr int kM16Rows = 7;
    return checkTileRoundTrip<float>(local_full_capacity, kFullTileSide, kFullTileSide, gap, "64 KiB Local copy") &&
           checkTileRoundTrip<__fp8_e6m2>(copy_f8e6m2, 1, kEncodedColumns, gap, "F8E6M2 raw payload") &&
           checkTileRoundTrip<__fp8_rcpe6m2>(copy_rcpe6m2, 1, kEncodedColumns, gap, "RCPE6M2 raw payload") &&
           checkTileRoundTrip<float>(n8_store_f32, kN8Rows, kN8Cols, gap, "F32 N8 store") &&
           checkTileRoundTrip<__half>(n8_store_f16, kN8Rows, kN8Cols, gap, "F16 N8 store") &&
           checkTileRoundTrip<float>(m16_copy, kM16Rows, kCols, gap, "M16 TMOV") && checkWideMove(gap);
}

} // namespace

int main()
{
    if (!checkInvalidStrides()) {
        return 1;
    }
    for (int gap : {0, kPaddedGap}) {
        bool passed = checkPrefetchDescriptors(gap) && checkCopyAndTriangle(gap) &&
                      checkHalfTriangle(gap) &&
                      checkMatrixCopy(gap) && checkIndexed(gap) && checkPackedCopy(gap) &&
                      checkScatterE8M0(gap) && checkCapacityCopies(gap);
        if (!passed) {
            return 1;
        }
    }
    std::cout << "PASS: TCore Local copy, triangle, prefetch, gather, scatter, 64 KiB copy and encoded FP8 payloads\n";
    return 0;
}
