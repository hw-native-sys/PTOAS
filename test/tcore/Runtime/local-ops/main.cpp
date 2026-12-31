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
    const bool narrow = checkPrefetch<float>(prefetch_only, kInputRows, kCols, gap, {{0, 0, 1, 1, 4}});
    const bool wide = checkPrefetch<uint8_t>(prefetch_wide, 1, kByteCols, gap, {{0, 0, 1, 1, kStripe}});
    constexpr int kFullCols = 8;
    constexpr int kWideRows = 2;
    constexpr int kTailCols = 5;
    constexpr int kOneRow = 1;
    const bool half =
        checkPrefetch<__half>(prefetch_full_f16, kInputRows, kFullCols, gap, {{0, 0, kInputRows, kFullCols}});
    const bool wideType =
        checkPrefetch<double>(prefetch_f64, kWideRows, kCols, gap, {{0, 0, 1, 1, 4}});
    const bool partialWide = checkPrefetch<uint8_t>(
        [](uint8_t* ptr, int pitch) { prefetch_wide_partial(ptr, pitch, kStripe + kTailCols, kOneRow); },
        kWideRows, kByteCols, gap, {{0, 0, kOneRow, kStripe}, {0, kStripe, kOneRow, kTailCols, kStripe}});
    return narrow && wide && half && wideType && partialWide &&
           checkPrefetch<uint8_t>(prefetch_tall, kHeight + 1, 4, gap, {{0, 0, 1, 1, 4}});
}

void fillInput(Grid<float>& input)
{
    for (int row = 0; row < kInputRows; ++row) {
        for (int col = 0; col < kCols; ++col) {
            cell(input, row, col) = static_cast<float>(row * kCols - col);
        }
    }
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
    constexpr int kStoreRows = 9;
    constexpr int kStoreCols = 10;
    constexpr int kM16Rows = 7;
    return checkTileRoundTrip<float>(local_full_capacity, kFullTileSide, kFullTileSide, gap, "64 KiB Local copy") &&
           checkTileRoundTrip<__fp8_e6m2>(copy_f8e6m2, 1, kEncodedColumns, gap, "F8E6M2 raw payload") &&
           checkTileRoundTrip<__fp8_rcpe6m2>(copy_rcpe6m2, 1, kEncodedColumns, gap, "RCPE6M2 raw payload") &&
           checkTileRoundTrip<float>(m16_store_f32, kStoreRows, kStoreCols, gap, "F32 M16 store") &&
           checkTileRoundTrip<__half>(m16_store_f16, kStoreRows, kStoreCols, gap, "F16 M16 store") &&
           checkTileRoundTrip<float>(m16_copy, kM16Rows, kCols, gap, "M16 TMOV") && checkWideMove(gap);
}

} // namespace

int main()
{
    for (int gap : {0, kPaddedGap}) {
        bool passed = checkPrefetchDescriptors(gap) && checkMatrixCopy(gap) &&
                      checkCapacityCopies(gap);
        if (!passed) {
            return 1;
        }
    }
    std::cout << "PASS: TCore Local copy, prefetch, 64 KiB copy and encoded FP8 payloads\n";
    return 0;
}
