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
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
constexpr int kRows = 4;
constexpr int kCols = 32;
constexpr int kPadding = 5;
constexpr int kGuard = 3;
constexpr int kStride = kCols + kPadding;
constexpr int kSize = kGuard + kRows * kStride + kGuard;
constexpr int kSentinel = -9231;

bool check(int stride)
{
    std::array<int32_t, kSize> source;
    std::array<int64_t, kSize> result;
    std::array<int32_t, kSize> copy;
    source.fill(kSentinel);
    result.fill(kSentinel);
    copy.fill(kSentinel);
    auto golden = result;
    auto expectedCopy = copy;
    for (int row = 0; row < kRows; ++row) {
        for (int col = 0; col < kCols; ++col) {
            int offset = kGuard + row * stride + col;
            int value = row * kCols + col - kCols + 7;
            source[offset] = value;
            golden[kGuard + (kRows - row - 1) * stride + col] = int64_t(value) * sizeof(int32_t);
            expectedCopy[offset] = value;
        }
    }
    const auto old = source;
    fragment_offsets(source.data() + kGuard, stride, result.data() + kGuard, stride, 1, kCols);
    single_copy(source.data() + kGuard, stride, copy.data() + kGuard, stride);
    std::array<int32_t, kGuard + 1 + kGuard> amended;
    amended.fill(kSentinel);
    auto expectedAmended = amended;
    expectedAmended[kGuard] = source[kGuard + stride];
    amend_reader(source.data() + kGuard, stride, amended.data() + kGuard, 1);
    return old == source && result == golden && copy == expectedCopy && amended == expectedAmended;
}
bool checkInPlace(int padding)
{
    constexpr int kWidth = 16;
    constexpr int kGuard = 3;
    constexpr int kPad = 5;
    constexpr int kArraySize = kWidth + kPad + 2 * kGuard;
    std::array<int64_t, kArraySize> indices;
    std::array<int64_t, kArraySize> offsets;
    indices.fill(kSentinel);
    offsets.fill(kSentinel);
    auto expected = offsets;
    for (int col = 0; col < kWidth; ++col) {
        constexpr int64_t kMagnitude = int64_t{1} << 35;
        const int64_t index = (col - kWidth / 2) * kMagnitude + col;
        indices[kGuard + col] = index;
        expected[kGuard + col] = index * static_cast<int64_t>(sizeof(int16_t));
    }
    const auto original = indices;
    tlea_in_place(indices.data() + kGuard, kWidth + padding, offsets.data() + kGuard, kWidth + padding);
    return original == indices && offsets == expected;
}
template <typename T, typename Kernel>
bool checkCube(Kernel kernel, int rows, int cols, int partRows, int partCols, int rowOffset, int colOffset, int gap)
{
    tcore_test::Grid<T> src(rows, cols, gap);
    tcore_test::Grid<T> out(partRows, partCols, 2 * gap);
    tcore_test::Grid<T> first(partRows, partCols, 3 * gap);
    auto expected = out;
    auto reference = first;
    auto cell = [](auto& grid, int r, int c) -> T& { return grid.data()[r * grid.rowStride() + c]; };
    auto value = [](int r, int c) -> T {
        constexpr int kWordBits = 32;
        constexpr uint64_t kBase = 0xf1234521ULL;
        if constexpr (std::is_same_v<T, uint64_t>) {
            return ((kBase + r * 5 + c) << kWordBits) | static_cast<uint64_t>(c * 19 + r);
        } else {
            return static_cast<T>(r * 83 - 3 * c);
        }
    };
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            cell(src, r, c) = value(r, c);
        }
    }
    for (int r = 0; r < partRows; ++r) {
        for (int c = 0; c < partCols; ++c) {
            cell(expected, r, c) = value(r + rowOffset, c + colOffset);
            cell(reference, r, c) = value(r, c);
        }
    }
    const auto original = src;
    kernel(src.data(), src.rowStride(), out.data(), out.rowStride(), first.data(), first.rowStride());
    return src.unchanged(original) && out.unchanged(expected) && first.unchanged(reference);
}

bool checkCubeReaders(int gap)
{
    return checkCube<int32_t>(read_m16, 5, 8, 5, 2, 0, 4, gap) &&
           checkCube<float>(read_m32, 7, 8, 7, 2, 0, 3, gap) &&
           checkCube<uint64_t>(read_m32_cell_pair, 5, 4, 5, 1, 0, 1, gap) &&
           checkCube<float>(read_n8, 12, 8, 4, 8, 8, 0, gap);
}

bool checkWindow(int gap)
{
    constexpr int kRows = 4;
    constexpr int kPartRows = 2;
    constexpr int kCols = 32;
    constexpr int kWindow = 17;
    tcore_test::Grid<int32_t> src(kRows, kCols, gap);
    tcore_test::Grid<int32_t> out(kPartRows, kCols, 2 * gap);
    auto golden = out;
    for (int r = 0; r < kRows; ++r) {
        for (int c = 0; c < kCols; ++c) {
            src.set(r, c, (r + 1) * 123 + c);
        }
    }
    for (int c = 0; c < kWindow; ++c) {
        golden.set(0, c, src.data()[src.rowStride() + c]);
    }
    const auto original = src;
    read_window(src.data(), src.rowStride(), out.data(), out.rowStride(), 1, 1, kWindow);
    bool passed = src.unchanged(original) && out.unchanged(golden);
    if (!passed) {
        return false;
    }
    try {
        read_window(src.data(), src.rowStride(), out.data(), out.rowStride(), kRows, 1, kWindow);
    } catch (const std::invalid_argument&) {
        return src.unchanged(original) && out.unchanged(golden);
    }
    return false;
}

template <typename Kernel>
bool checkInterleavedWriter(Kernel kernel, int rows, int gap)
{
    constexpr int kDepth = 8;
    constexpr int kHalfDepth = 4;
    constexpr int kCols = 8;
    tcore_test::Grid<float> a0(rows, kHalfDepth, gap);
    tcore_test::Grid<float> a1(rows, kHalfDepth, 2 * gap);
    tcore_test::Grid<float> b0(kHalfDepth, kCols, gap + 1);
    tcore_test::Grid<float> b1(kHalfDepth, kCols, 2 * gap + 1);
    tcore_test::Grid<float> output(rows, kCols, 3 * gap);
    tcore_test::Grid<float> a(rows, kDepth, 4 * gap);
    tcore_test::Grid<float> b(kDepth, kCols, 5 * gap);
    auto left = [](int r, int k) { return (r + 2 * k) % 11 - 5; };
    auto right = [](int k, int n) { return (3 * k - n + 11) % 9 - 4; };
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < kHalfDepth; ++k) {
            a0.set(r, k, left(r, k));
            a1.set(r, k, left(r, k + kHalfDepth));
        }
    }
    for (int k = 0; k < kHalfDepth; ++k) {
        for (int c = 0; c < kCols; ++c) {
            b0.set(k, c, right(k, c));
            b1.set(k, c, right(k + kHalfDepth, c));
        }
    }
    const auto oldA0 = a0;
    const auto oldA1 = a1;
    const auto oldB0 = b0;
    const auto oldB1 = b1;
    kernel(a0.data(), a0.rowStride(), a1.data(), a1.rowStride(), b0.data(), b0.rowStride(), b1.data(), b1.rowStride(),
           output.data(), output.rowStride(), a.data(), a.rowStride(), b.data(), b.rowStride());
    auto reference = [&](int row, int col) {
        int product = 0;
        for (int k = 0; k < kDepth; ++k) {
            product += left(row, k) * right(k, col);
        }
        return product;
    };
    return a0.unchanged(oldA0) && a1.unchanged(oldA1) && b0.unchanged(oldB0) && b1.unchanged(oldB1) &&
           output.check(rows, kCols, reference, "interleaved Left and Right writers") &&
           a.check(rows, kDepth, left, "assembled Left") && b.check(kDepth, kCols, right, "assembled Right");
}

bool checkPairWriter(int gap)
{
    constexpr int kRows = 5;
    constexpr int kCols = 2;
    constexpr uint64_t kHigh = 0xabcd123400000000ULL;
    tcore_test::Grid<uint64_t> a(kRows, 1, gap);
    tcore_test::Grid<uint64_t> b(kRows, 1, 2 * gap);
    tcore_test::Grid<uint64_t> dst(kRows, kCols, 3 * gap);
    auto expected = dst;
    for (int r = 0; r < kRows; ++r) {
        const uint64_t row = r;
        a.data()[r * a.rowStride()] = kHigh | row;
        b.data()[r * b.rowStride()] = (~kHigh) ^ (row << 2);
        expected.data()[r * expected.rowStride()] = a.data()[r * a.rowStride()];
        expected.data()[r * expected.rowStride() + 1] = b.data()[r * b.rowStride()];
    }
    const auto oldA = a;
    const auto oldB = b;
    write_cell_pairs(a.data(), a.rowStride(), b.data(), b.rowStride(), dst.data(), dst.rowStride());
    tcore_test::Grid<uint64_t> unpacked(kRows, 1, gap);
    unpack_second_pair(dst.data(), dst.rowStride(), unpacked.data(), unpacked.rowStride());
    auto selected = [&](int r, int) { return (b.data()[r * b.rowStride()] >> 8) & 0x000000ff000000ffULL; };
    return a.unchanged(oldA) && b.unchanged(oldB) && dst.unchanged(expected) &&
           unpacked.check(kRows, 1, selected, "TUNPACK second CELL pair");
}

bool checkWindowWriter(int gap)
{
    constexpr int kRows = 2;
    constexpr int kCols = 32;
    constexpr int kWindow = 17;
    tcore_test::Grid<float> input(kRows, kCols, gap);
    tcore_test::Grid<float> out(kRows, kCols, 2 * gap);
    auto expected = out;
    for (int r = 0; r < kRows; ++r) {
        for (int c = 0; c < kCols; ++c) {
            input.set(r, c, r * kCols + c - 8);
        }
    }
    for (int c = 0; c < kWindow; ++c) {
        expected.set(0, c, 2 * (c - 8));
    }
    const auto saved = input;
    write_window(input.data(), input.rowStride(), out.data(), out.rowStride(), 1, kWindow);
    return input.unchanged(saved) && out.unchanged(expected);
}

bool checkDynamicWriter(int gap)
{
    constexpr int kCols = 32;
    constexpr int kRows = 2;
    tcore_test::Grid<int32_t> a(1, kCols, gap);
    tcore_test::Grid<int32_t> b(1, kCols, 2 * gap);
    tcore_test::Grid<int32_t> out(kRows, kCols, 3 * gap);
    auto expected = out;
    for (int c = 0; c < kCols; ++c) {
        a.set(0, c, c - 53);
        b.set(0, c, 3 * c + 11);
        expected.set(0, c, c - 53);
        expected.set(1, c, 3 * c + 11);
    }
    const auto oldA = a;
    const auto oldB = b;
    writer_dynamic_pair(a.data(), a.rowStride(), b.data(), b.rowStride(), out.data(), out.rowStride(), 0, 1);
    if (!out.unchanged(expected)) {
        return false;
    }
    writer_dynamic_pair(b.data(), b.rowStride(), a.data(), a.rowStride(), out.data(), out.rowStride(), 1, 0);
    if (!out.unchanged(expected)) {
        return false;
    }
    // Distinct SSA arguments can still overlap at runtime.
    try {
        writer_dynamic_pair(a.data(), a.rowStride(), b.data(), b.rowStride(), out.data(), out.rowStride(), 0, 0);
    } catch (const std::invalid_argument& error) {
        return std::string_view(error.what()).find("overlapping writer fragments") != std::string_view::npos &&
               a.unchanged(oldA) && b.unchanged(oldB) && out.unchanged(expected);
    }
    return false;
}

bool checkMoveWindow(int gap)
{
    constexpr int kWidth = 4;
    tcore_test::Grid<int32_t> input(1, kWidth, gap);
    auto value = [](int, int col) { return 11 * (col + 1); };
    auto triangle = [](int, int col) { return col == 0 ? 1 : 0; };
    for (int c = 0; c < kWidth; ++c) {
        input.set(0, c, value(0, c));
    }
    const auto original = input;
    for (int cols = 1; cols <= kWidth; ++cols) {
        tcore_test::Grid<int32_t> copy(1, kWidth, 2 * gap);
        tcore_test::Grid<int32_t> tri(1, kWidth, 3 * gap);
        tcore_test::Grid<int32_t> first(1, 1, gap);
        move_window(input.data(), input.rowStride(), copy.data(), copy.rowStride(), tri.data(), tri.rowStride(), cols);
        gather_window(first.data(), first.rowStride(), cols);
        if (!input.unchanged(original) || !copy.check(1, cols, value, "TMOV window") ||
            !tri.check(1, cols, triangle, "TTRI window") ||
            !first.check(1, 1, [](int, int) { return 2; }, "TGATHER window")) {
            return false;
        }
    }
    return true;
}

bool checkPermuteWriterTail(int gap)
{
    constexpr int kWidth = 2;
    constexpr int kCellRowBytes = 8;
    tcore_test::Grid<uint8_t> input(1, kWidth, gap);
    input.set(0, 0, 42);
    input.set(0, 1, 13);
    const auto original = input;
    tcore_test::Grid<uint8_t> moved(1, kWidth, gap);
    move_partial_cell(input.data(), input.rowStride(), moved.data(), moved.rowStride());
    if (!moved.unchanged(original)) {
        return false;
    }
    for (int base : {0, kCellRowBytes}) {
        tcore_test::Grid<uint8_t> indices(1, kWidth, 2 * gap);
        tcore_test::Grid<uint8_t> output(1, kWidth, 3 * gap);
        indices.set(0, 0, base);
        indices.set(0, 1, base + kCellRowBytes - 1);
        const auto saved = indices;
        permute_writer_tail(input.data(), input.rowStride(), indices.data(), indices.rowStride(),
                            output.data(), output.rowStride());
        auto expected = [](int, int col) { return col == 0 ? 42 : 0; };
        if (!input.unchanged(original) || !indices.unchanged(saved) ||
            !output.check(1, kWidth, expected, "TPERMUTE writer padding")) {
            return false;
        }
    }
    return true;
}

bool checkPermuteFullRow(int gap)
{
    constexpr int kWidth = 2;
    constexpr int kBytes = kWidth * sizeof(float);
    tcore_test::Grid<float> input(1, kWidth, gap);
    tcore_test::Grid<uint8_t> indices(1, kBytes, 2 * gap);
    tcore_test::Grid<float> output(1, kWidth, 3 * gap);
    input.set(0, 0, 3);
    input.set(0, 1, -5);
    for (int i = 0; i < kBytes; ++i) {
        indices.set(0, i, (i + sizeof(float)) % kBytes);
    }
    const auto original = input;
    const auto saved = indices;
    permute_full_row(input.data(), input.rowStride(), indices.data(), indices.rowStride(),
                     output.data(), output.rowStride(), 0);
    auto expected = [](int, int col) { return col == 0 ? -10 : 6; };
    return input.unchanged(original) && indices.unchanged(saved) &&
           output.check(1, kWidth, expected, "TPERMUTE full CELL row");
}

bool checkNewWriters(int gap)
{
    constexpr int kM16Rows = 16;
    constexpr int kM32Rows = 32;
    return checkInterleavedWriter(writer_matrix_m16, kM16Rows, gap) &&
           checkInterleavedWriter(writer_matrix_m32, kM32Rows, gap) &&
           checkPairWriter(gap) && checkWindowWriter(gap) && checkDynamicWriter(gap) &&
           checkMoveWindow(gap) && checkPermuteWriterTail(gap) && checkPermuteFullRow(gap);
}

} // namespace

int main()
{
    const bool passed = check(kCols) && check(kStride) && checkInPlace(0) && checkInPlace(kPadding) &&
                        checkCubeReaders(0) && checkCubeReaders(kPadding) && checkWindow(0) && checkWindow(kPadding) &&
                        checkNewWriters(0) && checkNewWriters(kPadding);
    if (!passed) {
        std::cerr << "TCore Reader/Writer result or guard mismatch\n";
        return 1;
    }
    std::cout << "PASS: Reader/Writer CELL offsets, signed TLEA, full and padded strides\n";
}
