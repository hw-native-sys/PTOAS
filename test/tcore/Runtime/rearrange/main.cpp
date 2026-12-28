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
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string_view>

namespace {

using tcore_test::Grid;

constexpr int kRows = 3;
constexpr int kCols = 4;
constexpr unsigned kBitsPerByte = 8;
constexpr unsigned kByteMask = 0xff;
constexpr int kRowPadding = 5;

template <typename T>
T& cell(Grid<T>& grid, int row, int col)
{
    return grid.data()[row * grid.rowStride() + col];
}

bool checked(bool passed, std::string_view name)
{
    if (!passed) {
        std::cerr << name << " produced incorrect values or modified guards, padding or inputs\n";
    }
    return passed;
}

bool checkPack(int gap)
{
    constexpr int kLeftCols = 7;
    constexpr int kRightCols = 3;
    constexpr uint64_t kPrefixOneFromEach = 0x0101;
    constexpr uint16_t kRightSeed = 0x1234;
    Grid<uint8_t> left(kRows, kLeftCols, gap);
    Grid<uint16_t> right(kRows, kRightCols, gap);
    Grid<uint16_t> output(kRows, kCols, gap);
    auto golden = output;
    for (int row = 0; row < kRows; ++row) {
        for (int col = 0; col < kLeftCols; ++col) {
            cell(left, row, col) = static_cast<uint8_t>(row + col + 1);
        }
        for (int col = 0; col < kRightCols; ++col) {
            cell(right, row, col) = static_cast<uint16_t>(kRightSeed + row + col);
        }
        for (int col = 0; col < kCols; col += 2) {
            auto prefix = static_cast<uint16_t>((cell(right, row, col) & kByteMask) << kBitsPerByte);
            cell(golden, row, col) = prefix | cell(left, row, col * 2);
            cell(golden, row, col + 1) = 0;
        }
    }
    const auto oldLeft = left;
    const auto oldRight = right;
    pack_dynamic(left.data(), left.rowStride(), right.data(), right.rowStride(), kPrefixOneFromEach,
                 output.data(), output.rowStride());
    return checked(output.unchanged(golden) && left.unchanged(oldLeft) && right.unchanged(oldRight), "TPACK");
}

bool checkUnpack(int gap)
{
    constexpr uint32_t kInput = 0x77665544;
    constexpr uint32_t kLowHalfMask = 0xffff;
    Grid<uint32_t> input(kRows, kCols, gap);
    Grid<uint32_t> output(kRows, kCols, gap);
    auto golden = output;
    for (int row = 0; row < kRows; ++row) {
        for (int col = 0; col < kCols; ++col) {
            uint32_t value = kInput + static_cast<uint32_t>((row * kCols + col) << kBitsPerByte);
            cell(input, row, col) = value;
            cell(golden, row, col) = (value >> kBitsPerByte) & kLowHalfMask;
        }
    }
    const auto old = input;
    unpack_constant(input.data(), input.rowStride(), output.data(), output.rowStride());
    return checked(output.unchanged(golden) && input.unchanged(old), "TUNPACK");
}

bool checkUnpackTail(int gap)
{
    constexpr int kTailRows = 32;
    constexpr uint16_t kFirstHalfword = 0xabcd;
    Grid<uint16_t> input(kTailRows, 1, gap);
    Grid<uint32_t> output(kTailRows, 1, gap);
    auto golden = output;
    for (int row = 0; row < kTailRows; ++row) {
        cell(input, row, 0) = static_cast<uint16_t>(kFirstHalfword + row);
        cell(golden, row, 0) = cell(input, row, 0);
    }
    const auto old = input;
    unpack_tail(input.data(), input.rowStride(), output.data(), output.rowStride());
    Grid<uint32_t> dynamic(kTailRows, 1, gap);
    constexpr uint64_t kBothBytes = 0x0200;
    unpack_dynamic_tail(input.data(), input.rowStride(), kBothBytes, dynamic.data(), dynamic.rowStride());
    return checked(output.unchanged(golden) && dynamic.unchanged(golden) && input.unchanged(old),
                   "TUNPACK two-byte tail");
}

bool checkPermute(int gap)
{
    constexpr int kIndexCols = 2 * kCols;
    constexpr unsigned kFirstHighByte = 0x72;
    Grid<uint16_t> a(kRows, kCols, gap);
    Grid<uint16_t> b(kRows, kCols, gap);
    Grid<uint8_t> indices(kRows, kIndexCols, gap);
    Grid<uint16_t> output(kRows, kCols, gap);
    auto golden = output;
    for (int row = 0; row < kRows; ++row) {
        for (int col = 0; col < kCols; ++col) {
            cell(a, row, col) = static_cast<uint16_t>(row * kCols + col + 1);
            cell(b, row, col) = static_cast<uint16_t>((kFirstHighByte + row + col) << kBitsPerByte);
        }
        for (int col = 0; col < kCols; ++col) {
            int reverse = kCols - 1 - col;
            cell(indices, row, 2 * col) = static_cast<uint8_t>(2 * reverse);
            cell(indices, row, 2 * col + 1) = static_cast<uint8_t>(kIndexCols + 2 * col + 1);
            cell(golden, row, col) = cell(a, row, reverse) | cell(b, row, col);
        }
    }
    const auto oldA = a;
    const auto oldB = b;
    const auto oldIndices = indices;
    permute_bytes(a.data(), a.rowStride(), b.data(), b.rowStride(), indices.data(), indices.rowStride(),
                  output.data(), output.rowStride());
    return checked(output.unchanged(golden) && a.unchanged(oldA) && b.unchanged(oldB) && indices.unchanged(oldIndices),
                   "TPERMUTE");
}

bool checkShuffle(int gap)
{
    constexpr int kShuffleRows = 5;
    constexpr int kShuffleCols = 2;
    constexpr int kSegmentRows = 4;
    Grid<uint16_t> input(kShuffleRows, kShuffleCols, gap);
    Grid<uint32_t> controls(kShuffleRows, 1, gap);
    Grid<uint16_t> output(kShuffleRows, kShuffleCols, gap);
    auto golden = output;
    for (int row = 0; row < kShuffleRows; ++row) {
        cell(controls, row, 0) = 1;
        for (int col = 0; col < kShuffleCols; ++col) {
            cell(input, row, col) = static_cast<uint16_t>(row * kShuffleCols + col + 1);
            int source = row % kSegmentRows == 0 ? row : row - 1;
            cell(golden, row, col) = cell(input, source, col);
        }
    }
    const auto oldInput = input;
    const auto oldControls = controls;
    shuffle_rows(input.data(), input.rowStride(), controls.data(), controls.rowStride(), output.data(),
                 output.rowStride());
    return checked(output.unchanged(golden) && input.unchanged(oldInput) && controls.unchanged(oldControls), "TSHUF");
}

template <int Rows, int Cols, typename Run>
bool checkGpr(const std::array<uint64_t, 4>& words, int gap, Run run)
{
    constexpr int kM16Rows = 16;
    constexpr int kPlaneShift = Rows == kM16Rows ? 2 : 1;
    constexpr int kPlanesPerWord = 1 << kPlaneShift;
    constexpr int kActiveCols = kPlanesPerWord >> 1;
    Grid<uint8_t> output(Rows, Cols, gap);
    auto golden = output;
    for (int row = 0; row < Rows; ++row) {
        for (int col = 0; col < Cols; ++col) {
            uint8_t value = 0;
            if (col < kActiveCols) {
                for (unsigned bit = 0; bit < kBitsPerByte; ++bit) {
                    unsigned plane = col * kBitsPerByte + bit;
                    unsigned sourceBit = (plane % kPlanesPerWord) * Rows + row;
                    value |= ((words[plane >> kPlaneShift] >> sourceBit) & 1u) << bit;
                }
            }
            cell(golden, row, col) = value;
        }
    }
    run(output);
    return checked(output.unchanged(golden), "TGPR2T");
}

bool checkGprTiles(int gap)
{
    constexpr uint64_t kEvenBits = 0xaaaaaaaa55555555ULL;
    constexpr uint64_t kHighBit = 0x8000000080000000ULL;
    constexpr uint64_t kEveryBit = std::numeric_limits<uint64_t>::max();
    constexpr uint64_t kUnevenBits = 0xb1111234bee41234ULL;
    constexpr std::array<uint64_t, 4> kWords{kEvenBits, kEveryBit, kHighBit, kUnevenBits};
    bool m32 = checkGpr<32, 4>(kWords, gap, [&](auto& output) {
        gpr_to_m32(kWords[0], kWords[2], kWords[3], output.data(), output.rowStride());
    });
    bool m16 = checkGpr<16, 8>(kWords, gap, [&](auto& output) {
        gpr_to_m16(kWords[0], kWords[1], kWords[2], kWords[3], output.data(), output.rowStride());
    });
    return m32 && m16;
}

template <typename T>
std::byte* rowBytes(Grid<T>& grid, int row)
{
    const int stride = std::is_same_v<T, __fp4_e2m1x2> ? (grid.rowStride() + 1) >> 1 : grid.rowStride();
    return std::as_writable_bytes(std::span(grid.data() + row * stride, stride)).data();
}

bool checkLowPrecisionPadding(int gap)
{
    Grid<__fp8_e8m0> scales(kRows, 1, gap);
    Grid<__fp8_e8m0> outScale(kRows, 1, gap);
    Grid<__fp4_e2m1x2> pairs(kRows, 2, gap);
    Grid<__fp4_e2m1x2> outPair(kRows, 2, gap);
    Grid<uint8_t> offsets(kRows, 1, gap);
    constexpr std::array<uint8_t, kRows> select{0, 1, 7};
    constexpr std::array<uint8_t, kRows> scaleBytes{0x7f, 0, 0xfe};
    constexpr std::array<uint8_t, kRows> pairBytes{0x12, 0xff, 0x77};
    auto expectedScale = outScale;
    auto expectedPair = outPair;
    for (int r = 0; r < kRows; ++r) {
        cell(offsets, r, 0) = select[r];
        *rowBytes(scales, r) = std::byte{0x7f};
        *rowBytes(pairs, r) = std::byte{0x12};
        *rowBytes(expectedScale, r) = std::byte{scaleBytes[r]};
        *rowBytes(expectedPair, r) = std::byte{pairBytes[r]};
    }
    low_precision_padding(scales.data(), scales.rowStride(), pairs.data(), pairs.rowStride(),
                          offsets.data(), offsets.rowStride(), outScale.data(), outScale.rowStride(),
                          outPair.data(), outPair.rowStride());
    return outScale.unchanged(expectedScale) && outPair.unchanged(expectedPair);
}

template <typename T>
void seedBytes(Grid<T>& grid, int cols, unsigned seed)
{
    const unsigned bytes = std::is_same_v<T, __fp4_e2m1x2> ? (cols + 1) >> 1 : sizeof(T) * cols;
    for (int r = 0; r < kRows; ++r) {
        for (unsigned i = 0; i < bytes; ++i) {
            rowBytes(grid, r)[i] = std::byte{static_cast<uint8_t>(seed + r * 17 + i * 7)};
        }
    }
}

constexpr unsigned kWordBytes = 4;

uint64_t byteControl(unsigned low, unsigned high)
{
    return low | (uint64_t{high} << kBitsPerByte);
}

template <typename A, typename B, typename D, typename Kernel>
bool checkPackedWords(Kernel kernel, int gap, unsigned left, unsigned right, std::string_view name)
{
    constexpr int kBytes = 8;
    constexpr int kACols = kBytes / sizeof(A);
    constexpr int kBCols = kBytes / sizeof(B);
    constexpr int kDCols = kBytes / sizeof(D);
    Grid<A> a(kRows, kACols, gap);
    Grid<B> b(kRows, kBCols, 2 * gap);
    Grid<D> result(kRows, kDCols, 3 * gap);
    seedBytes(a, kACols, 19);
    seedBytes(b, kBCols, 90);
    auto golden = result;
    for (int r = 0; r < kRows; ++r) {
        for (unsigned word = 0; word < kBytes; word += kWordBytes) {
            auto* dest = rowBytes(golden, r) + word;
            std::copy_n(rowBytes(a, r) + word, left, dest);
            std::copy_n(rowBytes(b, r) + word, right, dest + left);
            std::fill(dest + left + right, dest + kWordBytes, std::byte{0});
        }
    }
    const auto oldA = a;
    const auto oldB = b;
    kernel(a.data(), a.rowStride(), b.data(), b.rowStride(), result.data(), result.rowStride());
    return checked(a.unchanged(oldA) && b.unchanged(oldB) && result.unchanged(golden), name);
}

template <typename A, typename D, typename Kernel>
bool checkUnpackedWords(Kernel kernel, int gap, int cols, unsigned offset, unsigned count, std::string_view name)
{
    constexpr int kBytes = 8;
    constexpr int kDestCols = kBytes / sizeof(D);
    Grid<A> input(kRows, cols, gap);
    Grid<D> result(kRows, kDestCols, 2 * gap);
    seedBytes(input, cols, 21);
    auto golden = result;
    for (int r = 0; r < kRows; ++r) {
        for (unsigned word = 0; word < kBytes; word += kWordBytes) {
            auto* dest = rowBytes(golden, r) + word;
            std::copy_n(rowBytes(input, r) + word + offset, count, dest);
            std::fill(dest + count, dest + kWordBytes, std::byte{0});
        }
    }
    const auto original = input;
    kernel(input.data(), input.rowStride(), result.data(), result.rowStride());
    return checked(input.unchanged(original) && result.unchanged(golden), name);
}

bool checkControlCombinations(int gap)
{
    for (unsigned left = 1; left < kWordBytes; ++left) {
        for (unsigned right = 1; right <= kWordBytes - left; ++right) {
            auto kernel = [=](auto* a, int sa, auto* b, int sb, auto* d, int sd) {
                pack_controls(a, sa, b, sb, byteControl(left, right), d, sd);
            };
            if (!checkPackedWords<uint8_t, uint8_t, uint8_t>(kernel, gap, left, right, "TPACK controls")) {
                return false;
            }
        }
    }
    for (unsigned offset = 0; offset < kWordBytes; ++offset) {
        for (unsigned count = 1; count <= kWordBytes - offset; ++count) {
            auto kernel = [=](auto* a, int sa, auto* d, int sd) {
                unpack_controls(a, sa, byteControl(offset, count), d, sd);
            };
            if (!checkUnpackedWords<uint8_t, uint8_t>(kernel, gap, 8, offset, count, "TUNPACK controls")) {
                return false;
            }
        }
    }
    return true;
}

bool checkPackTypes(int gap)
{
    return checkPackedWords<int8_t, float, uint8_t>(pack_ui8, gap, 3, 1, "TPACK ui8") &&
           checkPackedWords<__half, int32_t, uint32_t>(pack_ui32, gap, 1, 3, "TPACK ui32") &&
           checkPackedWords<int64_t, uint64_t, uint64_t>(pack_ui64, gap, 2, 2, "TPACK ui64");
}

bool checkSeparateLifetimes(int gap)
{
    Grid<uint64_t> input(kRows, 1, gap);
    Grid<uint64_t> sum(kRows, 1, gap);
    Grid<uint64_t> out(kRows, 1, gap);
    auto golden = sum;
    for (int r = 0; r < kRows; ++r) {
        // A carry into the high word distinguishes B64 addition from two U32 adds.
        const uint64_t value = (uint64_t{1} << 32) - 1 - r;
        input.data()[r * input.rowStride()] = value;
        golden.data()[r * golden.rowStride()] = 2 * value;
    }
    const auto original = input;
    separate_word_lifetimes(input.data(), input.rowStride(), sum.data(), sum.rowStride(), out.data(), out.rowStride());
    return input.unchanged(original) && sum.unchanged(golden) && out.unchanged(original);
}

bool checkUnpackTypes(int gap)
{
    return checkUnpackedWords<float, uint16_t>(unpack_ui16, gap, 2, 3, 1, "TUNPACK ui16") &&
           checkUnpackedWords<__half, uint8_t>(unpack_half, gap, 4, 1, 3, "TUNPACK f16 source") &&
           checkUnpackedWords<int8_t, uint32_t>(unpack_signed8, gap, 8, 0, 4, "TUNPACK i8 source") &&
           checkUnpackedWords<int32_t, uint16_t>(unpack_signed32, gap, 2, 2, 1, "TUNPACK i32 source") &&
           checkUnpackedWords<int64_t, int64_t>(unpack_views, gap, 1, 0, 4, "TUNPACK views") &&
           checkUnpackedWords<int64_t, uint64_t>(unpack_ui64, gap, 1, 0, 4, "TUNPACK ui64") &&
           checkUnpackedWords<uint64_t, uint32_t>(unpack_u64_source, gap, 1, 0, 3, "TUNPACK ui64 source") &&
           checkUnpackedWords<double, uint64_t>(unpack_f64_source, gap, 1, 3, 1, "TUNPACK f64 source") &&
           checkUnpackedWords<uint8_t, uint8_t>(unpack_tail_one, gap, 5, 0, 1, "TUNPACK one-byte tail") &&
           checkUnpackedWords<uint8_t, uint16_t>(unpack_tail_three, gap, 7, 0, 3, "TUNPACK three-byte tail");
}

bool checkPackFragments(int gap)
{
    constexpr int kCols = 4;
    constexpr int kPartCols = 2;
    Grid<uint32_t> a(kRows, kCols, gap);
    Grid<uint32_t> b(kRows, kCols, 2 * gap);
    Grid<uint32_t> out(kRows, kCols, 3 * gap);
    seedBytes(a, kCols, 15);
    seedBytes(b, kCols, 99);
    auto golden = out;
    for (int r = 0; r < kRows; ++r) {
        for (int c = 0; c < kCols; ++c) {
            const bool head = c < kPartCols;
            const unsigned left = head ? 2 : 1;
            const unsigned right = head ? 1 : 2;
            auto* dest = rowBytes(golden, r) + c * kWordBytes;
            std::copy_n(rowBytes(a, r) + (c ^ kPartCols) * kWordBytes, left, dest);
            std::copy_n(rowBytes(b, r) + c * kWordBytes, right, dest + left);
            dest[kWordBytes - 1] = std::byte{0};
        }
    }
    const auto aSave = a;
    const auto bSave = b;
    pack_fragments(a.data(), a.rowStride(), b.data(), b.rowStride(), out.data(), out.rowStride());
    return checked(a.unchanged(aSave) && b.unchanged(bSave) && out.unchanged(golden), "TPACK fragments");
}

bool checkUnpackFragments(int gap)
{
    constexpr int kCols = 4;
    constexpr int kPartCols = 2;
    Grid<uint32_t> a(kRows, kCols, gap);
    Grid<uint32_t> out(kRows, kCols, 2 * gap);
    seedBytes(a, kCols, 15);
    auto golden = out;
    for (int r = 0; r < kRows; ++r) {
        for (int c = 0; c < kCols; ++c) {
            const bool head = c < kPartCols;
            const unsigned offset = head ? 3 : 1;
            const unsigned count = head ? 1 : 3;
            auto* dest = rowBytes(golden, r) + c * kWordBytes;
            std::copy_n(rowBytes(a, r) + (c ^ kPartCols) * kWordBytes + offset, count, dest);
            std::fill(dest + count, dest + kWordBytes, std::byte{0});
        }
    }
    const auto saved = a;
    unpack_fragments(a.data(), a.rowStride(), out.data(), out.rowStride());
    return checked(a.unchanged(saved) && out.unchanged(golden), "TUNPACK fragments");
}

template <typename Kernel>
bool rejectsControl(Kernel kernel, std::string_view message)
{
    try {
        kernel();
    } catch (const std::invalid_argument& error) {
        return std::string_view(error.what()) == message;
    }
    return false;
}

bool checkInvalidTails(int gap)
{
    constexpr int kLeftCols = 7;
    constexpr int kRightCols = 3;
    constexpr int kTailRows = 32;
    constexpr auto kPackError = "TPACK prefix extends beyond the valid source bytes";
    Grid<uint8_t> a(kRows, kLeftCols, gap);
    Grid<uint16_t> b(kRows, kRightCols, 2 * gap);
    Grid<uint16_t> packed(kRows, kCols, gap);
    Grid<uint16_t> tail(kTailRows, 1, gap);
    Grid<uint32_t> unpacked(kTailRows, 1, gap);
    const auto oldPacked = packed;
    const auto oldUnpacked = unpacked;
    auto rightOverrun = [&] {
        pack_dynamic(a.data(), a.rowStride(), b.data(), b.rowStride(), byteControl(1, 3),
                     packed.data(), packed.rowStride());
    };
    auto leftOverrun = [&] {
        pack_dynamic_left_tail(a.data(), a.rowStride(), b.data(), b.rowStride(), byteControl(3, 1),
                               packed.data(), packed.rowStride());
    };
    auto unpackOverrun = [&] {
        unpack_dynamic_tail(tail.data(), tail.rowStride(), byteControl(2, 1), unpacked.data(), unpacked.rowStride());
    };
    return rejectsControl(rightOverrun, kPackError) && rejectsControl(leftOverrun, kPackError) &&
           rejectsControl(unpackOverrun, "TUNPACK selection extends beyond the valid source bytes") &&
           packed.unchanged(oldPacked) && unpacked.unchanged(oldUnpacked);
}

bool checkInvalidPackWords(int gap)
{
    constexpr int kCols = 8;
    constexpr uint64_t kReserved = uint64_t{1} << 32;
    Grid<uint8_t> a(kRows, kCols, gap);
    Grid<uint8_t> b(kRows, kCols, 2 * gap);
    Grid<uint8_t> out(kRows, kCols, 3 * gap);
    const auto saved = out;
    auto pack = [&](uint64_t word) {
        auto invoke = [&] {
            pack_controls(a.data(), a.rowStride(), b.data(), b.rowStride(), word, out.data(), out.rowStride());
        };
        return rejectsControl(invoke, "invalid TPACK byte selection");
    };
    auto unpack = [&](uint64_t word) {
        auto invoke = [&] {
            unpack_controls(a.data(), a.rowStride(), word, out.data(), out.rowStride());
        };
        return rejectsControl(invoke, "invalid TUNPACK byte selection");
    };
    return pack(byteControl(2, 3)) && pack(kReserved | byteControl(1, 1)) &&
           unpack(byteControl(1, 0)) && unpack(kReserved | byteControl(0, 1)) &&
           unpack(byteControl(3, 2)) && out.unchanged(saved);
}

bool checkBytePacking(int gap)
{
    return checkControlCombinations(gap) && checkPackTypes(gap) && checkUnpackTypes(gap) &&
           checkPackFragments(gap) && checkUnpackFragments(gap) && checkInvalidPackWords(gap) &&
           checkInvalidTails(gap);
}

constexpr uint8_t kM16Bytes = 8;
constexpr uint8_t kM32Bytes = 4;

template <unsigned Cell>
uint8_t byteIndex(int row, unsigned i)
{
    const unsigned seed = row * 5 + (i & 1) + (i & ~(Cell - 1));
    return static_cast<uint8_t>(seed & (2 * Cell - 1));
}

template <typename T>
const std::byte* inputsForSelector(Grid<T>& a, Grid<T>& b, int r, uint8_t idx, unsigned cell)
{
    return idx < cell ? rowBytes(a, r) : rowBytes(b, r);
}

template <typename T, unsigned Cell, int Cols, typename Kernel>
bool checkPermutation(Kernel kernel, int gap, std::string_view label, bool same = false)
{
    constexpr bool kPacked = std::is_same_v<T, __fp4_e2m1x2>;
    constexpr unsigned kBytes = kPacked ? (Cols + 1) >> 1 : Cols * sizeof(T);
    Grid<T> a(kRows, Cols, gap);
    Grid<T> b(kRows, Cols, 2 * gap);
    Grid<T> out(kRows, Cols, 3 * gap);
    Grid<uint8_t> idx(kRows, kBytes, gap + 1);
    seedBytes(a, Cols, 19);
    seedBytes(b, Cols, 91);
    auto golden = out;
    for (int r = 0; r < kRows; ++r) {
        for (unsigned i = 0; i < kBytes; ++i) {
            const unsigned base = i & ~(Cell - 1);
            const auto index = kBytes == 1 ? uint8_t{2} : byteIndex<Cell>(r, i);
            const unsigned selected = base + (index & (Cell - 1));
            cell(idx, r, i) = index;
            const auto* raw = inputsForSelector(a, same ? a : b, r, index, Cell);
            uint8_t value = selected < kBytes ? std::to_integer<uint8_t>(raw[selected]) : 0;
            if constexpr (kPacked && (Cols & 1)) {
                constexpr uint8_t kLowMask = 0x0f;
                constexpr uint8_t kHighMask = 0xf0;
                if (selected == kBytes - 1) {
                    value &= kLowMask;
                }
                if (i == kBytes - 1) {
                    value = (std::to_integer<uint8_t>(rowBytes(golden, r)[i]) & kHighMask) | (value & kLowMask);
                }
            }
            rowBytes(golden, r)[i] = std::byte{value};
        }
    }
    const auto oldA = a;
    const auto oldB = b;
    const auto oldIdx = idx;
    kernel(a.data(), a.rowStride(), b.data(), b.rowStride(), idx.data(), idx.rowStride(), out.data(), out.rowStride());
    return checked(a.unchanged(oldA) && b.unchanged(oldB) && idx.unchanged(oldIdx) && out.unchanged(golden), label);
}

bool checkPermuteCarriers(int gap)
{
    constexpr auto same = [](uint8_t* a, int sa, uint8_t*, int, uint8_t* idx, int si, uint8_t* out, int so) {
        permute_same_source(a, sa, idx, si, out, so);
    };
    return checkPermutation<uint8_t, kM16Bytes, 8>(same, gap, "TPERMUTE same source", true) &&
           checkPermutation<uint8_t, kM32Bytes, 12>(permute_m32_ui8, gap, "TPERMUTE M32 bytes") &&
           checkPermutation<int8_t, kM16Bytes, 16>(permute_m16_i8, gap, "TPERMUTE M16 bytes") &&
           checkPermutation<float, kM32Bytes, 4>(permute_f32, gap, "TPERMUTE f32") &&
           checkPermutation<__half, kM16Bytes, 8>(permute_f16, gap, "TPERMUTE f16") &&
           checkPermutation<__bf16, kM32Bytes, 8>(permute_bf16, gap, "TPERMUTE bf16") &&
           checkPermutation<uint64_t, kM32Bytes, 2>(permute_ui64, gap, "TPERMUTE ui64") &&
           checkPermutation<__fp4_e2m1x2, kM32Bytes, 31>(permute_packed, gap, "TPERMUTE odd FP4") &&
           checkPermutation<uint8_t, kM32Bytes, 1>(permute_partial, gap, "TPERMUTE zero-filled CELL tail");
}

template <unsigned Bytes, int Cols, typename Kernel>
bool checkPermuteBadIndex(Kernel kernel, int gap)
{
    constexpr int kBytes = Cols;
    using T = std::conditional_t<Bytes == kM16Bytes, int8_t, uint8_t>;
    Grid<T> a(kRows, Cols, gap);
    Grid<T> b(kRows, Cols, gap);
    Grid<T> out(kRows, Cols, gap);
    Grid<uint8_t> idx(kRows, kBytes, 2 * gap);
    for (int r = 0; r < kRows; ++r) {
        for (int c = 0; c < kBytes; ++c) {
            cell(idx, r, c) = 0;
        }
    }
    cell(idx, kRows - 1, kBytes - 1) = 2 * Bytes;
    const auto saved = out;
    return rejectsControl([&] {
        kernel(a.data(), a.rowStride(), b.data(), b.rowStride(), idx.data(), idx.rowStride(),
               out.data(), out.rowStride());
    }, "TPERMUTE byte index is outside both source CELLs") && out.unchanged(saved);
}

bool checkPermuteFragments(int gap)
{
    constexpr int kCols = 4;
    constexpr int kPartCols = 2;
    constexpr int kBytes = kCols * sizeof(uint32_t);
    Grid<uint32_t> a(kRows, kCols, gap);
    Grid<uint32_t> b(kRows, kCols, 2 * gap);
    Grid<uint32_t> out(kRows, kCols, 3 * gap);
    Grid<uint8_t> idx(kRows, kBytes, gap + 1);
    seedBytes(a, kCols, 17);
    seedBytes(b, kCols, 101);
    auto golden = out;
    for (int r = 0; r < kRows; ++r) {
        for (int col = 0; col < kCols; ++col) {
            for (unsigned byte = 0; byte < kWordBytes; ++byte) {
                const int pos = col * kWordBytes + byte;
                const auto index = byteIndex<kM32Bytes>(r, pos);
                cell(idx, r, pos) = index;
                const unsigned offset = index & (kM32Bytes - 1);
                const auto fromA = rowBytes(a, r)[(col ^ kPartCols) * kWordBytes + offset];
                const auto fromB = rowBytes(b, r)[col * kWordBytes + offset];
                rowBytes(golden, r)[pos] = index < kM32Bytes ? fromA : fromB;
            }
        }
    }
    const auto aSave = a;
    const auto bSave = b;
    const auto idxSave = idx;
    permute_fragments(a.data(), a.rowStride(), b.data(), b.rowStride(), idx.data(), idx.rowStride(),
                      out.data(), out.rowStride());
    return checked(a.unchanged(aSave) && b.unchanged(bSave) && idx.unchanged(idxSave) && out.unchanged(golden),
                   "TPERMUTE fragments");
}

constexpr unsigned kShuffleModeCount = 4;
constexpr unsigned kShuffleLowBits = 31;

uint64_t shuffleWord(unsigned mode, unsigned segment, bool zero)
{
    return byteControl(mode, segment) | (uint64_t{zero} << (2 * kBitsPerByte));
}

int shuffleRow(int row, unsigned shift, unsigned mode, int span, int valid, bool zero)
{
    const int origin = row & ~(span - 1);
    const int lane = row - origin;
    int selected = lane;
    switch (mode) {
        case 0: selected = lane - static_cast<int>(shift); break;
        case 1: selected = lane + static_cast<int>(shift); break;
        case 2: selected = lane ^ static_cast<int>(shift); break;
        case 3: selected = static_cast<int>(shift) & (span - 1); break;
    }
    if (selected < 0 || selected >= span || origin + selected >= valid) {
        return zero ? -1 : row;
    }
    return origin + selected;
}

template <typename T, int Rows, typename Kernel>
bool checkShuffleOption(Kernel kernel, int gap, unsigned mode, unsigned segment, bool zero)
{
    constexpr int kBytes = 16;
    constexpr int kColWords = kBytes / kWordBytes;
    constexpr int kCols = kBytes / sizeof(T);
    Grid<T> data(Rows, kCols, gap);
    Grid<T> out(Rows, kCols, 2 * gap);
    Grid<uint32_t> ctrls(Rows, kColWords, 3 * gap);
    auto golden = out;
    const int span = 2 << segment;
    for (int r = 0; r < Rows; ++r) {
        for (int c = 0; c < kCols; ++c) {
            if constexpr (std::is_same_v<T, uint64_t>) {
                constexpr uint64_t kHighWord = 0x40000000000;
                cell(data, r, c) = (kHighWord * (r + 1)) | static_cast<uint64_t>(r * 13 + c + 1);
            } else {
                cell(data, r, c) = static_cast<T>(r * 13 + c + 1);
            }
        }
        for (int w = 0; w < kColWords; ++w) {
            const unsigned shift = (r * 3 + w * 5) & kShuffleLowBits;
            cell(ctrls, r, w) = shift | (1u << 7);
        }
    }
    for (int r = 0; r < Rows; ++r) {
        for (int c = 0; c < kCols; ++c) {
            const int word = c * sizeof(T) / kWordBytes;
            auto select = [&](int w) -> T {
                const unsigned shift = cell(ctrls, r, w) & kShuffleLowBits;
                const int source = shuffleRow(r, shift, mode, span, Rows, zero);
                return source < 0 ? T{} : cell(data, source, c);
            };
            if constexpr (std::is_same_v<T, uint64_t>) {
                constexpr uint64_t low = UINT32_MAX;
                cell(golden, r, c) = (select(word) & low) | (select(word + 1) & ~low);
            } else {
                cell(golden, r, c) = select(word);
            }
        }
    }
    const auto oldData = data;
    const auto oldCtrls = ctrls;
    kernel(data.data(), data.rowStride(), ctrls.data(), ctrls.rowStride(),
           shuffleWord(mode, segment, zero) | 0xa5000000ULL,
           out.data(), out.rowStride());
    return checked(data.unchanged(oldData) && ctrls.unchanged(oldCtrls) && out.unchanged(golden), "TSHUF options");
}

template <typename T, int Rows, typename Kernel>
bool checkShuffleModes(Kernel kernel, int gap, unsigned maxSegment)
{
    for (unsigned mode = 0; mode < kShuffleModeCount; ++mode) {
        for (unsigned segment = 0; segment <= maxSegment; ++segment) {
            const bool passed = checkShuffleOption<T, Rows>(kernel, gap, mode, segment, false) &&
                                checkShuffleOption<T, Rows>(kernel, gap, mode, segment, true);
            if (!passed) {
                return false;
            }
        }
    }
    return true;
}

bool checkShuffleFragment(int gap)
{
    constexpr int kCols = 4;
    constexpr int kPartCols = 2;
    constexpr int kUp = 1;
    constexpr int kSpan = 8;
    Grid<uint32_t> a(kRows, kCols, gap);
    Grid<uint32_t> controls(kRows, kCols, 2 * gap);
    Grid<uint32_t> out(kRows, kCols, 3 * gap);
    auto golden = out;
    for (int r = 0; r < kRows; ++r) {
        for (int c = 0; c < kCols; ++c) {
            cell(a, r, c) = r * 29 + c + 1;
            cell(controls, r, c) = (r + c) & 3;
        }
    }
    for (int r = 0; r < kRows; ++r) {
        for (int c = 0; c < kCols; ++c) {
            const int selected = shuffleRow(r, cell(controls, r, c), kUp, kSpan, kRows, true);
            cell(golden, r, c) = selected < 0 ? 0 : cell(a, selected, c ^ kPartCols);
        }
    }
    const auto savedA = a;
    const auto savedControls = controls;
    shuf_fragments(a.data(), a.rowStride(), controls.data(), controls.rowStride(), out.data(), out.rowStride());
    return checked(
        a.unchanged(savedA) && controls.unchanged(savedControls) && out.unchanged(golden), "TSHUF fragments");
}

bool checkInvalidShuffle(int gap)
{
    constexpr int kRows = 15;
    constexpr int kCols = 4;
    constexpr uint64_t kReserved = 1ULL << 32;
    Grid<int32_t> a(kRows, kCols, gap);
    Grid<int32_t> out(kRows, kCols, 2 * gap);
    Grid<uint32_t> controls(kRows, kCols, gap);
    const auto initial = out;
    auto run = [&](uint64_t word, std::string_view message) {
        return rejectsControl([&] {
            shuffle_m16_words(a.data(), a.rowStride(), controls.data(), controls.rowStride(), word,
                              out.data(), out.rowStride());
        }, message) && out.unchanged(initial);
    };
    return run(kReserved, "reserved TSHUF control") && run(shuffleWord(0, 4, false), "TSHUF segment exceeds CELL rows");
}

bool checkCubePadding(int gap)
{
    Grid<int8_t> input(kRows, 1, gap);
    Grid<uint8_t> indices(kRows, 1, gap);
    Grid<int8_t> limits(kRows, 1, gap);
    Grid<int8_t> zeros(kRows, 1, gap);
    Grid<int8_t> valid(kRows, 1, gap);
    // Select a valid byte, a byte from the copied Max tail and a byte from the Min tail.
    constexpr std::array<uint8_t, kRows> offsets{0, 1, 7};
    for (int r = 0; r < kRows; ++r) {
        cell(input, r, 0) = static_cast<int8_t>(42 + r);
        cell(indices, r, 0) = offsets[r];
    }
    auto saved = input;
    auto savedIndices = indices;
    cube_padding(input.data(), input.rowStride(), indices.data(), indices.rowStride(), limits.data(),
                 limits.rowStride(), zeros.data(), zeros.rowStride(), valid.data(), valid.rowStride());
    constexpr std::array<int, kRows> expected{42, INT8_MAX, INT8_MIN};
    return input.unchanged(saved) && indices.unchanged(savedIndices) && valid.unchanged(saved) &&
           limits.check(kRows, 1, [&](int r, int) { return expected[r]; }, "CUBE Max/Min") &&
           zeros.check(kRows, 1, [](int r, int) { return r == 0 ? 42 : 0; }, "CUBE Zero");
}

bool checkShuffleLayouts(int gap)
{
    return checkShuffleModes<int32_t, 15>(shuffle_m16_words, gap, 3) &&
           checkShuffleModes<float, 31>(shuffle_m32_words, gap, 4) &&
           checkShuffleOption<__half, 15>(shuffle_f16, gap, 2, 3, true) &&
           checkShuffleOption<uint8_t, 31>(shuffle_ui8, gap, 3, 2, false) &&
           checkShuffleModes<uint64_t, 31>(shuffle_ui64, gap, 4) &&
           checkShuffleFragment(gap) && checkInvalidShuffle(gap);
}

uint8_t gprLane(const std::array<uint64_t, 4>& word, int row, int col)
{
    constexpr unsigned kRows = 16;
    constexpr unsigned kPlanes = 4;
    constexpr unsigned kActiveCols = 2;
    if (col >= kActiveCols) {
        return 0;
    }
    uint8_t data = 0;
    for (unsigned bit = 0; bit < kBitsPerByte; ++bit) {
        const unsigned plane = col * kBitsPerByte + bit;
        const uint64_t source = word[plane / kPlanes];
        data |= ((source >> ((plane % kPlanes) * kRows + row)) & 1) << bit;
    }
    return data;
}

bool checkGprFragments(int gap)
{
    constexpr int kRows = 16;
    constexpr int kCols = 16;
    constexpr int kPart = 8;
    constexpr std::array<uint64_t, 4> words{0, 0x13579bdf2468ace0ULL, 0x8000000040000001ULL, 0xa521bee41982c40dULL};
    Grid<uint8_t> direct(kRows, kCols, gap);
    Grid<uint8_t> packed(kRows, kCols, 2 * gap);
    auto expected = direct;
    auto expectedPack = packed;
    for (int r = 0; r < kRows; ++r) {
        for (int c = 0; c < kCols; ++c) {
            cell(expected, r, c) = c < kPart ? 0 : gprLane(words, r, c - kPart);
            cell(expectedPack, r, c) = (c & 3) < 2 && c >= kPart ? gprLane(words, r, (c - kPart) & ~3) : 0;
        }
    }
    gpr_fragments(words[0], words[1], words[2], words[3], direct.data(), direct.rowStride(),
                  packed.data(), packed.rowStride());
    return checked(direct.unchanged(expected) && packed.unchanged(expectedPack), "TGPR2T fragments and pack");
}

bool checkPaddedGpr(int gap)
{
    constexpr std::array<uint64_t, 4> zero{};
    return checkGpr<16, 8>(zero, gap, [&](auto& out) {
               gpr_padded_m16(zero[0], zero[1], zero[2], zero[3], out.data(), out.rowStride());
           }) && checkGprFragments(gap);
}

} // namespace

int main()
{
    for (int gap : {0, kRowPadding}) {
        bool passed = checkBytePacking(gap) && checkSeparateLifetimes(gap) && checkPack(gap) &&
                      checkUnpack(gap) && checkUnpackTail(gap) &&
                      checkPermute(gap) && checkPermuteCarriers(gap) && checkPermuteFragments(gap) &&
                      checkPermuteBadIndex<kM16Bytes, 16>(permute_m16_i8, gap) &&
                      checkPermuteBadIndex<kM32Bytes, 12>(permute_m32_ui8, gap) &&
                      checkCubePadding(gap) && checkLowPrecisionPadding(gap) && checkShuffle(gap) &&
                      checkShuffleLayouts(gap) && checkGprTiles(gap) && checkPaddedGpr(gap);
        if (!passed) {
            return 1;
        }
    }
    std::cout << "PASS: TCore Cube rearrangement and GPR bit planes\n";
    return 0;
}
