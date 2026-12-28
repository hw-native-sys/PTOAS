// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "../matrix-and-tci/Grid.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "generated.cpp"

namespace {

using tcore_test::Grid;
constexpr int kRows = 2;
constexpr int kCols = 3;
constexpr int kLanes = kRows * kCols;
constexpr int kPadded = 5;
constexpr int kMemoryCols = 5;
constexpr int kBase = 2;
constexpr int kWordBytes = sizeof(uint32_t);
constexpr auto kTargets = std::to_array<int>({-1, 0, 1, 0, -1, 1});

template <typename T>
T& cell(Grid<T>& grid, int row, int col)
{
    return grid.data()[grid.rowStride() * row + col];
}

template <typename F>
void lanes(F fn)
{
    for (int row = 0; row < kRows; ++row) {
        for (int col = 0; col < kCols; ++col) {
            int lane = row * kCols + col;
            fn(row, col, lane);
        }
    }
}

template <typename F>
bool rangeRejected(F fn)
{
    try {
        fn();
    } catch (const std::invalid_argument& error) {
        std::string_view reason(error.what());
        return reason == "invalid indexed byte range" || reason == "indexed byte displacement exceeds certified range";
    }
    return false;
}

bool checkGather(bool masked, int gap)
{
    Grid<float> src(1, kMemoryCols, gap);
    Grid<float> scattered(1, kMemoryCols, gap);
    Grid<float> out(kRows, kCols, gap + 1);
    Grid<int32_t> idx(kRows, kCols, gap);
    Grid<uint8_t> mask(kRows, kCols, gap + 1);
    auto expectedOut = out;
    auto expectedScatter = scattered;
    for (int c = 0; c < kMemoryCols; ++c) {
        src.set(0, c, c - kBase);
    }
    lanes([&](int r, int c, int lane) {
        int offset = kTargets[lane];
        bool active = !masked || (lane & 1) == 0;
        idx.set(r, c, active ? offset * kWordBytes : std::numeric_limits<int32_t>::max());
        mask.set(r, c, active);
        float data = cell(src, 0, kBase + offset);
        cell(expectedOut, r, c) = active ? data : std::numeric_limits<float>::max();
        if (active) {
            cell(expectedScatter, 0, kBase + offset) = data;
        }
    });
    auto savedSrc = src;
    auto savedIdx = idx;
    auto savedMask = mask;
    if (masked) {
        bounded_mask(src.data() + kBase, src.rowStride(), scattered.data() + kBase, scattered.rowStride(),
                     idx.data(), idx.rowStride(), mask.data(), mask.rowStride(), out.data(), out.rowStride(),
                     -kWordBytes, kWordBytes);
    } else {
        bounded_plain(src.data() + kBase, src.rowStride(), idx.data(), idx.rowStride(),
                      scattered.data() + kBase, scattered.rowStride(), out.data(), out.rowStride());
    }
    return src.unchanged(savedSrc) && idx.unchanged(savedIdx) && mask.unchanged(savedMask) &&
           scattered.unchanged(expectedScatter) && out.unchanged(expectedOut);
}

bool checkZero(int gap)
{
    Grid<float> src(1, kMemoryCols, gap);
    Grid<float> out(kRows, kCols, gap);
    Grid<int32_t> idx(kRows, kCols, gap);
    Grid<uint8_t> mask(kRows, kCols, gap + 1);
    src.set(0, kBase, kLanes);
    auto expected = out;
    lanes([&](int r, int c, int lane) {
        idx.set(r, c, 0);
        bool active = lane != 0;
        mask.set(r, c, active);
        cell(expected, r, c) = active ? kLanes : std::numeric_limits<float>::lowest();
    });
    auto run = [&] {
        bounded_zero(src.data() + kBase, src.rowStride(), idx.data(), idx.rowStride(), mask.data(), mask.rowStride(),
                     out.data(), out.rowStride());
    };
    auto savedSrc = src;
    auto savedIdx = idx;
    auto savedMask = mask;
    run();
    bool matched = out.unchanged(expected) && idx.unchanged(savedIdx);
    if (!matched) {
        return false;
    }
    // A single-byte-start range [0, 0] still permits the entire 4-byte element at offset zero.
    idx.set(0, 0, kWordBytes);
    savedIdx = idx;
    return rangeRejected(run) && out.unchanged(expected) && src.unchanged(savedSrc) &&
           idx.unchanged(savedIdx) && mask.unchanged(savedMask);
}

using Reducer = uint32_t (*)(uint32_t, uint32_t);
constexpr Reducer kExch = [](uint32_t, uint32_t v) { return v; };
constexpr Reducer kAdd = [](uint32_t x, uint32_t v) { return x + v; };
constexpr Reducer kMax = [](uint32_t x, uint32_t v) { return std::max(x, v); };
constexpr Reducer kMin = [](uint32_t x, uint32_t v) { return std::min(x, v); };
constexpr Reducer kAnd = [](uint32_t x, uint32_t v) { return x & v; };
constexpr Reducer kXor = [](uint32_t x, uint32_t v) { return x ^ v; };
constexpr Reducer kInc = [](uint32_t x, uint32_t v) { return x >= v ? 0 : x + 1; };
constexpr Reducer kDec = [](uint32_t x, uint32_t v) { return x == 0 || x > v ? v : x - 1; };
constexpr Reducer kOr = [](uint32_t x, uint32_t v) { return x | v; };
constexpr Reducer kPopc = [](uint32_t x, uint32_t) { return x + 1; };

bool checkAtomics(int gap)
{
    Grid<uint32_t> mem(1, kMemoryCols, gap);
    Grid<uint32_t> vals(kRows, kCols, gap);
    Grid<uint32_t> old(kRows, kCols, gap + 1);
    Grid<int32_t> idx(kRows, kCols, gap + 1);
    auto expected = mem;
    auto expectedOld = old;
    lanes([&](int r, int c, int lane) {
        int target = kTargets[lane];
        idx.set(r, c, target * kWordBytes);
        vals.set(r, c, lane + 1);
        cell(expectedOld, r, c) = cell(mem, 0, kBase + target);
    });
    for (auto op : {kExch, kAdd, kMax, kMin, kAnd, kXor, kInc, kDec, kOr,
                    kAdd, kMax, kMin, kAnd, kXor, kInc, kDec, kOr, kPopc}) {
        lanes([&](int r, int c, int lane) {
            auto& dest = cell(expected, 0, kBase + kTargets[lane]);
            dest = op(dest, cell(vals, r, c));
        });
    }
    auto savedVals = vals;
    auto savedIdx = idx;
    auto run = [&](int64_t lo, int64_t hi) {
        bounded_atomics(mem.data() + kBase, mem.rowStride(), idx.data(), idx.rowStride(), vals.data(),
                        vals.rowStride(), old.data(), old.rowStride(), lo, hi);
    };
    run(-kWordBytes, kWordBytes);
    bool matched = old.unchanged(expectedOld) && mem.unchanged(expected);
    if (!matched) {
        return false;
    }
    return rangeRejected([&] { run(kWordBytes, -kWordBytes); }) &&
           rangeRejected([&] { run(0, kWordBytes); }) && rangeRejected([&] { run(-kWordBytes, 0); }) &&
           old.unchanged(expectedOld) && mem.unchanged(expected) && vals.unchanged(savedVals) &&
           idx.unchanged(savedIdx);
}

bool checkFragmentAtomic(int gap)
{
    Grid<uint32_t> gm(1, 1, gap);
    Grid<uint32_t> values(kRows, kCols, gap);
    Grid<uint32_t> old(kRows, kCols, gap + 1);
    Grid<int32_t> offsets(kRows, kCols, gap + 2);
    gm.set(0, 0, 9);
    auto expectedGm = gm;
    auto expectedOld = old;
    uint32_t counter = 9;
    lanes([&](int r, int c, int lane) {
        values.set(r, c, lane + 1);
        offsets.set(r, c, 0);
        cell(expectedOld, r, c) = counter;
        counter += lane + 1;
    });
    auto savedOffsets = offsets;
    auto savedValues = values;
    cell(expectedGm, 0, 0) = 2 * counter - 9;
    fragment_rmw(gm.data(), gm.rowStride(), offsets.data(), offsets.rowStride(), values.data(), values.rowStride(),
                 old.data(), old.rowStride());
    return gm.unchanged(expectedGm) && old.unchanged(expectedOld) && offsets.unchanged(savedOffsets) &&
           values.unchanged(savedValues);
}

bool checkPacked()
{
    // Each offset selects both nibbles of one byte. The disabled lanes deliberately have unaddressable offsets.
    using Bytes = std::array<uint8_t, 6>;
    using Packed = std::array<__fp4_e2m1x2, 6>;
    const Bytes original{0xf3, 0x12, 0x54, 0xa7, 0x8e, 0xc1};
    auto input = std::bit_cast<Packed>(original);
    auto output = std::bit_cast<Packed>(Bytes{0x53, 0x77, 0x77, 0x77, 0x77, 0x8b});
    auto scatter = output;
    std::array<int32_t, 4> off{2, INT32_MIN, 0, INT32_MAX};
    std::array<int32_t, 4> safe{0, 1, 2, 3};
    std::array<uint8_t, 4> basis{2, 0, 8, 0};
    using Basis = pto::Tile<pto::TileType::Vec, uint8_t, 16, 4, pto::BLayout::CubeM16, 1, 4, pto::SLayout::NoneBox>;
    using GM = pto::GlobalTensor<uint8_t, pto::Shape<1, 1, 1, 1, 4>, pto::Stride<4, 4, 4, 4, 1>>;
    GM gm(basis.data());
    Basis tile;
    TLOAD(tile, gm);
    pto::PredicateTile<Basis> mask;
    pto::TCMPS<pto::CmpMode::GT>(mask, tile, uint8_t{1});
    packed_fragments(input.data() + 1, 8, off.data(), 4, mask,
                     output.data() + 1, 8, scatter.data() + 1, 8, safe.data(), 4);
    const Bytes expected{0x53, 0xa7, 0, 0x12, 0, 0x8b};
    const Bytes masked{0x53, 0x12, 0x77, 0xa7, 0x77, 0x8b};
    return std::bit_cast<Bytes>(input) == original && std::bit_cast<Bytes>(output) == expected &&
           std::bit_cast<Bytes>(scatter) == masked;
}

bool checkLeaOffsets(int gap)
{
    constexpr int kMemoryCols = 9;
    constexpr int kBaseCol = 4;
    constexpr auto kElements = std::to_array<int>({-4, 2, 0, 4, -1, 1});
    Grid<float> src(1, kMemoryCols, gap);
    Grid<float> dst(1, kMemoryCols, 2 * gap);
    Grid<float> gathered(kRows, kCols, gap + 1);
    Grid<int32_t> indices(kRows, kCols, gap + 2);
    for (int col = 0; col < kMemoryCols; ++col) {
        src.set(0, col, col * col - kBaseCol);
    }
    auto expectedGm = dst;
    auto expectedGather = gathered;
    lanes([&](int r, int c, int lane) {
        const int index = kElements[lane];
        indices.set(r, c, index);
        const float value = cell(src, 0, kBaseCol + index);
        cell(expectedGather, r, c) = value;
        cell(expectedGm, 0, kBaseCol + index) = value;
    });
    const auto original = src;
    const auto offsets = indices;
    lea_gm_indexed(src.data() + kBaseCol, src.rowStride(), indices.data(), indices.rowStride(),
                   dst.data() + kBaseCol, dst.rowStride(), gathered.data(), gathered.rowStride());
    return src.unchanged(original) && dst.unchanged(expectedGm) && gathered.unchanged(expectedGather) &&
           indices.unchanged(offsets);
}

template <typename I, typename Kernel>
bool checkOneSidedRange(Kernel kernel, int gap, int direction, bool overflow)
{
    constexpr int kMemCols = 7;
    constexpr int kOrigin = 3;
    constexpr uint64_t kWideOffset = (uint64_t{1} << 32) + kWordBytes;
    Grid<float> input(1, kMemCols, gap);
    Grid<float> destination(1, kMemCols, 2 * gap);
    Grid<float> result(kRows, kCols, 3 * gap);
    Grid<I> index(kRows, kCols, gap);
    const auto initialResult = result;
    const auto initialDestination = destination;
    auto expectedOutput = result;
    auto expectedDestination = destination;
    for (int c = 0; c < kMemCols; ++c) {
        input.set(0, c, 31 - 11 * c);
    }
    lanes([&](int r, int c, int lane) {
        const int offset = direction * (1 + (lane & 1));
        cell(index, r, c) = static_cast<I>(offset * kWordBytes);
        const float data = cell(input, 0, kOrigin + offset);
        cell(expectedOutput, r, c) = data;
        cell(expectedDestination, 0, kOrigin + offset) = data;
    });
    const auto savedInput = input;
    const auto savedIndex = index;
    auto run = [&] {
        kernel(input.data() + kOrigin, input.rowStride(), index.data(), index.rowStride(),
               destination.data() + kOrigin, destination.rowStride(), result.data(), result.rowStride());
    };
    run();
    const bool passed = result.unchanged(expectedOutput) && destination.unchanged(expectedDestination) &&
                        input.unchanged(savedInput) && index.unchanged(savedIndex);
    if (!passed || !overflow) {
        return passed;
    }
    cell(index, kRows - 1, kCols - 1) = static_cast<I>(kWideOffset);
    const auto overflowIndex = index;
    destination = initialDestination;
    result = initialResult;
    return rangeRejected(run) && input.unchanged(savedInput) && index.unchanged(overflowIndex) &&
           destination.unchanged(initialDestination) && result.unchanged(initialResult);
}

bool checkActiveOutOfRange(int gap)
{
    Grid<float> src(1, kMemoryCols, gap);
    Grid<float> dst(1, kMemoryCols, 2 * gap);
    Grid<float> out(kRows, kCols, gap);
    Grid<float> payload(kRows, kCols, 3 * gap);
    Grid<int32_t> indices(kRows, kCols, gap);
    Grid<uint8_t> mask(kRows, kCols, 2 * gap);
    src.set(0, kBase, -3);
    lanes([&](int r, int c, int lane) {
        indices.set(r, c, 0);
        mask.set(r, c, 1);
        payload.set(r, c, 1 + lane);
    });
    indices.set(kRows - 1, kCols - 1, 2 * kWordBytes);
    const auto original = src;
    const auto oldDst = dst;
    const auto oldOut = out;
    const auto oldValues = payload;
    const auto oldIndices = indices;
    const auto oldMask = mask;
    const bool gatherRejected = rangeRejected([&] {
        bounded_mask(src.data() + kBase, src.rowStride(), dst.data() + kBase, dst.rowStride(),
                     indices.data(), indices.rowStride(), mask.data(), mask.rowStride(), out.data(), out.rowStride(),
                     -kWordBytes, kWordBytes);
    });
    const bool scatterRejected = rangeRejected([&] {
        bounded_scatter_only(payload.data(), payload.rowStride(), indices.data(), indices.rowStride(),
                             mask.data(), mask.rowStride(), dst.data() + kBase, dst.rowStride(),
                             -kWordBytes, kWordBytes);
    });
    return gatherRejected && scatterRejected && src.unchanged(original) && dst.unchanged(oldDst) &&
           out.unchanged(oldOut) && payload.unchanged(oldValues) && indices.unchanged(oldIndices) &&
           mask.unchanged(oldMask);
}

bool checkFiniteExtremaKernel(auto kernel)
{
    using Bytes = std::array<uint8_t, 2>;
    const Bytes payload{0x12, 0x34};
    auto scale = std::bit_cast<std::array<__fp8_e8m0, 2>>(payload);
    auto pair = std::bit_cast<std::array<__fp4_e2m1x2, 2>>(payload);
    auto out = scale;
    auto packed = pair;
    int32_t offsets[] = {0, 1};
    uint8_t active[] = {0, 1};
    // Observe the inactive byte, then the second source's physical CELL tail.
    uint8_t select[] = {0, 6};
    auto gather = [&] {
        kernel(scale.data(), 2, pair.data(), 4, offsets, 2, active, 2, select, 2,
               out.data(), 2, packed.data(), 4);
    };
    gather();
    if (std::bit_cast<Bytes>(out) != Bytes{0, 0} || std::bit_cast<Bytes>(packed) != Bytes{0x77, 0xff}) {
        return false;
    }
    select[0] = 1;
    select[1] = 5;
    gather();
    const Bytes expected{payload[1], payload[1]};
    return std::bit_cast<Bytes>(out) == expected && std::bit_cast<Bytes>(packed) == expected;
}

bool checkFiniteExtrema()
{
    return checkFiniteExtremaKernel(gather_finite_extrema) && checkFiniteExtremaKernel(gather_fragment_extrema);
}

bool checkGatherCellTails()
{
    uint8_t src[] = {7, 19};
    int32_t offsets[] = {0, 1};
    uint8_t active[] = {1, 1};
    // The last two bytes of each M32 CELL are outside the 1x2 payload.
    uint8_t select[] = {2, 7};
    uint8_t out[] = {11, 12, 13};
    gather_cell_tails(src, 2, offsets, 2, active, 2, select, 2, out, 3);
    return out[0] == 0 && out[1] == UINT8_MAX && out[2] == 13;
}

bool checkOneSidedRanges(int gap)
{
    auto halfDynamic = [](float* src, int sa, uint32_t* idx, int si, float* dst, int sd, float* out, int so) {
        bounded_positive_u32(src, sa, idx, si, dst, sd, out, so, 2 * kWordBytes);
    };
    return checkOneSidedRange<int64_t>(bounded_negative, gap, -1, false) &&
           checkOneSidedRange<uint32_t>(halfDynamic, gap, 1, false) &&
           checkOneSidedRange<uint64_t>(bounded_positive_u64, gap, 1, true) && checkActiveOutOfRange(gap);
}

} // namespace

int main()
{
    for (int gap : {0, kPadded}) {
        bool gather = checkFiniteExtrema() && checkGatherCellTails() && checkGather(false, gap) &&
                      checkGather(true, gap);
        bool ranges = checkZero(gap) && checkAtomics(gap);
        bool passed = gather && ranges && checkPacked() && checkFragmentAtomic(gap) && checkLeaOffsets(gap) &&
                      checkOneSidedRanges(gap);
        if (!passed) {
            std::cerr << "TCore indexed byte range mismatch with stride gap " << gap << '\n';
            return 1;
        }
    }
    std::cout << "TCore indexed byte ranges passed\n";
    return 0;
}
