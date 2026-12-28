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
#include <type_traits>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string_view>

namespace {

using tcore_test::Grid;

constexpr int kPEs = 4;
constexpr int kRows = 32;
constexpr int kCols = 4;
constexpr int kGap = 7;
constexpr unsigned kPeerMask = 14;
constexpr unsigned kExtractMask = 12;
constexpr unsigned kPartMask = 1;
constexpr unsigned kPe0Mask = 8;

using PerPe = std::array<Grid<float>, kPEs>;

template <typename T>
std::array<Grid<T>, kPEs> peerGrids(int rows, int cols, int gap)
{
    return {Grid<T>(rows, cols, gap), Grid<T>(rows, cols, gap),
            Grid<T>(rows, cols, gap), Grid<T>(rows, cols, gap)};
}

PerPe grids(int gap)
{
    return peerGrids<float>(kRows, kCols, gap);
}

float& cell(Grid<float>& tile, int row, int col)
{
    return tile.data()[row * tile.rowStride() + col];
}

template <typename T>
bool matches(const std::array<Grid<T>, kPEs>& actual, const std::array<Grid<T>, kPEs>& golden, std::string_view name)
{
    for (int pe = 0; pe < kPEs; ++pe) {
        if (!actual[pe].unchanged(golden[pe])) {
            std::cerr << name << " mismatch on PE " << pe << '\n';
            return false;
        }
    }
    return true;
}

PerPe makeInput(int gap)
{
    auto input = grids(gap);
    for (int pe = 0; pe < kPEs; ++pe) {
        for (int row = 0; row < kRows; ++row) {
            for (int col = 0; col < kCols; ++col) {
                cell(input[pe], row, col) = static_cast<float>((pe * kRows + row) * kCols + col);
            }
        }
    }
    return input;
}

bool checkPeer(int gap)
{
    auto input = makeInput(gap);
    const auto oldInput = input;
    auto output = grids(gap);
    auto golden = output;
    for (int pe = 0; pe < kPEs; ++pe) {
        int source = (kPeerMask & (kPe0Mask >> pe)) ? (pe + 1) % kPEs : pe;
        for (int row = 0; row < kRows; ++row) {
            for (int col = 0; col < kCols; ++col) {
                cell(golden[pe], row, col) = cell(input[source], row, col);
            }
        }
    }
    ptoas_tcore::cpu::runCore([&] {
        auto pe = pto::get_thread_idx();
        uint64_t peer = (pe + 1) % kPEs;
        collective_peer(input[pe].data(), input[pe].rowStride(), peer, output[pe].data(), output[pe].rowStride());
    });
    return matches(output, golden, "GMOV") && matches(input, oldInput, "GMOV inputs");
}

void sharedGolden(PerPe& input, PerPe& broadcast, PerPe& extract, PerPe& part)
{
    for (int pe = 0; pe < kPEs; ++pe) {
        unsigned bit = kPe0Mask >> pe;
        for (int row = 0; row < kRows; ++row) {
            for (int col = 0; col < kCols; ++col) {
                float published = cell(input[0], row, col);
                cell(broadcast[pe], row, col) = published;
                cell(extract[pe], row, col) = bit & kExtractMask ? published : cell(input[pe], row, col);
                if (bit & kPartMask) {
                    cell(part[pe], row, col) = published;
                }
            }
        }
    }
}

bool checkShared(int gap)
{
    auto input = makeInput(gap);
    const auto oldInput = input;
    auto broadcast = grids(gap);
    auto extract = grids(gap);
    auto part = grids(gap);
    auto goldenBroadcast = broadcast;
    auto goldenExtract = extract;
    auto goldenPart = part;
    sharedGolden(input, goldenBroadcast, goldenExtract, goldenPart);
    ptoas_tcore::cpu::runCore([&] {
        auto pe = pto::get_thread_idx();
        collective_shared(input[pe].data(), input[pe].rowStride(), broadcast[pe].data(), broadcast[pe].rowStride(),
                          extract[pe].data(), extract[pe].rowStride(), part[pe].data(), part[pe].rowStride());
    });
    return matches(broadcast, goldenBroadcast, "Shared broadcast") &&
           matches(extract, goldenExtract, "Shared extract") && matches(part, goldenPart, "masked TSTORE") &&
           matches(input, oldInput, "Shared inputs");
}

bool checkFragments(int gap)
{
    const auto source = makeInput(gap);
    auto input = source;
    auto output = grids(gap);
    auto expected = output;
    constexpr int kPartRows = kRows / kPEs;
    for (int pe = 0; pe < kPEs; ++pe) {
        for (int r = 0; r < kPartRows; ++r) {
            for (int c = 0; c < kCols; ++c) {
                cell(expected[pe], r, c) = cell(input[pe], pe * kPartRows + r, c);
            }
        }
    }
    ptoas_tcore::cpu::runCore([&] {
        auto pe = pto::get_thread_idx();
        shared_fragments(input[pe].data(), input[pe].rowStride(), pe, output[pe].data(), output[pe].rowStride());
    });
    return matches(input, source, "Shared fragment inputs") && matches(output, expected, "Shared fragment outputs");
}

template <typename T>
int peerValue(int pe, int row, int col, int cols)
{
    constexpr int kTernaryValues = 3;
    if constexpr (std::is_same_v<T, __fp4_e2m1x2>) {
        return (pe + col + (pe >> 1) * row) % kTernaryValues - 1;
    }
    return -((pe + row * kPEs) * cols + col + 1);
}

template <typename T>
void setPeerValue(Grid<T>& grid, int row, int col, int value)
{
    if constexpr (std::is_same_v<T, double>) {
        constexpr double kLowWordIncrement = 0x1p-30;
        grid.data()[row * grid.rowStride() + col] = static_cast<double>(value) + kLowWordIncrement;
    } else {
        grid.set(row, col, value);
    }
}

template <typename T, typename Kernel>
bool checkPeerLayout(int gap, Kernel kernel, bool exchange, std::string_view label)
{
    constexpr int kTileRows = 4;
    constexpr int kTileCols = 8;
    auto input = peerGrids<T>(kTileRows, kTileCols, gap);
    auto output = peerGrids<T>(kTileRows, kTileCols, gap + gap);
    auto golden = output;
    for (int pe = 0; pe < kPEs; ++pe) {
        const int expectedPeer = exchange ? (pe + 1) % kPEs : pe;
        for (int row = 0; row < kTileRows; ++row) {
            for (int col = 0; col < kTileCols; ++col) {
                setPeerValue(input[pe], row, col, peerValue<T>(pe, row, col, kTileCols));
                setPeerValue(golden[pe], row, col, peerValue<T>(expectedPeer, row, col, kTileCols));
            }
        }
    }
    const auto original = input;
    ptoas_tcore::cpu::runCore([&] {
        const auto pe = pto::get_thread_idx();
        kernel(input[pe].data(), input[pe].rowStride(), (pe + 1) % kPEs, output[pe].data(), output[pe].rowStride());
    });
    return matches(output, golden, label) && matches(input, original, "GMOV inputs");
}

bool checkPeerViews(int gap)
{
    constexpr int kParentRows = 8;
    constexpr int kPartRows = 4;
    constexpr int kPartCols = 8;
    auto input = peerGrids<int32_t>(kParentRows, kPartCols, gap);
    auto output = peerGrids<float>(kPartRows, kPartCols, gap + gap);
    auto golden = output;
    for (int pe = 0; pe < kPEs; ++pe) {
        for (int row = 0; row < kParentRows; ++row) {
            for (int col = 0; col < kPartCols; ++col) {
                const float value = peerValue<float>(pe, row, col, kPartCols);
                input[pe].set(row, col, std::bit_cast<int32_t>(value));
            }
        }
        for (int row = 0; row < kPartRows; ++row) {
            for (int col = 0; col < kPartCols; ++col) {
                golden[pe].set(row, col, peerValue<float>((pe + 1) % kPEs, row + kPartRows, col, kPartCols));
            }
        }
    }
    const auto original = input;
    ptoas_tcore::cpu::runCore([&] {
        const auto pe = pto::get_thread_idx();
        peer_fragment(input[pe].data(), input[pe].rowStride(), (pe + 1) % kPEs, output[pe].data(),
                      output[pe].rowStride());
    });
    return matches(output, golden, "GMOV reinterpret and writer views") && matches(input, original, "GMOV view inputs");
}

bool checkPeerVariants(int gap)
{
    return checkPeerLayout<float>(gap, peer_row, true, "GMOV RowMajor") &&
           checkPeerLayout<__half>(gap, peer_m16, true, "GMOV F16 M16") &&
           checkPeerLayout<double>(gap, peer_f64, true, "GMOV F64") &&
           checkPeerLayout<__fp4_e2m1x2>(gap, peer_packed, true, "GMOV packed FP4") &&
           checkPeerLayout<float>(gap, peer_zero, false, "GMOV zero mask") && checkPeerViews(gap);
}

} // namespace

int main()
{
    for (int gap : {0, kGap}) {
        bool passed = checkPeer(gap) && checkPeerVariants(gap) && checkShared(gap) && checkFragments(gap);
        if (!passed) {
            return 1;
        }
    }
    std::cout << "PASS: TCore Core4 peer moves, Shared generations and masked stores\n";
    return 0;
}
