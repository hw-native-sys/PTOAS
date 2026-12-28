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
#include <cstdint>
#include <iostream>
#include <string_view>

namespace {

using tcore_test::Grid;

constexpr int kPeCount = 4;
constexpr int kCubeRows = 32;
constexpr int kCubeCols = 4;
constexpr int kShardRows = 16;
constexpr int kWeightChannels = 3;
constexpr int kGroupRows = kPeCount * kShardRows;
constexpr int kPaddedChannels = 8;
constexpr int kUnitsPerCube = 4;
constexpr int kStaticSubviewPe = 1;
constexpr int kGap = 7;

using CoreTiles = std::array<Grid<float>, kPeCount>;

float& cell(Grid<float>& tile, int row, int col)
{
    return tile.data()[row * tile.rowStride() + col];
}

CoreTiles grids(int rows, int cols, int gap)
{
    return {Grid<float>(rows, cols, gap), Grid<float>(rows, cols, gap),
            Grid<float>(rows, cols, gap), Grid<float>(rows, cols, gap)};
}

bool matchCore(const CoreTiles& actual, const CoreTiles& expected, std::string_view name)
{
    for (int pe = 0; pe < kPeCount; ++pe) {
        if (!actual[pe].unchanged(expected[pe])) {
            std::cerr << name << " mismatch on PE " << pe << '\n';
            return false;
        }
    }
    return true;
}

CoreTiles makeCubeInputs(int gap)
{
    auto input = grids(kCubeRows, kCubeCols, gap);
    for (int pe = 0; pe < kPeCount; ++pe) {
        for (int row = 0; row < kCubeRows; ++row) {
            for (int col = 0; col < kCubeCols; ++col) {
                cell(input[pe], row, col) = static_cast<float>((pe * kCubeRows + row) * kCubeCols + col);
            }
        }
    }
    return input;
}

void copyCube(Grid<float>& dst, Grid<float>& src)
{
    for (int row = 0; row < kCubeRows; ++row) {
        for (int col = 0; col < kCubeCols; ++col) {
            cell(dst, row, col) = cell(src, row, col);
        }
    }
}

bool checkWordTransfers(int gap)
{
    constexpr int kCols = 2;
    auto make = [=] { return Grid<uint64_t>(kCubeRows, kCols, gap); };
    std::array input{make(), make(), make(), make()};
    auto broadcast = input;
    auto unchanged = input;
    auto doubled = input;
    auto expected = input;
    for (int pe = 0; pe < kPeCount; ++pe) {
        for (int row = 0; row < kCubeRows; ++row) {
            for (int col = 0; col < kCols; ++col) {
                const auto value = (uint64_t{1} << 32) - 1 - ((pe * kCubeRows + row) * kCols + col);
                int at = row * input[pe].rowStride() + col;
                input[pe].data()[at] = value;
                expected[pe].data()[at] = value * 2;
            }
        }
    }
    // Mask 4 replaces only PE1 with the value published by PE0.
    expected[1] = expected[0];
    const auto original = input;
    ptoas_tcore::cpu::runCore([&] {
        const auto pe = pto::get_thread_idx();
        const int stride = input[pe].rowStride();
        shared_unpack(input[pe].data(), stride, broadcast[pe].data(), stride);
        masked_word_writes(input[pe].data(), stride, unchanged[pe].data(), stride, doubled[pe].data(), stride);
    });
    for (int pe = 0; pe < kPeCount; ++pe) {
        if (!input[pe].unchanged(original[pe]) || !broadcast[pe].unchanged(original[0]) ||
            !unchanged[pe].unchanged(original[pe]) || !doubled[pe].unchanged(expected[pe])) {
            std::cerr << "Shared 64-bit word transfer mismatch on PE " << pe << '\n';
            return false;
        }
    }
    return true;
}

bool checkWholeMove(int gap)
{
    auto input = makeCubeInputs(gap);
    const auto oldInput = input;
    auto output = grids(kCubeRows, kCubeCols, gap);
    auto golden = output;
    for (auto& tile : golden) {
        copyCube(tile, input.front());
    }
    ptoas_tcore::cpu::runCore([&] {
        auto pe = pto::get_thread_idx();
        shared_nd_whole(input[pe].data(), input[pe].rowStride(), output[pe].data(), output[pe].rowStride());
    });
    return matchCore(output, golden, "whole Shared ND") && matchCore(input, oldInput, "whole Shared ND inputs");
}

bool checkAssembly(int gap)
{
    auto input = makeCubeInputs(gap);
    const auto oldInput = input;
    auto dynamic = grids(kCubeRows, kCubeCols, gap);
    auto fixed = grids(kCubeRows, kCubeCols, gap);
    auto origin = grids(kCubeRows, kCubeCols, gap);
    auto masked = grids(kCubeRows, kCubeCols, gap);
    auto mixed = masked;
    auto expectedMasked = masked;
    for (auto& dst : expectedMasked) {
        copyCube(dst, input[1]);
    }
    auto expectedDynamic = dynamic;
    auto expectedFixed = fixed;
    auto expectedOrigin = origin;
    for (int pe = 0; pe < kPeCount; ++pe) {
        copyCube(expectedDynamic[pe], input[(pe + 1) % kPeCount]);
        copyCube(expectedFixed[pe], input[kStaticSubviewPe]);
        copyCube(expectedOrigin[pe], input.front());
    }
    ptoas_tcore::cpu::runCore([&] {
        auto pe = pto::get_thread_idx();
        uint64_t base = ((pe + 1) % kPeCount) * kUnitsPerCube;
        shared_mixed_parts(input[pe].data(), input[pe].rowStride(), mixed[pe].data(), mixed[pe].rowStride(),
                           pe * kUnitsPerCube);
        shared_masked_parts(input[pe].data(), input[pe].rowStride(), masked[pe].data(), masked[pe].rowStride());
        shared_nd_assembly(input[pe].data(), input[pe].rowStride(), base, dynamic[pe].data(),
                           dynamic[pe].rowStride(), fixed[pe].data(), fixed[pe].rowStride(),
                           origin[pe].data(), origin[pe].rowStride());
    });
    return matchCore(mixed, expectedMasked, "mixed dynamic and Core4 writer offsets") &&
           matchCore(masked, expectedMasked, "two active Shared producers") &&
           matchCore(dynamic, expectedDynamic, "dynamic Shared ND subview") &&
           matchCore(fixed, expectedFixed, "static Shared ND subview") &&
           matchCore(origin, expectedOrigin, "zero-offset Shared ND subview") &&
           matchCore(input, oldInput, "Shared ND assembly inputs");
}


Grid<float> panel(int gap, int seed)
{
    Grid<float> values(kGroupRows, kPaddedChannels, gap);
    constexpr int kPeriod = 13;
    for (int row = 0; row < kGroupRows; ++row) {
        for (int col = 0; col < kPaddedChannels; ++col) {
            cell(values, row, col) = col < kWeightChannels ? float((row + col + seed) % kPeriod - 6) : 0;
        }
    }
    return values;
}

using Weights = std::array<float, kPaddedChannels * kWeightChannels>;

CoreTiles expectedPipeline(const CoreTiles& output, Grid<float>& input, const Weights& weights)
{
    auto expected = output;
    for (int pe = 0; pe < kPeCount; ++pe) {
        for (int row = 0; row < kShardRows; ++row) {
            for (int col = 0; col < kPaddedChannels; ++col) {
                float sum = 0;
                for (int k = 0; k < kWeightChannels; ++k) {
                    sum += cell(input, pe * kShardRows + row, k) * weights[col * kWeightChannels + k];
                }
                cell(expected[pe], row, col) = sum;
            }
        }
    }
    return expected;
}

bool checkPipeline(int gap)
{
    auto input = panel(gap, 0);
    auto nextInput = panel(gap + 1, 5);
    const auto savedInput = input;
    const auto savedNext = nextInput;
    Weights weights{};
    Weights nextWeights{};
    constexpr int kFirstPeriod = 7;
    constexpr int kNextPeriod = 5;
    for (int i = 0; i < kPaddedChannels * kWeightChannels; ++i) {
        weights[i] = float(i % kFirstPeriod - 3);
        nextWeights[i] = float(2 - i % kNextPeriod);
    }
    const auto savedWeights = weights;
    const auto savedNextWeights = nextWeights;
    auto output = grids(kShardRows, kPaddedChannels, gap + 2);
    auto nextOutput = grids(kShardRows, kPaddedChannels, gap + 3);
    auto repeated = nextOutput;
    auto nextRepeated = output;
    const auto expected = expectedPipeline(output, input, weights);
    const auto nextExpected = expectedPipeline(nextOutput, nextInput, nextWeights);
    const auto params = pto::make_weight_tload_params(kWeightChannels, kPaddedChannels, 1, 1);
    ptoas_tcore::cpu::runCore([&] {
        auto pe = pto::get_thread_idx();
        shared_pipeline(input.data(), input.rowStride(), nextInput.data(), nextInput.rowStride(),
                        weights.data(), nextWeights.data(), params.shape_word, params.start_word,
                        output[pe].data(), output[pe].rowStride(), nextOutput[pe].data(), nextOutput[pe].rowStride());
        shared_pipeline(nextInput.data(), nextInput.rowStride(), input.data(), input.rowStride(),
                        nextWeights.data(), weights.data(), params.shape_word, params.start_word,
                        repeated[pe].data(), repeated[pe].rowStride(), nextRepeated[pe].data(),
                        nextRepeated[pe].rowStride());
    });
    return matchCore(output, expected, "first load and weight generation") &&
           matchCore(nextOutput, nextExpected, "second load and weight generation") &&
           matchCore(repeated, nextExpected, "repeated first generation") &&
           matchCore(nextRepeated, expected, "repeated second generation") &&
           input.unchanged(savedInput) && nextInput.unchanged(savedNext) &&
           weights == savedWeights && nextWeights == savedNextWeights;
}

bool checkRowMajorAssembly(int gap)
{
    constexpr int kPartRows = 4;
    constexpr int kCols = 8;
    constexpr std::array<int, kPeCount> kSourceAtCell{1, 3, 0, 2};
    constexpr int kFirstReadCell = 3;
    constexpr int kLastReadCell = 2;
    auto input = grids(2 * kPartRows, kCols, gap);
    auto full = grids(kPeCount * kPartRows, kCols, gap + gap);
    auto result = grids(2 * kPartRows, kCols, gap + 1);
    for (int pe = 0; pe < kPeCount; ++pe) {
        for (int row = 0; row < kPartRows; ++row) {
            for (int col = 0; col < kCols; ++col) {
                input[pe].set(row, col, -((pe * kPartRows + row) * kCols + col + 1));
            }
        }
    }
    const auto original = input;
    auto wantFull = full;
    auto wantResult = result;
    for (int row = 0; row < kPartRows; ++row) {
        for (int col = 0; col < kCols; ++col) {
            for (int frag = 0; frag < kPeCount; ++frag) {
                const float value = cell(input[kSourceAtCell[frag]], row, col);
                for (auto& dst : wantFull) {
                    cell(dst, frag * kPartRows + row, col) = value;
                }
            }
            for (auto& dst : wantResult) {
                cell(dst, row, col) = cell(input[kSourceAtCell[kFirstReadCell]], row, col);
                cell(dst, kPartRows + row, col) = cell(input[kSourceAtCell[kLastReadCell]], row, col);
            }
        }
    }
    ptoas_tcore::cpu::runCore([&] {
        auto pe = pto::get_thread_idx();
        shared_rowmajor_moves(input[pe].data(), input[pe].rowStride(), full[pe].data(), full[pe].rowStride(),
                              result[pe].data(), result[pe].rowStride());
    });
    return matchCore(full, wantFull, "RowMajor Shared writer") &&
           matchCore(result, wantResult, "RowMajor Local writer and zero-mask move") &&
           matchCore(input, original, "RowMajor Shared writer inputs");
}

template <bool Core4, typename Kernel>
bool checkStages(Kernel kernel, int gap)
{
    constexpr int kStageCount = 4;
    constexpr int kPeers = Core4 ? kPeCount : 1;
    constexpr int kRows = kStageCount * kPeers * kCubeRows;
    auto a = makeCubeInputs(gap);
    auto b = makeCubeInputs(2 * gap);
    auto c = makeCubeInputs(3 * gap);
    auto d = makeCubeInputs(4 * gap);
    for (int pe = 0; pe < kPeCount; ++pe) {
        for (int r = 0; r < kCubeRows; ++r) {
            for (int n = 0; n < kCubeCols; ++n) {
                cell(b[pe], r, n) = 101 - 3 * cell(a[pe], r, n);
                cell(c[pe], r, n) = 1007 + 7 * cell(a[pe], r, n);
                cell(d[pe], r, n) = 2003 - 5 * cell(a[pe], r, n);
            }
        }
    }
    const auto initialA = a;
    const auto initialB = b;
    const auto initialC = c;
    const auto initialD = d;
    auto out = grids(kRows, kCubeCols, 4 * gap);
    auto expected = out;
    CoreTiles* stages[] = {&a, &b, &c, &d};
    for (int stage = 0; stage < kStageCount; ++stage) {
        for (int pe = 0; pe < kPeers; ++pe) {
            for (int r = 0; r < kCubeRows; ++r) {
                for (int n = 0; n < kCubeCols; ++n) {
                    const int row = (stage * kPeers + pe) * kCubeRows + r;
                    cell(expected.front(), row, n) = cell((*stages[stage])[pe], r, n);
                }
            }
        }
    }
    ptoas_tcore::cpu::runCore([&] {
        const auto pe = pto::get_thread_idx();
        kernel(a[pe].data(), a[pe].rowStride(), b[pe].data(), b[pe].rowStride(), c[pe].data(), c[pe].rowStride(),
               d[pe].data(), d[pe].rowStride(), out[pe].data(), out[pe].rowStride());
    });
    return matchCore(out, expected, "Shared writer stages") && matchCore(a, initialA, "stage A input") &&
           matchCore(b, initialB, "stage B input") && matchCore(c, initialC, "stage C input") &&
           matchCore(d, initialD, "stage D input");
}

} // namespace

int main()
{
    for (int gap : {0, kGap}) {
        bool passed = checkWordTransfers(gap) && checkWholeMove(gap) &&
                       checkAssembly(gap) && checkStages<true>(core4_multistage, gap) &&
                      checkStages<false>(shared_writer_stages, gap) && checkPipeline(gap) && checkRowMajorAssembly(gap);
        if (!passed) {
            return 1;
        }
    }
    std::cout << "PASS: TCore Core4 Shared assembly, ND moves and two matrix generations\n";
    return 0;
}
