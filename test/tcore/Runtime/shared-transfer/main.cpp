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
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using tcore_test::Grid;
constexpr int kPEs = 4;
constexpr int kRows = 3;
constexpr int kCols = 5;
constexpr int kPitchGap = 7;

template <typename T>
std::vector<Grid<T>> grids(int rows, int cols, int gap, int count = kPEs)
{
    return std::vector<Grid<T>>(count, Grid<T>(rows, cols, gap));
}

template <typename T>
bool equal(const std::vector<Grid<T>>& actual, const std::vector<Grid<T>>& expected)
{
    return std::equal(actual.begin(), actual.end(), expected.begin(),
                      [](const Grid<T>& a, const Grid<T>& b) { return a.unchanged(b); });
}

bool sharedStores(int gap)
{
    auto src = grids<unsigned>(kRows, kCols, gap);
    auto all = grids<unsigned>(kRows, kCols, gap + 1);
    auto part = all;
    auto wantAll = all;
    auto wantPart = part;
    constexpr int kDistinguishPE = 32;
    for (int pe = 0; pe < kPEs; ++pe) {
        for (int r = 0; r < kRows; ++r) {
            for (int c = 0; c < kCols; ++c) {
                int value = r * kCols + c;
                src[pe].set(r, c, value + pe * kDistinguishPE);
                wantAll[pe].set(r, c, value);
                if (pe < 2) {
                    wantPart[pe].set(r, c, value);
                }
            }
        }
    }
    auto original = src;
    ptoas_tcore::cpu::runCore([&] {
        auto pe = pto::get_thread_idx();
        shared_stores(src[pe].data(), src[pe].rowStride(), all[pe].data(), all[pe].rowStride(),
                      part[pe].data(), part[pe].rowStride());
    });
    return equal(src, original) && equal(all, wantAll) && equal(part, wantPart);
}

template <typename Kernel>
bool sharedAlternatingProducers(int gap, Kernel kernel)
{
    constexpr int cols = 8;
    constexpr int firstProducer = 1;
    constexpr int lastProducer = kPEs - 1;
    auto src = grids<unsigned>(kPEs, cols, gap);
    auto all = grids<unsigned>(kPEs, cols, gap + 1);
    auto part = all;
    auto wantAll = all;
    auto wantPart = part;
    for (int pe = 0; pe < kPEs; ++pe) {
        for (int row = 0; row < kPEs; ++row) {
            for (int col = 0; col < cols; ++col) {
                src[pe].set(row, col, (pe * kPEs + row) * cols + col);
                wantAll[pe].set(row, col, (lastProducer * kPEs + row) * cols + col);
                wantPart[pe].set(row, col, (firstProducer * kPEs + row) * cols + col);
            }
        }
    }
    auto original = src;
    ptoas_tcore::cpu::runCore([&] {
        auto pe = pto::get_thread_idx();
        kernel(src[pe].data(), src[pe].rowStride(), part[pe].data(), part[pe].rowStride(),
               all[pe].data(), all[pe].rowStride());
    });
    return equal(src, original) && equal(all, wantAll) && equal(part, wantPart);
}

bool weights(int gap)
{
    constexpr int ci = 3;
    constexpr int co = 4;
    constexpr int kw = 2;
    constexpr int c0 = 8;
    Grid<float> ohwi(co, kw * ci, 0);
    Grid<float> oihw = ohwi;
    auto first = grids<float>(co, kw * c0, gap);
    auto second = first;
    auto expected = first;
    for (int n = 0; n < co; ++n) {
        for (int w = 0; w < kw; ++w) {
            for (int c = 0; c < c0; ++c) {
                int value = 0;
                if (c < ci) {
                    value = (n * kw + w) * ci + c + 1;
                    ohwi.set(n, w * ci + c, value);
                    oihw.set(n, c * kw + w, value);
                }
                for (auto& grid : expected) {
                    grid.set(n, w * c0 + c, value);
                }
            }
        }
    }
    auto originalA = ohwi;
    auto originalB = oihw;
    auto params = pto::make_weight_tload_params(ci, co, 1, kw);
    ptoas_tcore::cpu::runCore([&] {
        auto pe = pto::get_thread_idx();
        load_weights(ohwi.data(), oihw.data(), params.shape_word,
                     params.start_word, first[pe].data(), first[pe].rowStride(),
                     second[pe].data(), second[pe].rowStride());
    });
    return equal(first, expected) && equal(second, expected) &&
           ohwi.unchanged(originalA) && oihw.unchanged(originalB);
}
bool weightSubwindows(int gap)
{
    constexpr int rows = 2;
    constexpr int ci = 12;
    constexpr int spatial = 3;
    constexpr int firstK = 8;
    constexpr int paddedCi = 16;
    constexpr int ohwiLength = 56;
    constexpr int oihwLength = 70;
    Grid<float> ohwi(1, ohwiLength, 0);
    Grid<float> oihw(1, oihwLength, 0);
    auto first = grids<float>(rows, paddedCi, gap);
    auto second = grids<float>(rows, paddedCi, gap + 1);
    auto expectedA = first;
    auto expectedB = second;
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < paddedCi; ++col) {
            int k = firstK + col;
            int channel = k % paddedCi;
            int value = 0;
            if (channel < ci) {
                int position = k / paddedCi;
                int base = row * ci * spatial;
                value = base + k + 1;
                ohwi.set(0, base + position * ci + channel, value);
                oihw.set(0, base + channel * spatial + position, value);
            }
            for (int pe = 0; pe < kPEs; ++pe) {
                expectedA[pe].set(row, col, value);
                expectedB[pe].set(row, col, value);
            }
        }
    }
    auto originalA = ohwi;
    auto originalB = oihw;
    ptoas_tcore::cpu::runCore([&] {
        auto pe = pto::get_thread_idx();
        weight_subwindows(ohwi.data(), oihw.data(), first[pe].data(), first[pe].rowStride(),
                          second[pe].data(), second[pe].rowStride());
    });
    return equal(first, expectedA) && equal(second, expectedB) &&
           ohwi.unchanged(originalA) && oihw.unchanged(originalB);
}

bool scaleWeights(int gap)
{
    constexpr int rows = 4;
    constexpr int channels = 3;
    constexpr int padded = 32;
    Grid<__fp8_e8m0> source(rows, channels, 0);
    auto outputs = grids<__fp8_e8m0>(rows, padded, gap);
    auto expected = outputs;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < padded; ++c) {
            int bits = 0;
            if (c < channels) {
                bits = r * channels + c + 1;
                source.set(r, c, bits);
            }
            for (auto& grid : expected) {
                grid.set(r, c, bits);
            }
        }
    }
    auto original = source;
    auto params = pto::make_weight_tload_params(channels, rows, 1, 1);
    ptoas_tcore::cpu::runCore([&] {
        auto& dst = outputs[pto::get_thread_idx()];
        load_scale_weights(source.data(), params.shape_word, params.start_word,
                           dst.data(), dst.rowStride());
    });
    return equal(outputs, expected) && source.unchanged(original);
}

template <typename T, pto::WeightLayoutEnum Layout, typename Kernel>
bool weights16Bit(int gap, Kernel kernel)
{
    constexpr int kOutputChannels = 4;
    constexpr int kInputChannels = 3;
    constexpr int kWidth = 2;
    constexpr int kC0 = 16;
    Grid<T> input(kOutputChannels, kWidth * kInputChannels, 0);
    auto output = grids<T>(kOutputChannels, kWidth * kC0, gap);
    auto golden = output.front();
    for (int row = 0; row < kOutputChannels; ++row) {
        for (int w = 0; w < kWidth; ++w) {
            for (int c = 0; c < kC0; ++c) {
                int value = 0;
                if (c < kInputChannels) {
                    value = (row * kWidth + w) * kInputChannels + c + 1;
                    const int col = Layout == pto::OHWI2NK ? w * kInputChannels + c : c * kWidth + w;
                    input.set(row, col, value);
                }
                golden.set(row, w * kC0 + c, value);
            }
        }
    }
    const auto original = input;
    auto params = pto::make_weight_tload_params(kInputChannels, kOutputChannels, 1, kWidth);
    ptoas_tcore::cpu::runCore([&] {
        auto& dst = output[pto::get_thread_idx()];
        kernel(input.data(), params.shape_word, params.start_word, dst.data(), dst.rowStride());
    });
    return equal(output, std::vector<Grid<T>>(kPEs, golden)) && input.unchanged(original);
}

bool sharedStoreFragments(int gap)
{
    constexpr int kCols = 8;
    constexpr int kParentRows = 8;
    constexpr int kPartRows = 4;
    constexpr int kFirstSourceRow = 4; // CELL 1 skips 128 bytes.
    constexpr int kFirstOutputRow = 2;
    constexpr int kSelectedPEs = 2; // Mask 12 selects PE0 and PE1.
    Grid<float> input(kParentRows, kCols, gap);
    auto output = grids<float>(kParentRows, kCols, gap + gap);
    auto untouched = output;
    auto originalUntouched = untouched;
    for (int row = 0; row < kParentRows; ++row) {
        for (int col = 0; col < kCols; ++col) {
            input.set(row, col, -(row * kCols + col + 1));
        }
    }
    const auto original = input;
    auto golden = output;
    for (int pe = 0; pe < kSelectedPEs; ++pe) {
        for (int row = 0; row < kPartRows; ++row) {
            for (int col = 0; col < kCols; ++col) {
                const int value = -((kFirstSourceRow + row) * kCols + col + 1);
                golden[pe].set(kFirstOutputRow + row, col, value);
            }
        }
    }
    ptoas_tcore::cpu::runCore([&] {
        const auto pe = pto::get_thread_idx();
        auto& dst = output[pe];
        auto& noStore = untouched[pe];
        shared_store_slice(input.data(), input.rowStride(), dst.data() + kFirstOutputRow * dst.rowStride(),
                           dst.rowStride(), noStore.data(), noStore.rowStride());
    });
    return equal(output, golden) && equal(untouched, originalUntouched) && input.unchanged(original);
}

template <typename Kernel>
bool sharedFullCapacity(int gap, Kernel kernel)
{
    constexpr int kFullTileSide = 256;
    constexpr int kSelectedPE = 0; // Mask 8 selects PE0.
    auto input = grids<float>(kFullTileSide, kFullTileSide, gap);
    auto output = grids<float>(kFullTileSide, kFullTileSide, gap + gap);
    auto golden = output;
    for (int pe = 0; pe < kPEs; ++pe) {
        for (int row = 0; row < kFullTileSide; ++row) {
            for (int col = 0; col < kFullTileSide; ++col) {
                const int value = -((pe * kFullTileSide + row) * kFullTileSide + col + 1);
                input[pe].set(row, col, value);
                if (pe == kSelectedPE) {
                    golden[pe].set(row, col, value);
                }
            }
        }
    }
    const auto original = input;
    ptoas_tcore::cpu::runCore([&] {
        const auto pe = pto::get_thread_idx();
        kernel(input[pe].data(), input[pe].rowStride(), output[pe].data(), output[pe].rowStride());
    });
    return equal(output, golden) && equal(input, original);
}
bool returnedSharedTail(int gap)
{
    constexpr int kProducer = 2;
    auto input = grids<float>(kRows, kCols, gap);
    auto output = grids<float>(kRows, kCols, gap + gap);
    auto golden = output.front();
    for (int pe = 0; pe < kPEs; ++pe) {
        for (int row = 0; row < kRows; ++row) {
            for (int col = 0; col < kCols; ++col) {
                const int value = -((pe * kRows + row) * kCols + col + 1);
                input[pe].set(row, col, value);
                if (pe == kProducer) {
                    golden.set(row, col, value);
                }
            }
        }
    }
    const auto original = input;
    const auto untouched = output;
    try {
        ptoas_tcore::cpu::runCore([&] {
            const auto pe = pto::get_thread_idx();
            returned_shared_tail(input[pe].data(), kCols - 1, output[pe].data(), output[pe].rowStride());
        });
        return false;
    } catch (const std::invalid_argument& error) {
        if (std::string_view(error.what()) != "GM row stride is smaller than the logical column count" ||
            !equal(output, untouched)) {
            return false;
        }
    }
    ptoas_tcore::cpu::runCore([&] {
        const auto pe = pto::get_thread_idx();
        returned_shared_tail(input[pe].data(), input[pe].rowStride(), output[pe].data(), output[pe].rowStride());
    });
    return equal(output, std::vector<Grid<float>>(kPEs, golden)) && equal(input, original);
}

bool checkReturnedMatrix(int gap)
{
    constexpr int kShard = 16;
    constexpr int kK = 8;
    constexpr int kN = 8;
    constexpr int kM = kShard * kPEs;
    constexpr int kInputPeriod = 17;
    constexpr int kWeightPeriod = 11;
    Grid<float> input(kM, kK, gap);
    Grid<float> weights(kN, kK, gap + 1);
    auto output = grids<float>(kShard, kN, gap + gap);
    auto golden = output;
    for (int row = 0; row < kM; ++row) {
        for (int k = 0; k < kK; ++k) {
            input.set(row, k, (row + k + k) % kInputPeriod - kK);
        }
    }
    for (int col = 0; col < kN; ++col) {
        for (int k = 0; k < kK; ++k) {
            weights.set(col, k, (col * kK + k) % kWeightPeriod - kK);
        }
    }
    for (int row = 0; row < kM; ++row) {
        for (int col = 0; col < kN; ++col) {
            float value = 0;
            for (int k = 0; k < kK; ++k) {
                value += input.data()[row * input.rowStride() + k] * weights.data()[col * weights.rowStride() + k];
            }
            auto& dst = golden[row / kShard];
            dst.data()[(row % kShard) * dst.rowStride() + col] = value;
        }
    }
    const auto original = input;
    const auto originalWeights = weights;
    ptoas_tcore::cpu::runCore([&] {
        auto& dst = output[pto::get_thread_idx()];
        shared_basic_matrix(input.data(), input.rowStride(), weights.data(), weights.rowStride(), dst.data(),
                            dst.rowStride());
    });
    return equal(output, golden) && input.unchanged(original) && weights.unchanged(originalWeights);
}

} // namespace

int main()
{
    for (int gap : {0, kPitchGap}) {
        bool shared = sharedStores(gap) && sharedAlternatingProducers(gap, shared_alternating_producers) &&
                      sharedAlternatingProducers(gap, returned_shared_producers) && weights(gap) &&
                      weightSubwindows(gap) && scaleWeights(gap);
        if (!shared) {
            std::cerr << "Shared transfer or weight load mismatch at row gap " << gap << '\n';
            return 1;
        }
        bool loadCases = weights16Bit<__half, pto::OHWI2NK>(gap, weights_f16) &&
                         weights16Bit<__bf16, pto::OIHW2NK>(gap, weights_bf16);
        if (!loadCases) {
            std::cerr << "Shared 16-bit weight padding mismatch at row gap " << gap << '\n';
            return 1;
        }
        const bool returned = returnedSharedTail(gap) && checkReturnedMatrix(gap);
        if (!returned) {
            std::cerr << "Returned Shared tail or matrix mismatch at row gap " << gap << '\n';
            return 1;
        }
        if (!sharedStoreFragments(gap)) {
            std::cerr << "Shared fragment or zero-mask store mismatch at row gap " << gap << '\n';
            return 1;
        }
        const bool fullCapacity = sharedFullCapacity(gap, shared_full_capacity) &&
                                  sharedFullCapacity(gap, returned_shared_capacity);
        if (!fullCapacity) {
            std::cerr << "256 KiB Shared copy or PE mask mismatch at row gap " << gap << '\n';
            return 1;
        }
    }
    std::cout << "Shared transfer, 256 KiB copy and weight load checks passed\n";
    return 0;
}
