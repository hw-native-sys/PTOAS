// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "matrix.cpp"
#include "tci.cpp"
#include "Grid.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <string_view>
#include <type_traits>

namespace {

using tcore_test::Grid;

template <typename T, typename Values>
Grid<T> makeInput(int rows, int cols, int gap, Values values)
{
    Grid<T> result(rows, cols, gap);
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            result.set(row, col, values(row, col));
        }
    }
    return result;
}

int leftExponent(int row, int group) { return (row + group * 2) % 3 - 1; }
int rightExponent(int col, int group) { return (col * 2 + group) % 3 - 1; }

template <typename A, typename B, typename D, bool Scaled = false, bool HasPlain = true, typename Kernel>
bool checkMatrix(Kernel kernel, int m, int k, int n, int gap, std::string_view name)
{
    auto left = [](int row, int col) { return (row + col * 2) % 3 - (std::is_unsigned_v<A> ? 0 : 1); };
    auto right = [](int row, int col) { return (row * 2 + col + row / 3) % 3 - (std::is_unsigned_v<B> ? 0 : 1); };
    auto accumulator = [](int row, int col) { return 2 + row * 5 + col; };
    auto columnBias = [](int, int col) { return 3 + col * 2; };
    auto a = makeInput<A>(m, k, gap, left);
    auto b = makeInput<B>(k, n, gap, right);
    auto c = makeInput<D>(m, n, gap, accumulator);
    auto bias = makeInput<D>(1, n, gap, columnBias);
    const auto originalA = a;
    const auto originalB = b;
    const auto originalC = c;
    const auto originalBias = bias;
    Grid<D> plain(m, n, gap);
    Grid<D> acc(m, n, gap);
    Grid<D> biased(m, n, gap);
    if constexpr (Scaled) {
        int groups = (k + 31) / 32;
        auto sa =
            makeInput<__fp8_e8m0>(m, groups, gap, [](int row, int group) { return 127 + leftExponent(row, group); });
        auto sb =
            makeInput<__fp8_e8m0>(n, groups, gap, [](int col, int group) { return 127 + rightExponent(col, group); });
        const auto originalSa = sa;
        const auto originalSb = sb;
        kernel(
            a.data(), a.rowStride(), b.data(), b.rowStride(), c.data(), c.rowStride(), bias.data(), bias.rowStride(),
            sa.data(), sa.rowStride(), sb.data(), sb.rowStride(), plain.data(), plain.rowStride(), acc.data(),
            acc.rowStride(), biased.data(), biased.rowStride());
        if (!sa.unchanged(originalSa) || !sb.unchanged(originalSb)) {
            std::cerr << name << " changed input scales\n";
            return false;
        }
    } else if constexpr (HasPlain) {
        kernel(
            a.data(), a.rowStride(), b.data(), b.rowStride(), c.data(), c.rowStride(), bias.data(), bias.rowStride(),
            plain.data(), plain.rowStride(), acc.data(), acc.rowStride(), biased.data(), biased.rowStride());
    } else {
        kernel(
            a.data(), a.rowStride(), b.data(), b.rowStride(), c.data(), c.rowStride(), bias.data(), bias.rowStride(),
            acc.data(), acc.rowStride(), biased.data(), biased.rowStride());
    }
    if (!a.unchanged(originalA) || !b.unchanged(originalB) || !c.unchanged(originalC) ||
        !bias.unchanged(originalBias)) {
        std::cerr << name << " changed a matrix input\n";
        return false;
    }
    auto dot = [&](int row, int col) {
        double sum = 0;
        for (int i = 0; i < k; ++i) {
            auto product = left(row, i) * right(i, col);
            if constexpr (Scaled) {
                sum += std::ldexp(product, leftExponent(row, i / 32) + rightExponent(col, i / 32));
            } else {
                sum += product;
            }
        }
        return sum;
    };
    auto withAcc = [&](int row, int col) { return dot(row, col) + accumulator(row, col); };
    auto withBias = [&](int row, int col) { return dot(row, col) + columnBias(row, col); };
    return (!HasPlain || plain.check(m, n, dot, name)) && acc.check(m, n, withAcc, name) &&
           biased.check(m, n, withBias, name);
}

template <typename A, typename B, typename D, typename Kernel>
bool checkEncodedProduct(Kernel kernel, int gap, std::string_view name)
{
    constexpr int k = 4;
    constexpr int n = 3;
    constexpr bool isUnsigned = std::is_same_v<D, uint32_t>;
    auto left = [](int, int c) { return isUnsigned ? 15 - c : (c % 3) - 1; };
    auto right = [](int r, int c) { return isUnsigned ? 8 + r + c : (r + 2 * c) % 3 - 1; };
    auto a = makeInput<A>(1, k, gap, left);
    auto b = makeInput<B>(k, n, gap, right);
    auto originalA = a;
    auto originalB = b;
    Grid<D> d(1, n, gap);
    kernel(a.data(), a.rowStride(), b.data(), b.rowStride(), d.data(), d.rowStride());
    auto dot = [&](int, int col) {
        int sum = 0;
        for (int i = 0; i < k; ++i) {
            sum += left(0, i) * right(i, col);
        }
        return sum;
    };
    return a.unchanged(originalA) && b.unchanged(originalB) && d.check(1, n, dot, name);
}

bool checkHif8(int gap)
{
    constexpr int m = 3;
    constexpr int k = 5;
    constexpr int n = 7;
    auto left = [](int row, int col) { return (row + col * 2) % 3 - 1; };
    auto right = [](int row, int col) { return (row * 3 + col) % 7 - 3; };
    auto a = makeInput<__hif8>(m, k, gap, left);
    auto b = makeInput<float>(k, n, gap, right);
    const auto originalA = a;
    const auto originalB = b;
    Grid<float> d(m, n, gap);
    matmul_hif8(a.data(), a.rowStride(), b.data(), b.rowStride(), d.data(), d.rowStride());
    if (!a.unchanged(originalA) || !b.unchanged(originalB)) {
        std::cerr << "matmul_hif8 changed a matrix input\n";
        return false;
    }
    return d.check(
        m, n,
        [&](int row, int col) {
            float expected = 0;
            for (int inner = 0; inner < k; ++inner) {
                expected += left(row, inner) * right(inner, col);
            }
            return expected;
        },
        "matmul_hif8");
}

template <typename T, typename Kernel>
bool checkSequence(Kernel kernel, int cols, int gap, T start, int step, std::string_view name)
{
    Grid<T> result(1, cols, gap);
    kernel(result.data(), result.rowStride());
    return result.check(1, cols, [&](int, int col) { return static_cast<double>(start) + step * col; }, name);
}

bool checkSequences(int gap)
{
    return checkSequence(sequence_i32, 9, gap, int32_t{-5}, 1, "sequence_i32") &&
           checkSequence(
               [](int16_t* d, int stride) { sequence_i16(d, stride, -3); }, 9, gap, int16_t{-3}, -1, "sequence_i16") &&
           checkSequence(
               [](uint32_t* d, int stride) { sequence_ui32(d, stride, 0xf0000000u); }, 9, gap, uint32_t{0xf0000000u},
               -1, "sequence_ui32") &&
           checkSequence(
               [](uint16_t* d, int stride) { sequence_ui16(d, stride, 50000); }, 9, gap, uint16_t{50000}, 1,
               "sequence_ui16");
}

} // namespace

int main()
{
    for (int gap : {0, 7}) {
        if (!checkMatrix<float, float, float, false, false>(matmul_variants, 3, 5, 7, gap, "matmul_variants") ||
            !checkMatrix<__half, __bf16, float>(gemv_variants, 1, 5, 7, gap, "gemv_variants") ||
            !checkMatrix<__fp8_e4m3, __fp4_e2m1x2, float, true>(
                matmul_mx_variants, 3, 35, 7, gap, "matmul_mx_variants") ||
            !checkMatrix<__fp4_e1m2x2, __fp8_e5m2, float, true>(gemv_mx_variants, 1, 35, 7, gap, "gemv_mx_variants") ||
            !checkMatrix<int8_t, int16_t, int32_t>(matmul_signed, 3, 5, 7, gap, "matmul_signed") ||
            !checkMatrix<uint8_t, uint16_t, uint32_t>(gemv_unsigned, 1, 5, 7, gap, "gemv_unsigned") ||
            !checkEncodedProduct<__tf32, __hf32, float>(wide_float, gap, "TF32/HF32 matmul") ||
            !checkEncodedProduct<__fp6_e3m2, __fp6_e2m3, float>(six_bit, gap, "FP6 GEMV") ||
            !checkEncodedProduct<__uint4x2, __uint4x2, uint32_t>(packed_unsigned, gap, "U4X2 matmul") ||
            !checkHif8(gap) || !checkSequences(gap)) {
            return 1;
        }
    }
    std::cout << "PASS: TCore matrix variants and TCI, contiguous/padded strides, guards and input preservation\n";
    return 0;
}
