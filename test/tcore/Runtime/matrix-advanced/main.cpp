// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "matrix-advanced.cpp"
#include "Field.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string_view>
#include <tuple>

namespace {
using tcore_test::Field;

constexpr int rows = 3;
constexpr int inner = 4;
constexpr int cols = 10;
constexpr int mxInner = 32;
constexpr int mxCols = 8;
constexpr int sharedRows = 64;
constexpr int shardRows = 16;
constexpr int groupWidth = 8;
constexpr unsigned lreluShift = 13;
constexpr uint8_t scaleOne = 127;


int left(int row, int k) { return (row + 1) * (k + 1); }
int right(int k, int col) { return k % 2 == 0 ? col - inner : 0; }
int dot(int row, int col)
{
    int sum = 0;
    for (int k = 0; k < inner; ++k) {
        sum += left(row, k) * right(k, col);
    }
    return sum;
}
float relu(float value) { return value < 0 ? value * 0.0f : value; }

bool checkAux(int gap)
{
    Field<float> a(rows, inner, gap, left);
    Field<float> b(inner, cols, gap, right);
    auto priorValue = [](int r, int) { return r == 0 ? 99 : 1; };
    Field<__half> prior(rows, 1, gap, priorValue);
    Field<__half> result(rows, cols, gap);
    Field<__half> row(rows, 1, gap);
    Field<__half> group(rows, 2, gap);
    matrix_aux(a.data(), a.rowStride(), b.data(), b.rowStride(), prior.data(), prior.rowStride(),
               result.data(), result.rowStride(), row.data(), row.rowStride(), group.data(), group.rowStride());
    auto reduced = [](int r, int g) {
        float value = 0;
        for (int n = g * groupWidth; n < std::min(cols, (g + 1) * groupWidth); ++n) {
            value = std::max(value, relu(dot(r, n)));
        }
        return value;
    };
    auto maximum = [&](int r, int) {
        return std::max({static_cast<float>(priorValue(r, 0)), reduced(r, 0), reduced(r, 1)});
    };
    return a.unchanged() && b.unchanged() && prior.unchanged() &&
           result.matches([](int r, int n) { return relu(dot(r, n)); }, "converted D") &&
           row.matches(maximum, "RowMax start") && group.matches(reduced, "GroupMax tail");
}

bool checkAccumulator(int gap)
{
    Field<float> a(rows, inner, gap, left);
    Field<float> b(inner, cols, gap, right);
    auto acc = [](int r, int n) { return (1 << rows) * (1 + r + n); };
    Field<float> c(rows, cols, gap, acc);
    Field<float> result(rows, cols, gap);
    Field<uint8_t> scale(rows, 1, gap, [](int r, int) { return r; });
    matrix_scaled_acc(a.data(), a.rowStride(), b.data(), b.rowStride(), c.data(), c.rowStride(),
                      scale.data(), scale.rowStride(), result.data(), result.rowStride());
    return a.unchanged() && b.unchanged() && c.unchanged() && scale.unchanged() &&
           result.matches([&](int r, int n) { return dot(r, n) + (acc(r, n) >> r); }, "scaled accumulator");
}

uint64_t quantScale(float value) { return std::bit_cast<uint32_t>(value); }
uint64_t activationScale(float value) { return quantScale(value) >> lreluShift; }

bool checkVectorQuant(int gap)
{
    Field<float> a(rows, inner, gap, left);
    Field<float> b(inner, cols, gap, right);
    auto biasValue = [](int, int n) { return (n & 1) * 2; };
    Field<float> bias(1, cols, gap, biasValue);
    Field<uint64_t> quant(1, cols, gap, [](int, int n) { return quantScale((n & 1) ? 2.f : 1.f); });
    Field<uint64_t> slope(1, cols, gap, [](int, int n) { return activationScale((n & 1) ? .5f : 1.f); });
    Field<int8_t> result(rows, cols, gap);
    matrix_vector_quant(a.data(), a.rowStride(), b.data(), b.rowStride(), bias.data(), bias.rowStride(),
                        quant.data(), quant.rowStride(), slope.data(), slope.rowStride(),
                        result.data(), result.rowStride());
    auto expected = [&](int r, int n) {
        int raw = dot(r, n) + biasValue(0, n);
        float factor = (n & 1) ? (raw < 0 ? .5f : 2.f) : 1.f;
        return raw * factor;
    };
    return a.unchanged() && b.unchanged() && bias.unchanged() && quant.unchanged() && slope.unchanged() &&
           result.matches(expected, "per-column quant and PReLU");
}

bool checkGemv(int gap)
{
    Field<float> a(1, inner, gap, left);
    Field<float> b(inner, cols, gap, right);
    Field<float> c(1, cols, gap, [](int, int n) { return n; });
    constexpr float kBiasFraction = .03125f;
    Field<float> bias(1, cols, gap, [](int, int n) { return -n + kBiasFraction; });
    Field<int8_t> quantized(1, cols, gap);
    Field<float> acc(1, cols, gap);
    Field<__bf16> biased(1, cols, gap);
    gemv_postprocess(a.data(), a.rowStride(), b.data(), b.rowStride(), c.data(), c.rowStride(),
                     bias.data(), bias.rowStride(), quantScale(2.f), activationScale(.5f),
                     quantized.data(), quantized.rowStride(), acc.data(), acc.rowStride(),
                     biased.data(), biased.rowStride());
    auto quantizedValue = [](int r, int n) {
        int v = dot(r, n);
        return v < 0 ? v * .5f : v * 2.f;
    };
    return a.unchanged() && b.unchanged() && c.unchanged() && bias.unchanged() &&
           quantized.matches(quantizedValue, "scalar quant") &&
           acc.matches([](int r, int n) { return dot(r, n) + n; }, "GEMV accumulator") &&
           biased.matches([](int r, int n) { return dot(r, n) - n + kBiasFraction; }, "GEMV BF16 bias rounding");
}

template <typename Kernel>
bool checkPartialMx(Kernel kernel, int m, int gap)
{
    constexpr uint8_t fp8AOne = 0x38;
    constexpr uint8_t fp8BOne = 0x3c;
    constexpr uint8_t fp8Sign = 0x80;
    Field<__fp8_e4m3> a(m, mxInner, gap, [&](int r, int) { return fp8AOne | ((r & 1) ? fp8Sign : 0); });
    Field<__fp8_e5m2> b(mxInner, mxCols, gap, [&](int, int n) { return fp8BOne | ((n & 1) ? fp8Sign : 0); });
    Field<__half> plainA(m, mxInner, gap, [](int r, int) { return r + 1; });
    Field<__half> plainB(mxInner, mxCols, gap, [](int, int n) { return n - inner; });
    Field<float> c(m, mxCols, gap, [](int r, int n) { return r + n; });
    Field<float> bias(1, mxCols, gap, [](int, int n) { return n; });
    Field<__fp8_e8m0> sa(m, 1, gap, [](int r, int) { return scaleOne + r; });
    Field<__fp8_e8m0> sb(mxCols, 1, gap, [](int n, int) { return scaleOne + (n & 1); });
    Field<float> d(m, mxCols, gap);
    Field<float> acc(m, mxCols, gap);
    Field<float> biased(m, mxCols, gap);
    kernel(a.data(), a.rowStride(), b.data(), b.rowStride(), c.data(), c.rowStride(), bias.data(), bias.rowStride(),
           plainA.data(), plainA.rowStride(), plainB.data(), plainB.rowStride(), sa.data(), sa.rowStride(),
           sb.data(), sb.rowStride(), d.data(), d.rowStride(), acc.data(), acc.rowStride(),
           biased.data(), biased.rowStride());
    auto leftScale = [](int r, int n) { return mxInner * (n - inner) * ((r & 1) ? -1 : 1) * (1 << r); };
    auto rightScale = [](int r, int n) { return mxInner * (r + 1) * ((n & 1) ? -2 : 1) + r + n; };
    auto unscaled = [](int r, int n) { return relu(mxInner * (r + 1) * (n - inner) + n); };
    return a.unchanged() && b.unchanged() && c.unchanged() && bias.unchanged() && plainA.unchanged() &&
           plainB.unchanged() && sa.unchanged() && sb.unchanged() && d.matches(leftScale, "scale A") &&
           acc.matches(rightScale, "scale B") && biased.matches(unscaled, "no scale");
}

bool checkShared(int gap)
{
    Field<float> a(sharedRows, inner, gap, left);
    Field<float> physicalB(cols, inner, gap, [](int n, int k) { return right(k, n); });
    Field<float> transposedA(inner, sharedRows, gap, [](int k, int r) { return left(r, k); });
    Field<float> transposedB(inner, cols, gap, right);
    Field<float> cooperative(sharedRows, cols, gap);
    Field<float> transposed(sharedRows, cols, gap);
    ptoas_tcore::cpu::runCore([&] {
        const int shard = static_cast<int>(pto::get_thread_idx()) * shardRows;
        matrix_cooperative(a.data() + shard * a.rowStride(), a.rowStride(), physicalB.data(), physicalB.rowStride(),
                           sharedRows, cooperative.data() + shard * cooperative.rowStride(), cooperative.rowStride());
        matrix_transpose(transposedA.data(), transposedA.rowStride(), transposedB.data(), transposedB.rowStride(),
                         transposed.data() + shard * transposed.rowStride(), transposed.rowStride());
    });
    return a.unchanged() && physicalB.unchanged() && transposedA.unchanged() && transposedB.unchanged() &&
           cooperative.matches([](int r, int n) { return relu(dot(r, n)); }, "Local A + Shared B groupM") &&
           transposed.matches(dot, "Shared transpose A and B");
}

template <typename Kernel>
bool checkOneTranspose(Kernel kernel, bool transposeA, int gap)
{
    auto aValue = [=](int r, int k) { return transposeA ? left(k, r) : left(r, k); };
    auto bValue = [=](int k, int n) { return transposeA ? right(n, k) : right(k, n); };
    Field<float> a(transposeA ? inner : sharedRows, transposeA ? sharedRows : inner, gap, aValue);
    Field<float> b(transposeA ? cols : inner, transposeA ? inner : cols, gap + 1, bValue);
    Field<float> result(sharedRows, cols, gap + gap);
    ptoas_tcore::cpu::runCore([&] {
        const int shard = static_cast<int>(pto::get_thread_idx()) * shardRows;
        kernel(a.data(), a.rowStride(), b.data(), b.rowStride(), result.data() + shard * result.rowStride(),
               result.rowStride());
    });
    return a.unchanged() && b.unchanged() && result.matches(dot, transposeA ? "transpose_a only" : "transpose_b only");
}

int absoluteRight(int k, int n)
{
    constexpr int kNegative = -20;
    constexpr int kPositivePattern = 5;
    return k == 0 ? (n == 0 ? kNegative : 1 + n % kPositivePattern) : 0;
}

bool checkAbsoluteReduction(int gap)
{
    Field<float> a(rows, inner, gap, left);
    Field<float> b(inner, cols, gap + 1, absoluteRight);
    Field<__half> dst(rows, cols, gap);
    Field<__half> row(rows, 1, gap);
    Field<__half> groups(rows, 2, gap);
    matrix_absolute(a.data(), a.rowStride(), b.data(), b.rowStride(), dst.data(), dst.rowStride(), row.data(),
                    row.rowStride(), groups.data(), groups.rowStride());
    auto element = [](int r, int n) { return left(r, 0) * absoluteRight(0, n); };
    auto group = [&](int r, int g) {
        int value = 0;
        for (int n = g * groupWidth; n < std::min(cols, (g + 1) * groupWidth); ++n) {
            value = std::max(value, std::abs(element(r, n)));
        }
        return value;
    };
    auto maximum = [&](int r, int) { return std::max(group(r, 0), group(r, 1)); };
    return a.unchanged() && b.unchanged() && dst.matches(element, "signed Fixp output") &&
           row.matches(maximum, "max_abs RowMax") && groups.matches(group, "max_abs GroupMax");
}

template <typename Input, typename Kernel>
bool checkLowPrecision(Kernel kernel, int gap, std::string_view name)
{
    constexpr int kDepth = 257;
    constexpr int kCols = 8;
    constexpr int kWave = 17;
    auto aValue = [](int r, int k) { return (static_cast<float>((3 * r + k) % kWave) - 8.f) * .125f; };
    auto bValue = [](int k, int n) { return (static_cast<float>((2 * k + n) % kWave) - 8.f) * .25f; };
    Field<Input> a(rows, kDepth, gap, aValue);
    Field<Input> b(kDepth, kCols, gap + 1, bValue);
    Field<float> out(rows, kCols, gap + gap);
    kernel(a.data(), a.rowStride(), b.data(), b.rowStride(), out.data(), out.rowStride());
    auto golden = [&](int r, int n) {
        double exact = 0;
        for (int k = 0; k < kDepth; ++k) {
            exact += static_cast<double>(aValue(r, k)) * bValue(k, n);
        }
        return static_cast<float>(exact);
    };
    return a.unchanged() && b.unchanged() && out.matches(golden, name);
}

bool checkBasicOptions(int gap)
{
    Field<float> a(rows, inner, gap, left);
    Field<float> b(inner, cols, gap + 1, right);
    constexpr float kSlope = .25f;
    auto vectorSlope = [](int col) { return col % 2 ? .5f : .125f; };
    Field<uint64_t> slopes(1, cols, gap, [&](int, int col) { return activationScale(vectorSlope(col)); });
    Field<__bf16> lrelu(rows, cols, gap);
    Field<float> prelu(rows, cols, gap);
    Field<float> raw(rows, cols, gap);
    basic_options(a.data(), a.rowStride(), b.data(), b.rowStride(), activationScale(kSlope),
                  slopes.data(), slopes.rowStride(), lrelu.data(), lrelu.rowStride(),
                  prelu.data(), prelu.rowStride(), raw.data(), raw.rowStride());
    return a.unchanged() && b.unchanged() && slopes.unchanged() &&
           lrelu.matches([](int r, int n) { return dot(r, n) < 0 ? dot(r, n) * kSlope : dot(r, n); }, "BF16 LReLU") &&
           prelu.matches(
               [&](int r, int n) { return dot(r, n) < 0 ? dot(r, n) * vectorSlope(n) : dot(r, n); }, "PReLU") &&
           raw.matches(dot, "raw_acc");
}

bool checkImplicitGroup(int gap)
{
    constexpr int groupRows = 128;
    constexpr int shard = 32;
    constexpr int width = 8;
    Field<float> a(groupRows, width, gap, left);
    Field<float> identity(width, width, gap, [](int r, int c) { return r == c ? 1 : 0; });
    Field<float> result(groupRows, width, gap);
    ptoas_tcore::cpu::runCore([&] {
        int row = static_cast<int>(pto::get_thread_idx()) * shard;
        implicit_group_m32(a.data() + row * a.rowStride(), a.rowStride(), identity.data(), identity.rowStride(),
                           result.data() + row * result.rowStride(), result.rowStride());
    });
    return a.unchanged() && identity.unchanged() && result.matches(left, "default groupM uses all four M32 shards");
}

bool checkTriangleTail(int gap)
{
    constexpr int activeRows = 17;
    constexpr int width = 8;
    constexpr int untouched = -999;
    Field<float> a(sharedRows, width, gap, left);
    Field<float> result(sharedRows, width, gap, [](int, int) { return untouched; });
    ptoas_tcore::cpu::runCore([&] {
        int firstRow = static_cast<int>(pto::get_thread_idx()) * shardRows;
        cooperative_triangle_tail(a.data() + firstRow * a.rowStride(), a.rowStride(),
                                  result.data() + firstRow * result.rowStride(), result.rowStride());
    });
    // The Shared right operand is stored in NK order. Each product takes a prefix sum.
    auto expected = [&](int row, int col) {
        if (row >= activeRows) {
            return untouched;
        }
        int sum = 0;
        for (int k = 0; k <= col; ++k) {
            sum += (col + 1 - k) * left(row, k);
        }
        return sum;
    };
    return a.unchanged() && result.matches(expected, "cooperative triangle products with a partial PE1 shard");
}

bool checkSharedMx(int gap)
{
    Field<__half> a(sharedRows, mxInner, gap, [](int r, int) { return r + 1; });
    Field<__half> b(mxCols, mxInner, gap, [](int n, int) { return n + 1; });
    Field<float> result(sharedRows, mxCols, gap);
    ptoas_tcore::cpu::runCore([&] {
        const int shard = static_cast<int>(pto::get_thread_idx()) * shardRows;
        mx_cooperative(a.data() + shard * a.rowStride(), a.rowStride(), b.data(), b.rowStride(), sharedRows,
                       result.data() + shard * result.rowStride(), result.rowStride());
    });
    return a.unchanged() && b.unchanged() &&
           result.matches([](int r, int n) { return mxInner * (r + 1) * (n + 1); }, "MX groupM without scales");
}

bool checkSharedScaled(int gap)
{
    constexpr int activeRows = 17;
    constexpr int untouched = -257;
    constexpr uint8_t fp8One = 0x3c;
    constexpr uint8_t fp8Sign = 0x80;
    Field<__half> a(sharedRows, mxInner, gap, [](int r, int) { return r + 1; });
    Field<__fp8_e5m2> b(mxCols, mxInner, gap, [](int n, int) { return fp8One | ((n & 1) ? fp8Sign : 0); });
    Field<__fp8_e8m0> scale(mxCols, 1, gap, [](int n, int) { return scaleOne + (n & 1); });
    Field<float> c(sharedRows, mxCols, gap, [](int r, int n) { return r + n; });
    Field<float> bias(1, mxCols, gap, [](int, int n) { return n; });
    Field<float> acc(sharedRows, mxCols, gap, [](int, int) { return untouched; });
    Field<float> biased(sharedRows, mxCols, gap, [](int, int) { return untouched; });
    ptoas_tcore::cpu::runCore([&] {
        int r = shardRows * static_cast<int>(pto::get_thread_idx());
        cooperative_mx_options(
            a.data() + r * a.rowStride(), a.rowStride(), b.data(), b.rowStride(), scale.data(), scale.rowStride(),
            c.data() + r * c.rowStride(), c.rowStride(), bias.data(), bias.rowStride(),
            acc.data() + r * acc.rowStride(), acc.rowStride(), biased.data() + r * biased.rowStride(),
            biased.rowStride());
    });
    auto product = [](int r, int n) { return mxInner * (r + 1) * ((n & 1) ? -2 : 1); };
    auto withAcc = [&](int r, int n) { return r < activeRows ? product(r, n) + r + n : untouched; };
    auto withBias = [&](int r, int n) { return r < activeRows ? relu(product(r, n) + n) : untouched; };
    return a.unchanged() && b.unchanged() && scale.unchanged() && c.unchanged() && bias.unchanged() &&
           acc.matches(withAcc, "groupM with Shared MX B scale and accumulator") &&
           biased.matches(withBias, "groupM with Shared MX B scale, bias and ReLU");
}

template <typename Kernel>
bool checkAccBiasShards(Kernel kernel, bool transpose, int gap)
{
    Field<float> a(transpose ? inner : sharedRows, transpose ? sharedRows : inner, gap,
                   [=](int r, int k) { return transpose ? left(k, r) : left(r, k); });
    Field<float> b(transpose ? inner : mxCols, transpose ? mxCols : inner, gap + 1,
                   [=](int k, int n) { return transpose ? right(k, n) : right(n, k); });
    Field<float> prior(sharedRows, mxCols, gap, [](int r, int n) { return r - n; });
    Field<float> bias(1, mxCols, gap, [](int, int n) { return n + 1; });
    Field<float> acc(sharedRows, mxCols, gap);
    Field<float> biased(sharedRows, mxCols, gap);
    ptoas_tcore::cpu::runCore([&] {
        const int start = shardRows * static_cast<int>(pto::get_thread_idx());
        float* input = transpose ? a.data() : a.data() + start * a.rowStride();
        kernel(input, a.rowStride(), b.data(), b.rowStride(), prior.data() + start * prior.rowStride(),
               prior.rowStride(), bias.data(), bias.rowStride(), acc.data() + start * acc.rowStride(), acc.rowStride(),
               biased.data() + start * biased.rowStride(), biased.rowStride());
    });
    return a.unchanged() && b.unchanged() && prior.unchanged() && bias.unchanged() &&
           acc.matches([](int r, int n) { return dot(r, n) + r - n; }, "cooperative ACC") &&
           biased.matches([](int r, int n) { return dot(r, n) + n + 1; }, "cooperative BIAS");
}

bool checkConvertedAcc(int gap)
{
    Field<__half> a(rows, inner, gap, left);
    Field<__bf16> b(inner, cols, gap + 1, right);
    auto prior = [](int r, int n) { return (r - n) * .5f; };
    auto slope = [](int n) { return n % 2 ? .5f : .125f; };
    Field<float> c(rows, cols, gap, prior);
    Field<uint64_t> slopes(1, cols, gap, [&](int, int n) { return activationScale(slope(n)); });
    Field<__half> plain(rows, cols, gap);
    Field<__half> leaky(rows, cols, gap);
    Field<__half> parametric(rows, cols, gap);
    Field<__half> row(rows, 1, gap);
    Field<__half> group(rows, 2, gap);
    constexpr float kLeaky = .25f;
    acc_convert_and_reduce(a.data(), a.rowStride(), b.data(), b.rowStride(), c.data(), c.rowStride(),
                           slopes.data(), slopes.rowStride(), activationScale(kLeaky), plain.data(), plain.rowStride(),
                           leaky.data(), leaky.rowStride(), parametric.data(), parametric.rowStride(), row.data(),
                           row.rowStride(), group.data(), group.rowStride());
    auto acc = [&](int r, int n) { return dot(r, n) + prior(r, n); };
    auto prelu = [&](int r, int n) { return acc(r, n) < 0 ? acc(r, n) * slope(n) : acc(r, n); };
    auto groupMax = [&](int r, int g) {
        float value = prelu(r, g * groupWidth);
        for (int n = g * groupWidth + 1; n < std::min(cols, (g + 1) * groupWidth); ++n) {
            value = std::max(value, prelu(r, n));
        }
        return value;
    };
    return a.unchanged() && b.unchanged() && c.unchanged() && slopes.unchanged() &&
           plain.matches([&](int r, int n) { return relu(acc(r, n)); }, "converted ACC ReLU") &&
           leaky.matches([&](int r, int n) { return acc(r, n) < 0 ? acc(r, n) * kLeaky : acc(r, n); },
                         "converted ACC LReLU") &&
           parametric.matches(prelu, "converted ACC PReLU") && group.matches(groupMax, "converted ACC GroupMax") &&
           row.matches([&](int r, int) { return std::max(groupMax(r, 0), groupMax(r, 1)); }, "converted ACC RowMax");
}

constexpr int kMxTail = 68;
constexpr int kHiGroup = 64;

int mxLeftPattern(int row, int k) { return ((row + 2 * k) % 5) % 3 - 1; }
int mxRightPattern(int n, int k) { return (n + k + (k >> 2)) % 3 - 1; }

template <bool E2M1 = false>
int fp4Unit(int value)
{
    constexpr int kPositive = E2M1 ? 2 : 4;
    constexpr int kNegative = kPositive | 8;
    return value < 0 ? kNegative : value > 0 ? kPositive : 0;
}

constexpr unsigned kHiFirstLevel = 8;
constexpr unsigned kHiSecondLevel = 16;
int rootScale(int axis, int group) { return (axis + group) & 1; }
int eightLaneScale(int axis, int group) { return (axis + group) & 7; }
int fourLaneScale(int axis, int group) { return (2 * axis + group) & 15; }

uint32_t hierarchicalScale(int axis, int group)
{
    constexpr uint32_t kOne = 0xc0;
    constexpr uint32_t kExponentStep = 4;
    return (kOne + kExponentStep * rootScale(axis, group)) |
           (uint32_t{1} << (kHiFirstLevel + eightLaneScale(axis, group))) |
           (uint32_t{1} << (kHiSecondLevel + fourLaneScale(axis, group)));
}

template <bool Hierarchical>
int scaledUnit(int value, int axis, int k)
{
    constexpr int kGroup = Hierarchical ? kHiGroup : mxInner;
    const int group = k / kGroup;
    int exponent = rootScale(axis, group);
    if constexpr (Hierarchical) {
        const int lane = k % kHiGroup;
        exponent += lane / 8 == eightLaneScale(axis, group);
        exponent += lane / 4 == fourLaneScale(axis, group);
    }
    return value * (1 << exponent);
}

template <bool Hierarchical>
int sharedMxDot(int row, int n, bool scaleRight)
{
    int result = 0;
    for (int k = 0; k < kMxTail; ++k) {
        const int a = scaledUnit<Hierarchical>(mxLeftPattern(row, k), row, k);
        int b = mxRightPattern(n, k);
        if (scaleRight) {
            b = scaledUnit<Hierarchical>(b, n, k);
        }
        result += a * b;
    }
    return result;
}

template <bool Hierarchical>
auto scaleWord(int axis, int group)
{
    if constexpr (Hierarchical) {
        return hierarchicalScale(axis, group);
    } else {
        return scaleOne + rootScale(axis, group);
    }
}

template <bool Hierarchical, bool ScaleRight, typename Kernel>
bool checkSharedMxTail(Kernel kernel, int gap)
{
    using Primary = std::conditional_t<Hierarchical, __fp4_hif4x2, __fp4_e1m2x2>;
    using Right = std::conditional_t<ScaleRight, Primary, __bf16>;
    using Scale = std::conditional_t<Hierarchical, uint32_t, __fp8_e8m0>;
    constexpr int kGroups = Hierarchical ? 2 : 3;
    Field<Primary> a(kMxTail, sharedRows, gap, [](int k, int r) { return fp4Unit(mxLeftPattern(r, k)); });
    Field<Right> b(kMxTail, mxCols, gap + 1, [](int k, int n) {
        return ScaleRight ? fp4Unit(mxRightPattern(n, k)) : mxRightPattern(n, k);
    });
    Field<Scale> sa(sharedRows, kGroups, gap, scaleWord<Hierarchical>);
    Field<Scale> sb(mxCols, kGroups, gap + 1, scaleWord<Hierarchical>);
    auto accumulator = [](int r, int n) { return r + n; };
    auto biasValue = [](int, int n) { return n - mxCols; };
    Field<float> c(sharedRows, mxCols, gap, accumulator);
    Field<float> bias(1, mxCols, gap, biasValue);
    Field<__half> prior(sharedRows, 1, gap, [](int r, int) { return r + 1; });
    Field<uint8_t> cscale(sharedRows, 1, gap, [](int r, int) { return r % 2; });
    Field<__half> plain(sharedRows, mxCols, gap);
    Field<__half> acc(sharedRows, mxCols, gap);
    Field<__half> biased(sharedRows, mxCols, gap);
    Field<__half> row(sharedRows, 1, gap);
    Field<__half> group(sharedRows, 1, gap);
    Field<float> raw(sharedRows, mxCols, gap);
    ptoas_tcore::cpu::runCore([&] {
        const int r = static_cast<int>(pto::get_thread_idx()) * shardRows;
        auto shard = [r](auto& field) { return std::tuple{field.data() + r * field.rowStride(), field.rowStride()}; };
        auto primary = std::tuple{a.data(), a.rowStride(), b.data(), b.rowStride(), sa.data(), sa.rowStride()};
        auto payload = std::tuple_cat(shard(c), std::tuple{bias.data(), bias.rowStride()}, shard(prior), shard(cscale),
                                      shard(plain), shard(acc), shard(biased), shard(row), shard(group), shard(raw));
        if constexpr (ScaleRight) {
            std::apply(kernel, std::tuple_cat(primary, std::tuple{sb.data(), sb.rowStride()}, payload));
        } else {
            std::apply(kernel, std::tuple_cat(primary, payload));
        }
    });
    auto product = [](int r, int n) { return sharedMxDot<Hierarchical>(r, n, ScaleRight); };
    auto withBias = [&](int r, int n) { return product(r, n) + biasValue(0, n); };
    auto groupMax = [&](int r, int) {
        int best = withBias(r, 0);
        for (int n = 1; n < mxCols; ++n) {
            best = std::max(best, withBias(r, n));
        }
        return best;
    };
    return a.unchanged() && b.unchanged() && sa.unchanged() && sb.unchanged() && c.unchanged() && bias.unchanged() &&
           prior.unchanged() && cscale.unchanged() && plain.matches(product, "Shared MX tail") &&
           acc.matches([&](int r, int n) { return product(r, n) + accumulator(r, n); }, "Shared MX_ACC tail") &&
           biased.matches(withBias, "Shared MX_BIAS tail") && group.matches(groupMax, "Shared MX GroupMax") &&
           row.matches([&](int r, int) { return std::max(groupMax(r, 0), r + 1); }, "Shared MX RowMax") &&
           raw.matches([&](int r, int n) { return product(r, n) + std::ldexp(float(accumulator(r, n)), -(r % 2)); },
                       "Shared MX_ACC cscale and raw_acc");
}

bool checkBf16Mx(int gap)
{
    auto av = [](int r, int k) { return (r - k) * .25f; };
    auto bv = [](int k, int n) { return (k + n) * .125f; };
    Field<__bf16> a(rows, mxCols, gap, av);
    Field<__bf16> b(mxCols, mxCols, gap + 1, bv);
    Field<float> c(rows, mxCols, gap, [](int r, int n) { return (r + n) * .5f; });
    Field<float> bias(1, mxCols, gap, [](int, int n) { return n * .25f; });
    Field<float> plain(rows, mxCols, gap);
    Field<float> acc(rows, mxCols, gap);
    Field<float> biased(rows, mxCols, gap);
    local_bf16_mx_variants(a.data(), a.rowStride(), b.data(), b.rowStride(), c.data(), c.rowStride(), bias.data(),
                           bias.rowStride(), plain.data(), plain.rowStride(), acc.data(), acc.rowStride(),
                           biased.data(), biased.rowStride());
    auto expected = [&](int r, int n) {
        float sum = 0;
        for (int k = 0; k < mxCols; ++k) {
            sum += av(r, k) * bv(k, n);
        }
        return sum;
    };
    return a.unchanged() && b.unchanged() && c.unchanged() && bias.unchanged() &&
           plain.matches(expected, "BF16 MX") &&
           acc.matches([&](int r, int n) { return expected(r, n) + (r + n) * .5f; }, "BF16 MX_ACC") &&
           biased.matches([&](int r, int n) { return expected(r, n) + n * .25f; }, "BF16 MX_BIAS");
}

bool checkHiF4(int gap)
{
    constexpr int hierarchicalGroup = 64;
    constexpr uint8_t hif4One = 4;
    constexpr uint32_t leftScale = 0xffffffc0u;
    constexpr uint32_t rightScale = 0xc0u;
    Field<__fp4_hif4x2> a(sharedRows, hierarchicalGroup, gap, [&](int, int) { return hif4One; });
    Field<__fp4_hif4x2> b(mxCols, hierarchicalGroup, gap, [&](int, int) { return hif4One; });
    Field<uint32_t> sa(sharedRows, 1, gap, [&](int, int) { return leftScale; });
    Field<uint32_t> sb(mxCols, 1, gap, [&](int, int) { return rightScale; });
    Field<float> d(sharedRows, mxCols, gap);
    ptoas_tcore::cpu::runCore([&] {
        const int shard = static_cast<int>(pto::get_thread_idx()) * shardRows;
        hierarchical_mx(a.data(), a.rowStride(), b.data(), b.rowStride(), sa.data(), sa.rowStride(),
                        sb.data(), sb.rowStride(), d.data() + shard * d.rowStride(), d.rowStride());
    });
    constexpr int expected = hierarchicalGroup * 4;
    return a.unchanged() && b.unchanged() && sa.unchanged() && sb.unchanged() &&
           d.matches([&](int, int) { return expected; }, "HiF4 hierarchical scale");
}

template <typename T>
struct QuantOutput {
    Field<T> scalar;
    Field<T> vector;

    explicit QuantOutput(int gap) : scalar(rows, cols, gap), vector(rows, cols, gap) {}

    auto arguments()
    {
        return std::tuple{scalar.data(), scalar.rowStride(), vector.data(), vector.rowStride()};
    }

    template <typename S, typename V>
    bool check(S scalarGolden, V vectorGolden, std::string_view name) const
    {
        return scalar.matches(scalarGolden, name) && vector.matches(vectorGolden, name);
    }
};

int integerQuantInput(int r, int n)
{
    constexpr int kStep = 11;
    constexpr int kCenter = 5;
    return ((r * kCenter + n) % cols - kCenter) * kStep;
}

int floatQuantExponent(int r, int n) { return (r + n) % inner - 2; }
int floatQuantSign(int r, int n) { return (r + n) % 2 ? -1 : 1; }

float floatQuantInput(int r, int n)
{
    return std::ldexp(static_cast<float>(floatQuantSign(r, n)), floatQuantExponent(r, n));
}

constexpr float kScalarScale = 2.f;
constexpr float kIntegerScale = .5f;
constexpr int kScalarOffset = 3;
constexpr int kScalarShift = 3;

int vectorExponent(int col) { return col % 2 ? 2 : -1; }
int vectorOffset(int col) { return col % 2 ? 1 : 2; }
int vectorShift(int col) { return 2 + col % 3; }

uint64_t quantOffset(float scale, unsigned offset)
{
    constexpr unsigned kOffsetBit = 37;
    return (static_cast<uint64_t>(offset) << kOffsetBit) | quantScale(scale);
}

uint64_t quantShift(unsigned shift)
{
    constexpr unsigned kShiftBit = 32;
    return static_cast<uint64_t>(shift - 1) << kShiftBit;
}

template <int OutputMin, int OutputMax, typename Source>
int quantizedInteger(Source src, float scale, int offset)
{
    constexpr int intermediateMin = OutputMin * 2;
    constexpr int intermediateMax = OutputMax * 2 + 1;
    const auto rounded = static_cast<int>(std::nearbyint(src * scale));
    const auto sum = std::clamp(rounded, intermediateMin, intermediateMax) + offset;
    // The Fixp intermediate saturates, then the destination narrows modulo its width.
    constexpr unsigned kResultMask = intermediateMax;
    constexpr int kResultModulus = intermediateMax + 1;
    const unsigned narrowed = static_cast<unsigned>(sum) & kResultMask;
    return static_cast<int>(narrowed) - (narrowed > OutputMax ? kResultModulus : 0);
}

uint8_t quantizedFp8(int r, int n, int scaleExponent, bool hi)
{
    constexpr std::array<uint8_t, 7> kHiF8Powers{0x38, 0x30, 0x18, 0x08, 0x10, 0x20, 0x28};
    constexpr int kMinimumPower = -3;
    constexpr int kE4M3One = 0x38;
    constexpr int kE4M3ExponentStep = 8;
    constexpr uint8_t kSign = 0x80;
    const int power = floatQuantExponent(r, n) + scaleExponent;
    const auto encoded = hi ? kHiF8Powers[power - kMinimumPower] : kE4M3One + kE4M3ExponentStep * power;
    return static_cast<uint8_t>(encoded | (floatQuantSign(r, n) < 0 ? kSign : 0));
}

struct QuantOutputs {
    QuantOutput<int8_t> reqs8;
    QuantOutput<__half> deq;
    QuantOutput<int16_t> shift;
    QuantOutput<__int4x2> s4;
    QuantOutput<int16_t> s16;
    QuantOutput<__bf16> s32bf16;
    QuantOutput<int8_t> f32s8;
    QuantOutput<__hif8> hi;
    QuantOutput<__fp8_e4m3> fp8;
    QuantOutput<float> f32;
    QuantOutput<__half> f16;
    QuantOutput<__bf16> bf16;

    explicit QuantOutputs(int gap)
        : reqs8(gap), deq(gap), shift(gap), s4(gap), s16(gap), s32bf16(gap), f32s8(gap), hi(gap),
          fp8(gap), f32(gap), f16(gap), bf16(gap)
    {}

    auto arguments()
    {
        return std::tuple_cat(reqs8.arguments(), deq.arguments(), shift.arguments(), s4.arguments(), s16.arguments(),
                              s32bf16.arguments(), f32s8.arguments(), hi.arguments(), fp8.arguments(), f32.arguments(),
                              f16.arguments(), bf16.arguments());
    }

    bool checkIntegerModes() const
    {
        constexpr int kS4Min = -8;
        constexpr int kS4Max = 7;
        constexpr int kS8Min = -128;
        constexpr int kS8Max = 127;
        constexpr int kS16Min = -32768;
        constexpr int kS16Max = 32767;
        auto requantScalar = [](int r, int n) {
            return quantizedInteger<kS8Min, kS8Max>(integerQuantInput(r, n), kIntegerScale, kScalarOffset);
        };
        auto requantVector = [](int r, int n) {
            return quantizedInteger<kS8Min, kS8Max>(integerQuantInput(r, n), kIntegerScale, vectorOffset(n));
        };
        auto s4Scalar = [](int r, int n) {
            return quantizedInteger<kS4Min, kS4Max>(integerQuantInput(r, n), kIntegerScale, kScalarOffset);
        };
        auto s4Vector = [](int r, int n) {
            return quantizedInteger<kS4Min, kS4Max>(integerQuantInput(r, n), kIntegerScale, vectorOffset(n));
        };
        auto s16Scalar = [](int r, int n) {
            return quantizedInteger<kS16Min, kS16Max>(integerQuantInput(r, n), kIntegerScale, kScalarOffset);
        };
        auto s16Vector = [](int r, int n) {
            return quantizedInteger<kS16Min, kS16Max>(integerQuantInput(r, n), kIntegerScale, vectorOffset(n));
        };
        auto s8Scalar = [](int r, int n) {
            return quantizedInteger<kS8Min, kS8Max>(floatQuantInput(r, n), kIntegerScale, kScalarOffset);
        };
        auto s8Vector = [](int r, int n) {
            return quantizedInteger<kS8Min, kS8Max>(floatQuantInput(r, n), kIntegerScale, vectorOffset(n));
        };
        auto shiftScalar = [](int r, int n) {
            return std::floor(std::ldexp(static_cast<float>(integerQuantInput(r, n)), -kScalarShift));
        };
        auto shiftVector = [](int r, int n) {
            return std::floor(std::ldexp(static_cast<float>(integerQuantInput(r, n)), -vectorShift(n)));
        };
        return reqs8.check(requantScalar, requantVector, "REQS8Pre/VREQS8Pre") &&
               s4.check(s4Scalar, s4Vector, "QF322S4Pre/VQF322S4Pre") &&
               s16.check(s16Scalar, s16Vector, "QF322S16Pre/VQF322S16Pre") &&
               f32s8.check(s8Scalar, s8Vector, "QF322S8Pre/VQF322S8Pre") &&
               shift.check(shiftScalar, shiftVector, "SHIFTS322S16/VSHIFTS322S16");
    }

    bool checkFloatingModes() const
    {
        auto scalarInteger = [](int r, int n) { return integerQuantInput(r, n) * kScalarScale; };
        auto vectorInteger = [](int r, int n) {
            return std::ldexp(static_cast<float>(integerQuantInput(r, n)), vectorExponent(n));
        };
        auto scalarFloat = [](int r, int n) { return floatQuantInput(r, n) * kScalarScale; };
        auto vectorFloat = [](int r, int n) { return std::ldexp(floatQuantInput(r, n), vectorExponent(n)); };
        return deq.check(scalarInteger, vectorInteger, "DEQF16/VDEQF16") &&
               s32bf16.check(scalarInteger, vectorInteger, "QS322BF16Pre/VQS322BF16Pre") &&
               hi.check([](int r, int n) { return quantizedFp8(r, n, 1, true); },
                        [](int r, int n) { return quantizedFp8(r, n, vectorExponent(n), true); },
                        "QF322HIF8Pre/VQF322HIF8Pre") &&
               fp8.check([](int r, int n) { return quantizedFp8(r, n, 1, false); },
                         [](int r, int n) { return quantizedFp8(r, n, vectorExponent(n), false); },
                         "QF322FP8Pre/VQF322FP8Pre") &&
               f32.check(scalarFloat, vectorFloat, "QF322F32Pre/VQF322F32Pre") &&
               f16.check(scalarFloat, vectorFloat, "QF322F16Pre/VQF322F16Pre") &&
               bf16.check(scalarFloat, vectorFloat, "QF322BF16Pre/VQF322BF16Pre");
    }
};

bool checkConversionModes(int gap)
{
    auto identity = [](int r, int k) { return r == k ? 1 : 0; };
    Field<int8_t> ia(rows, inner, gap, identity);
    Field<int8_t> ib(inner, cols, gap, integerQuantInput);
    Field<float> fa(rows, inner, gap, identity);
    Field<float> fb(inner, cols, gap, floatQuantInput);
    Field<uint64_t> vq(1, cols, gap, [](int, int n) { return quantScale(std::ldexp(1.f, vectorExponent(n))); });
    Field<uint64_t> voffset(1, cols, gap, [](int, int n) { return quantOffset(kIntegerScale, vectorOffset(n)); });
    Field<uint64_t> vshift(1, cols, gap, [](int, int n) { return quantShift(vectorShift(n)); });
    QuantOutputs out(gap);
    auto inputs = std::tuple{ia.data(), ia.rowStride(), ib.data(), ib.rowStride(), fa.data(), fa.rowStride(),
                             fb.data(), fb.rowStride(), quantScale(kScalarScale), vq.data(), vq.rowStride(),
                             quantOffset(kIntegerScale, kScalarOffset), voffset.data(), voffset.rowStride(),
                             quantShift(kScalarShift), vshift.data(), vshift.rowStride()};
    std::apply(quant_mode_signatures, std::tuple_cat(inputs, out.arguments()));
    return ia.unchanged() && ib.unchanged() && fa.unchanged() && fb.unchanged() && vq.unchanged() &&
           voffset.unchanged() && vshift.unchanged() && out.checkIntegerModes() && out.checkFloatingModes();
}

template <int Rows, int Cols, class Tile, class T>
void loadUniform(Tile& tile, T value)
{
    std::array<T, Rows * Cols> elements;
    elements.fill(value);
    pto::global_tensor<T, pto::RowMajor<Rows, Cols>> gm(elements.data());
    pto::TLOAD(tile, gm);
}

// The SDK also permits a Left-role scale when both scale and vector positions look like Left operands.
bool checkLeftRoleScale(int gap)
{
    constexpr uint8_t encodedBOne = 0x3c;
    constexpr int rightMultiplier = 2;
    constexpr unsigned scaleBMask = 2;
    __fp8_e5m2 one{};
    one.data = encodedBOne;
    __fp8_e8m0 twice{};
    twice.data = scaleOne + 1;
    pto::CubeTileM16<__half, 1, mxInner> vector;
    pto::CubeTileN8<__fp8_e5m2, mxInner, mxCols> matrix;
    pto::CubeTileM32<__fp8_e8m0, mxCols, 1> rightScale;
    pto::CubeAccumulatorM16<float, 1, mxCols> result;
    loadUniform<1, mxInner>(vector, static_cast<__half>(1));
    loadUniform<mxInner, mxCols>(matrix, one);
    loadUniform<mxCols, 1>(rightScale, twice);
    pto::fixp::NoOperand noLeftScale;
    pto::TGEMV_MX<scaleBMask>(result, matrix, rightScale, vector, noLeftScale, pto::fixp::keep_acc());
    Field<float> output(1, mxCols, gap);
    pto::global_tensor<float, pto::RowMajor<1, pto::DYNAMIC>> gm(output.data(), 1, mxCols, output.rowStride());
    pto::TSTORE(gm, result);
    return output.matches([](int, int) { return rightMultiplier * mxInner; }, "GEMV with Left-role B scale");
}

constexpr int kGemvDepth = 33;
constexpr int kGemvWide = 35;
constexpr int kGemvCols = 17;
constexpr int kGemvGroups = 5;
constexpr int kSigned8Min = -128;
constexpr int kSigned8Max = 127;

int signedGemvInput(int, int k) { return (k % 7) - 3; }
int signedGemvWeights(int k, int n) { return ((k + 2 * n) % 13) - 8; }

int signedGemvDot(int n)
{
    int sum = 0;
    for (int k = 0; k < kGemvDepth; ++k) {
        sum += signedGemvInput(0, k) * signedGemvWeights(k, n);
    }
    return sum;
}

bool checkSignedGemv(int gap)
{
    Field<int16_t> a(1, kGemvDepth, gap, signedGemvInput);
    Field<int16_t> b(kGemvDepth, kGemvCols, gap + 1, signedGemvWeights);
    Field<int32_t> c(1, kGemvCols, gap, [](int, int n) { return n - kGemvCols; });
    Field<int32_t> v(1, kGemvCols, gap, [](int, int n) { return 2 * n; });
    Field<int32_t> plain(1, kGemvCols, gap);
    Field<int32_t> acc(1, kGemvCols, gap);
    Field<int32_t> bias(1, kGemvCols, gap);
    gemv_basic_i16(a.data(), a.rowStride(), b.data(), b.rowStride(), c.data(), c.rowStride(), v.data(),
                   v.rowStride(), plain.data(), plain.rowStride(), acc.data(), acc.rowStride(),
                   bias.data(), bias.rowStride());
    return a.unchanged() && b.unchanged() && c.unchanged() && v.unchanged() &&
           plain.matches([](int, int n) { return signedGemvDot(n); }, "signed GEMV") &&
           acc.matches([](int, int n) { return signedGemvDot(n) + n - kGemvCols; }, "signed GEMV_ACC") &&
           bias.matches([](int, int n) { return signedGemvDot(n) + 2 * n; }, "signed GEMV_BIAS");
}

bool checkVectorIntegerGemv(int gap)
{
    Field<int8_t> a(1, kGemvDepth, gap, signedGemvInput);
    Field<int8_t> b(kGemvDepth, kGemvCols, gap + 1, signedGemvWeights);
    auto scale = [](int col) { return col % 2 ? .5f : 2.f; };
    Field<uint64_t> q(1, kGemvCols, gap, [&](int, int n) { return quantOffset(scale(n), vectorOffset(n)); });
    Field<uint64_t> f(1, kGemvCols, gap, [&](int, int n) { return quantScale(scale(n)); });
    Field<int8_t> signed8(1, kGemvCols, gap);
    Field<__half> half(1, kGemvCols, gap);
    gemv_integer_vector_quant(a.data(), a.rowStride(), b.data(), b.rowStride(), q.data(), q.rowStride(),
                              f.data(), f.rowStride(), signed8.data(), signed8.rowStride(), half.data(),
                              half.rowStride());
    auto req = [&](int, int n) {
        return quantizedInteger<kSigned8Min, kSigned8Max>(signedGemvDot(n), scale(n), vectorOffset(n));
    };
    return a.unchanged() && b.unchanged() && q.unchanged() && f.unchanged() &&
           signed8.matches(req, "GEMV VREQS8Pre") &&
           half.matches([&](int, int n) { return signedGemvDot(n) * scale(n); }, "GEMV VDEQF16");
}

bool checkFractionalGemv(int gap)
{
    constexpr std::array<float, 4> kValues{.25f, .5f, 1.5f, 3.5f};
    constexpr std::array<uint8_t, 4> kE3M2{0x04, 0x08, 0x0e, 0x13};
    constexpr std::array<uint8_t, 4> kE2M3{0x02, 0x04, 0x0c, 0x16};
    constexpr uint8_t kSign = 0x20;
    auto aSlot = [](int k) { return k % 4; };
    auto bSlot = [](int k, int n) { return (k + n + (n >> 1)) % 4; };
    auto aNegative = [](int k) { return k % 5 == 0; };
    auto bNegative = [](int k, int n) { return (k + n) % 3 == 0; };
    Field<__fp6_e3m2> a(1, kGemvDepth, gap, [&](int, int k) {
        return kE3M2[aSlot(k)] | (aNegative(k) ? kSign : 0);
    });
    Field<__fp6_e2m3> b(kGemvDepth, kGemvCols, gap + 1, [&](int k, int n) {
        return kE2M3[bSlot(k, n)] | (bNegative(k, n) ? kSign : 0);
    });
    Field<float> c(1, kGemvCols, gap, [](int, int n) { return n * .125f; });
    Field<float> v(1, kGemvCols, gap, [](int, int n) { return n * -.25f; });
    Field<float> plain(1, kGemvCols, gap);
    Field<float> acc(1, kGemvCols, gap);
    Field<float> biased(1, kGemvCols, gap);
    gemv_basic_fp6(a.data(), a.rowStride(), b.data(), b.rowStride(), c.data(), c.rowStride(),
                   v.data(), v.rowStride(), plain.data(), plain.rowStride(), acc.data(), acc.rowStride(),
                   biased.data(), biased.rowStride());
    auto expected = [&](int, int n) {
        float sum = 0;
        for (int k = 0; k < kGemvDepth; ++k) {
            const float term = kValues[aSlot(k)] * kValues[bSlot(k, n)];
            sum += aNegative(k) == bNegative(k, n) ? term : -term;
        }
        return sum;
    };
    return a.unchanged() && b.unchanged() && c.unchanged() && v.unchanged() &&
           plain.matches(expected, "fractional FP6 GEMV") &&
           acc.matches([&](int r, int n) { return expected(r, n) + n * .125f; }, "fractional FP6 GEMV_ACC") &&
           biased.matches([&](int r, int n) { return expected(r, n) - n * .25f; }, "fractional FP6 GEMV_BIAS");
}

float largeGemvVector(int, int k) { return k == 0 ? 1.f : (k % 5 - 2) * .25f; }
float largeGemvMatrix(int k, int n)
{
    constexpr int kCenter = 17;
    constexpr int kSpacing = 40;
    return k == 0 ? (n - kCenter) * kSpacing + .5f : ((k + n) % 7 - 3) * .5f;
}
float largeGemvDot(int, int n)
{
    float sum = 0;
    for (int k = 0; k < kGemvDepth; ++k) {
        sum += largeGemvVector(0, k) * largeGemvMatrix(k, n);
    }
    return sum;
}

template <typename Predicate>
float gemvGroupMax(int g, Predicate value)
{
    const int begin = g * groupWidth;
    float best = value(begin);
    for (int n = begin + 1; n < std::min(kGemvWide, (g + 1) * groupWidth); ++n) {
        best = std::max(best, value(n));
    }
    return best;
}

bool checkLargeGemv(int gap)
{
    constexpr float kSlope = .5f;
    constexpr float kRowPrior = -1024;
    auto quant = [](int n) { return n % 2 ? .5f : 2.f; };
    auto slope = [](int n) { return n % 2 ? 1.f : .5f; };
    auto acc = [](int n) { return (n - kGemvCols) * .125f; };
    auto bias = [](int n) { return (kGemvCols - n) * .25f; };
    Field<float> a(1, kGemvDepth, gap, largeGemvVector);
    Field<float> b(kGemvDepth, kGemvWide, gap + 1, largeGemvMatrix);
    Field<float> c(1, kGemvWide, gap, [&](int, int n) { return acc(n); });
    Field<float> v(1, kGemvWide, gap, [&](int, int n) { return bias(n); });
    Field<uint64_t> q(1, kGemvWide, gap, [&](int, int n) { return quantOffset(quant(n), vectorOffset(n)); });
    Field<uint64_t> slopes(1, kGemvWide, gap, [&](int, int n) { return activationScale(slope(n)); });
    Field<__half> prior(1, 1, gap, [](int, int) { return kRowPrior; });
    Field<float> raw(1, kGemvWide, gap);
    Field<__bf16> bf16(1, kGemvWide, gap);
    Field<int8_t> vector(1, kGemvWide, gap);
    Field<int8_t> biasedQuant(1, kGemvWide, gap);
    Field<__half> converted(1, kGemvWide, gap);
    Field<__half> row(1, 1, gap);
    Field<__half> group(1, kGemvGroups, gap);
    Field<__half> accOut(1, kGemvWide, gap);
    Field<__half> biased(1, kGemvWide, gap);
    gemv_large_fixp(a.data(), a.rowStride(), b.data(), b.rowStride(), c.data(), c.rowStride(), v.data(),
                    v.rowStride(), q.data(), q.rowStride(), slopes.data(), slopes.rowStride(), prior.data(),
                    prior.rowStride(), activationScale(kSlope), raw.data(), raw.rowStride(), bf16.data(),
                    bf16.rowStride(), vector.data(), vector.rowStride(), converted.data(), converted.rowStride(),
                    row.data(), row.rowStride(), group.data(), group.rowStride(), accOut.data(), accOut.rowStride(),
                    biased.data(), biased.rowStride(), biasedQuant.data(), biasedQuant.rowStride());
    auto groupGolden = [&](int, int g) {
        return gemvGroupMax(
            g, [](int n) { return std::fabs(static_cast<float>(static_cast<__half>(largeGemvDot(0, n)))); });
    };
    auto vectorGolden = [&](int, int n) {
        const float value = largeGemvDot(0, n);
        return quantizedInteger<kSigned8Min, kSigned8Max>(value, value < 0 ? slope(n) : quant(n), vectorOffset(n));
    };
    auto biasGolden = [&](int, int n) {
        const float value = largeGemvDot(0, n) + bias(n);
        return quantizedInteger<kSigned8Min, kSigned8Max>(value, value < 0 ? kSlope : quant(n), vectorOffset(n));
    };
    auto convertedAcc = [&](int r, int n) {
        const float sum = largeGemvDot(r, n) + acc(n);
        return sum < 0 ? sum * kSlope : sum;
    };
    auto convertedBias = [&](int r, int n) {
        const float sum = largeGemvDot(r, n) + bias(n);
        return sum < 0 ? sum * slope(n) : sum;
    };
    return a.unchanged() && b.unchanged() && c.unchanged() && v.unchanged() && prior.unchanged() &&
           q.unchanged() && slopes.unchanged() && raw.matches(largeGemvDot, "long GEMV raw") &&
           bf16.matches([](int r, int n) { return relu(largeGemvDot(r, n)); }, "GEMV BF16 rounding") &&
           vector.matches(vectorGolden, "GEMV vector requantization endpoints") &&
           converted.matches(largeGemvDot, "GEMV F16 conversion") &&
           group.matches(groupGolden, "GEMV max_abs group tail") &&
           row.matches([](int, int) { return std::abs(kRowPrior); }, "GEMV max_abs row_in") &&
           accOut.matches(convertedAcc, "converted GEMV_ACC") &&
           biased.matches(convertedBias, "converted GEMV_BIAS") &&
           biasedQuant.matches(biasGolden, "quantized GEMV_BIAS");
}

bool checkLargeRightScale(int gap)
{
    constexpr int kDepth = 1024;
    constexpr uint8_t kE5M2OneAndHalf = 0x3e;
    constexpr uint8_t kE5M2ThreeQuarters = 0x3a;
    constexpr uint8_t kSign = 0x80;
    auto aValue = [](int, int k) { return (k % 5 - 2) * .25f; };
    auto exponent = [](int n, int group) { return (n + 2 * group) % 3 - 1; };
    auto negative = [](int k, int n) { return (k + n) % 5 == 0; };
    Field<__half> a(1, kDepth, gap, aValue);
    Field<__fp8_e5m2> b(kDepth, mxCols, gap + 1, [&](int k, int n) {
        return (k % 2 ? kE5M2OneAndHalf : kE5M2ThreeQuarters) | (negative(k, n) ? kSign : 0);
    });
    Field<__fp8_e8m0> scale(mxCols, kDepth / mxInner, gap, [&](int n, int group) {
        return scaleOne + exponent(n, group);
    });
    Field<float> out(1, mxCols, gap);
    gemv_right_scale(a.data(), a.rowStride(), b.data(), b.rowStride(), scale.data(), scale.rowStride(),
                     out.data(), out.rowStride());
    auto golden = [&](int, int n) {
        double sum = 0;
        for (int k = 0; k < kDepth; ++k) {
            const float value = k % 2 ? 1.5f : .75f;
            const float signedValue = negative(k, n) ? -value : value;
            sum += aValue(0, k) * std::ldexp(signedValue, exponent(n, k / mxInner));
        }
        return static_cast<float>(sum);
    };
    return a.unchanged() && b.unchanged() && scale.unchanged() && out.matches(golden, "1024-term GEMV MX scale B");
}

template <unsigned Mask, typename Kernel>
bool checkGemvMxTail(Kernel kernel, int gap)
{
    using A = std::conditional_t<Mask == 1, __fp4_e2m1x2, __bf16>;
    using B = std::conditional_t<Mask == 2, __fp4_e2m1x2, __bf16>;
    constexpr int kDepth = 35;
    constexpr int kScaleGroups = 2;
    constexpr int kOutputGroups = 3;
    constexpr float kLeaky = .25f;
    auto aValue = [](int k) { return Mask == 1 ? mxLeftPattern(0, k) : mxLeftPattern(0, k) * .5f; };
    auto bValue = [](int k, int n) { return Mask == 2 ? mxRightPattern(n, k) : mxRightPattern(n, k) * .25f; };
    Field<A> a(1, kDepth, gap, [&](int, int k) {
        if constexpr (Mask == 1) {
            return fp4Unit<true>(mxLeftPattern(0, k));
        } else {
            return aValue(k);
        }
    });
    Field<B> b(kDepth, kGemvCols, gap + 1, [&](int k, int n) {
        if constexpr (Mask == 2) {
            return fp4Unit<true>(mxRightPattern(n, k));
        } else {
            return bValue(k, n);
        }
    });
    Field<__fp8_e8m0> aScale(1, kScaleGroups, gap, [](int r, int g) { return scaleOne + rootScale(r, g); });
    Field<__fp8_e8m0> bScale(kGemvCols, kScaleGroups, gap, [](int n, int g) { return scaleOne + rootScale(n, g); });
    Field<float> c(1, kGemvCols, gap, [](int, int n) { return (n - 8) * .125f; });
    Field<float> bias(1, kGemvCols, gap, [](int, int n) { return n * .25f; });
    Field<__half> prior(1, 1, gap, [](int, int) { return 1; });
    auto slope = [](int n) { return n % 2 ? 0.5f : 0.125f; };
    Field<uint64_t> slopes(1, kGemvCols, gap, [&](int, int n) { return activationScale(slope(n)); });
    Field<__half> plain(1, kGemvCols, gap);
    Field<__half> acc(1, kGemvCols, gap);
    Field<__half> biased(1, kGemvCols, gap);
    Field<__half> row(1, 1, gap);
    Field<__half> group(1, kOutputGroups, gap);
    Field<float> raw(1, kGemvCols, gap);
    auto pair = [](auto& field) { return std::tuple{field.data(), field.rowStride()}; };
    auto input = std::tuple_cat(pair(a), pair(b), pair(c), pair(bias), pair(prior), pair(slopes));
    auto out = std::tuple_cat(std::tuple{activationScale(kLeaky)}, pair(plain), pair(acc), pair(biased),
                              pair(row), pair(group), pair(raw));
    if constexpr (Mask == 0) {
        std::apply(kernel, std::tuple_cat(input, out));
    } else if constexpr (Mask == 1) {
        std::apply(kernel, std::tuple_cat(input, pair(aScale), out));
    } else {
        std::apply(kernel, std::tuple_cat(input, pair(bScale), out));
    }
    auto product = [&](int, int n) {
        float sum = 0;
        for (int k = 0; k < kDepth; ++k) {
            const auto left = std::ldexp(aValue(k), Mask == 1 ? rootScale(0, k / mxInner) : 0);
            const auto right = std::ldexp(bValue(k, n), Mask == 2 ? rootScale(n, k / mxInner) : 0);
            sum += left * right;
        }
        return sum;
    };
    auto groupMax = [&](int, int g) {
        float best = 0;
        for (int n = g * groupWidth; n < std::min(kGemvCols, (g + 1) * groupWidth); ++n) {
            best = std::max(best, std::fabs(product(0, n)));
        }
        return best;
    };
    auto rawAcc = [&](int r, int n) { return product(r, n) + (n - 8) * .125f; };
    auto mxBias = [&](int r, int n) {
        const float value = product(r, n) + n * .25f;
        return value < 0 ? value * slope(n) : value;
    };
    return a.unchanged() && b.unchanged() && aScale.unchanged() && bScale.unchanged() &&
           c.unchanged() && bias.unchanged() && prior.unchanged() && slopes.unchanged() &&
           plain.matches(product, "M32 GEMV MX multi-group tail") && raw.matches(rawAcc, "GEMV MX_ACC raw") &&
           group.matches(groupMax, "GEMV MX GroupMax with tail") &&
           row.matches([&](int, int) { return std::max({1.f, groupMax(0, 0), groupMax(0, 1), groupMax(0, 2)}); },
                       "GEMV MX RowMax") &&
           acc.matches([&](int r, int n) { return rawAcc(r, n) < 0 ? rawAcc(r, n) * kLeaky : rawAcc(r, n); },
                       "GEMV MX_ACC F16 LReLU") &&
           biased.matches(mxBias, "GEMV MX_BIAS F16 PReLU");
}

} // namespace

int main()
{
    constexpr int paddedGap = 7;
    for (int gap : {0, paddedGap}) {
        bool options = checkAux(gap) && checkAccumulator(gap) && checkVectorQuant(gap) &&
                       checkConversionModes(gap) && checkAbsoluteReduction(gap) && checkBasicOptions(gap);
        bool mx = checkPartialMx(partial_tmatmul_mx, rows, gap) && checkPartialMx(partial_tgemv_mx, 1, gap);
        bool shared = checkShared(gap) && checkSharedMx(gap) && checkSharedScaled(gap) && checkTriangleTail(gap) &&
                      checkImplicitGroup(gap) && checkOneTranspose(matrix_transpose_a, true, gap) &&
                      checkOneTranspose(matrix_transpose_b, false, gap) &&
                      checkAccBiasShards(shared_acc_bias, true, gap) &&
                      checkAccBiasShards(cooperative_acc_bias, false, gap);
        bool inputs = checkGemv(gap) && checkHiF4(gap) && checkLeftRoleScale(gap) &&
                      checkLowPrecision<__half>(basic_f16, gap, "257-term f16") &&
                      checkLowPrecision<__bf16>(basic_bf16, gap, "257-term bf16");
        const bool expanded = checkConvertedAcc(gap) && checkBf16Mx(gap) &&
                              checkSharedMxTail<false, true>(shared_mx_fp4_tail, gap) &&
                              checkSharedMxTail<true, true>(shared_mx_hif4_tail, gap) &&
                              checkSharedMxTail<false, false>(shared_mx_left_scale, gap);
        const bool gemv = checkSignedGemv(gap) && checkVectorIntegerGemv(gap) && checkFractionalGemv(gap) &&
                          checkLargeGemv(gap) && checkLargeRightScale(gap) &&
                          checkGemvMxTail<0>(gemv_mx_m32_mask0, gap) && checkGemvMxTail<1>(gemv_mx_m32_mask1, gap) &&
                          checkGemvMxTail<2>(gemv_mx_m32_mask2, gap);
        if (!options || !mx || !shared || !inputs || !expanded || !gemv) {
            return 1;
        }
    }
    std::cout << "TCore matrix options, shared operands and selective MX scales passed\n";
    return 0;
}
