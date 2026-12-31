// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "generated.cpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
bool checkWindow(int gap, bool broadcast)
{
    constexpr int side = 8;
    constexpr int rows = 7;
    constexpr int cols = 5;
    constexpr int maxGap = 7;
    constexpr int capacity = side * (side + maxGap) + 2;
    constexpr float sentinel = -1234.5f;
    std::array<float, capacity> x;
    std::array<float, capacity> y;
    x.fill(sentinel);
    y.fill(sentinel);
    auto golden = y;
    const int pitch = side + gap;
    const int outPitch = cols + gap;
    for (int r = 0; r < side; ++r) {
        for (int c = 0; c < side; ++c) {
            x[1 + r * pitch + c] = static_cast<float>(r * side + c + 1);
        }
    }
    const auto original = x;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            golden[1 + r * outPitch + c] = original[1 + (broadcast ? pitch : (r + 1) * pitch + 2) + c];
        }
    }
    if (broadcast) {
        broadcast_window(x.data() + 1, pitch, y.data() + 1, outPitch);
    } else {
        copy_window(x.data() + 1, pitch, y.data() + 1, outPitch, 1);
    }
    return x == original && y == golden;
}

bool checkStorePitch(int parentPitch, int64_t pitch, bool expectRejection)
{
    constexpr int cols = 4;
    constexpr int maxPitch = 7;
    constexpr float sentinel = -1.0f;
    std::array<float, 2 * cols> input{1, 2, 3, 4, 5, 6, 7, 8};
    const auto original = input;
    // Keep guards on both sides. With parentPitch=4, a wrong second row at offset 16 is in the trailing guard.
    std::array<float, 1 + 4 * maxPitch + cols> output;
    output.fill(sentinel);
    auto golden = output;
    if (!expectRejection) {
        std::copy_n(input.begin(), cols, golden.begin() + 1);
        std::copy_n(input.begin() + cols, cols, golden.begin() + 1 + parentPitch);
    }
    bool rejected = false;
    try {
        copy_into_window(input.data(), cols, output.data() + 1, parentPitch, pitch);
    } catch (const std::invalid_argument& error) {
        rejected = std::string_view(error.what()) == "partition row stride must be zero or match the parent GM view";
    }
    return rejected == expectRejection && input == original && output == golden;
}
} // namespace

int main()
{
    for (int gap : {0, 7}) {
        if (!checkWindow(gap, false) || !checkWindow(gap, true)) {
            std::cerr << "partition value, input, padding or guard mismatch\n";
            return 1;
        }
    }
    if (!checkStorePitch(4, 4, false) || !checkStorePitch(7, 7, false) || !checkStorePitch(4, 16, true) ||
        !checkStorePitch(4, 12, true) || !checkStorePitch(7, 4, true) || !checkStorePitch(0, 4, true) ||
        !checkStorePitch(4, (int64_t{1} << 32) + 4, true)) {
        std::cerr << "partition store stride, rejection or guard mismatch\n";
        return 1;
    }
    std::cout << "PASS: inherited, zero and explicit GM row strides\n";
    return 0;
}
