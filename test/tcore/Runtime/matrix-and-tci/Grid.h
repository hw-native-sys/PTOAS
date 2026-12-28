// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#ifndef PTO_TEST_TCORE_MATRIX_AND_TCI_GRID_H
#define PTO_TEST_TCORE_MATRIX_AND_TCI_GRID_H

// Some runners instrument PTO-C before including the generated kernel.
#if defined(PTO_CPU_SIM_TARGET_TCORE) && !defined(PTO_CPU_SIM_TARGET_LINX)
#define PTO_CPU_SIM_TARGET_LINX PTO_CPU_SIM_TARGET_TCORE
#endif
#include <pto/pto-inst.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

namespace tcore_test {

template <typename T>
class Grid {
public:
    Grid(int rows, int cols, int gap)
        : stride(cols + gap),
          carriersPerRow(isPacked ? (stride + 1) / 2 : stride),
          storage(rows * carriersPerRow + 2 * guardSize)
    {
        for (T& item : storage) {
            if constexpr (isEncodedCarrier) {
                item.data = sentinel;
            } else {
                item = static_cast<T>(sentinel);
            }
        }
    }

    T* data() { return storage.data() + guardSize; }
    int rowStride() const { return stride; }

    void set(int row, int col, int value)
    {
        if constexpr (isPacked) {
            auto& carrier = data()[row * carriersPerRow + col / 2];
            unsigned nibble = static_cast<unsigned>(value);
            if constexpr (!std::is_same_v<T, __uint4x2>) {
                constexpr unsigned one = std::is_same_v<T, __fp4_e2m1x2> ? 0x2 : 0x4;
                nibble = value == 0 ? 0 : value < 0 ? one | 0x8 : one;
            }
            unsigned shift = static_cast<unsigned>(col % 2) * 4;
            carrier.data = static_cast<uint8_t>((carrier.data & ~(0xfu << shift)) | (nibble << shift));
        } else {
            auto& item = data()[row * carriersPerRow + col];
            if constexpr (isWideFloat) {
                item.data = std::bit_cast<uint32_t>(static_cast<float>(value));
            } else if constexpr (isSixBit) {
                constexpr unsigned one = std::is_same_v<T, __fp6_e3m2> ? 0x0c : 0x08;
                constexpr unsigned sign = 0x20;
                item.data = value == 0 ? 0 : value < 0 ? one | sign : one;
            } else if constexpr (isFp8) {
                item.data = value == 0 ? 0 : value < 0 ? fp8One | 0x80 : fp8One;
            } else if constexpr (isRawFp8) {
                item.data = static_cast<uint8_t>(value);
            } else {
                item = static_cast<T>(value);
            }
        }
    }

    bool unchanged(const Grid& baseline) const
    {
        return std::ranges::equal(std::as_bytes(std::span(storage)), std::as_bytes(std::span(baseline.storage)));
    }

    template <typename Golden>
    bool check(int rows, int cols, Golden golden, std::string_view name) const
    {
        for (size_t i = 0; i < storage.size(); ++i) {
            int offset = static_cast<int>(i) - guardSize;
            double expected = sentinel;
            if (offset >= 0 && offset < rows * stride && offset % stride < cols) {
                expected = golden(offset / stride, offset % stride);
            }
            double actual = static_cast<double>(storage[i]);
            if (!std::isfinite(actual) || std::abs(actual - expected) > 1e-6) {
                std::cerr << name << " mismatch at buffer index " << i << " with row stride " << stride << ": expected "
                          << expected << ", got " << actual << "\n";
                return false;
            }
        }
        return true;
    }

private:
    static constexpr int guardSize = 8;
    static constexpr int sentinel = 113;
    static constexpr bool isWideFloat = std::is_same_v<T, __tf32> || std::is_same_v<T, __hf32>;
    static constexpr bool isSixBit = std::is_same_v<T, __fp6_e3m2> || std::is_same_v<T, __fp6_e2m3>;
    static constexpr bool isPacked =
        std::is_same_v<T, __fp4_e2m1x2> || std::is_same_v<T, __fp4_e1m2x2> || std::is_same_v<T, __uint4x2>;
    static constexpr bool isFp8 =
        std::is_same_v<T, __fp8_e4m3> || std::is_same_v<T, __fp8_e5m2> || std::is_same_v<T, __hif8>;
    static constexpr uint8_t fp8One = std::is_same_v<T, __hif8> ? 0x08 : (std::is_same_v<T, __fp8_e4m3> ? 0x38 : 0x3c);
    static constexpr bool isRawFp8 =
        std::is_same_v<T, __fp8_e8m0> || std::is_same_v<T, __fp8_e6m2> || std::is_same_v<T, __fp8_rcpe6m2>;
    static constexpr bool isEncodedCarrier = isPacked || isWideFloat || isSixBit || isFp8 || isRawFp8;

    int stride;
    int carriersPerRow;
    std::vector<T> storage;
};

} // namespace tcore_test

#endif
