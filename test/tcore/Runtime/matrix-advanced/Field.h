// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#ifndef PTO_TEST_TCORE_MATRIX_ADVANCED_FIELD_H
#define PTO_TEST_TCORE_MATRIX_ADVANCED_FIELD_H

#include <pto/pto-inst.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

namespace tcore_test {

template <typename T>
class Field {
public:
    Field(int h, int w, int gap) : height(h), width(w), stride(w + gap), storage(guard * 2 + height * pitch())
    {
        auto bytes = std::as_writable_bytes(std::span(storage));
        std::fill(bytes.begin(), bytes.end(), std::byte{poison});
        initial = storage;
    }

    template <typename F>
    Field(int h, int w, int gap, F f) : Field(h, w, gap)
    {
        fill(f);
        initial = storage;
    }

    T* data() { return storage.data() + guard; }
    int rowStride() const { return stride; }

    bool unchanged() const { return sameBytes(initial); }

    template <typename F>
    bool matches(F golden, std::string_view name) const
    {
        Field expected = *this;
        expected.storage = initial;
        expected.fill(golden);
        if (sameBytes(expected.storage)) {
            return true;
        }
        std::cerr << name << " differs from its guarded reference\n";
        return false;
    }

private:
    static constexpr int guard = 7;
    static constexpr uint8_t poison = 0x55;
    static constexpr bool packed = std::is_same_v<T, __fp4_hif4x2> || std::is_same_v<T, __int4x2> ||
                                   std::is_same_v<T, __fp4_e1m2x2> || std::is_same_v<T, __fp4_e2m1x2> ||
                                   std::is_same_v<T, __uint4x2>;
    int pitch() const { return packed ? (stride + 1) >> 1 : stride; }
    bool sameBytes(const std::vector<T>& other) const
    {
        return std::ranges::equal(std::as_bytes(std::span(storage)), std::as_bytes(std::span(other)));
    }
    template <typename F>
    void fill(F f)
    {
        for (int r = 0; r < height; ++r) {
            for (int c = 0; c < width; ++c) {
                auto value = f(r, c);
                if constexpr (packed) {
                    constexpr unsigned laneBits = 4;
                    constexpr unsigned laneMask = 0xf;
                    unsigned shift = (c & 1) * laneBits;
                    auto& byte = data()[r * pitch() + (c >> 1)].data;
                    byte = static_cast<uint8_t>((byte & ~(laneMask << shift)) | ((value & laneMask) << shift));
                } else if constexpr (std::is_same_v<T, __fp8_e4m3> || std::is_same_v<T, __fp8_e5m2> ||
                                     std::is_same_v<T, __fp8_e8m0> || std::is_same_v<T, __hif8> ||
                                     std::is_same_v<T, __fp6_e3m2> || std::is_same_v<T, __fp6_e2m3>) {
                    data()[r * stride + c].data = static_cast<uint8_t>(value);
                } else {
                    data()[r * stride + c] = static_cast<T>(value);
                }
            }
        }
    }
    int height;
    int width;
    int stride;
    std::vector<T> storage;
    std::vector<T> initial;
};

} // namespace tcore_test

#endif
