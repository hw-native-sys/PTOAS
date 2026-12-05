#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check stride-2 gather results and exact scatter write coverage."""

import numpy as np
from common import auto_main
from ptodsl import pto


def build_kernel(name, dtype, index_dtype, lanes, channel_stride, byte_count, *, scatter, static_count):
    @pto.jit(name=name, target="a5", backend="vpto", mode="explicit", kernel_kind="vector", insert_sync=False)
    def kernel(src: pto.ptr(dtype, "gm"), dst: pto.ptr(dtype, "gm"), count: pto.i32):
        ub_src = pto.castptr(pto.i64(0), pto.ptr(dtype, "ub"))
        ub_dst = pto.castptr(pto.i64(4096), pto.ptr(dtype, "ub"))
        pto.mte_gm_ub(src, ub_src, 0, byte_count, nburst=(1, byte_count, byte_count))
        pto.mte_gm_ub(dst, ub_dst, 0, byte_count, nburst=(1, byte_count, byte_count))
        pto.set_flag("MTE2", "V", event_id=0)
        pto.wait_flag("MTE2", "V", event_id=0)
        mask = pto.vmi.create_mask(count if static_count is None else static_count, size=lanes)
        ramp = pto.vmi.vci(index_dtype(0), size=lanes)
        ones = pto.vmi.vbrc(index_dtype(1), size=lanes)
        even = pto.vmi.vshl(ramp, pto.i16(1), mask)
        odd = pto.vmi.vor(even, ones, mask)
        if scatter:
            lo = pto.vmi.vload(ub_src, 0, size=lanes)
            hi = pto.vmi.vload(ub_src, channel_stride, size=lanes)
            pto.vmi.vscatter(hi, ub_dst, odd, mask)
            pto.vmi.vscatter(lo, ub_dst, even, mask)
        else:
            hi = pto.vmi.vgather(ub_src, odd, mask)
            lo = pto.vmi.vgather(ub_src, even, mask)
            pto.vmi.vstore(lo, ub_dst, 0, mask)
            pto.vmi.vstore(hi, ub_dst, channel_stride, mask)
        pto.set_flag("V", "MTE3", event_id=0)
        pto.wait_flag("V", "MTE3", event_id=0)
        pto.mte_ub_gm(ub_dst, dst, byte_count, nburst=(1, byte_count, byte_count))
        pto.pipe_barrier(pto.Pipe.ALL)

    return kernel


def make_cases(name, dtype, np_dtype, lanes, *, scatter=False, static_count=None, counts):
    item_bytes = np.dtype(np_dtype).itemsize
    index_dtype = pto.i16 if item_bytes == 2 else pto.i32
    # The second gather store also needs a 32-byte aligned address.
    channel_stride = max(lanes, 32 // item_bytes)
    byte_count = 2 * channel_stride * item_bytes
    kernel = build_kernel(
        name, dtype, index_dtype, lanes, channel_stride, byte_count, scatter=scatter, static_count=static_count
    )

    def check(inputs, expected):
        np.testing.assert_array_equal(inputs[-1].cpu().numpy(), expected)

    def make_input(count):
        # BF16 uses uint16 host buffers to check unchanged bits, including NaN payloads.
        source = ((np.arange(2 * channel_stride) * 157 + 913) ^ 0x7F80).astype(np_dtype)
        canary = np.full_like(source, 127)
        expected = canary.copy()
        active = min(max(count, 0), lanes)
        if scatter:
            expected[:2 * active:2] = source[:active]
            expected[1:2 * active:2] = source[channel_stride:channel_stride + active]
        else:
            expected[:active] = source[:2 * active:2]
            expected[channel_stride:channel_stride + active] = source[1:2 * active:2]
        return [source, canary], expected, [count]

    return [
        dict(name=f"{name}_{count}", kernel=kernel, make_case=lambda count=count: make_input(count), check=check)
        for count in counts
    ]


CASES = [
    *make_cases("gather_bf16", pto.bf16, np.uint16, 64, counts=(0, 17, 64)),
    *make_cases("gather_short_f32", pto.f32, np.float32, 8, counts=(3, 8)),
    *make_cases("gather_short_f16", pto.f16, np.float16, 8, counts=(3, 8)),
    *make_cases("scatter_bf16", pto.bf16, np.uint16, 64, scatter=True, counts=(-(2**31), 0, 17, 63, 2**31 - 1)),
    *make_cases("scatter_i16", pto.i16, np.int16, 64, scatter=True, static_count=17, counts=(17,)),
    *make_cases("scatter_full_i32", pto.i32, np.int32, 64, scatter=True, static_count=64, counts=(64,)),
]

auto_main(globals())
