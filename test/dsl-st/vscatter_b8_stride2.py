#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import numpy as np

from common import auto_main, golden_output_case
from ptodsl import pto

CANARY = 173
GUARD_BYTES = 32


def _kernel(name, lanes, dynamic, shifted=False):
    output_start = GUARD_BYTES if shifted else 0
    output_bytes = output_start + 2 * lanes + GUARD_BYTES

    @pto.jit(name=name, target="a5", backend="vpto", mode="explicit",
             kernel_kind="vector", insert_sync=False)
    def kernel(even_input: pto.ptr(pto.ui8, "gm"),
               odd_input: pto.ptr(pto.ui8, "gm"),
               initial: pto.ptr(pto.ui8, "gm"),
               output: pto.ptr(pto.ui8, "gm"),
               active: pto.i32):
        even_ub = pto.castptr(pto.i64(0), pto.ptr(pto.ui8, "ub"))
        odd_ub = pto.castptr(pto.i64(256), pto.ptr(pto.ui8, "ub"))
        output_ub = pto.castptr(pto.i64(512), pto.ptr(pto.ui8, "ub"))
        scatter_ub = pto.castptr(pto.i64(512 + output_start - int(shifted)), pto.ptr(pto.ui8, "ub"))

        pto.mte_gm_ub(even_input, even_ub, 0, lanes, nburst=(1, lanes, lanes))
        pto.mte_gm_ub(odd_input, odd_ub, 0, lanes, nburst=(1, lanes, lanes))
        pto.mte_gm_ub(initial, output_ub, 0, output_bytes, nburst=(1, output_bytes, output_bytes))
        pto.set_flag(pto.Pipe.MTE2, pto.Pipe.V, event_id=0)
        pto.wait_flag(pto.Pipe.MTE2, pto.Pipe.V, event_id=0)

        count = active if dynamic else lanes
        mask = pto.vmi.create_mask(count, size=lanes)
        ramp = pto.vmi.vci(pto.i16(0), size=lanes)
        one = pto.vmi.vbrc(pto.i16(1), size=lanes)
        two = pto.vmi.vbrc(pto.i16(2), size=lanes)
        even_offsets = pto.vmi.vmul(ramp, two, mask)
        if shifted:
            even_offsets = pto.vmi.vadd(even_offsets, one, mask)
        odd_offsets = pto.vmi.vadd(even_offsets, one, mask)
        even_values = pto.vmi.vload(even_ub, 0, size=lanes)
        odd_values = pto.vmi.vload(odd_ub, 0, size=lanes)
        if shifted:
            pto.vmi.vscatter(even_values, scatter_ub, even_offsets, mask)
            pto.vmi.vscatter(odd_values, scatter_ub, odd_offsets, mask)
        else:
            pto.vmi.vscatter(odd_values, scatter_ub, odd_offsets, mask)
            pto.vmi.vscatter(even_values, scatter_ub, even_offsets, mask)

        pto.set_flag(pto.Pipe.V, pto.Pipe.MTE3, event_id=0)
        pto.wait_flag(pto.Pipe.V, pto.Pipe.MTE3, event_id=0)
        pto.mte_ub_gm(output_ub, output, output_bytes, nburst=(1, output_bytes, output_bytes))
        pto.pipe_barrier(pto.Pipe.ALL)

    return kernel


def _case(name, kernel, lanes, count, output_start=0):
    even = (np.arange(lanes, dtype=np.uint16) * 13 + 5).astype(np.uint8)
    odd = 255 - even
    initial = np.full(output_start + 2 * lanes + GUARD_BYTES, CANARY, dtype=np.uint8)
    expected = initial.copy()
    active = min(lanes, max(0, count))
    expected[output_start:output_start + 2 * active:2] = even[:active]
    expected[output_start + 1:output_start + 2 * active:2] = odd[:active]
    return golden_output_case(
        name, kernel, inputs=[even, odd, initial], expected=expected,
        launch_args=[count], rtol=0.0, atol=0.0,
    )


_full = _kernel("vscatter_b8_stride2_full", 256, dynamic=False)
_half = _kernel("vscatter_b8_stride2_half", 128, dynamic=True)
_tail = _kernel("vscatter_b8_stride2_tail", 256, dynamic=True)
_shifted_full = _kernel("vscatter_b8_stride2_shifted_full", 256, dynamic=False, shifted=True)
_shifted_half = _kernel("vscatter_b8_stride2_shifted_half", 128, dynamic=True, shifted=True)
_shifted_tail = _kernel("vscatter_b8_stride2_shifted_tail", 256, dynamic=True, shifted=True)
CASES = [
    _case("vscatter_b8_stride2_full_256", _full, 256, 256),
    _case("vscatter_b8_stride2_tail_128", _half, 128, 65),
    _case("vscatter_b8_stride2_empty_128", _half, 128, -1),
    _case("vscatter_b8_stride2_clamped_128", _half, 128, 2147483647),
    _case("vscatter_b8_stride2_tail_256", _tail, 256, 129),
    _case("vscatter_b8_stride2_shifted_full_256", _shifted_full, 256, 256, output_start=GUARD_BYTES),
    _case("vscatter_b8_stride2_shifted_tail_128", _shifted_half, 128, 65, output_start=GUARD_BYTES),
    _case("vscatter_b8_stride2_shifted_tail_256", _shifted_tail, 256, 129, output_start=GUARD_BYTES),
]

auto_main(globals())
