#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Probe: does `pto.vstus` with a zero stream advance touch memory?

The kernel loads 256 bytes of 0xCD from the input buffer and issues
`vstus(advance = 0)` followed by `vstas` onto a 0xAB sentinel output buffer.
The golden keeps the sentinel, so any byte the zero-advance store writes shows
up as a mismatch.
"""

import numpy as np

from common import auto_main, golden_output_case
from ptodsl import pto


ELEMS = 128
BYTES = ELEMS * 4
LANES = 64
IN_UB_OFFSET = 0
OUT_UB_OFFSET = 1024


@pto.jit(
    name="vstus_zero_advance_probe",
    kernel_kind="vector",
    target="a5",
    backend="vpto",
    mode="explicit",
    insert_sync=False,
)
def vstus_zero_advance_probe(
    in_gm: pto.ptr(pto.f32, "gm"),
    seed_gm: pto.ptr(pto.f32, "gm"),
    out_gm: pto.ptr(pto.f32, "gm"),
):
    in_ub = pto.castptr(pto.i64(IN_UB_OFFSET), pto.ptr(pto.f32, "ub"))
    out_ub = pto.castptr(pto.i64(OUT_UB_OFFSET), pto.ptr(pto.f32, "ub"))

    pto.mte_gm_ub(in_gm, in_ub, 0, BYTES, nburst=(1, BYTES, BYTES))
    # The harness zero-initialises the output buffer, so seed the sentinel from a
    # second input: any write by the zero-advance store then becomes visible.
    pto.mte_gm_ub(seed_gm, out_ub, 0, BYTES, nburst=(1, BYTES, BYTES))
    pto.set_flag("MTE2", "V", event_id=0)
    pto.wait_flag("MTE2", "V", event_id=0)

    with pto.vecscope():
        value = pto.vlds(in_ub, 0)
        align = pto.init_align()
        # A real write, then the zero-advance step the generated chain appends,
        # then the flush: the tail must not disturb the committed lanes.
        advanced = pto.vstus(align, pto.i32(4), value, out_ub)
        advanced = pto.vstus(advanced, pto.i32(0), value, pto.addptr(out_ub, 4))
        pto.vstas(advanced, out_ub, pto.i32(4))

    pto.set_flag("V", "MTE3", event_id=0)
    pto.wait_flag("V", "MTE3", event_id=0)
    pto.mte_ub_gm(out_ub, out_gm, BYTES, nburst=(1, BYTES, BYTES))
    pto.pipe_barrier(pto.Pipe.ALL)


@pto.jit(
    name="vstus_zero_advance_bytes_probe",
    kernel_kind="vector",
    target="a5",
    backend="vpto",
    mode="explicit",
    insert_sync=False,
)
def vstus_zero_advance_bytes_probe(
    in_gm: pto.ptr(pto.ui8, "gm"),
    seed_gm: pto.ptr(pto.ui8, "gm"),
    out_gm: pto.ptr(pto.ui8, "gm"),
):
    u8_bytes = 512
    in_ub = pto.castptr(pto.i64(0), pto.ptr(pto.ui8, "ub"))
    out_ub = pto.castptr(pto.i64(1024), pto.ptr(pto.ui8, "ub"))

    pto.mte_gm_ub(in_gm, in_ub, 0, u8_bytes, nburst=(1, u8_bytes, u8_bytes))
    pto.mte_gm_ub(seed_gm, out_ub, 0, u8_bytes, nburst=(1, u8_bytes, u8_bytes))
    pto.set_flag("MTE2", "V", event_id=0)
    pto.wait_flag("MTE2", "V", event_id=0)

    with pto.vecscope():
        value = pto.vlds(in_ub, 0)
        align = pto.init_align()
        advanced = pto.vstus(align, pto.i32(0), value, out_ub)
        pto.vstas(advanced, out_ub, pto.i32(0))

    pto.set_flag("V", "MTE3", event_id=0)
    pto.wait_flag("V", "MTE3", event_id=0)
    pto.mte_ub_gm(out_ub, out_gm, u8_bytes, nburst=(1, u8_bytes, u8_bytes))
    pto.pipe_barrier(pto.Pipe.ALL)



def make_inputs_bytes():
    return [
        np.full((512,), 0xCD, dtype=np.uint8),
        np.full((512,), 0xAB, dtype=np.uint8),
    ]


def make_expected_bytes(filled, seed):
    return seed.copy()


def make_inputs():
    # Only the kernel's input buffer is supplied; the harness allocates the
    # output buffer and initialises it from the expected shape.
    return [
        np.full((ELEMS,), 2.0, dtype=np.float32),
        np.full((ELEMS,), 1.0, dtype=np.float32),
    ]


def make_expected(filled, seed):
    # A zero stream advance must not write anything: the output keeps whatever
    # the harness seeded it with, so the golden is the sentinel pattern.
    expected = np.full((ELEMS,), 1.0, dtype=np.float32)
    expected[:4] = filled[:4]
    return expected


CASES = [
    golden_output_case(
        "vstus_zero_advance_probe",
        vstus_zero_advance_probe,
        inputs=make_inputs,
        expected=make_expected,
        rtol=0.0,
        atol=0.0,
    ),
    golden_output_case(
        "vstus_zero_advance_bytes_probe",
        vstus_zero_advance_bytes_probe,
        inputs=make_inputs_bytes,
        expected=make_expected_bytes,
        rtol=0.0,
        atol=0.0,
    ),
]


auto_main(globals())
