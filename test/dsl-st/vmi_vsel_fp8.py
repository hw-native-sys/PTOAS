#!/usr/bin/env python3
# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Check both FP8 vsel arms bit for bit with a runtime prefix mask."""

import numpy as np

from common import auto_main, golden_output_case
from ptodsl import pto


def make_cases(fmt, dtype, lanes):
    name = f"vmi_vsel_{fmt}_{lanes}"

    @pto.jit(name=name, kernel_kind="vector", target="a5", backend="vpto", mode="explicit", insert_sync=False)
    def kernel(src: pto.ptr(pto.ui8, "gm"), dst: pto.ptr(pto.ui8, "gm"), count: pto.index):
        # DMA raw bytes so the host never interprets or canonicalizes FP8 NaNs.
        src_bytes = pto.castptr(pto.i64(0), pto.ptr(pto.ui8, "ub"))
        dst_bytes = pto.castptr(pto.i64(512), pto.ptr(pto.ui8, "ub"))
        src_fp8 = pto.castptr(pto.i64(0), pto.ptr(dtype, "ub"))
        dst_fp8 = pto.castptr(pto.i64(512), pto.ptr(dtype, "ub"))
        pto.mte_gm_ub(src, src_bytes, 0, 512, nburst=(1, 512, 512))
        pto.set_flag("MTE2", "V", event_id=0)
        pto.wait_flag("MTE2", "V", event_id=0)
        with pto.vecscope():
            active = pto.vmi.create_mask(count, size=lanes)
            new = pto.vmi.vload(src_fp8, 0, size=lanes)
            old = pto.vmi.vload(src_fp8, 256, size=lanes)
            result = pto.vmi.vsel(active, new, old)
            pto.vmi.vstore(result, dst_fp8, 0)
        pto.set_flag("V", "MTE3", event_id=0)
        pto.wait_flag("V", "MTE3", event_id=0)
        pto.mte_ub_gm(dst_bytes, dst, lanes, nburst=(1, lanes, lanes))
        pto.pipe_barrier(pto.Pipe.ALL)

    # Cover every byte at VL=256. The first three include -0 and a NaN.
    new = np.uint8(0x80) - np.arange(256, dtype=np.uint8)
    old = new ^ 0xff
    src = np.concatenate((new, old))
    for count in ((0, 1) if lanes == 1 else (0, 3, lanes)):
        expected = np.concatenate((new[:count], old[count:lanes]))
        yield golden_output_case(
            f"{name}_active{count}", kernel, inputs=[src], expected=expected,
            launch_args=[count], rtol=0, atol=0,
        )


CASES = [
    case
    for fmt, dtype in (("e4m3fn", pto.f8e4m3), ("e5m2", pto.f8e5m2))
    for lanes in (1, 64, 128, 256)
    for case in make_cases(fmt, dtype, lanes)
]

auto_main(globals())
