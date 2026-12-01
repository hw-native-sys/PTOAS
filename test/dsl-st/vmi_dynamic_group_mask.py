#!/usr/bin/env python3
# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check runtime grouped predicates on A5 byte/halfword selects and byte histograms."""

from functools import partial

import numpy as np

from common import auto_main, golden_output_case
from ptodsl import pto


def make_kernel(name, op, width, bins, lanes, groups):
    """Build a kernel with a runtime count and one grouped-mask consumer."""
    dtype = pto.ui8 if width == 8 else pto.ui16
    output_type = dtype if op == "select" else pto.ui16
    outputs = lanes if op == "select" else bins
    src_bytes = lanes * (width // 8)
    out_bytes = outputs * (1 if output_type == pto.ui8 else 2)

    @pto.jit(name=name, kernel_kind="vector", target="a5", backend="vpto", mode="explicit", insert_sync=False)
    def kernel(src: pto.ptr(dtype, "gm"), alt: pto.ptr(output_type, "gm"),
               dst: pto.ptr(output_type, "gm"), count: pto.index):
        x = pto.castptr(pto.i64(0), pto.ptr(dtype, "ub"))
        y = pto.castptr(pto.i64(1024), pto.ptr(output_type, "ub"))
        z = pto.castptr(pto.i64(2048), pto.ptr(output_type, "ub"))
        pto.mte_gm_ub(src, x, 0, src_bytes, nburst=(1, src_bytes, src_bytes))
        pto.mte_gm_ub(alt, y, 0, out_bytes, nburst=(1, out_bytes, out_bytes))
        pto.set_flag("MTE2", "V", event_id=0)
        pto.wait_flag("MTE2", "V", event_id=0)
        with pto.vecscope():
            data = pto.vmi.vload(x, 0, size=lanes)
            other = pto.vmi.vload(y, 0, size=outputs)
            mask = pto.vmi.create_mask(count, size=lanes, group=groups)
            if op == "select":
                result = pto.vmi.vsel(mask, data, other)
            elif op == "vchist":
                result = pto.vmi.vchist(other, data, mask)
            else:
                result = pto.vmi.vdhist(other, data, mask)
            pto.vmi.vstore(result, z, 0)
        pto.set_flag("V", "MTE3", event_id=0)
        pto.wait_flag("V", "MTE3", event_id=0)
        pto.mte_ub_gm(z, dst, out_bytes, nburst=(1, out_bytes, out_bytes))
        pto.pipe_barrier(pto.Pipe.ALL)

    return kernel


def expected(src, alt, *, op, count, group_size):
    active = np.arange(src.size) % group_size < count
    if op == "select":
        return np.where(active, src, alt)
    counts = np.bincount(src[active], minlength=256)[:alt.size]
    if op == "vchist":
        counts = np.cumsum(counts)
    return (alt + counts).astype(np.uint16)


def make_cases(op, width, bins, lanes, groups, partial_count):
    name = f"group_mask_{op}_b{width}_{bins}"
    if groups == 4:
        name += "_g4"
    kernel = make_kernel(name, op, width, bins, lanes, groups)
    group_size = lanes // groups
    dtype = np.uint8 if width == 8 else np.uint16
    src = (np.arange(lanes) * 73 + 11).astype(dtype)
    if op == "select":
        alt = np.bitwise_not(src)
    else:
        alt = np.arange(bins, dtype=np.uint16)
    return [
        golden_output_case(
            f"{name}_count{count}", kernel,
            inputs=[src, alt], expected=partial(expected, op=op, count=count, group_size=group_size),
            launch_args=[count], rtol=0, atol=0,
        )
        for count in (0, partial_count, group_size)
    ]


CASES = []
for width in (8, 16):
    CASES.extend(make_cases("select", width, 0, lanes=64, groups=4, partial_count=7))
    CASES.extend(make_cases("select", width, 0, lanes=256, groups=1, partial_count=137))
for histogram in ("vchist", "vdhist"):
    for bins in (128, 256):
        CASES.extend(make_cases(histogram, 8, bins, lanes=256, groups=4, partial_count=17))
        CASES.extend(make_cases(histogram, 8, bins, lanes=256, groups=2, partial_count=73))

auto_main(globals())
