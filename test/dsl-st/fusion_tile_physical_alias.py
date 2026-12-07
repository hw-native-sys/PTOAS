#!/usr/bin/env python3
# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""A5 level3 tile fusion must not reorder across physically aliasing tile buffers (issue #1801).

At level3 the user owns every UB address, so two ``pto.alloc_tile`` results
with different SSA identities can still cover the same or overlapping bytes.
``OpScheduling`` used to decide RAW/WAR/WAW from SSA identity alone, so a fusion
group that reads ``p`` could be hoisted above an ungrouped write of ``q``
whenever the two tile handles differed -- even when ``q`` overwrote the bytes
``p`` reads.

The kernel below is the shape the issue reports. One 32x32 f32 tile is 4096 B:
``p`` lives at ``[0, 4096)`` and ``q`` moves between the three interesting
relations to it:

- ``q`` at ``[0, 4096)``: identical buffer,
- ``q`` at ``[2048, 6144)``: second half of ``p`` overlaps,
- ``q`` at ``[4096, 8192)``: half-open ranges that only touch, no overlap.

Source order is ``A -> write q -> read p -> join``, and ``A``, ``read p`` and
``join`` are one fusion group. ``A = 2 * 3``, ``write q = 10 + 20 = 30``,
``read p`` scales ``p`` by 4 and ``join = A + read p``, so the stored value is
``6 + 4 * p`` where ``p`` is whatever the aliasing write left in those bytes:
``1`` (the loaded constant) outside the written range and ``30`` inside it.
Getting ``10`` where ``126`` is expected means the read ran before the write.

Every case must equal the golden computed from the address intervals, which is
what makes the three address relations one assertion: preserving order for the
aliasing pairs and still hoisting the disjoint one.

This is the runtime counterpart of
`test/lit/tile_fusion/op_scheduling_physical_alias.pto`, which pins the same
four decisions in the scheduled IR. Here the numbers are what fails: a hoisted
read stores 10 where the golden has 126, so the regression cannot hide behind
an IR ordering that still looks plausible.
"""

import numpy as np

from common import auto_main, golden_output_case
from ptodsl import pto

TILE = 32
TILE_BYTES = TILE * TILE * 4

# Tile addresses, in bytes, of one level3 UB layout. ``P_ADDR`` and the
# control tiles are fixed; ``q`` is the variable under test.
P_ADDR = 0
A_ADDR = 8192
B_ADDR = 12288
C_ADDR = 16384
G0_ADDR = 20480
G2_ADDR = 24576
G3_ADDR = 28672
R0_ADDR = 32768
R1_ADDR = 33024

SAME_ADDR = 0
HALF_OVERLAP_ADDR = 2048
DISJOINT_ADDR = 4096

# The values that make every expected element one of two numbers.
P_FILL = 1.0
A_FACTOR = 2.0
A_ROW = 3.0
Q_LHS = 10.0
Q_RHS = 20.0
READ_FACTOR = 4.0
Q_VALUE = Q_LHS + Q_RHS
A_VALUE = A_FACTOR * A_ROW


def _alias_kernel(name, q_addr):
    """Declare one kernel whose only difference from its siblings is ``q``'s address."""

    @pto.jit(
        name=name,
        kernel_kind="vector",
        target="a5",
        backend="vpto",
        mode="explicit",
        ptoas_flags=("--enable-op-fusion=true",),
    )
    def kernel(
        p_src: pto.ptr(pto.f32, "gm"),
        g0_src: pto.ptr(pto.f32, "gm"),
        g2_src: pto.ptr(pto.f32, "gm"),
        g3_src: pto.ptr(pto.f32, "gm"),
        r0_src: pto.ptr(pto.f32, "gm"),
        r1_src: pto.ptr(pto.f32, "gm"),
        dst: pto.ptr(pto.f32, "gm"),
    ):
        p_view = pto.make_tensor_view(p_src, shape=[TILE, TILE], strides=[TILE, 1])
        g0_view = pto.make_tensor_view(g0_src, shape=[TILE, TILE], strides=[TILE, 1])
        g2_view = pto.make_tensor_view(g2_src, shape=[TILE, TILE], strides=[TILE, 1])
        g3_view = pto.make_tensor_view(g3_src, shape=[TILE, TILE], strides=[TILE, 1])
        r0_view = pto.make_tensor_view(r0_src, shape=[TILE, 1], strides=[1, 1])
        r1_view = pto.make_tensor_view(r1_src, shape=[TILE, 1], strides=[1, 1])
        dst_view = pto.make_tensor_view(dst, shape=[TILE, TILE], strides=[TILE, 1])

        p = pto.alloc_tile(shape=[TILE, TILE], dtype=pto.f32, addr=P_ADDR,
                           valid_shape=[TILE, TILE], blayout="RowMajor")
        q = pto.alloc_tile(shape=[TILE, TILE], dtype=pto.f32, addr=q_addr,
                           valid_shape=[TILE, TILE], blayout="RowMajor")
        a = pto.alloc_tile(shape=[TILE, TILE], dtype=pto.f32, addr=A_ADDR,
                           valid_shape=[TILE, TILE], blayout="RowMajor")
        b = pto.alloc_tile(shape=[TILE, TILE], dtype=pto.f32, addr=B_ADDR,
                           valid_shape=[TILE, TILE], blayout="RowMajor")
        c = pto.alloc_tile(shape=[TILE, TILE], dtype=pto.f32, addr=C_ADDR,
                           valid_shape=[TILE, TILE], blayout="RowMajor")
        g0 = pto.alloc_tile(shape=[TILE, TILE], dtype=pto.f32, addr=G0_ADDR,
                            valid_shape=[TILE, TILE], blayout="RowMajor")
        g2 = pto.alloc_tile(shape=[TILE, TILE], dtype=pto.f32, addr=G2_ADDR,
                            valid_shape=[TILE, TILE], blayout="RowMajor")
        g3 = pto.alloc_tile(shape=[TILE, TILE], dtype=pto.f32, addr=G3_ADDR,
                            valid_shape=[TILE, TILE], blayout="RowMajor")
        r0 = pto.alloc_tile(shape=[TILE, 1], dtype=pto.f32, addr=R0_ADDR,
                            valid_shape=[TILE, 1], blayout="ColMajor")
        r1 = pto.alloc_tile(shape=[TILE, 1], dtype=pto.f32, addr=R1_ADDR,
                            valid_shape=[TILE, 1], blayout="ColMajor")

        pto.tile.load(p_view, p)
        pto.tile.load(g0_view, g0)
        pto.tile.load(g2_view, g2)
        pto.tile.load(g3_view, g3)
        pto.tile.load(r0_view, r0)
        pto.tile.load(r1_view, r1)
        pto.set_flag("MTE2", "V", event_id=0)
        pto.wait_flag("MTE2", "V", event_id=0)

        # Fusion group: A, read p, join. The write of q sits between A and the
        # read on purpose, and only its physical relation to p decides whether
        # the group may move above it.
        pto.tile.rowexpandmul(g0, r0, a)
        pto.tile.add(g2, g3, q)
        pto.tile.rowexpandmul(p, r1, b)
        pto.tile.add(a, b, c)

        pto.set_flag("V", "MTE3", event_id=0)
        pto.wait_flag("V", "MTE3", event_id=0)
        pto.tile.store(c, dst_view)

    return kernel


def _inputs():
    return [
        np.full((TILE, TILE), P_FILL, dtype=np.float32),
        np.full((TILE, TILE), A_FACTOR, dtype=np.float32),
        np.full((TILE, TILE), Q_LHS, dtype=np.float32),
        np.full((TILE, TILE), Q_RHS, dtype=np.float32),
        np.full((TILE, 1), A_ROW, dtype=np.float32),
        np.full((TILE, 1), READ_FACTOR, dtype=np.float32),
    ]


def _expected(q_addr):
    """Golden from the byte intervals alone: which of p's elements q overwrites."""

    q_start = q_addr
    q_end = q_addr + TILE_BYTES
    p = np.full(TILE * TILE, P_FILL, dtype=np.float32)
    for element in range(TILE * TILE):
        element_start = element * 4
        element_end = element_start + 4
        if element_start < q_end and q_start < element_end:
            p[element] = Q_VALUE
    return (A_VALUE + p * READ_FACTOR).reshape(TILE, TILE)


CASES = [
    golden_output_case(
        "fusion_alias_same_address",
        _alias_kernel("fusion_alias_same_address", SAME_ADDR),
        inputs=_inputs,
        expected=lambda *_: _expected(SAME_ADDR),
        rtol=0.0,
        atol=0.0,
    ),
    golden_output_case(
        "fusion_alias_half_overlap",
        _alias_kernel("fusion_alias_half_overlap", HALF_OVERLAP_ADDR),
        inputs=_inputs,
        expected=lambda *_: _expected(HALF_OVERLAP_ADDR),
        rtol=0.0,
        atol=0.0,
    ),
    golden_output_case(
        "fusion_alias_disjoint",
        _alias_kernel("fusion_alias_disjoint", DISJOINT_ADDR),
        inputs=_inputs,
        expected=lambda *_: _expected(DISJOINT_ADDR),
        rtol=0.0,
        atol=0.0,
    ),
]


auto_main(globals())
