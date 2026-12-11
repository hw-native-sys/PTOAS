# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Flat physical graphs for the VMI widening 32x32 multiply.

``pto.vmi.vmull`` accepts exactly signless ``i32`` or unsigned ``ui32`` data
with 64/128/256 logical lanes and a ``b32`` predicate.  The legacy lowering
creates one physical ``pto.vmull`` per 64-lane data part and flattens the
physical results as every low part followed by every high part.  This module
reproduces that SSA order for the supported dense layouts: contiguous and
deinterleaved factor 2/4, all with ``lane_stride`` 1.  Group-slot,
block-deinterleaved, and strided layouts are deliberately absent because the
VMULL layout contract rejects them.

Each physical part zips the same-position ``a``, ``b``, and ``mask`` ports.
Each valid lane is independent. Padding predicate bits need not be cleared:
padding lanes cannot influence any valid result lane.
"""
from vmipat_framework import VReg
from vmipat_framework import Mask
from vmipat_framework import N

from framework.model.spec_types import MaskGranularity
from framework.model.spec_layouts import layouts as layout_types
from framework.model.spec_types import builtin

VMULL_ELEMENTS = (builtin.i32, builtin.ui32)
VMULL_COUNTS = (64, 128, 256)
# ``lane_stride`` 1 is the canonical spelling and is omitted from the layout
# attribute, matching the existing VMULL lit tests.
VMULL_STRIDE_ONE_LAYOUTS = (
    (layout_types.contiguous(), "c"),
    (layout_types.deinterleaved(2), "d2"),
    (layout_types.deinterleaved(4), "d4"),
)


def _register_vmull(pattern, vreg, mask_type, n, pto, element, count, layout, suffix):
    vector = vreg[n, element, layout]
    predicate = mask_type[n, MaskGranularity.B32, layout]

    @pattern("pto.vmi.vmull", N=(count,), name=f"vmull_{element}_{suffix}")
    def lower(a: vector, b: vector, mask: predicate) -> (vector, vector):
        if not (len(a) == len(b) == len(mask)):
            raise ValueError("vmull data and predicate groups differ in arity")
        lows, highs = [], []
        for lhs, rhs, part_mask in zip(a, b, mask):
            low, high = pto.vmull(
                lhs, rhs, part_mask, low=lhs.type, high=lhs.type, role="semantic"
            )
            lows.append(low)
            highs.append(high)
        return tuple(lows + highs)


def register(pattern, pto):
    """Register the finite i32/ui32, 64/128/256, C/D2/D4 stride-1 domain."""
    for element in VMULL_ELEMENTS:
        for count in VMULL_COUNTS:
            for layout, suffix in VMULL_STRIDE_ONE_LAYOUTS:
                _register_vmull(
                    pattern, VReg, Mask, N, pto, element, count, layout, suffix
                )
