# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exponent difference: native f32 lanes or f16 even/odd widening."""
from vmipat_framework import VReg as vreg
from vmipat_framework import Mask as mask_type
from vmipat_framework import N as n

from framework.model.spec_types import MaskGranularity, builtin

from framework.model.spec_layouts import layouts as layout_types
from definitions.representations.type_expansion import LEGAL_ELEMENT_COUNTS


def register(pattern, pto):
    def same_width(layout, suffix):
        vector = vreg[n, builtin.f32, layout]
        predicate = mask_type[n, MaskGranularity.B32, layout]

        @pattern("pto.vmi.vexpdif", N=sorted(LEGAL_ELEMENT_COUNTS),
                 name=f"vexpdif_f32_{suffix}")
        def lower(x: vector, maximum: vector, mask: predicate) -> vector:
            return tuple(pto.vexpdif(a, b, active, part="ODD",
                                     result=a.type, role="semantic")
                         for a, b, active in zip(x, maximum, mask))

    for layout, suffix in (
            (layout_types.contiguous(), "c"),
            (layout_types.deinterleaved(2), "d2"),
            (layout_types.deinterleaved(4), "d4"),
            (layout_types.block_deinterleaved(2), "bd2"),
            (layout_types.block_deinterleaved(4), "bd4")):
        same_width(layout, suffix)

    source = vreg[n, builtin.f16, layout_types.contiguous()]
    predicate = mask_type[n, MaskGranularity.B16, layout_types.contiguous()]
    result = vreg[n, builtin.f32, layout_types.deinterleaved(2)]

    @pattern("pto.vmi.vexpdif", N=(2, 4, 8, 64, 128, 256),
             name="vexpdif_f16_c_to_d2")
    def widening(x: source, maximum: source, mask: predicate) -> result:
        # Channel-major: every even chunk precedes every odd chunk.
        outputs = []
        for parity in ("EVEN", "ODD"):
            for a, b, active in zip(x, maximum, mask):
                outputs.append(pto.vexpdif(a, b, active, part=parity,
                                           result=pto.vreg(elementCount=64, elementType=builtin.f32),
                                           role="semantic"))
        return tuple(outputs)

    merged_result = vreg[n, builtin.f32, layout_types.contiguous()]

    @pattern("pto.vmi.vexpdif", N=(1, 2, 4, 8, 64),
             name="vexpdif_f16_c_to_c")
    def merged(x: source, maximum: source, mask: predicate) -> merged_result:
        # One short packed source supplies both parity streams. Their low
        # interleaved half contains every logical result lane.
        even = pto.vexpdif(x[0], maximum[0], mask[0], part="EVEN",
                           result=pto.vreg(elementCount=64, elementType=builtin.f32), role="semantic")
        odd = pto.vexpdif(x[0], maximum[0], mask[0], part="ODD",
                          result=pto.vreg(elementCount=64, elementType=builtin.f32), role="semantic")
        low, _ = pto.vintlv(even, odd, low=pto.vreg(elementCount=64, elementType=builtin.f32),
                            high=pto.vreg(elementCount=64, elementType=builtin.f32), role="interleave")
        return (low,)
