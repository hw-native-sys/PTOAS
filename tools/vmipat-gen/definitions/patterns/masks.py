# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Logical mask operations lowered over their physical mask parts."""
from vmipat_framework import Mask as mask_type
from vmipat_framework import N as n

from framework.model.spec_types import MaskGranularity


from framework.model.spec_layouts import layouts as layout_types

from definitions.representations.arity_contract import physical_parts_mask, mask_carrier
from definitions.patterns.broadcast import compact_group_layouts


def register(pattern, pto):
    def register_width(bits, counts, layout, physical_bits):
        logical = mask_type[n, MaskGranularity(bits), layout]
        result_type = pto.mask(granularity=MaskGranularity(physical_bits))
        suffix = str(layout).replace(" = ", "_").replace(", ", "_")

        @pattern("pto.vmi.mask_not", N=counts, name=f"mask_not_b{bits}_{suffix}")
        def mask_not(source: logical) -> logical:
            results = []
            for part in source:
                predicate = getattr(pto, f"pset_b{physical_bits}")(
                    pattern='PAT_ALL', result=result_type, role="predicateSetup")
                results.append(pto.pnot(part, predicate, result=part.type,
                                        role="semantic"))
            return tuple(results)

        @pattern("pto.vmi.mask_and", N=counts, name=f"mask_and_b{bits}_{suffix}")
        def mask_and(lhs: logical, rhs: logical) -> logical:
            if len(lhs) != len(rhs):
                raise ValueError("mask binary groups have different physical arity")
            results = []
            for left, right in zip(lhs, rhs):
                predicate = getattr(pto, f"pset_b{physical_bits}")(
                    pattern='PAT_ALL', result=result_type, role="predicateSetup")
                results.append(pto.pand(left, right, predicate, result=left.type,
                                        role="semantic"))
            return tuple(results)

        @pattern("pto.vmi.mask_or", N=counts, name=f"mask_or_b{bits}_{suffix}")
        def mask_or(lhs: logical, rhs: logical) -> logical:
            if len(lhs) != len(rhs):
                raise ValueError("mask binary groups have different physical arity")
            results = []
            for left, right in zip(lhs, rhs):
                predicate = getattr(pto, f"pset_b{physical_bits}")(
                    pattern='PAT_ALL', result=result_type, role="predicateSetup")
                results.append(pto.por(left, right, predicate, result=left.type,
                                       role="semantic"))
            return tuple(results)

        @pattern("pto.vmi.mask_xor", N=counts, name=f"mask_xor_b{bits}_{suffix}")
        def mask_xor(lhs: logical, rhs: logical) -> logical:
            if len(lhs) != len(rhs):
                raise ValueError("mask binary groups have different physical arity")
            results = []
            for left, right in zip(lhs, rhs):
                predicate = getattr(pto, f"pset_b{physical_bits}")(
                    pattern='PAT_ALL', result=result_type, role="predicateSetup")
                results.append(pto.pxor(left, right, predicate, result=left.type,
                                        role="semantic"))
            return tuple(results)

    counts = (1, 2, 4, 8, 64, 128, 256)
    layouts = [(layout_types.contiguous(), counts)]
    layouts += [(constructor(factor), counts)
                for constructor in (layout_types.deinterleaved, layout_types.block_deinterleaved)
                for factor in (2, 4)]
    layouts += [(base.with_stride(stride), counts)
                for base in (layout_types.contiguous(), layout_types.deinterleaved(2), layout_types.deinterleaved(4))
                for stride in (2, 4)]
    for groups in (1, 2, 4, 8):
        for slots in (1, 8):
            for stride in (1, 2, 4):
                layouts.append((layout_types.group(groups, slots=slots, lane_stride=stride),
                                (groups,)))
    layouts += [(layout, (groups,))
                for groups in (1, 2, 4, 8)
                for layout, _ in compact_group_layouts(groups)]
    for bits in (8, 16, 32):
        for layout, domain in layouts:
            try:
                physical_parts_mask(domain[0], MaskGranularity(bits), layout)
            except ValueError:
                continue
            physical_bits = mask_carrier(MaskGranularity(bits), layout).bits
            register_width(bits, domain, layout, physical_bits)
