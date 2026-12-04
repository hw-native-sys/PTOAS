# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Broadcast graphs: scalar duplication and lowest-lane vector duplication."""

from arity_contract import physical_arity
from type_expansion import LEGAL_ELEMENT_COUNTS


def layouts(count):
    yield "contiguous", "c"
    for stride in (2, 4):
        yield f"contiguous, lane_stride = {stride}", f"ls{stride}"
    for factor in (2, 4):
        for stride in (1, 2, 4):
            suffix = f"d{factor}" if stride == 1 else f"d{factor}ls{stride}"
            layout = f"deinterleaved = {factor}"
            if stride != 1:
                layout += f", lane_stride = {stride}"
            yield layout, suffix
        yield f"block_deinterleaved = {factor}", f"bd{factor}"
    if count not in (1, 2, 4, 8):
        return
    for slots in (1, 8):
        for stride in (1, 2, 4):
            layout = f"num_groups = {count}, slots = {slots}"
            suffix = f"g{count}s{slots}"
            if stride != 1:
                layout += f", lane_stride = {stride}"
                suffix += f"ls{stride}"
            yield layout, suffix


def compact_group_layouts(count):
    """No-slots ``num_groups`` compact alias, one row per legal stride spelling.

    The physical placement is *not* slots=1 or slots=8: data lanes stay compact
    at their logical position (part 0, lane i) and the layout ``lane_stride``
    spelling does not move them.  Mask carriers still spell the residual stride,
    which ``arity_contract.mask_carrier``/``mask_windows`` handle.  Keep this
    opt-in: roots with their own no-slots handling must not grow a second copy.
    """
    if count not in (1, 2, 4, 8):
        return
    for stride in (1, 2, 4):
        layout = f"num_groups = {count}"
        suffix = f"g{count}"
        if stride != 1:
            layout += f", lane_stride = {stride}"
            suffix += f"ls{stride}"
        yield layout, suffix


def layouts_with_compact_groups(count):
    """Existing layouts plus the legal no-slots group alias."""
    yield from layouts(count)
    yield from compact_group_layouts(count)


def register(pattern, vreg, scalar_type, n, pto, physical_type):
    elements = (("f16", 16), ("bf16", 16), ("f32", 32)) + tuple(
        (f"{prefix}{bits}", bits)
        for bits in (8, 16, 32) for prefix in ("i", "si", "ui"))

    def register_case(element, bits, count, layout, suffix):
        result = vreg[count, element, layout]
        scalar = scalar_type[element]
        physical = physical_type(element)
        arity = physical_arity(count, 2048 // bits, layout)

        @pattern("pto.vmi.broadcast", N=(count,),
                 name=f"broadcast_{element}_{suffix}_scalar")
        def broadcast(value: scalar) -> result:
            parts = []
            for _ in range(arity):
                mask = getattr(pto, f"pset_b{bits}")(
                    pattern="PAT_ALL", result=f"!pto.mask<b{bits}>",
                    role="predicateSetup")
                parts.append(pto.vdup(value[0], mask, result=physical,
                                      role="semantic"))
            return tuple(parts)

        def register_lane(source_layout, source_suffix):
            source = vreg[1, element, source_layout]

            @pattern("pto.vmi.broadcast", N=(count,),
                     name=f"broadcast_{element}_{suffix}_from_{source_suffix}")
            def broadcast_lane(value: source) -> result:
                parts = []
                for _ in range(arity):
                    mask = getattr(pto, f"pset_b{bits}")(
                        pattern="PAT_ALL", result=f"!pto.mask<b{bits}>",
                        role="predicateSetup")
                    parts.append(pto.vdup(value[0], mask, position="LOWEST",
                                          result=physical, role="semantic"))
                return tuple(parts)

        for source_layout, source_suffix in layouts_with_compact_groups(1):
            register_lane(source_layout, source_suffix)

    for element, bits in elements:
        for count in sorted(LEGAL_ELEMENT_COUNTS):
            for layout, suffix in layouts_with_compact_groups(count):
                register_case(element, bits, count, layout, suffix)
