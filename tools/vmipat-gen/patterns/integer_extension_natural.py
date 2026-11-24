# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Contiguous integer widening by ordered half-unpacks, no layout repair.

A candidate exists only when every live result lane is read directly by the
chosen physical instruction. Padding lanes impose no extra requirement. These unpacks implement the cast
semantics; they are not layout-conversion unpacks. With one live element,
only lane zero matters: widening is compute, without a rearrangement coupling.
"""

from type_expansion import LEGAL_ELEMENT_COUNTS, STORAGE_BITS
from vmipat_framework import AttrLiteral


def type_pairs():
    for source_bits, target_bits in ((8, 16), (8, 32), (16, 32)):
        yield "pto.vmi.extsi", f"si{source_bits}", f"si{target_bits}"
        for source_prefix in ("i", "ui"):
            for target_prefix in ("i", "ui"):
                yield "pto.vmi.extui", f"{source_prefix}{source_bits}", f"{target_prefix}{target_bits}"


def register_unpack(pattern, VReg, N, pto, physical_type, case, plan):
    root, source, target, count, source_layout, target_layout = case
    width = STORAGE_BITS[source]
    ratio = STORAGE_BITS[target] // width
    prefix = target[:-len(str(STORAGE_BITS[target]))]
    role = "compute" if count == 1 else "rearrange"

    @pattern(root, N=(count,), name=f"{root.rsplit('.', 1)[-1]}_{source}_to_{target}_c_c_unpack")
    def natural_unpack(src: VReg[N, source, source_layout]) -> VReg[N, target, target_layout]:
        unpack = pto.vsunpack if root == "pto.vmi.extsi" else pto.vzunpack
        selectors = {selector if ratio == 2 else selector // 2 for _, selector in plan}
        if ratio == 4:
            selectors |= {selector % 2 for _, selector in plan}
        half = {part: pto.constant(value=AttrLiteral(f"{part} : index"), result="index", role="scalar")
                for part in sorted(selectors)}
        first = {}
        outputs = []
        for part, selector in plan:
            first_half = selector if ratio == 2 else selector // 2
            key = (part, first_half)
            if key not in first:
                first[key] = unpack(src[part], half[first_half], result=physical_type(f"{prefix}{width * 2}"),
                                    role=role)
            value = first[key]
            if ratio == 4:
                value = unpack(value, half[selector % 2], result=physical_type(target), role=role)
            outputs.append(value)
        return tuple(outputs)


def register(pattern, VReg, N, pto, physical_type):
    """Contiguous half-unpacks preserve order while widening each element.

    Layout changes are separate ensure_layout candidates. Existing vcvt rows
    remain equal candidates for their natural channel/stride placements.
    """
    for root, source, target in type_pairs():
        ratio = STORAGE_BITS[target] // STORAGE_BITS[source]
        result_lanes = 2048 // STORAGE_BITS[target]
        for count in sorted(LEGAL_ELEMENT_COUNTS):
            result_parts = (count + result_lanes - 1) // result_lanes
            plan = tuple((part // ratio, part % ratio) for part in range(result_parts))
            case = (root, source, target, count, "contiguous", "contiguous")
            register_unpack(pattern, VReg, N, pto, physical_type, case, plan)
