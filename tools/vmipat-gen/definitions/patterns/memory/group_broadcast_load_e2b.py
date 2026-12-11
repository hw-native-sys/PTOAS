# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""One E2B packet shared by each compatible dense result channel.

A full packet reads eight source elements. Four-group tails therefore retain
an explicit padded-read envelope; unit group stride alone cannot prove safety.
"""
from itertools import product

from vmipat_framework import VReg as vreg
from vmipat_framework import Scalar as scalar_type
from vmipat_framework import N as n
from definitions.representations.type_expansion import physical_type

from framework.model.spec_types import builtin, pto as pto_types

from framework.model.spec_layouts import layouts as layout_types, LayoutKind

from definitions.representations.arity_contract import physical_parts_vreg
from definitions.representations.type_expansion import LEGAL_ELEMENT_COUNTS, STORAGE_BITS
from vmipat_framework import AlignedAddress
from vmipat_framework import ReadEnvelope


def register(pattern, pto):
    def register_case(element, bits, count, groups, factor):
        layout = layout_types.contiguous() if factor == 1 else layout_types.deinterleaved(factor)
        pointer = pto.ptr(elementType=element, memorySpace=pto.attrs.address_space.vec)
        memory = scalar_type[pointer]
        index = scalar_type[builtin.index]
        element_offset = scalar_type[(builtin.index, builtin.i32, builtin.i64)]
        result = vreg[n, element, layout]
        parts = len(physical_parts_vreg(count, element, layout, STORAGE_BITS))
        tag = str(element).removeprefix("!pto.") + "_ptr"

        @pattern("pto.vmi.group_broadcast_load", N=(count,), attrs={"num_groups": groups},
                 where={"source_group_stride": 1,
                        ('source', 'offset'): (AlignedAddress("source", "offset", bytes=bits), ReadEnvelope(bits, groups
                            * bits // 8))},
                 name=f"group_e2b_load_{tag}_g{groups}_d{factor}")
        def load(source: memory, offset: element_offset, source_group_stride: index) -> result:
            value = pto.vlds(source[0], offset[0], dist=f"E2B_B{bits}",
                             result=physical_type(element), role="memoryRead")
            return tuple(value for _ in range(parts))

    # Mainline memory contract requires !pto.ptr for every layout in this family.
    for element, bits in STORAGE_BITS.items():
        if bits not in (16, 32):
            continue
        for groups, factor in product((4, 8), (1, 2, 4)):
            count = groups * (256 // bits) * factor
            if count not in LEGAL_ELEMENT_COUNTS:
                continue
            register_case(element, bits, count, groups, factor)
