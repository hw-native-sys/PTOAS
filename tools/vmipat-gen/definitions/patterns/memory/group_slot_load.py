# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Group slot loads: each physical read and its address are visible in the graph."""
from itertools import product

from vmipat_framework import VReg as vreg
from vmipat_framework import Scalar as scalar_type
from vmipat_framework import N as n
from definitions.representations.type_expansion import physical_type

from framework.model.spec_types import NumericAttr, pto as pto_types, builtin

from framework.model.spec_layouts import layouts as layout_types, LayoutKind

from vmipat_framework import ConstantRange, ODSOps, ReadEnvelope
from definitions.representations.type_expansion import STORAGE_BITS
from definitions.patterns.reductions import _range_mask
from definitions.patterns.memory.memory_basic import add_scaled_element_offset


def register(pattern, pto):
    def register_case(element, bits, groups, slots, lane_stride):
        pointer = scalar_type[pto.ptr(elementType=element, memorySpace=pto.attrs.address_space.vec)]
        index = scalar_type[builtin.index]
        element_offset = scalar_type[(builtin.index, builtin.i32, builtin.i64)]
        carrier = physical_type(element)
        layout = layout_types.group(groups)
        if slots:
            layout = layout.with_slots(slots)
        if lane_stride != 1:
            layout = layout.with_stride(lane_stride)
        result = vreg[n, element, layout]
        element_name = str(element).removeprefix("!pto.")

        # Match the native group-slot stride contract for every element type.
        stride_constraints = {}
        if slots == 8:
            stride_constraints["source_group_stride"] = 1
        elif slots == 1:
            stride_constraints["source_group_stride"] = ConstantRange(1, 2**63 - 1)

        @pattern("pto.vmi.group_slot_load", N=(groups,),
                 attrs={"num_groups": groups},
                 where={**stride_constraints,
                        ('source', 'offset', 'source_group_stride'): tuple(
                            ReadEnvelope(bits // 8, bits // 8, stride_multiplier=group)
                            for group in range(groups))},
                 name=f"gslot_{element_name}_g{groups}s{slots}l{lane_stride}")
        def load(src: pointer, off: element_offset, source_group_stride: index
                 ) -> result:
            src, off, source_group_stride = src[0], off[0], source_group_stride[0]
            if groups == 1 or slots == 1:
                parts = []
                for group in range(groups):
                    address = off
                    if group:
                        address = add_scaled_element_offset(
                            pto, off, source_group_stride, group)
                    parts.append(pto.vlds(
                        src, address, dist=f"BRC_B{bits}",
                        result=carrier, role="memoryRead"))
                return tuple(parts)

            # Layouts without slots place successive group values in adjacent lanes.
            unsigned = physical_type(builtin.unsigned[bits])
            packet = None
            for group in range(groups):
                address = add_scaled_element_offset(
                    pto, off, source_group_stride, group)
                value = pto.vlds(src, address, dist=f"BRC_B{bits}",
                                  result=carrier, role="memoryRead")
                value = pto.vbitcast(value, result=unsigned, role="view")
                if packet is None:
                    packet = value
                else:
                    active = _range_mask(pto, bits, group, group + 1)
                    packet = pto.vsel(value, packet, active, result=unsigned,
                                       role="merge")
            return (pto.vbitcast(packet, result=carrier, role="view"),)

    def register_block(element, bits, groups, lane_stride):
        # The prefix enables a whole 32-byte block. Record that physical read.
        pointer = scalar_type[pto.ptr(elementType=element, memorySpace=pto.attrs.address_space.vec)]
        index = scalar_type[builtin.index]
        element_offset = scalar_type[(builtin.index, builtin.i32, builtin.i64)]
        element_name = str(element).removeprefix("!pto.")
        layout = layout_types.group(groups, slots=8)
        suffix = ""
        if lane_stride != 1:
            layout = layout.with_stride(lane_stride)
            suffix = f"_ls{lane_stride}"

        @pattern("pto.vmi.group_slot_load", N=(groups,),
                 attrs={"num_groups": groups},
                 where={"source_group_stride": 1,
                        ('source', 'offset'): ReadEnvelope(32, groups * bits // 8)},
                 name=f"gslot_{element_name}_g{groups}s8_block{suffix}")
        def load(src: pointer, off: element_offset, source_group_stride: index
                 ) -> vreg[n, element, layout]:
            mask = _range_mask(pto, bits, 0, groups)
            base = pto.addptr(src[0], off[0], result=src[0].type, role="scalar")
            arith = ODSOps(pto.graph, pto.schemas, "arith")
            zero = arith.constant(value=NumericAttr(0, builtin.i16), result=builtin.i16, role="scalar")
            value = pto.vsldb(base, zero, zero, mask,
                              result=physical_type(element), role="memoryRead")
            if lane_stride != 1:
                carrier = physical_type(builtin.unsigned[bits])
                if value.type != carrier:
                    value = pto.vbitcast(value, result=carrier, role="view")
                part = pto.constant(value=NumericAttr(0, builtin.index),
                                    result=builtin.index, role="scalar")
                width = bits
                while width < bits * lane_stride:
                    width *= 2
                    value = pto.vzunpack(value, part,
                                        result=physical_type(builtin.unsigned[width]), role="unpack")
                value = pto.vbitcast(value, result=physical_type(element), role="view")
            return (value,)

    # Mainline memory contract requires !pto.ptr for every layout in this family.
    for (element, bits), groups, lane_stride in product(STORAGE_BITS.items(), (1, 2, 4, 8), (1, 2, 4)):
        register_case(element, bits, groups, 0, lane_stride)
        register_case(element, bits, groups, 1, lane_stride)
        if groups == 1:
            register_case(element, bits, groups, 8, lane_stride)
        elif bits * lane_stride <= 32:
            register_block(element, bits, groups, lane_stride)
