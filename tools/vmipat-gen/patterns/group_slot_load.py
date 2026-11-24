# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Group slot loads: each physical read and its address are visible in the graph."""

from vmipat_framework import AttrLiteral, ConstantRange, ODSOps, ReadEnvelope
from type_expansion import STORAGE_BITS
from patterns.reductions import _range_mask
from patterns.memory_basic import add_scaled_element_offset


def register(pattern, VReg, Scalar, N, pto, physical_type):
    def register_case(element, bits, groups, slots, lane_stride):
        pointer = Scalar[f"!pto.ptr<{element}, ub>"]
        index = Scalar["index"]
        element_offset = Scalar[("index", "i32", "i64")]
        carrier = physical_type(element)
        layout = f"num_groups = {groups}"
        if slots:
            layout += f", slots = {slots}"
        if lane_stride != 1:
            layout += f", lane_stride = {lane_stride}"
        result = VReg[N, element, layout]
        element_name = element.removeprefix("!pto.")

        # Match the native group-slot stride contract for every element type.
        stride_constraints = {}
        if slots == 8:
            stride_constraints["source_group_stride"] = 1
        elif slots == 1:
            stride_constraints["source_group_stride"] = ConstantRange(1, 2**63 - 1)

        @pattern("pto.vmi.group_slot_load", N=(groups,),
                 attrs={"num_groups": groups},
                 where={**stride_constraints,
                        "source,offset,source_group_stride": tuple(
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
            unsigned = physical_type(f"ui{bits}")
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
        pointer = Scalar[f"!pto.ptr<{element}, ub>"]
        index = Scalar["index"]
        element_offset = Scalar[("index", "i32", "i64")]
        element_name = element.removeprefix("!pto.")
        layout = f"num_groups = {groups}, slots = 8"
        suffix = ""
        if lane_stride != 1:
            layout += f", lane_stride = {lane_stride}"
            suffix = f"_ls{lane_stride}"

        @pattern("pto.vmi.group_slot_load", N=(groups,),
                 attrs={"num_groups": groups},
                 where={"source_group_stride": 1,
                        "source,offset": ReadEnvelope(32, groups * bits // 8)},
                 name=f"gslot_{element_name}_g{groups}s8_block{suffix}")
        def load(src: pointer, off: element_offset, source_group_stride: index
                 ) -> VReg[N, element, layout]:
            mask = _range_mask(pto, bits, 0, groups)
            base = pto.addptr(src[0], off[0], result=src[0].type, role="scalar")
            arith = ODSOps(pto.graph, pto.schemas, "arith")
            zero = arith.constant(value=AttrLiteral("0 : i16"), result="i16", role="scalar")
            value = pto.vsldb(base, zero, zero, mask,
                              result=physical_type(element), role="memoryRead")
            if lane_stride != 1:
                carrier = physical_type(f"ui{bits}")
                if value.type != carrier:
                    value = pto.vbitcast(value, result=carrier, role="view")
                part = pto.constant(value=AttrLiteral("0 : index"),
                                    result="index", role="scalar")
                width = bits
                while width < bits * lane_stride:
                    width *= 2
                    value = pto.vzunpack(value, part,
                                        result=physical_type(f"ui{width}"), role="unpack")
                value = pto.vbitcast(value, result=physical_type(element), role="view")
            return (value,)

    # Mainline memory contract requires !pto.ptr for every layout in this family.
    for element, bits in STORAGE_BITS.items():
        for groups in (1, 2, 4, 8):
            for lane_stride in (1, 2, 4):
                register_case(element, bits, groups, 0, lane_stride)
                register_case(element, bits, groups, 1, lane_stride)
                if groups == 1:
                    register_case(element, bits, groups, 8, lane_stride)
                elif bits * lane_stride <= 32:
                    register_block(element, bits, groups, lane_stride)
