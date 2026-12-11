# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Read one scalar per group, then place its broadcast in explicit lane windows."""
from vmipat_framework import VReg as vreg
from vmipat_framework import Scalar as scalar_type
from vmipat_framework import N as n
from definitions.representations.type_expansion import physical_type

from framework.model.spec_types import MaskGranularity, NumericAttr, pto as pto_types, builtin

from definitions.representations.type_expansion import PHYSICAL_VREG_BITS
from framework.model.spec_layouts import layouts as layout_types, LayoutKind
from definitions.patterns.group_broadcast import _layout_pairs, _layout_tag, emit_group_broadcast
from definitions.patterns.reductions import source_windows
from definitions.patterns.memory.memory_basic import add_scaled_element_offset
from definitions.representations.type_expansion import STORAGE_BITS
from vmipat_framework import AlignedAddress
from vmipat_framework import ConstantRange, ODSOps, ReadEnvelope


def supported_layouts(bits, count, groups):
    """Baseline broadcast-load rows: layout and adjacent-stride requirement."""
    if bits not in (8, 16, 32):
        return
    size, block, lanes = count // groups, 256 // bits, PHYSICAL_VREG_BITS // bits
    full = size >= lanes and size % lanes == 0
    rows = (
        (size * 4 == block, layout_types.contiguous(lane_stride=4), True),
        (size * 2 == block, layout_types.contiguous(lane_stride=2), True),
        (size in (block, 2 * block, 4 * block) or full or
         groups == 1 and size in (block // 2, block // 4),
         layout_types.contiguous(), False),
        (size == 4 * block,
         layout_types.deinterleaved(4), True),
        (size == 2 * block, layout_types.deinterleaved(2), True),
        (groups == 1 and full, layout_types.deinterleaved(2), False),
        (groups == 1 and full, layout_types.deinterleaved(4), False),
        (groups == 1 and full,
         layout_types.contiguous(lane_stride=2), False),
        # The sub-full scalar LS2 row is memContiguous in mainline;
        # only the full-part scalar row admits arbitrary group stride.
        (groups == 1 and size == 4 * block,
         layout_types.contiguous(lane_stride=2), True),
    )
    for matches, layout, adjacent in rows:
        if matches:
            yield layout, adjacent


def register(pattern, pto):
    def prefix_mask(bits, active):
        mask_type = pto.mask(granularity=MaskGranularity(bits))
        if active == PHYSICAL_VREG_BITS // bits:
            token = 'PAT_ALL'
        elif active in (0, 1, 2, 3, 4, 8, 16, 32, 64, 128, 256):
            token = 'PAT_ALLF' if active == 0 else f"PAT_VL{active}"
        else:
            arith = ODSOps(pto.graph, pto.schemas, "arith")
            amount = arith.constant(value=NumericAttr(active, builtin.i32),
                                    result=builtin.i32, role="scalar")
            return getattr(pto, f"plt_b{bits}")(
                amount, mask=mask_type, scalar_out=builtin.i32, role="predicateSetup")[0]
        return getattr(pto, f"pset_b{bits}")(
            pattern=token, result=mask_type, role="predicateSetup")

    def interval_mask(bits, begin, end):
        # Native constant-mask materialization starts with alltrue, even for
        # the final interval ending at the carrier boundary.
        all_mask = prefix_mask(bits, PHYSICAL_VREG_BITS // bits)
        upper = prefix_mask(bits, end)
        lower = prefix_mask(bits, begin)
        inverse = pto.pnot(lower, all_mask, result=all_mask.type, role="semantic")
        return pto.pand(upper, inverse, all_mask,
                        result=all_mask.type, role="semantic")

    def register_case(element, bits, count, groups, layout, adjacent, fallback=None, stride=None, address=None):
        # Mainline's fused fallback uses the declared payload directly.
        # vdup LOWEST excludes custom floats; vselr additionally excludes
        # f8E8M0 and bf16x2. Do not invent unsigned bit-view alternatives.
        native_payload = element.kind == "integer" or element in (builtin.f16, builtin.bf16, builtin.f32)
        if fallback == 1 and not native_payload:
            return
        if fallback == 8 and element in (pto.f8E8M0, pto.bf16x2):
            return
        source = scalar_type[pto.ptr(elementType=element, memorySpace=pto.attrs.address_space.vec)]
        result = vreg[n, element, layout]
        index = scalar_type[builtin.index]
        element_offset = scalar_type[(builtin.index, builtin.i32, builtin.i64)]
        carrier = physical_type(element)
        windows = source_windows(count, bits, layout)
        tag = str(element).removeprefix("!pto.") + "_ptr"

        constraints = {('source', 'offset', 'source_group_stride'): tuple(
            ReadEnvelope(bits // 8, bits // 8, stride_multiplier=group)
            for group in range(groups))}
        if adjacent:
            # Table-level memContiguous includes the absent-stride sentinel 0.
            # Fallback loads below override this with their executable contract.
            constraints["source_group_stride"] = ConstantRange(0, 1)
        if stride is not None and not fallback:
            constraints["source_group_stride"] = stride
            tag += "_negative" if stride.maximum < 0 else "_nonadjacent"
        if fallback:
            constraints["source_group_stride"] = stride
            tag += f"_slots{fallback}_{'unit' if stride == 1 else 'other'}"
            if fallback == 8:
                constraints = {"source_group_stride": 1,
                               ('source', 'offset'): AlignedAddress("source", "offset", bytes=32),
                               ('source', 'offset', 'source_group_stride'): tuple(
                                   ReadEnvelope(bits // 8 if groups == 1 else 32,
                                                min(8, groups - first) * bits // 8,
                                                stride_multiplier=first)
                                   for first in range(0, groups, 8))}
            elif stride == 1:
                constraints[('source', 'offset')] = AlignedAddress("source", "offset", bytes=32, negate=True)

        if address:
            constraints[('source', 'offset')] = address

        def fallback_load(src, offset, source_group_stride):
            parts = []
            if fallback == 8 and groups > 1:
                for first in range(0, groups, 8):
                    mask = prefix_mask(bits, min(8, groups - first))
                    address = offset[0]
                    if first:
                        address = add_scaled_element_offset(
                            pto, address, source_group_stride[0], first)
                    base = pto.addptr(src[0], address, result=src[0].type, role="scalar")
                    arith = ODSOps(pto.graph, pto.schemas, "arith")
                    zero = arith.constant(value=NumericAttr(0, builtin.i16), result=builtin.i16, role="scalar")
                    parts.append(pto.vsldb(base, zero, zero, mask,
                                           result=carrier, role="memoryRead"))
            else:
                for group in range(groups):
                    address = offset[0]
                    if group:
                        address = add_scaled_element_offset(
                            pto, address, source_group_stride[0], group)
                    parts.append(pto.vlds(src[0], address, dist=f"BRC_B{bits}",
                                          result=carrier, role="memoryRead"))
            return emit_group_broadcast(pto, parts, (element, bits), count, groups,
                                        fallback, 1, layout, preserve_payload=True)

        @pattern("pto.vmi.group_broadcast_load", N=(count,), attrs={"num_groups": groups},
                 where=constraints,
                 assignment=groups <= 8 or layout.kind == LayoutKind.CONTIGUOUS,
                 name=f"group_brc_load_{tag}_g{groups}_{_layout_tag(layout)}")
        def load(src: source, offset: element_offset, source_group_stride: index) -> result:
            if fallback:
                return fallback_load(src, offset, source_group_stride)
            # Native direct BRC emits each physical result independently.
            # Only the smaller multi-group form merges several values per part.
            if groups == 1 or count // groups >= PHYSICAL_VREG_BITS // bits:
                outputs = []
                chunks_per_group = len(windows) // groups
                for part in range(len(windows)):
                    group = part // chunks_per_group
                    address = offset[0]
                    if group:
                        address = add_scaled_element_offset(
                            pto, offset[0], source_group_stride[0], group)
                    outputs.append(pto.vlds(
                        src[0], address, dist=f"BRC_B{bits}",
                        result=carrier, role="memoryRead"))
                return tuple(outputs)

            lanes = PHYSICAL_VREG_BITS // bits
            group_size = count // groups
            if layout == layout_types.contiguous() and count % lanes == 0:
                group_values = []
                for group in range(groups):
                    address = offset[0]
                    if group:
                        address = add_scaled_element_offset(
                            pto, offset[0], source_group_stride[0], group)
                    group_values.append(pto.vlds(
                        src[0], address, dist=f"BRC_B{bits}",
                        result=carrier, role="memoryRead"))
                groups_per_part = lanes // group_size
                masks = [interval_mask(bits, group * group_size,
                                       (group + 1) * group_size)
                         for group in range(1, groups_per_part)]
                outputs = []
                for first in range(0, groups, groups_per_part):
                    packet = group_values[first]
                    for local, mask in enumerate(masks, 1):
                        packet = pto.vsel(group_values[first + local], packet,
                                         mask, result=carrier, role="merge")
                    outputs.append(packet)
                return tuple(outputs)

            raise ValueError("broadcast-load row has no mainline direct recipe")

    def register_fallback_layouts(element, bits, count, groups, layout, adjacent):
        for slots, source_stride, target in _layout_pairs(element, bits, count, groups, fused_load=True):
            if target != layout or source_stride != 1:
                continue
            register_case(element, bits, count, groups, layout,
                          adjacent, slots, 1)
            if slots == 1 and not adjacent:
                register_case(element, bits, count, groups, layout,
                              adjacent, slots, ConstantRange(2, 2**63 - 1, allow_dynamic=True))

    def is_e2b(bits, groups, size, layout):
        dense = layout == layout_types.contiguous()
        split = layout.kind == LayoutKind.DEINTERLEAVED and layout.factor in (2, 4)
        return (bits in (16, 32) and groups in (4, 8) and (dense or split)
                and size == layout.factor * 256 // bits)

    def register_layout(element, bits, count, groups, layout, adjacent):
        lanes, size = PHYSICAL_VREG_BITS // bits, count // groups
        direct_scalar = groups == 1 and (
            layout == layout_types.contiguous() or size >= lanes or
            layout == layout_types.contiguous(lane_stride=2) and size == 1024 // bits)
        direct = direct_scalar or size >= lanes or (
            layout == layout_types.contiguous() and count % lanes == 0)
        e2b = is_e2b(bits, groups, size, layout)
        if e2b and layout == layout_types.contiguous():
            register_case(element, bits, count, groups, layout,
                          adjacent, 1, 1, AlignedAddress("source", "offset", bytes=bits, negate=True))
        if direct:
            if e2b:
                for stride in (ConstantRange(-(2**63), -1),
                               ConstantRange(2, 2**63 - 1, allow_dynamic=True)):
                    register_case(element, bits, count, groups, layout,
                                  adjacent, stride=stride)
            else:
                register_case(element, bits, count, groups, layout, adjacent)
            return
        # E2B owns these rows; do not add an alternative fallback
        # for an address where mainline takes the packet load.
        if e2b:
            if layout == layout_types.contiguous():
                register_case(element, bits, count, groups, layout,
                              adjacent, 1, ConstantRange(2, 2**63 - 1, allow_dynamic=True))
            return
        register_fallback_layouts(element, bits, count, groups, layout, adjacent)


    def register_rows():
        # Mainline memory contract requires !pto.ptr for every layout in this family.
        for element, bits in STORAGE_BITS.items():
            for count in (1, 2, 4, 8, 64, 128, 256):
                for groups in range(1, count + 1):
                    register_group_layouts(element, bits, count, groups)

    def register_group_layouts(element, bits, count, groups):
        if count % groups:
            return
        for layout, adjacent in supported_layouts(bits, count, groups):
            register_layout(element, bits, count, groups, layout, adjacent)

    register_rows()
