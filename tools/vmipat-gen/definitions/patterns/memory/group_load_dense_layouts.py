# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exact group loads for the dense result layouts F1/F2/F5 do not cover.

The legacy optimized plans register only the unit-stride ``contiguous`` result
layout (F1/F2/F5) and a finite set of f32 block plans (F3/F4).  The VMI layout
verifier accepts every dense spelling on a group-load result: contiguous lane
strides 2/4, deinterleaved factors 2/4 with lane strides 1/2/4, and
block_deinterleaved factors 2/4.  This module registers the missing ten dense
spellings, for every legal logical count, every positive-divisor operation
``num_groups``, every storage element, and both pointer and legal
identity-memref ports.

Each graph reads each logical element exactly once at
``offset + group * row_stride + column`` through a broadcast scalar load and
selects it into the destination part/lane named by the result layout.  The
shared data-window mapper is the same coordinate contract as
``mapLogicalLaneToPhysical``; every row keeps its exact affine read envelope,
so the graph has no alignment or row-stride condition.  Existing optimized
rules stay registered as equal candidates; cost selection still prefers them
where they apply.

Cost roles are explicit per node.  The per-element scalar constants and
address arithmetic are ``scalar``; each broadcast load is ``memoryRead``; the
lane-range predicate construction is ``predicateSetup``; and the ``vsel`` that
places a loaded payload in its destination lane is a payload join (``merge``),
not layout coordinate generation, because the coordinate map is resolved in
Python before the graph is built.  Carrier reinterprets stay ``view``.  No node
relies on the native planner guessing from the group-load root name.

Group layouts are deliberately absent here.  A group result layout requires
its layout factor to equal the logical count, and the layout-label domain is
1/2/4/8, so N=64/128/256 has no legal group-result spelling.  The operation
``num_groups`` attribute remains independent of the layout label and is always
enumerated from the positive divisors of the logical count.
"""
from vmipat_framework import VReg
from vmipat_framework import Scalar
from vmipat_framework import N
from definitions.representations.type_expansion import physical_type as physical_vreg_type

from framework.model.spec_types import NumericAttr, pto as pto_types, builtin

from framework.model.spec_layouts import layouts as layout_types, LayoutKind
from definitions.patterns.reductions import _range_mask, source_windows
from definitions.patterns.lane_mapping import generic_layout_candidates, layout_reachable
from definitions.patterns.memory.group_signature import GroupMemorySignature
from definitions.representations.type_expansion import (LEGAL_ELEMENT_COUNTS, MEMREF_INCOMPATIBLE_ELEMENTS,
                            STORAGE_BITS, operation_group_counts)
from vmipat_framework import (IdentityMemRef, MERGE_ROLE,
                              ReadEnvelope)


# Dense result layouts not covered by the F1/F2/F5 unit-stride plan.
_MISSING_DENSE_LAYOUTS = frozenset({
    layout_types.contiguous(lane_stride=2),
    layout_types.contiguous(lane_stride=4),
    layout_types.deinterleaved(2),
    layout_types.deinterleaved(2, lane_stride=2),
    layout_types.deinterleaved(2, lane_stride=4),
    layout_types.deinterleaved(4),
    layout_types.deinterleaved(4, lane_stride=2),
    layout_types.deinterleaved(4, lane_stride=4),
    layout_types.block_deinterleaved(2),
    layout_types.block_deinterleaved(4),
})


class Signature(GroupMemorySignature):
    """One count/layout/storage/memory/group signature in the finite domain."""

    prefix = "gload_dense"


def signatures():
    """Enumerate the missing dense layouts and every operation group count."""
    for count in sorted(LEGAL_ELEMENT_COUNTS):
        for element in STORAGE_BITS:
            yield from _signatures_for_element(count, element)


def _signatures_for_element(count, element):
    for layout in generic_layout_candidates(count):
        if layout not in _MISSING_DENSE_LAYOUTS:
            continue
        if not layout_reachable(count, element, layout):
            continue
        for groups in operation_group_counts(count):
            yield Signature(count, element, layout, groups, False)
            if element not in MEMREF_INCOMPATIBLE_ELEMENTS:
                yield Signature(count, element, layout, groups, True)


def lane_coordinates(signature):
    """Logical lane -> (physical part, physical lane) for the result layout."""
    windows = source_windows(signature.count, STORAGE_BITS[signature.element],
                             signature.layout)
    coordinates = [None] * signature.count
    for part, window in enumerate(windows):
        for logical, lane in window:
            if coordinates[logical] is not None:
                raise ValueError("group_load mapping contains duplicate logical lanes")
            coordinates[logical] = (part, lane)
    if any(coordinate is None for coordinate in coordinates):
        raise ValueError("group_load mapping does not cover every logical lane")
    return tuple(coordinates), len(windows)


def _register_case(pattern, vreg, scalar_type, n, pto, physical_type, signature):
    value_type = vreg[n, signature.element, signature.layout]
    pointer = pto.ptr(elementType=signature.element, memorySpace=pto.attrs.address_space.vec)
    source = IdentityMemRef[pointer] if signature.memref else scalar_type[pointer]
    index = scalar_type[builtin.index]
    coordinates, part_count = lane_coordinates(signature)
    bits = STORAGE_BITS[signature.element]
    carrier = physical_type(signature.element)
    unsigned = physical_type(builtin.unsigned[bits])
    group_size = signature.count // signature.groups
    envelope = tuple(
        ReadEnvelope(group_size * bits // 8, group_size * bits // 8,
                     stride_multiplier=group)
        for group in range(signature.groups))

    @pattern("pto.vmi.group_load", N=(signature.count,),
             attrs={"num_groups": signature.groups},
             where={('source', 'offset', 'row_stride'): envelope},
             name=signature.identifier)
    def load(src: source, off: index, row_stride: index) -> value_type:
        constants = {}

        def constant(number, type_name=builtin.index):
            key = (number, type_name)
            if key not in constants:
                constants[key] = pto.constant(
                    value=NumericAttr(number, type_name),
                    result=type_name, role="scalar")
            return constants[key]

        def address_of(logical):
            group, column = divmod(logical, group_size)
            address = off[0]
            if group:
                displacement = pto.muli(row_stride[0], constant(group),
                                        result=builtin.index, role="scalar")
                address = pto.addi(address, displacement, result=builtin.index,
                                   role="scalar")
            if column:
                address = pto.addi(address, constant(column), result=builtin.index,
                                   role="scalar")
            return address

        outputs = [None] * part_count
        for logical, (part, lane) in enumerate(coordinates):
            value = pto.vlds(src[0], address_of(logical),
                             dist=f"BRC_B{bits}", result=carrier,
                             role="memoryRead")
            value = (value if value.type == unsigned else
                     pto.vbitcast(value, result=unsigned, role="view"))
            if outputs[part] is None:
                outputs[part] = value
            else:
                outputs[part] = pto.vsel(
                    value, outputs[part],
                    _range_mask(pto, bits, lane, lane + 1,
                                role="predicateSetup"),
                    result=unsigned, role=MERGE_ROLE)
        return tuple(value if value.type == carrier else
                     pto.vbitcast(value, result=carrier, role="view")
                     for value in outputs)


def register(pattern, pto):
    """Register only the missing dense result layout_types."""
    for signature in signatures():
        _register_case(pattern, VReg, Scalar, N, pto, physical_vreg_type, signature)
