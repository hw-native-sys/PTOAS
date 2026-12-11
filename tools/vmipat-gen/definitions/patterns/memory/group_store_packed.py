# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exact low-byte grouped stores for the complete finite layout domain.

Every source part is narrowed without saturation. Byte lane selection preserves
its declared logical mapping, and single-byte writes follow logical row order at
``offset + group * row_stride + column`` for every positive divisor of the
logical lane count.  The num_groups 1/2/4/8 label limit is a layout contract,
not an operation attribute limit.  Neither pointer alignment nor the value/sign
of row_stride changes this graph.
"""
from itertools import product

from vmipat_framework import VReg as vreg
from vmipat_framework import Scalar as scalar_type
from vmipat_framework import N as n
from definitions.representations.type_expansion import physical_type

from framework.model.spec_types import MaskGranularity, NumericAttr, pto as pto_types, builtin

from framework.model.spec_layouts import layouts as layout_types, LayoutKind

from definitions.patterns.reductions import source_windows
from definitions.patterns.lane_mapping import generic_layout_candidates, layout_reachable
from definitions.representations.type_expansion import operation_group_counts
from vmipat_framework import ContiguousMemRef


def register(pattern, pto):
    def register_case(count, element, destination_element, layout, groups, memref):
        value_type = vreg[n, element, layout]
        pointer = pto.ptr(elementType=destination_element, memorySpace=pto.attrs.address_space.vec)
        destination = ContiguousMemRef[pointer] if memref else scalar_type[pointer]
        index = scalar_type[builtin.index]
        # The historical group layout without slots is a contiguous alias.
        mapped_layout = (layout_types.contiguous() if layout.kind == LayoutKind.GROUP and
                         layout.slots is None else layout)
        coordinates = {}
        for part, window in enumerate(source_windows(count, 32, mapped_layout)):
            for logical, lane in window:
                coordinates[logical] = (part, lane)
        suffix = str(layout).replace(" = ", "").replace(", ", "_")
        memory = "memref" if memref else "ptr"

        @pattern("pto.vmi.group_store", N=(count,), attrs={"num_groups": groups},
                 name=f"gstore_packed_exact_{element}_{destination_element}_{suffix}_g{groups}_{memory}")
        def store(value: value_type, dst: destination, off: index,
                  row_stride: index) -> ():
            packed = []
            for part in value:
                half = pto.vpack(part, part='LOWER', result=physical_type(builtin.ui16),
                                 role="pack")
                packed.append(pto.vpack(half, part='LOWER', result=physical_type(builtin.ui8),
                                         role="pack"))
            all_mask = None
            if any(lane for _, lane in coordinates.values()):
                all_mask = pto.pset_b8(pattern='PAT_ALL',
                    result=pto.mask(granularity=MaskGranularity.B8),
                                       role="predicateSetup")
            point_mask = pto.pset_b8(pattern='PAT_VL1',
                result=pto.mask(granularity=MaskGranularity.B8),
                                     role="predicateSetup")
            row_size = count // groups
            for group in range(groups):
                base = off[0]
                if group:
                    number = pto.constant(value=NumericAttr(group, builtin.index),
                                          result=builtin.index, role="scalar")
                    displacement = pto.muli(row_stride[0], number,
                                             result=builtin.index, role="scalar")
                    base = pto.addi(base, displacement, result=builtin.index, role="scalar")
                for column in range(row_size):
                    logical = group * row_size + column
                    if logical not in coordinates:
                        raise ValueError("group store logical lane has no physical coordinate")
                    part, lane = coordinates[logical]
                    selected = packed[part]
                    if lane:
                        lane_index = pto.constant(value=NumericAttr(lane, builtin.i8),
                                                  result=builtin.i8, role="scalar")
                        indices = pto.vdup(lane_index, all_mask,
                                           result=physical_type(builtin.ui8), role="layoutRearrangement")
                        selected = pto.vselr(selected, indices,
                                             result=physical_type(builtin.ui8), role="layoutRearrangement")
                    address = base
                    if column:
                        delta = pto.constant(value=NumericAttr(column, builtin.index),
                                             result=builtin.index, role="scalar")
                        address = pto.addi(base, delta, result=builtin.index, role="scalar")
                    pto.vsts(selected, dst[0], address, point_mask,
                               dist="1PT_B8", role="memoryWrite")
            return ()

    for count in (1, 2, 4, 8, 64, 128, 256):
        for layout in generic_layout_candidates(count):
            if not layout_reachable(count, builtin.i32, layout):
                continue
            for groups, element, destination_element, memref in product(
                operation_group_counts(count),
                (builtin.i32, builtin.si32, builtin.ui32),
                (builtin.i8, builtin.si8, builtin.ui8),
                (False, True),
            ):
                register_case(count, element, destination_element, layout, groups, memref)
