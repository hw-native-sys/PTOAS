# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exact grouped writes for every reachable finite same-element contract.

The shared source-window mapper projects logical lane i to a physical part/lane.
Each selected storage lane is written by 1PT_B8/B16/B32 at
``offset + group * row_stride + column`` in group-major, column-major order.
The operation group count is every positive divisor of the logical lane count;
the finite num_groups 1/2/4/8 domain belongs only to the layout label and must
not restrict this attribute.  Padding lanes are never selected. Overlapping
rows, zero and negative strides therefore preserve the last logical write
without widening the memory footprint.

Data and destination use same-width integer views before lane selection/storage;
TF32, FP8, packed FP4 and packed-pair values never enter numeric permutations.
The graph has no alignment or row-stride condition. Existing cheap candidates
remain independent alternatives; selection uses the actual generated graph cost.
"""

from dataclasses import dataclass
import re

from patterns.reductions import source_windows
from patterns.lane_mapping import generic_layout_candidates, layout_reachable
from type_expansion import (LEGAL_ELEMENT_COUNTS, MEMREF_INCOMPATIBLE_ELEMENTS, STORAGE_BITS,
                           operation_group_counts)
from vmipat_framework import AttrLiteral, ContiguousMemRef


@dataclass(frozen=True)
class Signature:
    """One count/layout/storage/memory/group signature in the finite domain."""

    count: int
    element: str
    layout: str
    groups: int
    memref: bool

    @property
    def identifier(self):
        storage = re.sub(r"[^a-zA-Z0-9]+", "_", self.element).strip("_")
        layout = self.layout.replace(" = ", "").replace(", ", "_")
        memory = "memref" if self.memref else "ptr"
        return f"gstore_exact_{storage}_{layout}_g{self.groups}_{memory}"


def signatures():
    """Enumerate all reachable layouts, including historical dense aliases."""
    for count in sorted(LEGAL_ELEMENT_COUNTS):
        for element in STORAGE_BITS:
            for layout in generic_layout_candidates(count):
                if not layout_reachable(count, element, layout):
                    continue
                for groups in operation_group_counts(count):
                    yield Signature(count, element, layout, groups, False)
                    if element not in MEMREF_INCOMPATIBLE_ELEMENTS:
                        yield Signature(count, element, layout, groups, True)


def lane_coordinates(signature):
    """Reuse the common physical window mapping, normalizing dense aliases."""
    layout = signature.layout
    if "num_groups" in layout and "slots" not in layout:
        layout = "contiguous"
    coordinates = [None] * signature.count
    windows = source_windows(signature.count, STORAGE_BITS[signature.element], layout)
    for part, window in enumerate(windows):
        for logical, lane in window:
            if coordinates[logical] is not None:
                raise ValueError("group_store source mapping contains duplicate logical lanes")
            coordinates[logical] = (part, lane)
    if any(coordinate is None for coordinate in coordinates):
        raise ValueError("group_store source mapping does not cover every logical lane")
    return tuple(coordinates)


def _register_case(pattern, VReg, Scalar, N, pto, physical_type, signature):
    value_type = VReg[N, signature.element, signature.layout]
    pointer = f"!pto.ptr<{signature.element}, ub>"
    destination = ContiguousMemRef[pointer] if signature.memref else Scalar[pointer]
    index = Scalar["index"]
    coordinates = lane_coordinates(signature)

    @pattern("pto.vmi.group_store", N=(signature.count,),
             attrs={"num_groups": signature.groups}, name=signature.identifier)
    def store(value: value_type, dst: destination, off: index, row_stride: index) -> ():
        bits = STORAGE_BITS[signature.element]
        carrier = physical_type(f"i{bits}")
        index_carrier = physical_type(f"ui{bits}")
        pointer_type = f"!pto.ptr<i{bits}, ub>"
        mask_type = f"!pto.mask<b{bits}>"
        constants = {}
        indices = {}

        def constant(number, type_name="index"):
            key = (number, type_name)
            if key not in constants:
                constants[key] = pto.constant(
                    value=AttrLiteral(f"{number} : {type_name}"), result=type_name, role="scalar")
            return constants[key]

        sources = tuple(part if part.type == carrier else
                        pto.vbitcast(part, result=carrier, role="view") for part in value)
        destination = dst[0]
        if destination.type != pointer_type:
            destination = pto.castptr(destination, result=pointer_type, role="scalar")
        point_mask = getattr(pto, f"pset_b{bits}")(
            pattern="PAT_VL1", result=mask_type, role="predicateSetup")
        all_mask = None
        if any(lane for _, lane in coordinates):
            all_mask = getattr(pto, f"pset_b{bits}")(
                pattern="PAT_ALL", result=mask_type, role="predicateSetup")
        row_size = signature.count // signature.groups
        for group in range(signature.groups):
            base = off[0]
            if group:
                displacement = pto.muli(row_stride[0], constant(group), result="index", role="scalar")
                base = pto.addi(base, displacement, result="index", role="scalar")
            for column in range(row_size):
                part, lane = coordinates[group * row_size + column]
                selected = sources[part]
                if lane:
                    # Index materialization and lane extraction implement the storage layout.
                    if lane not in indices:
                        indices[lane] = pto.vdup(
                            constant(lane, f"i{bits}"), all_mask, result=index_carrier, role="layoutRearrangement")
                    selected = pto.vselr(selected, indices[lane], result=carrier, role="layoutRearrangement")
                address = base
                if column:
                    address = pto.addi(base, constant(column), result="index", role="scalar")
                pto.vsts(selected, destination, address, point_mask,
                         dist=f"1PT_B{bits}", role="memoryWrite")
        return ()


def register(pattern, VReg, Scalar, N, pto, physical_type):
    """Register the entire finite same-element family without changing gates."""
    for signature in signatures():
        _register_case(pattern, VReg, Scalar, N, pto, physical_type, signature)
