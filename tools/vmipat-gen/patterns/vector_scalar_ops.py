# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Contiguous, deinterleaved, lane-strided, and group-layout vector-scalar graphs.

The VMI vector-scalar roots take an explicit mask.  Every physical source part
is forwarded with the single scalar SSA value and the matching predicate part;
the graph never broadcasts the scalar or materializes a predicate setup.
Physical masks retain their assigned carrier type, as in the native
OneToNVMIVecScalarOpPattern. The carrier width is element bits times layout
lane stride and must be 8, 16, or 32; residual-stride masks are not part of
this lowering contract.
"""

from itertools import product

from arity_contract import parse_layout, physical_arity, physical_parts_mask
from vmipat_framework import carrier_compute_role

from patterns.broadcast import compact_group_layouts


LEGAL_COUNTS = (1, 2, 4, 8, 64, 128, 256)


def _group_layouts():
    for groups, slots, stride in product((1, 2, 4, 8), (1, 8), (1, 2, 4)):
        layout = f"num_groups = {groups}, slots = {slots}"
        if stride != 1:
            layout += f", lane_stride = {stride}"
        yield layout, (groups,)


GROUP_LAYOUTS = tuple(_group_layouts())
COMPACT_GROUP_LAYOUTS = tuple(
    (layout, (groups,))
    for groups in (1, 2, 4, 8)
    for layout, _ in compact_group_layouts(groups)
)
DENSE_LAYOUTS = (
    "contiguous", "deinterleaved = 2", "deinterleaved = 4",
    "block_deinterleaved = 2", "block_deinterleaved = 4",
    "contiguous, lane_stride = 2", "contiguous, lane_stride = 4",
)
LAYOUTS = tuple(
    (layout, LEGAL_COUNTS)
    for layout in DENSE_LAYOUTS
) + tuple(
    (f"deinterleaved = {factor}, lane_stride = {stride}", LEGAL_COUNTS)
    for factor, stride in product((2, 4), repeat=2)
) + GROUP_LAYOUTS + COMPACT_GROUP_LAYOUTS

# VMIMaxSOp/VMIMinSOp::verify accepts 8/16/32-bit integers and
# f16/bf16/f32, as does VMIAddSOp.
ALL_TYPES = (
    ("i8", 8), ("si8", 8), ("ui8", 8),
    ("i16", 16), ("si16", 16), ("ui16", 16),
    ("i32", 32), ("si32", 32), ("ui32", 32),
    ("f16", 16), ("bf16", 16), ("f32", 32),
)
# VMIMulSOp::verify accepts only 16/32-bit integers and f16/f32.  bf16 and
# 8-bit integers are intentionally absent even though the physical VPTO op can
# carry them.
VMULS_TYPES = (
    ("i16", 16), ("si16", 16), ("ui16", 16),
    ("i32", 32), ("si32", 32), ("ui32", 32),
    ("f16", 16), ("f32", 32),
)


def _layout_slug(layout):
    return (layout.replace(" = ", "_")
                  .replace(", ", "_")
                  .replace(",", "_")
                  .replace(" ", ""))


def _mask_counts(element_bits, layout, counts):
    """Keep counts whose data and predicate groups have equal physical arity."""
    _, _, stride, _ = parse_layout(layout)
    if element_bits * stride not in (8, 16, 32):
        return ()
    result = []
    for count in counts:
        try:
            data_parts = physical_arity(count, 2048 // element_bits, layout)
            mask_parts = len(physical_parts_mask(count, f"b{element_bits}",
                                                 layout))
        except ValueError:
            continue
        if data_parts == mask_parts:
            result.append(count)
    return tuple(result)


def _compatible_layouts(element_bits):
    result = []
    for layout, counts in LAYOUTS:
        compatible = _mask_counts(element_bits, layout, counts)
        if compatible:
            result.append((layout, compatible))
    return tuple(result)


def _register_masked(pattern, vreg, mask_type, n, operation, element, bits,
                     scalar, layout, count):
    root, target, physical = operation
    vector = vreg[n, element, layout]
    predicate = mask_type[n, f"b{bits}", layout]
    suffix = _layout_slug(layout)

    @pattern(root, N=(count,), name=f"{target}_{element}_masked_{suffix}")
    def masked(source: vector, value: scalar, mask: predicate) -> vector:
        if len(source) != len(mask) or len(value) != 1:
            raise ValueError(f"{target} physical operand arity mismatch")
        scalar_part = value[0]
        results = []
        for part, part_mask in zip(source, mask):
            results.append(physical(part, scalar_part, part_mask,
                                    result=part.type, role=carrier_compute_role(len(results), bits)))
        return tuple(results)


def _layout_counts(bits):
    for layout, counts in _compatible_layouts(bits):
        for count in counts:
            yield layout, count


def register(pattern, vreg, mask_type, scalar_type, n, pto):
    cases = (
        ("pto.vmi.vadds", "vadds", pto.vadds, ALL_TYPES),
        ("pto.vmi.vmuls", "vmuls", pto.vmuls, VMULS_TYPES),
        ("pto.vmi.vmaxs", "vmaxs", pto.vmaxs, ALL_TYPES),
        ("pto.vmi.vmins", "vmins", pto.vmins, ALL_TYPES),
    )
    for root, target, physical, elements in cases:
        operation = root, target, physical
        for element, bits in elements:
            scalar = scalar_type[element]
            for layout, count in _layout_counts(bits):
                _register_masked(pattern, vreg, mask_type, n, operation,
                                 element, bits, scalar, layout, count)

    # Shift amounts use i16 independently of the data element type.
    for operation in (
        ("pto.vmi.vshls", "vshls", pto.vshls),
        ("pto.vmi.vshrs", "vshrs", pto.vshrs),
    ):
        for bits, prefix in product((8, 16, 32), ("i", "si", "ui")):
            element = f"{prefix}{bits}"
            scalar = scalar_type["i16"]
            for layout, count in _layout_counts(bits):
                _register_masked(pattern, vreg, mask_type, n, operation,
                                 element, bits, scalar, layout, count)
