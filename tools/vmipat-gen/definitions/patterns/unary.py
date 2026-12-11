# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Unary VMI patterns over the complete finite layout domain.

Ordinary roots share one unmasked and one masked physical recurrence.  bf16
absolute value has a separate pair of graphs because a native bf16 physical
``vabs`` is unavailable: it views each carrier as signless i16, builds a
``0x7fff`` sign mask, and clears the sign bit with ``vand``.
"""
from itertools import product

from vmipat_framework import VReg
from vmipat_framework import Mask
from vmipat_framework import N

from framework.model.spec_types import MaskGranularity, NumericAttr, builtin
from definitions.representations.type_expansion import PHYSICAL_VREG_BITS


from vmipat_framework import carrier_compute_role

from definitions.patterns.broadcast import layouts_with_compact_groups
from definitions.patterns.predicate_alignment import align, masked_counts
from definitions.representations.type_expansion import LEGAL_ELEMENT_COUNTS


ELEMENT_BITS = {
    builtin.f16: 16, builtin.f32: 32,
    builtin.i8: 8, builtin.si8: 8, builtin.ui8: 8,
    builtin.i16: 16, builtin.si16: 16, builtin.ui16: 16,
    builtin.i32: 32, builtin.si32: 32, builtin.ui32: 32,
}


def _register_unmasked(pattern, vreg, n, pto, operation, element, bits, count, layout, suffix):
    root, target, physical = operation
    logical = vreg[n, element, layout]

    @pattern(root, N=(count,), name=f"{target}_{element}_{suffix}")
    def lower(source: logical) -> logical:
        results = []
        for part in source:
            predicate = getattr(pto, f"pset_b{bits}")(
                pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity(bits)),
                role="predicateSetup")
            results.append(physical(part, predicate, result=part.type,
                                    role=carrier_compute_role(len(results), bits)))
        return tuple(results)


def _register_masked(pattern, vreg, mask_type, n, pto, operation, element_bits, count, layout, suffix):
    root, target, physical = operation
    element, bits = element_bits
    logical = vreg[n, element, layout]
    predicate = mask_type[n, MaskGranularity(bits), layout]

    @pattern(root, N=(count,), name=f"{target}_{element}_{suffix}_masked")
    def masked(source: logical, mask: predicate) -> logical:
        aligned = align(mask, count, bits, layout, pto)
        if len(source) != len(aligned):
            raise ValueError("unary data and predicate groups have different physical arity")
        results = []
        for part, part_mask in zip(source, aligned):
            results.append(physical(part, part_mask, result=part.type,
                                    role=carrier_compute_role(len(results), bits)))
        return tuple(results)


def _register_bf16_abs_unmasked(pattern, vreg, n, pto, count, layout, suffix):
    logical = vreg[n, builtin.bf16, layout]
    native = pto.vreg(elementCount=PHYSICAL_VREG_BITS // 16, elementType=builtin.i16)

    @pattern("pto.vmi.vabs", N=(count,), name=f"vabs_bf16_{suffix}")
    def lower(source: logical) -> logical:
        results = []
        for part in source:
            bits = pto.vbitcast(part, result=native, role="view")
            constant = pto.constant(value=NumericAttr(32767, builtin.i16),
                                    result=builtin.i16, role="scalar")
            predicate = pto.pset_b16(pattern='PAT_ALL',
                                     result=pto.mask(granularity=MaskGranularity.B16),
                                     role="predicateSetup")
            signmask = pto.vdup(constant, predicate, result=native,
                                role="semantic")
            value = pto.vand(bits, signmask, predicate, result=native,
                             role=carrier_compute_role(len(results), 16))
            results.append(pto.vbitcast(value, result=part.type, role="view"))
        return tuple(results)


def _register_bf16_abs_masked(pattern, vreg, mask_type, n, pto, count, layout,
                              suffix):
    logical = vreg[n, builtin.bf16, layout]
    predicate = mask_type[n, MaskGranularity.B16, layout]
    native = pto.vreg(elementCount=PHYSICAL_VREG_BITS // 16, elementType=builtin.i16)

    @pattern("pto.vmi.vabs", N=(count,), name=f"vabs_bf16_{suffix}_masked")
    def masked(source: logical, mask: predicate) -> logical:
        aligned = align(mask, count, 16, layout, pto)
        if len(source) != len(aligned):
            raise ValueError("unary data and predicate groups have different physical arity")
        results = []
        for part, part_mask in zip(source, aligned):
            bits = pto.vbitcast(part, result=native, role="view")
            constant = pto.constant(value=NumericAttr(32767, builtin.i16),
                                    result=builtin.i16, role="scalar")
            all_mask = pto.pset_b16(pattern='PAT_ALL',
                                    result=pto.mask(granularity=MaskGranularity.B16),
                                    role="predicateSetup")
            signmask = pto.vdup(constant, all_mask, result=native,
                                role="semantic")
            value = pto.vand(bits, signmask, part_mask, result=native,
                             role=carrier_compute_role(len(results), 16))
            results.append(pto.vbitcast(value, result=part.type, role="view"))
        return tuple(results)


def _count_layouts():
    for count in sorted(LEGAL_ELEMENT_COUNTS):
        for layout, suffix in layouts_with_compact_groups(count):
            yield count, layout, suffix


def register(pattern, pto):
    integers = (
        builtin.i8, builtin.si8, builtin.ui8,
        builtin.i16, builtin.si16, builtin.ui16,
        builtin.i32, builtin.si32, builtin.ui32,
    )
    floats = (builtin.f16, builtin.f32)
    cases = (
        ("pto.vmi.vabs", "vabs", pto.vabs, (builtin.si8, builtin.si16, builtin.si32) + floats),
        ("pto.vmi.vneg", "vneg", pto.vneg, integers + floats),
        ("pto.vmi.vrelu", "vrelu", pto.vrelu, (builtin.si32,) + floats),
        ("pto.vmi.vsqrt", "vsqrt", pto.vsqrt, floats),
        ("pto.vmi.vexp", "vexp", pto.vexp, floats),
        ("pto.vmi.vln", "vln", pto.vln, floats),
        ("pto.vmi.not", "vnot", pto.vnot, integers),
    )
    for root, target, physical, elements in cases:
        operation = (root, target, physical)
        for element, (count, layout, suffix) in product(elements, _count_layouts()):
            bits = ELEMENT_BITS[element]
            _register_unmasked(pattern, VReg, N, pto, operation, element, bits, count, layout, suffix)
            counts = masked_counts(count, bits, layout)
            if counts:
                _register_masked(pattern, VReg, Mask, N, pto, operation, (element, bits), count, layout, suffix)

    for count in sorted(LEGAL_ELEMENT_COUNTS):
        for layout, suffix in layouts_with_compact_groups(count):
            _register_bf16_abs_unmasked(pattern, VReg, N, pto, count, layout,
                                        suffix)
            counts = masked_counts(count, 16, layout)
            if counts:
                _register_bf16_abs_masked(pattern, VReg, Mask, N, pto, count,
                                          layout, suffix)
