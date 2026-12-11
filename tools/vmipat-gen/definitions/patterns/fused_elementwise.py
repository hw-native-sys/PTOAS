# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Fused elementwise VMI data flows with explicit physical ports.

``vmula`` has an optional predicate group and supports the full 16/32-bit
integer and floating-point domain.  ``vaxpy``, ``vlrelu``, and ``vprelu``
currently cover their f16/f32 forms and require a predicate.  Every masked
graph maps the incoming logical predicate onto the physical data parts with
the shared predicate-alignment contract; a wider carrier or a residual stride
is materialized explicitly instead of being reinterpreted.  Unmasked
``vmula`` materializes its required physical predicate with ``pset_b*``
instead of relying on a C++ special case.

The VMI roots define inactive lanes as zero (``pmode="zero"`` is the only
accepted mode).  The physical ``vmula``/``vaxpy`` instructions use the merge
form, so their generated masked graphs add an explicit zero vector and a
``vsel`` against the aligned predicate.  That select is a real semantic node
and carries its graph cost; it is not a C++ lowering special case.  The
activation forms ``vlrelu``/``vprelu`` already use the physical zeroing form
and need no extra data flow.
"""
from vmipat_framework import VReg
from vmipat_framework import Mask
from vmipat_framework import Scalar
from vmipat_framework import N

from framework.model.spec_types import MaskGranularity, NumericAttr, builtin

from vmipat_framework import carrier_compute_role

from definitions.patterns.broadcast import layouts_with_compact_groups
from definitions.patterns.predicate_alignment import align, masked_counts
from definitions.representations.type_expansion import LEGAL_ELEMENT_COUNTS


VMULA_ELEMENTS = (
    (builtin.i16, 16), (builtin.si16, 16), (builtin.ui16, 16),
    (builtin.i32, 32), (builtin.si32, 32), (builtin.ui32, 32),
    (builtin.f16, 16), (builtin.bf16, 16), (builtin.f32, 32),
)
FLOAT_ELEMENTS = ((builtin.f16, 16), (builtin.f32, 32))


def _zero_vector(pto, part_type, bits, element):
    """Materialize the all-zero physical vector for ``part_type``.

    ``vdup`` re-types one scalar constant to the carrier element, so signed and
    unsigned VMI element types share the same signless integer literal.  The
    zero vector is a semantic data-flow node; it is not a predicate carrier.
    """
    if element.kind == "float":
        scalar_type = element
        literal = 0.0
    else:
        scalar_type = builtin.signless[bits]
        literal = 0
    scalar = pto.constant(value=NumericAttr(literal, scalar_type), result=scalar_type,
                          role="scalar")
    all_mask = getattr(pto, f"pset_b{bits}")(
        pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity(bits)),
        role="predicateSetup")
    return pto.vdup(scalar, all_mask, result=part_type, role="semantic")


def _zero_inactive(pto, value, part_mask, zero):
    """Apply the VMI ``pmode="zero"`` result contract with explicit data flow.

    The physical ``vmula``/``vaxpy`` instruction uses the merge form, so its
    inactive lanes retain the accumulator.  A ``vsel`` against the zero vector
    defines every inactive *logical* lane explicitly at the VMI boundary; the
    aligned predicate is false on nonlogical padding lanes as well.
    """
    return pto.vsel(value, zero, part_mask, result=value.type,
                    role="semantic")


def _register_vmula_unmasked(pattern, vreg, n, pto, element, bits, count,
                             layout, suffix):
    logical = vreg[n, element, layout]

    @pattern("pto.vmi.vmula", N=(count,), name=f"vmula_{element}_{suffix}")
    def lower(acc: logical, lhs: logical, rhs: logical) -> logical:
        if not (len(acc) == len(lhs) == len(rhs)):
            raise ValueError("vmula source groups have different physical arity")
        results = []
        for acc_part, lhs_part, rhs_part in zip(acc, lhs, rhs):
            predicate = getattr(pto, f"pset_b{bits}")(
                pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity(bits)),
                role="predicateSetup")
            results.append(pto.vmula(acc_part, lhs_part, rhs_part, predicate,
                                     result=acc_part.type, role=carrier_compute_role(len(results), bits)))
        return tuple(results)


def _register_vmula_masked(pattern, vreg, mask_type, n, pto, element, bits, counts,
                           layout, suffix):
    count = counts[0]
    logical = vreg[n, element, layout]
    predicate = mask_type[n, MaskGranularity(bits), layout]

    @pattern("pto.vmi.vmula", N=counts,
             name=f"vmula_{element}_masked_{suffix}")
    def masked(acc: logical, lhs: logical, rhs: logical,
               mask: predicate) -> logical:
        aligned = align(mask, count, bits, layout, pto)
        if not (len(acc) == len(lhs) == len(rhs) == len(aligned)):
            raise ValueError("vmula data and predicate groups differ in arity")
        zero = _zero_vector(pto, acc[0].type, bits, element)
        results = []
        for acc_part, lhs_part, rhs_part, part_mask in zip(acc, lhs, rhs,
                                                           aligned):
            merged = pto.vmula(acc_part, lhs_part, rhs_part, part_mask,
                               result=acc_part.type, role=carrier_compute_role(len(results), bits))
            results.append(_zero_inactive(pto, merged, part_mask, zero))
        return tuple(results)


def _register_vaxpy_masked(pattern, vreg, mask_type, scalar_type, n, pto, element_bits,
                           counts, layout, suffix):
    element, bits = element_bits
    count = counts[0]
    logical = vreg[n, element, layout]
    predicate = mask_type[n, MaskGranularity(bits), layout]
    scalar = scalar_type[element]

    @pattern("pto.vmi.vaxpy", N=counts,
             name=f"vaxpy_{element}_masked_{suffix}")
    def masked(x: logical, acc: logical, alpha: scalar,
               mask: predicate) -> logical:
        aligned = align(mask, count, bits, layout, pto)
        if not (len(x) == len(acc) == len(aligned)) or len(alpha) != 1:
            raise ValueError("vaxpy data, scalar, and predicate arity mismatch")
        alpha_part = alpha[0]
        zero = _zero_vector(pto, acc[0].type, bits, element)
        results = []
        for x_part, acc_part, part_mask in zip(x, acc, aligned):
            merged = pto.vaxpy(x_part, acc_part, alpha_part, part_mask,
                               result=x_part.type, role=carrier_compute_role(len(results), bits))
            results.append(_zero_inactive(pto, merged, part_mask, zero))
        return tuple(results)


def _register_vlrelu_masked(pattern, vreg, mask_type, scalar_type, n, pto, element_bits,
                            counts, layout, suffix):
    element, bits = element_bits
    count = counts[0]
    logical = vreg[n, element, layout]
    predicate = mask_type[n, MaskGranularity(bits), layout]
    scalar = scalar_type[element]

    @pattern("pto.vmi.vlrelu", N=counts,
             name=f"vlrelu_{element}_masked_{suffix}")
    def masked(x: logical, slope: scalar, mask: predicate) -> logical:
        aligned = align(mask, count, bits, layout, pto)
        if len(x) != len(aligned) or len(slope) != 1:
            raise ValueError("vlrelu data, scalar, and predicate arity mismatch")
        slope_part = slope[0]
        results = []
        for x_part, part_mask in zip(x, aligned):
            results.append(pto.vlrelu(x_part, slope_part, part_mask,
                                      result=x_part.type, role=carrier_compute_role(len(results), bits)))
        return tuple(results)


def _register_vprelu_masked(pattern, vreg, mask_type, n, pto, element, bits, counts,
                            layout, suffix):
    count = counts[0]
    logical = vreg[n, element, layout]
    predicate = mask_type[n, MaskGranularity(bits), layout]

    @pattern("pto.vmi.vprelu", N=counts,
             name=f"vprelu_{element}_masked_{suffix}")
    def masked(x: logical, alpha: logical, mask: predicate) -> logical:
        aligned = align(mask, count, bits, layout, pto)
        if not (len(x) == len(alpha) == len(aligned)):
            raise ValueError("vprelu data and predicate groups differ in arity")
        results = []
        for x_part, alpha_part, part_mask in zip(x, alpha, aligned):
            results.append(pto.vprelu(x_part, alpha_part, part_mask,
                                      result=x_part.type, role=carrier_compute_role(len(results), bits)))
        return tuple(results)


def _count_layouts():
    for count in sorted(LEGAL_ELEMENT_COUNTS):
        for layout, suffix in layouts_with_compact_groups(count):
            yield count, layout, suffix


def register(pattern, pto):
    """Register each fused root with its own explicit data-flow graphs."""
    for element, bits in VMULA_ELEMENTS:
        for count, layout, suffix in _count_layouts():
            _register_vmula_unmasked(pattern, VReg, N, pto, element, bits,
                                     count, layout, suffix)
            counts = masked_counts(count, bits, layout)
            if counts:
                _register_vmula_masked(pattern, VReg, Mask, N, pto, element,
                                       bits, counts, layout, suffix)

    for element, bits in FLOAT_ELEMENTS:
        for count, layout, suffix in _count_layouts():
            counts = masked_counts(count, bits, layout)
            if counts:
                _register_vaxpy_masked(pattern, VReg, Mask, Scalar, N, pto,
                                       (element, bits), counts, layout, suffix)

    for element, bits in FLOAT_ELEMENTS:
        for count, layout, suffix in _count_layouts():
            counts = masked_counts(count, bits, layout)
            if counts:
                _register_vlrelu_masked(pattern, VReg, Mask, Scalar, N, pto,
                                        (element, bits), counts, layout,
                                        suffix)

    for element, bits in FLOAT_ELEMENTS:
        for count, layout, suffix in _count_layouts():
            counts = masked_counts(count, bits, layout)
            if counts:
                _register_vprelu_masked(pattern, VReg, Mask, N, pto, element,
                                        bits, counts, layout, suffix)
