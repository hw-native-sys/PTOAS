# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Integer carry and borrow VMI patterns over explicit physical chunk layout_types."""
from vmipat_framework import VReg as vreg
from vmipat_framework import Mask as mask_type
from vmipat_framework import N as n

from framework.model.spec_types import MaskGranularity
from framework.model.spec_types import builtin
from definitions.patterns.broadcast import layouts_with_compact_groups
from definitions.patterns.predicate_alignment import align, masked_counts, unalign
from definitions.representations.type_expansion import LEGAL_ELEMENT_COUNTS


def register(pattern, pto):
    """Register four carry roots with data-aligned physical predicate chunks."""

    def register_element(element, count, layout, suffix):
        vector = vreg[n, element, layout]
        mask = mask_type[n, MaskGranularity.B32, layout]
        counts = masked_counts(count, 32, layout)
        if not counts:
            return

        @pattern("pto.vmi.vaddc", N=counts, name=f"vaddc_{element}_{suffix}")
        def vaddc(lhs: vector, rhs: vector, active: mask) -> (vector, mask):
            aligned = align(active, count, 32, layout, pto)
            if not (len(lhs) == len(rhs) == len(aligned)):
                raise ValueError("carry source groups have different physical arity")
            vectors, carries = [], []
            for left, right, predicate in zip(lhs, rhs, aligned):
                result, carry = pto.vaddc(
                    left, right, predicate, result=left.type, carry=predicate.type,
                    role="semantic")
                vectors.append(result)
                carries.append(unalign((carry,), count, 32, layout, pto)[0])
            return tuple(vectors) + tuple(carries)

        @pattern("pto.vmi.vsubc", N=counts, name=f"vsubc_{element}_{suffix}")
        def vsubc(lhs: vector, rhs: vector, active: mask) -> (vector, mask):
            aligned = align(active, count, 32, layout, pto)
            if not (len(lhs) == len(rhs) == len(aligned)):
                raise ValueError("carry source groups have different physical arity")
            vectors, carries = [], []
            for left, right, predicate in zip(lhs, rhs, aligned):
                result, carry = pto.vsubc(
                    left, right, predicate, result=left.type, carry=predicate.type,
                    role="semantic")
                vectors.append(result)
                carries.append(unalign((carry,), count, 32, layout, pto)[0])
            return tuple(vectors) + tuple(carries)

        @pattern("pto.vmi.vaddcs", N=counts, name=f"vaddcs_{element}_{suffix}")
        def vaddcs(lhs: vector, rhs: vector, carry_in: mask,
                   active: mask) -> (vector, mask):
            aligned_in = align(carry_in, count, 32, layout, pto)
            aligned_active = align(active, count, 32, layout, pto)
            if not (len(lhs) == len(rhs) == len(aligned_in) ==
                    len(aligned_active)):
                raise ValueError("carry source groups have different physical arity")
            vectors, carries = [], []
            for left, right, incoming, predicate in zip(lhs, rhs, aligned_in,
                                                        aligned_active):
                result, carry = pto.vaddcs(
                    left, right, incoming, predicate,
                    result=left.type, carry=predicate.type, role="semantic")
                vectors.append(result)
                carries.append(unalign((carry,), count, 32, layout, pto)[0])
            return tuple(vectors) + tuple(carries)

        @pattern("pto.vmi.vsubcs", N=counts, name=f"vsubcs_{element}_{suffix}")
        def vsubcs(lhs: vector, rhs: vector, carry_in: mask,
                   active: mask) -> (vector, mask):
            aligned_in = align(carry_in, count, 32, layout, pto)
            aligned_active = align(active, count, 32, layout, pto)
            if not (len(lhs) == len(rhs) == len(aligned_in) ==
                    len(aligned_active)):
                raise ValueError("carry source groups have different physical arity")
            vectors, carries = [], []
            for left, right, incoming, predicate in zip(lhs, rhs, aligned_in,
                                                        aligned_active):
                result, carry = pto.vsubcs(
                    left, right, incoming, predicate,
                    result=left.type, carry=predicate.type, role="semantic")
                vectors.append(result)
                carries.append(unalign((carry,), count, 32, layout, pto)[0])
            return tuple(vectors) + tuple(carries)

    for element in (builtin.i32, builtin.si32, builtin.ui32):
        for count in LEGAL_ELEMENT_COUNTS:
            for layout, suffix in layouts_with_compact_groups(count):
                register_element(element, count, layout, suffix)
