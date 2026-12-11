# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Vector shifts over explicit layouts, with signed shift-count carriers.

Each case has adjacent masked and unmasked SSA graphs. Layout/count loops
only expand signatures; predicate views and count views stay visible here.
"""
from itertools import product

from vmipat_framework import VReg as vreg
from vmipat_framework import Mask as mask_type
from vmipat_framework import N as n

from framework.model.spec_types import MaskGranularity, builtin
from definitions.representations.type_expansion import PHYSICAL_VREG_BITS


from vmipat_framework import carrier_compute_role

from definitions.patterns.broadcast import layouts_with_compact_groups
from definitions.patterns.predicate_alignment import align, masked_counts
from definitions.representations.type_expansion import LEGAL_ELEMENT_COUNTS


def register(pattern, pto):
    def register_pair(root, name, physical, element, bits, count, layout, suffix):
        vector = vreg[n, element, layout]
        predicate_type = mask_type[n, MaskGranularity(bits), layout]
        signed_type = pto.vreg(elementCount=PHYSICAL_VREG_BITS // bits, elementType=builtin.signed[bits])
        counts = (count,)
        masked_count = masked_counts(count, bits, layout)

        if masked_count:
            @pattern(root, N=masked_count, name=f"{name}_{element}_{suffix}_masked")
            def masked(value: vector, amount: vector, mask: predicate_type) -> vector:
                aligned = align(mask, count, bits, layout, pto)
                if not (len(value) == len(amount) == len(aligned)):
                    raise ValueError("shift source groups have different physical arity")
                results = []
                for left, part, predicate in zip(value, amount, aligned):
                    signed_count = (part if part.type == signed_type else
                                    pto.vbitcast(part, result=signed_type, role="view"))
                    results.append(physical(left, signed_count, predicate,
                                            result=left.type, role=carrier_compute_role(len(results), bits)))
                return tuple(results)

        @pattern(root, N=counts, name=f"{name}_{element}_{suffix}")
        def unmasked(value: vector, amount: vector) -> vector:
            if len(value) != len(amount):
                raise ValueError("shift source groups have different physical arity")
            results = []
            for left, part in zip(value, amount):
                predicate = getattr(pto, f"pset_b{bits}")(
                    pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity(bits)),
                    role="predicateSetup")
                signed_count = (part if part.type == signed_type else
                                pto.vbitcast(part, result=signed_type, role="view"))
                results.append(physical(left, signed_count, predicate,
                                        result=left.type, role=carrier_compute_role(len(results), bits)))
            return tuple(results)

    operations = (
        ("pto.vmi.vshl", "vshl", pto.vshl),
        ("pto.vmi.vshr", "vshr", pto.vshr),
    )
    for (root, name, physical), bits, types_by_width in product(
        operations, (8, 16, 32), (builtin.signless, builtin.signed, builtin.unsigned)
    ):
        element = types_by_width[bits]
        for count in LEGAL_ELEMENT_COUNTS:
            for layout, suffix in layouts_with_compact_groups(count):
                register_pair(root, name, physical, element, bits,
                              count, layout, suffix)
