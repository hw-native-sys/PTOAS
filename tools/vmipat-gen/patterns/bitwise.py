# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Vector bitwise operations over explicit layouts.

Each case has adjacent masked and unmasked SSA graphs. Layout/count loops
only expand signatures; predicate views stay visible here.
"""

from vmipat_framework import carrier_compute_role

from patterns.broadcast import layouts_with_compact_groups
from patterns.predicate_alignment import align, masked_counts
from type_expansion import LEGAL_ELEMENT_COUNTS


def register(pattern, VReg, Mask, N, pto):
    def register_case(root, name, physical, element, bits, count, layout, suffix):
        vector = VReg[N, element, layout]
        predicate_type = Mask[N, f"b{bits}", layout]
        counts = (count,)
        masked_count = masked_counts(count, bits, layout)

        if masked_count:
            @pattern(root, N=masked_count, name=f"{name}_{element}_{suffix}_masked")
            def masked(value: vector, other: vector, mask: predicate_type) -> vector:
                aligned = align(mask, count, bits, layout, pto)
                if not (len(value) == len(other) == len(aligned)):
                    raise ValueError("bitwise source groups have different physical arity")
                results = []
                for left, right, predicate in zip(value, other, aligned):
                    results.append(physical(left, right, predicate,
                                            result=left.type, role=carrier_compute_role(len(results), bits)))
                return tuple(results)

        @pattern(root, N=counts, name=f"{name}_{element}_{suffix}")
        def unmasked(value: vector, other: vector) -> vector:
            if len(value) != len(other):
                raise ValueError("bitwise source groups have different physical arity")
            results = []
            for left, right in zip(value, other):
                predicate = getattr(pto, f"pset_b{bits}")(
                    pattern="PAT_ALL", result=f"!pto.mask<b{bits}>",
                    role="predicateSetup")
                results.append(physical(left, right, predicate,
                                        result=left.type, role=carrier_compute_role(len(results), bits)))
            return tuple(results)

    for root, name, physical in (("pto.vmi.andi", "andi", pto.vand),
                                 ("pto.vmi.ori", "ori", pto.vor),
                                 ("pto.vmi.xori", "xori", pto.vxor)):
        for bits in (8, 16, 32):
            for element in (f"i{bits}", f"si{bits}", f"ui{bits}"):
                for count in sorted(LEGAL_ELEMENT_COUNTS):
                    for layout, suffix in layouts_with_compact_groups(count):
                        register_case(root, name, physical, element, bits, count,
                                      layout, suffix)
