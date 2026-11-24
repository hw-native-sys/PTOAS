# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Dense compare/select graphs with explicit predicate and view nodes.

A compare result is produced at the data lanes.  ``compare_bridge`` moves it
to the declared VMI mask carrier; only the compact no-slots group alias needs
an explicit lane transfer, because its data stays at lane ``i`` while the mask
carrier may spell a residual stride.  ``select`` always consumes the
data-aligned predicate returned by the shared ``align`` helper.
"""


from arity_contract import parse_layout, physical_arity, physical_parts_mask
from patterns.broadcast import compact_group_layouts
from patterns.predicate_alignment import align
from patterns.residual_mask_graphs import compare_bridge


COUNTS = (1, 2, 4, 8, 64, 128, 256)
LAYOUTS = (("contiguous", "c"),
           ("deinterleaved = 2", "d2"),
           ("deinterleaved = 4", "d4"),
           ("block_deinterleaved = 2", "bd2"),
           ("block_deinterleaved = 4", "bd4"))
LANE_LAYOUTS = (("contiguous, lane_stride = 2", "ls2", 2),
                ("contiguous, lane_stride = 4", "ls4", 4))
GROUP_LAYOUTS = tuple((f"num_groups = {groups}, slots = {slots}",
                       f"g{groups}s{slots}", groups)
                      for groups in (1, 2, 4, 8) for slots in (1, 8))
COMPACT_GROUP_LAYOUTS = tuple(
    (layout, suffix, parse_layout(layout)[2], groups)
    for groups in (1, 2, 4, 8)
    for layout, suffix in compact_group_layouts(groups)
)
FLOAT_TYPES = (("f16", 16), ("bf16", 16), ("f32", 32))
INTEGER_TYPES = tuple((f"{prefix}{bits}", bits)
                      for bits in (8, 16, 32) for prefix in ("i", "si", "ui"))
FLOAT_MODES = (("eq", "eq"), ("ne", "ne"), ("lt", "lt"),
               ("le", "le"), ("gt", "gt"), ("ge", "ge"),
               ("oeq", "eq"), ("one", "ne"), ("olt", "lt"),
               ("ole", "le"), ("ogt", "gt"), ("oge", "ge"))
INTEGER_MODES = (("eq", "eq"), ("ne", "ne"),
                 ("ult", "lt"), ("ule", "le"), ("ugt", "gt"), ("uge", "ge"),
                 ("slt", "lt"), ("sle", "le"), ("sgt", "gt"), ("sge", "ge"))


def register(pattern, VReg, Mask, N, pto):
    pset_by_bits = {8: pto.pset_b8, 16: pto.pset_b16, 32: pto.pset_b32}

    def register_float(element, bits, predicate, mode, layout, suffix, count):
        vector = VReg[N, element, layout]
        mask = Mask[N, f"b{bits}", layout]
        seed_type = f"!pto.mask<b{bits}>"
        pset = pset_by_bits[bits]

        @pattern("pto.vmi.cmpf", N=(count,), attrs={"predicate": predicate},
                 name=f"cmpf_{element}_{predicate}_{suffix}")
        def compare(lhs: vector, rhs: vector) -> mask:
            if len(lhs) != len(rhs):
                raise ValueError("cmpf physical operand arity mismatch")
            results = []
            for left, right in zip(lhs, rhs):
                seed = pset(pattern="PAT_ALL", result=seed_type,
                            role="predicateSetup")
                results.append(pto.vcmp(left, right, seed, cmp_mode=mode,
                                        result=seed.type, role="semantic"))
            return compare_bridge(results, count, bits, layout, pto)

    def register_integer(element, bits, predicate, mode, layout, suffix, count):
        vector = VReg[N, element, layout]
        mask = Mask[N, f"b{bits}", layout]
        seed_type = f"!pto.mask<b{bits}>"
        pset = pset_by_bits[bits]
        carrier_element = (f"ui{bits}" if predicate.startswith("u") else
                           f"si{bits}" if element.startswith("ui") else element)
        carrier = f"!pto.vreg<{2048 // bits}x{carrier_element}>"

        @pattern("pto.vmi.cmpi", N=(count,), attrs={"predicate": predicate},
                 name=f"cmpi_{element}_{predicate}_{suffix}")
        def compare(lhs: vector, rhs: vector) -> mask:
            if len(lhs) != len(rhs):
                raise ValueError("cmpi physical operand arity mismatch")
            results = []
            for left, right in zip(lhs, rhs):
                seed = pset(pattern="PAT_ALL", result=seed_type,
                            role="predicateSetup")
                if predicate not in ("eq", "ne") and left.type != carrier:
                    left = pto.vbitcast(left, result=carrier, role="view")
                    right = pto.vbitcast(right, result=carrier, role="view")
                results.append(pto.vcmp(left, right, seed, cmp_mode=mode,
                                        result=seed.type, role="semantic"))
            return compare_bridge(results, count, bits, layout, pto)

    def register_select(element, bits, layout, suffix, count):
        vector = VReg[N, element, layout]
        mask = Mask[N, f"b{bits}", layout]

        @pattern("pto.vmi.select", N=(count,),
                 name=f"select_{element}_b{bits}_{suffix}")
        def select(predicate: mask, true_value: vector,
                   false_value: vector) -> vector:
            aligned = align(predicate, count, bits, layout, pto)
            if not (len(aligned) == len(true_value) == len(false_value)):
                raise ValueError("select physical operand arity mismatch")
            results = []
            for pred, yes, no in zip(aligned, true_value, false_value):
                results.append(pto.vsel(yes, no, pred, result=yes.type,
                                        role="semantic"))
            return tuple(results)

    def register_float_cases(element, bits):
        for predicate, mode in FLOAT_MODES:
            for layout, suffix in LAYOUTS:
                for count in COUNTS:
                    register_float(element, bits, predicate, mode, layout,
                                   suffix, count)
            for layout, suffix, _ in LANE_LAYOUTS:
                for count in COUNTS:
                    register_float(element, bits, predicate, mode, layout,
                                   suffix, count)
            for layout, suffix, groups in GROUP_LAYOUTS:
                register_float(element, bits, predicate, mode, layout, suffix,
                               groups)
            for layout, suffix, _, groups in COMPACT_GROUP_LAYOUTS:
                register_float(element, bits, predicate, mode, layout, suffix,
                               groups)

    def register_integer_cases(element, bits):
        for predicate, mode in INTEGER_MODES:
            for layout, suffix in LAYOUTS:
                for count in COUNTS:
                    register_integer(element, bits, predicate, mode, layout,
                                     suffix, count)
            for layout, suffix, _ in LANE_LAYOUTS:
                for count in COUNTS:
                    register_integer(element, bits, predicate, mode, layout,
                                     suffix, count)
            for layout, suffix, groups in GROUP_LAYOUTS:
                register_integer(element, bits, predicate, mode, layout,
                                 suffix, groups)
            for layout, suffix, _, groups in COMPACT_GROUP_LAYOUTS:
                register_integer(element, bits, predicate, mode, layout,
                                 suffix, groups)

    for element, bits in FLOAT_TYPES:
        register_float_cases(element, bits)
    for element, bits in INTEGER_TYPES:
        register_integer_cases(element, bits)
    for element, bits in FLOAT_TYPES + INTEGER_TYPES:
        for layout, suffix in LAYOUTS:
            for count in COUNTS:
                register_select(element, bits, layout, suffix, count)
        for layout, suffix, _ in LANE_LAYOUTS:
            for count in COUNTS:
                register_select(element, bits, layout, suffix, count)
        for layout, suffix, groups in GROUP_LAYOUTS:
            register_select(element, bits, layout, suffix, groups)
        for layout, suffix, _, groups in COMPACT_GROUP_LAYOUTS:
            register_select(element, bits, layout, suffix, groups)

    # Combined dense lane-stride layouts keep the same pointwise graph.  Only
    # domains with representable, equally sized data and mask groups can
    # instantiate them.
    strided_dense_layouts = [
        (f"deinterleaved = {factor}, lane_stride = {stride}",
         f"d{factor}ls{stride}", COUNTS)
        for factor in (2, 4) for stride in (2, 4)
    ]
    for element, bits in FLOAT_TYPES + INTEGER_TYPES:
        for layout, suffix, domain in strided_dense_layouts:
            counts = tuple(count for count in domain
                           if physical_arity(count, 2048 // bits, layout)
                           == len(physical_parts_mask(count, f"b{bits}", layout)))
            if not counts:
                continue
            if (element, bits) in FLOAT_TYPES:
                for predicate, mode in FLOAT_MODES:
                    for count in counts:
                        register_float(element, bits, predicate, mode, layout,
                                       suffix, count)
            else:
                for predicate, mode in INTEGER_MODES:
                    for count in counts:
                        register_integer(element, bits, predicate, mode,
                                         layout, suffix, count)
            for count in counts:
                register_select(element, bits, layout, suffix, count)

    # Explicit group-slot packets also carry a lane stride.  The compact
    # no-slots alias is registered above from the shared enumerator.
    strided_group_layouts = [
        (f"num_groups = {groups}, slots = {slots}, lane_stride = {stride}",
         f"g{groups}s{slots}ls{stride}", groups)
        for groups in (1, 2, 4, 8) for slots in (1, 8) for stride in (2, 4)
    ]
    for element, bits in FLOAT_TYPES + INTEGER_TYPES:
        for layout, suffix, count in strided_group_layouts:
            if physical_arity(count, 2048 // bits, layout) != len(
                    physical_parts_mask(count, f"b{bits}", layout)):
                continue
            if (element, bits) in FLOAT_TYPES:
                for predicate, mode in FLOAT_MODES:
                    register_float(element, bits, predicate, mode, layout,
                                   suffix, count)
            else:
                for predicate, mode in INTEGER_MODES:
                    register_integer(element, bits, predicate, mode, layout,
                                     suffix, count)
            register_select(element, bits, layout, suffix, count)
