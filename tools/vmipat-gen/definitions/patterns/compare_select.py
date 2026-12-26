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
from itertools import product

from vmipat_framework import VReg as vreg
from vmipat_framework import Mask as mask_type
from vmipat_framework import N as n

from framework.model.spec_types import MaskGranularity, builtin
from definitions.representations.type_expansion import PHYSICAL_VREG_BITS, physical_type


from framework.model.spec_layouts import layouts as layout_types

from definitions.representations.arity_contract import layout_fields, physical_arity, physical_parts_mask
from definitions.patterns.broadcast import compact_group_layouts
from definitions.patterns.predicate_alignment import align
from definitions.patterns.residual_mask_graphs import compare_bridge


COUNTS = (1, 2, 4, 8, 64, 128, 256)
LAYOUTS = ((layout_types.contiguous(), "c"),
           (layout_types.deinterleaved(2), "d2"),
           (layout_types.deinterleaved(4), "d4"),
           (layout_types.block_deinterleaved(2), "bd2"),
           (layout_types.block_deinterleaved(4), "bd4"))
LANE_LAYOUTS = ((layout_types.contiguous(lane_stride=2), "ls2", 2),
                (layout_types.contiguous(lane_stride=4), "ls4", 4))
GROUP_LAYOUTS = tuple((layout_types.group(groups, slots=slots),
                       f"g{groups}s{slots}", groups)
                      for groups in (1, 2, 4, 8) for slots in (1, 8))
COMPACT_GROUP_LAYOUTS = tuple(
    (layout, suffix, layout_fields(layout)[2], groups)
    for groups in (1, 2, 4, 8)
    for layout, suffix in compact_group_layouts(groups)
)
FLOAT_TYPES = ((builtin.f16, 16), (builtin.bf16, 16), (builtin.f32, 32))
INTEGER_TYPES = tuple((types_by_width[bits], bits)
                      for bits in (8, 16, 32)
                      for types_by_width in (builtin.signless, builtin.signed, builtin.unsigned))
FP8_SELECT_TYPES = ((builtin.f8E4M3FN, 8), (builtin.f8E5M2, 8))
SELECT_TYPES = FLOAT_TYPES + INTEGER_TYPES + FP8_SELECT_TYPES
FLOAT_MODES = (("eq", 'eq'), ("ne", 'ne'), ("lt", 'lt'),
               ("le", 'le'), ("gt", 'gt'), ("ge", 'ge'),
               ("oeq", 'eq'), ("one", 'ne'), ("olt", 'lt'),
               ("ole", 'le'), ("ogt", 'gt'), ("oge", 'ge'))
# The root predicate controls signedness, independently of the operand type.
UNSIGNED_PREDICATES = frozenset(("ult", "ule", "ugt", "uge"))
INTEGER_MODES = (("eq", 'eq'), ("ne", 'ne'),
                 ("ult", 'lt'), ("ule", 'le'),
                 ("ugt", 'gt'), ("uge", 'ge'),
                 ("slt", 'lt'), ("sle", 'le'),
                 ("sgt", 'gt'), ("sge", 'ge'))


def _matching_physical_arity(count, bits, layout):
    return (physical_arity(count, PHYSICAL_VREG_BITS // bits, layout)
            == len(physical_parts_mask(count, MaskGranularity(bits), layout)))


def _base_layout_cases():
    for layout, suffix in LAYOUTS:
        for count in COUNTS:
            yield layout, suffix, count
    for layout, suffix, _ in LANE_LAYOUTS:
        for count in COUNTS:
            yield layout, suffix, count
    for layout, suffix, groups in GROUP_LAYOUTS:
        yield layout, suffix, groups
    for layout, suffix, _, groups in COMPACT_GROUP_LAYOUTS:
        yield layout, suffix, groups


def _strided_dense_layouts():
    # Pointwise graphs require equally sized physical data and mask groups.
    return tuple((layout_types.deinterleaved(factor, lane_stride=stride),
                  f"d{factor}ls{stride}", COUNTS)
                 for factor, stride in product((2, 4), repeat=2))


def _strided_group_layouts():
    # Compact no-slots aliases are already covered by the base cases.
    return tuple((layout_types.group(groups, slots=slots, lane_stride=stride),
                  f"g{groups}s{slots}ls{stride}", (groups,))
                 for groups, slots, stride in product((1, 2, 4, 8), (1, 8), (2, 4)))


def register(pattern, pto):
    pset_by_bits = {8: pto.pset_b8, 16: pto.pset_b16, 32: pto.pset_b32}

    def register_float(element, bits, predicate, mode, layout, suffix, count):
        vector = vreg[n, element, layout]
        mask = mask_type[n, MaskGranularity(bits), layout]
        seed_type = pto.mask(granularity=MaskGranularity(bits))
        if bits not in pset_by_bits:
            raise ValueError("unsupported compare predicate width")
        pset = pset_by_bits[bits]

        @pattern("pto.vmi.cmpf", N=(count,), attrs={"predicate": predicate},
                 name=f"cmpf_{element}_{predicate}_{suffix}")
        def compare(lhs: vector, rhs: vector) -> mask:
            if len(lhs) != len(rhs):
                raise ValueError("cmpf physical operand arity mismatch")
            results = []
            for left, right in zip(lhs, rhs):
                seed = pset(pattern='PAT_ALL', result=seed_type,
                            role="predicateSetup")
                results.append(pto.vcmp(left, right, seed, cmp_mode=mode,
                                        result=seed.type, role="semantic"))
            return compare_bridge(results, count, bits, layout, pto)

    def register_integer(element, bits, predicate, mode, layout, suffix, count):
        vector = vreg[n, element, layout]
        mask = mask_type[n, MaskGranularity(bits), layout]
        seed_type = pto.mask(granularity=MaskGranularity(bits))
        if bits not in pset_by_bits:
            raise ValueError("unsupported compare predicate width")
        pset = pset_by_bits[bits]
        carrier_element = (builtin.unsigned[bits] if predicate in UNSIGNED_PREDICATES else
                           builtin.signed[bits] if element.signedness == "unsigned" else element)
        carrier = pto.vreg(elementCount=PHYSICAL_VREG_BITS // bits, elementType=carrier_element)

        @pattern("pto.vmi.cmpi", N=(count,), attrs={"predicate": predicate},
                 name=f"cmpi_{element}_{predicate}_{suffix}")
        def compare(lhs: vector, rhs: vector) -> mask:
            if len(lhs) != len(rhs):
                raise ValueError("cmpi physical operand arity mismatch")
            results = []
            for left, right in zip(lhs, rhs):
                seed = pset(pattern='PAT_ALL', result=seed_type,
                            role="predicateSetup")
                if predicate not in ("eq", 'ne') and left.type != carrier:
                    left = pto.vbitcast(left, result=carrier, role="view")
                    right = pto.vbitcast(right, result=carrier, role="view")
                results.append(pto.vcmp(left, right, seed, cmp_mode=mode,
                                        result=seed.type, role="semantic"))
            return compare_bridge(results, count, bits, layout, pto)

    def register_select(element, bits, layout, suffix, count):
        vector = vreg[n, element, layout]
        mask = mask_type[n, MaskGranularity(bits), layout]
        # Select FP8 as bytes to preserve signed zeros and NaN payloads.
        carrier = physical_type(builtin.ui8) if (element, bits) in FP8_SELECT_TYPES else None

        @pattern("pto.vmi.select", N=(count,),
                 name=f"select_{element}_b{bits}_{suffix}")
        def select(predicate: mask, true_value: vector,
                   false_value: vector) -> vector:
            aligned = align(predicate, count, bits, layout, pto)
            if not (len(aligned) == len(true_value) == len(false_value)):
                raise ValueError("select physical operand arity mismatch")
            results = []
            for pred, yes, no in zip(aligned, true_value, false_value):
                result_type = yes.type
                if carrier is not None:
                    yes = pto.vbitcast(yes, result=carrier, role="view")
                    no = pto.vbitcast(no, result=carrier, role="view")
                result = pto.vsel(yes, no, pred, result=yes.type, role="semantic")
                if carrier is not None:
                    result = pto.vbitcast(result, result=result_type, role="view")
                results.append(result)
            return tuple(results)

    def register_compare_cases(element, bits, modes, register_case):
        for predicate, mode in modes:
            for layout, suffix, count in _base_layout_cases():
                register_case(element, bits, predicate, mode, layout, suffix, count)

    for element, bits in FLOAT_TYPES:
        register_compare_cases(element, bits, FLOAT_MODES, register_float)
    for element, bits in INTEGER_TYPES:
        register_compare_cases(element, bits, INTEGER_MODES, register_integer)
    for element, bits in SELECT_TYPES:
        for layout, suffix, count in _base_layout_cases():
            register_select(element, bits, layout, suffix, count)

    def register_strided_cases(layout_cases):
        for (element, bits), (layout, suffix, domain) in product(SELECT_TYPES, layout_cases):
            counts = tuple(count for count in domain
                           if _matching_physical_arity(count, bits, layout))
            if (element, bits) not in FP8_SELECT_TYPES:
                is_float = (element, bits) in FLOAT_TYPES
                register_case = register_float if is_float else register_integer
                modes = FLOAT_MODES if is_float else INTEGER_MODES
                for (predicate, mode), count in product(modes, counts):
                    register_case(element, bits, predicate, mode, layout, suffix, count)
            for count in counts:
                register_select(element, bits, layout, suffix, count)

    register_strided_cases(_strided_dense_layouts())
    register_strided_cases(_strided_group_layouts())
