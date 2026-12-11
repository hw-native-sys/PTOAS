# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Integer extension roots lowered through the ODS vcvt physical contract."""
from functools import partial

from vmipat_framework import VReg
from vmipat_framework import N
from definitions.representations.type_expansion import physical_type as physical_vreg_type

from framework.model.spec_types import MaskGranularity, NumericAttr, builtin

from framework.model.spec_layouts import layouts as layout_types


ALL = (1, 2, 4, 8, 64, 128, 256)
FROM_TWO = ALL[1:]
FROM_FOUR = ALL[2:]
HALVES = ("EVEN", "ODD")
QUARTERS = ("P0", "P1", "P2", "P3")

# Class 1: the result is split into more physical channels.  The selector set
# describes which half/quarter of each source chunk feeds each result channel.
SPLIT_CASES = (
    (builtin.si8, builtin.si16, "C_D2", layout_types.contiguous(), layout_types.deinterleaved(2), FROM_TWO, HALVES),
    (builtin.si16, builtin.si32, "C_D2", layout_types.contiguous(), layout_types.deinterleaved(2), FROM_TWO, HALVES),
    (builtin.si8, builtin.si16, "D2_D4", layout_types.deinterleaved(2), layout_types.deinterleaved(4),
        FROM_FOUR, HALVES),
    (builtin.si16, builtin.si32, "D2_D4", layout_types.deinterleaved(2), layout_types.deinterleaved(4),
        FROM_FOUR, HALVES),
    (builtin.si8, builtin.si32, "C_D4", layout_types.contiguous(), layout_types.deinterleaved(4), FROM_FOUR, QUARTERS),
)

# Class 2: a lane-strided source already carries the channel placement, so the
# extension either selects two lanes (LS2) or one lane (LS4) per source chunk.
LANE_STRIDE_CASES = (
    (builtin.si8, builtin.si32, "LS2_D2", layout_types.contiguous(lane_stride=2),
     layout_types.deinterleaved(2), FROM_TWO, ("P0", "P2")),
    (builtin.si8, builtin.si32, "LS4_C", layout_types.contiguous(lane_stride=4), layout_types.contiguous(),
        ALL, ("P0",)),
    (builtin.si16, builtin.si32, "LS2_C", layout_types.contiguous(lane_stride=2), layout_types.contiguous(),
        ALL, ("EVEN",)),
    (builtin.si8, builtin.si16, "LS2_C", layout_types.contiguous(lane_stride=2), layout_types.contiguous(),
        ALL, ("EVEN",)),
)

CASES = SPLIT_CASES + LANE_STRIDE_CASES

# Group-slot rows whose physical selector is the slot lane itself: slots=1
# carries one group per source part, while the natural stride-2/stride-4
# forms put group g on lane 2g/4g so a plain EVEN/P0 vcvt lands it on lane g.
GROUP_SLOT_CASES = (
    (builtin.si8, builtin.si16, "g1s1", partial(layout_types.group, slots=1),
     partial(layout_types.group, slots=1), (1, 2, 4, 8), 'PAT_VL1', "EVEN"),
    (builtin.si8, builtin.si16, "g8s8ls2",
     partial(layout_types.group, slots=8, lane_stride=2),
     partial(layout_types.group, slots=8), (1, 2, 4, 8), 'PAT_VL16', "EVEN"),
    (builtin.si16, builtin.si32, "g1s1", partial(layout_types.group, slots=1),
     partial(layout_types.group, slots=1), (1, 2, 4, 8), 'PAT_VL1', "EVEN"),
    (builtin.si16, builtin.si32, "g8s8ls2",
     partial(layout_types.group, slots=8, lane_stride=2),
     partial(layout_types.group, slots=8), (1, 2, 4, 8), 'PAT_VL16', "EVEN"),
    (builtin.si8, builtin.si32, "g1s1", partial(layout_types.group, slots=1),
     partial(layout_types.group, slots=1), (1, 2, 4, 8), 'PAT_VL1', "P0"),
    (builtin.si8, builtin.si32, "g8s8ls4",
     partial(layout_types.group, slots=8, lane_stride=4),
     partial(layout_types.group, slots=8), (1, 2, 4, 8), 'PAT_VL32', "P0"),
)

# slots=8 with unit lane stride is the dense group-slot packet: group g sits
# at physical lane g of one carrier, and the result layout keeps it there.
# Widening therefore needs no active-slot mask and no vcvt.  One unpack per
# 2x width step moves the carrier to the next element width.  Both endpoints
# use the full 2048-bit carrier; only lanes 0..G-1 carry live groups.
DENSE_GROUP_SLOT_LAYOUT = partial(layout_types.group, slots=8)
DENSE_GROUP_SLOT_GROUPS = (1, 2, 4, 8)


def _dense_unpack_steps(source, target):
    """Return the intermediate element widths of a dense group-slot widening."""
    sign = ("si" if target.signedness == "signed" else
            "ui" if target.signedness == "unsigned" else "i")
    width = 8 if source.width == 8 else 16
    final = 32 if target.width == 32 else 16
    steps = []
    while width < final:
        width *= 2
        steps.append(target.with_width(width))
    if not steps or steps[-1] != target:
        raise ValueError(f"no dense group-slot unpack path {source} -> {target}")
    return tuple(steps)


# ExtSI admits only signed integer spellings.  ExtUI admits unsigned and
# signless spellings on both ports, including a mixed pair; the widening
# intermediate follows the result spelling, exactly like the old carrier helper.
DENSE_GROUP_SLOT_SIGNED_TYPES = (
    (builtin.si8, builtin.si16), (builtin.si8, builtin.si32), (builtin.si16, builtin.si32),
)
DENSE_GROUP_SLOT_SIGNED_CASES = tuple(
    (source, target, _dense_unpack_steps(source, target))
    for source, target in DENSE_GROUP_SLOT_SIGNED_TYPES
)
DENSE_GROUP_SLOT_UNSIGNED_TYPES = (
    (builtin.i8, builtin.i16), (builtin.i8, builtin.ui16), (builtin.ui8, builtin.i16),
    (builtin.ui8, builtin.ui16), (builtin.i8, builtin.i32), (builtin.i8, builtin.ui32),
    (builtin.ui8, builtin.i32), (builtin.ui8, builtin.ui32), (builtin.i16, builtin.i32),
    (builtin.i16, builtin.ui32), (builtin.ui16, builtin.i32), (builtin.ui16, builtin.ui32),
)
DENSE_GROUP_SLOT_UNSIGNED_CASES = tuple(
    (source, target, _dense_unpack_steps(source, target))
    for source, target in DENSE_GROUP_SLOT_UNSIGNED_TYPES
)


def _register_case(pattern, vreg, n, pto, physical_type, root, source_target,
                   case, counts, selectors):
    source, target = source_target
    layout_name, source_layout, target_layout = case
    unsigned = root == "pto.vmi.extui"
    source = source.with_signedness("unsigned") if unsigned else source
    target = target.with_signedness("unsigned") if unsigned else target
    name = f"{root.rsplit('.', 1)[-1]}_{source}_to_{target}_{layout_name.lower()}"
    source_spec = vreg[n, source, source_layout]
    result_spec = vreg[n, target, target_layout]
    mask_bits = 16 if source.width == 16 else 8

    @pattern(root, N=counts, name=name)
    def lowering(src: source_spec) -> result_spec:
        predicate = getattr(pto, f"pset_b{mask_bits}")(
            pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity(mask_bits)),
            role="predicateSetup")
        return tuple(pto.vcvt(
            chunk, predicate, result=physical_type(target), part=part,
            role="compute") for part in selectors for chunk in src)


def _register_group_case(pattern, vreg, n, pto, physical_type, root, source_target,
                         case, mask_pattern, part):
    source, target = source_target
    suffix, source_layout, target_layout = case
    unsigned = root == "pto.vmi.extui"
    source = source.with_signedness("unsigned") if unsigned else source
    target = target.with_signedness("unsigned") if unsigned else target
    mask_bits = 16 if source.width == 16 else 8

    def register_case(groups):
        name = f"{root.rsplit('.', 1)[-1]}_{source}_to_{target}_{suffix}"
        source_spec = vreg[n, source, source_layout(groups)]
        result_spec = vreg[n, target, target_layout(groups)]

        @pattern(root, N=(groups,), name=name)
        def lowering(src: source_spec) -> result_spec:
            predicate = getattr(pto, f"pset_b{mask_bits}")(
                pattern=mask_pattern, result=pto.mask(granularity=MaskGranularity(mask_bits)),
                role="predicateSetup")
            return tuple(pto.vcvt(
                chunk, predicate, result=physical_type(target), part=part,
                role="compute") for chunk in src)

    for groups in (1, 2, 4, 8):
        register_case(groups)


def _element_bits(element):
    return element.width


def _unsigned_spelling(element):
    """Physical spelling that makes the zero-extension contract explicit.

    A signless ``iN`` VMI type classifies as a signed physical ``sN`` in the
    VPTO vcvt contract, so an ExtUI graph must view it as ``uiN`` before the
    conversion.  Unsigned ``uiN`` already has the correct spelling.
    """
    return builtin.unsigned[_element_bits(element)]


def _signless_converted_results(pto, physical_type, src, predicate, source,
                                target, physical_source, physical_target, selectors):
    results = []
    for part in selectors:
        for chunk in src:
            viewed = chunk
            if source != physical_source:
                viewed = pto.vbitcast(chunk, result=physical_type(physical_source), role="view")
            value = pto.vcvt(viewed, predicate, result=physical_type(physical_target),
                             part=part, role="compute")
            if target != physical_target:
                value = pto.vbitcast(value, result=physical_type(target), role="view")
            results.append(value)
    return tuple(results)


def _register_signless_case(pattern, vreg, n, pto, physical_type, source_target,
                            layout_name, layouts, counts, selectors):
    """ExtUI on a signless side, lowered through the unsigned physical view.

    The old S1 emitter converted on the unsigned element spelling regardless of
    the VMI signless spelling and reinterpreted the result back.  Keeping that
    rule in one ordinary graph preserves the user-facing signless semantics:
    ``i8 -> i16`` zero-extends, it never sign-extends because the physical
    type happens to be signless.
    """
    source, target = source_target
    source_layout, target_layout = layouts
    source_bits = _element_bits(source)
    physical_source = _unsigned_spelling(source)
    physical_target = _unsigned_spelling(target)
    name = f"extui_{source}_to_{target}_{layout_name.lower()}"
    source_spec = vreg[n, source, source_layout]
    result_spec = vreg[n, target, target_layout]

    @pattern("pto.vmi.extui", N=counts, name=name)
    def lowering(src: source_spec) -> result_spec:
        predicate = getattr(pto, f"pset_b{source_bits}")(
            pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity(source_bits)),
            role="predicateSetup")
        return _signless_converted_results(pto, physical_type, src, predicate, source,
                                           target, physical_source, physical_target, selectors)


def _register_signless_group_case(pattern, vreg, n, pto, physical_type,
                                   source_target, suffix, layouts, mask_pattern, part):
    source, target = source_target
    source_layout, target_layout = layouts
    source_bits = _element_bits(source)
    physical_source = _unsigned_spelling(source)
    physical_target = _unsigned_spelling(target)

    def register_case(groups):
        name = f"extui_{source}_to_{target}_{suffix}"
        source_spec = vreg[n, source, source_layout(groups)]
        result_spec = vreg[n, target, target_layout(groups)]

        @pattern("pto.vmi.extui", N=(groups,), name=name)
        def lowering(src: source_spec) -> result_spec:
            predicate = getattr(pto, f"pset_b{source_bits}")(
                pattern=mask_pattern, result=pto.mask(granularity=MaskGranularity(source_bits)),
                role="predicateSetup")
            return _signless_converted_results(pto, physical_type, src, predicate, source,
                                               target, physical_source, physical_target, (part,))

    for groups in (1, 2, 4, 8):
        register_case(groups)


def _signless_combinations(source_bits, target_bits):
    """Signless/unsigned pairs not already registered as ui->ui."""
    for source in (builtin.signless[source_bits], builtin.unsigned[source_bits]):
        for target in (builtin.signless[target_bits], builtin.unsigned[target_bits]):
            if source.signedness == "unsigned" and target.signedness == "unsigned":
                continue
            yield source, target


def _register_signless_completion(pattern, vreg, n, pto, physical_type):
    """Zero-extending ExtUI rows whose physical source/result is signless."""
    for source, target, layout_name, source_layout, target_layout, counts, selectors in (
            SPLIT_CASES + LANE_STRIDE_CASES):
        source_bits = _element_bits(source)
        target_bits = _element_bits(target)
        for logical_source, logical_target in _signless_combinations(
                source_bits, target_bits):
            _register_signless_case(
                pattern, vreg, n, pto, physical_type, (logical_source, logical_target),
                layout_name, (source_layout, target_layout), counts, selectors)

    for source, target, suffix, source_layout, target_layout, _, mask_pattern, part in GROUP_SLOT_CASES:
        source_bits = _element_bits(source)
        target_bits = _element_bits(target)
        for logical_source, logical_target in _signless_combinations(
                source_bits, target_bits):
            _register_signless_group_case(
                pattern, vreg, n, pto, physical_type, (logical_source, logical_target),
                suffix, (source_layout, target_layout), mask_pattern, part)


def _register_dense_group_signed(pattern, vreg, n, pto, physical_type,
                                 source, target, steps):
    """One sign-extension carrier chain: every part feeds pto.vsunpack."""
    def register_case(groups):
        name = f"extsi_{source}_to_{target}_g8s8"
        source_spec = vreg[n, source, DENSE_GROUP_SLOT_LAYOUT(groups)]
        result_spec = vreg[n, target, DENSE_GROUP_SLOT_LAYOUT(groups)]

        @pattern("pto.vmi.extsi", N=(groups,), name=name)
        def lowering(src: source_spec) -> result_spec:
            zero = pto.constant(value=NumericAttr(0, builtin.index),
                                result=builtin.index, role="scalar")
            results = []
            for chunk in src:
                current = chunk
                for step in steps:
                    current = pto.vsunpack(current, zero,
                                           result=physical_type(step),
                                           # One live lane needs widening only.
                                           role="compute" if groups == 1 else "rearrange")
                results.append(current)
            return tuple(results)

    for groups in DENSE_GROUP_SLOT_GROUPS:
        register_case(groups)


def _register_dense_group_unsigned(pattern, vreg, n, pto, physical_type,
                                   source, target, steps):
    """One zero-extension carrier chain: every part feeds pto.vzunpack."""
    def register_case(groups):
        name = f"extui_{source}_to_{target}_g8s8"
        source_spec = vreg[n, source, DENSE_GROUP_SLOT_LAYOUT(groups)]
        result_spec = vreg[n, target, DENSE_GROUP_SLOT_LAYOUT(groups)]

        @pattern("pto.vmi.extui", N=(groups,), name=name)
        def lowering(src: source_spec) -> result_spec:
            zero = pto.constant(value=NumericAttr(0, builtin.index),
                                result=builtin.index, role="scalar")
            results = []
            for chunk in src:
                current = chunk
                for step in steps:
                    current = pto.vzunpack(current, zero,
                                           result=physical_type(step),
                                           # One live lane needs widening only.
                                           role="compute" if groups == 1 else "rearrange")
                results.append(current)
            return tuple(results)

    for groups in DENSE_GROUP_SLOT_GROUPS:
        register_case(groups)


def register_dense_completion(pattern, vreg, n, pto, physical_type):
    """Register the slots=8 unit-stride carrier-move family."""
    for source, target, steps in DENSE_GROUP_SLOT_SIGNED_CASES:
        _register_dense_group_signed(pattern, vreg, n, pto, physical_type,
                                     source, target, steps)
    for source, target, steps in DENSE_GROUP_SLOT_UNSIGNED_CASES:
        _register_dense_group_unsigned(pattern, vreg, n, pto, physical_type,
                                       source, target, steps)


def register_completion(pattern, vreg, n, pto, physical_type):
    """Register the group-slot extension rows; IDs follow from registration."""
    for root in ("pto.vmi.extsi", "pto.vmi.extui"):
        for source, target, suffix, source_layout, target_layout, _, mask_pattern, part in GROUP_SLOT_CASES:
            _register_group_case(pattern, vreg, n, pto, physical_type, root,
                                 (source, target), (suffix, source_layout, target_layout), mask_pattern, part)


def register_signless_completion(pattern, vreg, n, pto, physical_type):
    """Register the signless ExtUI rows outside the dense slots=8 packet."""
    _register_signless_completion(pattern, vreg, n, pto, physical_type)


def register(pattern, pto):
    """Register the two extension layout classes for both signedness roots."""
    for root in ("pto.vmi.extsi", "pto.vmi.extui"):
        for source, target, layout_name, source_layout, target_layout, counts, selectors in SPLIT_CASES:
            _register_case(pattern, VReg, N, pto, physical_vreg_type, root, (source, target),
                           (layout_name, source_layout, target_layout), counts, selectors)
        for source, target, layout_name, source_layout, target_layout, counts, selectors in LANE_STRIDE_CASES:
            _register_case(pattern, VReg, N, pto, physical_vreg_type, root, (source, target),
                           (layout_name, source_layout, target_layout), counts, selectors)
    register_completion(pattern, VReg, N, pto, physical_vreg_type)
    register_dense_completion(pattern, VReg, N, pto, physical_vreg_type)
    register_signless_completion(pattern, VReg, N, pto, physical_vreg_type)
