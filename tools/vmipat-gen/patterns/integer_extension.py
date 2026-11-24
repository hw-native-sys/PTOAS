# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. See LICENSE in the root of the software repository.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
# either express or implied. See the License for the specific language governing permissions and
# limitations under the License.

"""Integer extension roots lowered through the ODS vcvt physical contract."""

from vmipat_framework import AttrLiteral


ALL = (1, 2, 4, 8, 64, 128, 256)
FROM_TWO = ALL[1:]
FROM_FOUR = ALL[2:]
HALVES = ("EVEN", "ODD")
QUARTERS = ("P0", "P1", "P2", "P3")

# Class 1: the result is split into more physical channels.  The selector set
# describes which half/quarter of each source chunk feeds each result channel.
SPLIT_CASES = (
    ("si8", "si16", "C_D2", "contiguous", "deinterleaved = 2", FROM_TWO, HALVES),
    ("si16", "si32", "C_D2", "contiguous", "deinterleaved = 2", FROM_TWO, HALVES),
    ("si8", "si16", "D2_D4", "deinterleaved = 2", "deinterleaved = 4", FROM_FOUR, HALVES),
    ("si16", "si32", "D2_D4", "deinterleaved = 2", "deinterleaved = 4", FROM_FOUR, HALVES),
    ("si8", "si32", "C_D4", "contiguous", "deinterleaved = 4", FROM_FOUR, QUARTERS),
)

# Class 2: a lane-strided source already carries the channel placement, so the
# extension either selects two lanes (LS2) or one lane (LS4) per source chunk.
LANE_STRIDE_CASES = (
    ("si8", "si32", "LS2_D2", "contiguous, lane_stride = 2",
     "deinterleaved = 2", FROM_TWO, ("P0", "P2")),
    ("si8", "si32", "LS4_C", "contiguous, lane_stride = 4", "contiguous", ALL, ("P0",)),
    ("si16", "si32", "LS2_C", "contiguous, lane_stride = 2", "contiguous", ALL, ("EVEN",)),
    ("si8", "si16", "LS2_C", "contiguous, lane_stride = 2", "contiguous", ALL, ("EVEN",)),
)

CASES = SPLIT_CASES + LANE_STRIDE_CASES

# Group-slot rows whose physical selector is the slot lane itself: slots=1
# carries one group per source part, while the natural stride-2/stride-4
# forms put group g on lane 2g/4g so a plain EVEN/P0 vcvt lands it on lane g.
GROUP_SLOT_CASES = (
    ("si8", "si16", "g1s1", "num_groups = {groups}, slots = 1",
     "num_groups = {groups}, slots = 1", (1, 2, 4, 8), "PAT_VL1", "EVEN"),
    ("si8", "si16", "g8s8ls2",
     "num_groups = {groups}, slots = 8, lane_stride = 2",
     "num_groups = {groups}, slots = 8", (1, 2, 4, 8), "PAT_VL16", "EVEN"),
    ("si16", "si32", "g1s1", "num_groups = {groups}, slots = 1",
     "num_groups = {groups}, slots = 1", (1, 2, 4, 8), "PAT_VL1", "EVEN"),
    ("si16", "si32", "g8s8ls2",
     "num_groups = {groups}, slots = 8, lane_stride = 2",
     "num_groups = {groups}, slots = 8", (1, 2, 4, 8), "PAT_VL16", "EVEN"),
    ("si8", "si32", "g1s1", "num_groups = {groups}, slots = 1",
     "num_groups = {groups}, slots = 1", (1, 2, 4, 8), "PAT_VL1", "P0"),
    ("si8", "si32", "g8s8ls4",
     "num_groups = {groups}, slots = 8, lane_stride = 4",
     "num_groups = {groups}, slots = 8", (1, 2, 4, 8), "PAT_VL32", "P0"),
)

# slots=8 with unit lane stride is the dense group-slot packet: group g sits
# at physical lane g of one carrier, and the result layout keeps it there.
# Widening therefore needs no active-slot mask and no vcvt.  One unpack per
# 2x width step moves the carrier to the next element width.  Both endpoints
# use the full 2048-bit carrier; only lanes 0..G-1 carry live groups.
DENSE_GROUP_SLOT_LAYOUT = "num_groups = {groups}, slots = 8"
DENSE_GROUP_SLOT_GROUPS = (1, 2, 4, 8)


def _dense_unpack_steps(source, target):
    """Return the intermediate element widths of a dense group-slot widening."""
    sign = ("si" if target.startswith("si") else
            "ui" if target.startswith("ui") else "i")
    width = 8 if source.endswith("8") else 16
    final = 32 if target.endswith("32") else 16
    steps = []
    while width < final:
        width *= 2
        steps.append(f"{sign}{width}")
    if not steps or steps[-1] != target:
        raise ValueError(f"no dense group-slot unpack path {source} -> {target}")
    return tuple(steps)


# ExtSI admits only signed integer spellings.  ExtUI admits unsigned and
# signless spellings on both ports, including a mixed pair; the widening
# intermediate follows the result spelling, exactly like the old carrier helper.
DENSE_GROUP_SLOT_SIGNED_CASES = tuple(
    (source, target, _dense_unpack_steps(source, target))
    for source, target in (("si8", "si16"), ("si8", "si32"),
                           ("si16", "si32"))
)
DENSE_GROUP_SLOT_UNSIGNED_CASES = tuple(
    (source, target, _dense_unpack_steps(source, target))
    for source, target in (
        ("i8", "i16"), ("i8", "ui16"),
        ("ui8", "i16"), ("ui8", "ui16"),
        ("i8", "i32"), ("i8", "ui32"),
        ("ui8", "i32"), ("ui8", "ui32"),
        ("i16", "i32"), ("i16", "ui32"),
        ("ui16", "i32"), ("ui16", "ui32"),
    )
)


def _register_case(pattern, VReg, N, pto, physical_type, root, source, target,
                   layout_name, source_layout, target_layout, counts, selectors):
    unsigned = root == "pto.vmi.extui"
    source = source.replace("si", "ui") if unsigned else source
    target = target.replace("si", "ui") if unsigned else target
    name = f"{root.rsplit('.', 1)[-1]}_{source}_to_{target}_{layout_name.lower()}"
    source_spec = VReg[N, source, source_layout]
    result_spec = VReg[N, target, target_layout]
    mask_bits = 16 if source.endswith("16") else 8

    @pattern(root, N=counts, name=name)
    def lowering(src: source_spec) -> result_spec:
        predicate = getattr(pto, f"pset_b{mask_bits}")(
            pattern="PAT_ALL", result=f"!pto.mask<b{mask_bits}>",
            role="predicateSetup")
        return tuple(pto.vcvt(
            chunk, predicate, result=physical_type(target), part=part,
            role="compute") for part in selectors for chunk in src)


def _register_group_case(pattern, VReg, N, pto, physical_type, root, source,
                         target, suffix, source_layout, target_layout,
                         mask_pattern, part):
    unsigned = root == "pto.vmi.extui"
    source = source.replace("si", "ui") if unsigned else source
    target = target.replace("si", "ui") if unsigned else target
    mask_bits = 16 if source.endswith("16") else 8

    def register(groups):
        name = f"{root.rsplit('.', 1)[-1]}_{source}_to_{target}_{suffix}"
        source_spec = VReg[N, source, source_layout.format(groups=groups)]
        result_spec = VReg[N, target, target_layout.format(groups=groups)]

        @pattern(root, N=(groups,), name=name)
        def lowering(src: source_spec) -> result_spec:
            predicate = getattr(pto, f"pset_b{mask_bits}")(
                pattern=mask_pattern, result=f"!pto.mask<b{mask_bits}>",
                role="predicateSetup")
            return tuple(pto.vcvt(
                chunk, predicate, result=physical_type(target), part=part,
                role="compute") for chunk in src)

    for groups in (1, 2, 4, 8):
        register(groups)


def _element_bits(element):
    return int(element.lstrip("sui"))


def _unsigned_spelling(element):
    """Physical spelling that makes the zero-extension contract explicit.

    A signless ``iN`` VMI type classifies as a signed physical ``sN`` in the
    VPTO vcvt contract, so an ExtUI graph must view it as ``uiN`` before the
    conversion.  Unsigned ``uiN`` already has the correct spelling.
    """
    return f"ui{_element_bits(element)}"


def _register_signless_case(pattern, VReg, N, pto, physical_type, source,
                            target, layout_name, source_layout, target_layout,
                            counts, selectors):
    """ExtUI on a signless side, lowered through the unsigned physical view.

    The old S1 emitter converted on the unsigned element spelling regardless of
    the VMI signless spelling and reinterpreted the result back.  Keeping that
    rule in one ordinary graph preserves the user-facing signless semantics:
    ``i8 -> i16`` zero-extends, it never sign-extends because the physical
    type happens to be signless.
    """
    source_bits = _element_bits(source)
    physical_source = _unsigned_spelling(source)
    physical_target = _unsigned_spelling(target)
    name = f"extui_{source}_to_{target}_{layout_name.lower()}"
    source_spec = VReg[N, source, source_layout]
    result_spec = VReg[N, target, target_layout]

    @pattern("pto.vmi.extui", N=counts, name=name)
    def lowering(src: source_spec) -> result_spec:
        predicate = getattr(pto, f"pset_b{source_bits}")(
            pattern="PAT_ALL", result=f"!pto.mask<b{source_bits}>",
            role="predicateSetup")
        results = []
        for part in selectors:
            for chunk in src:
                viewed = chunk
                if source != physical_source:
                    viewed = pto.vbitcast(
                        chunk, result=physical_type(physical_source),
                        role="view")
                value = pto.vcvt(
                    viewed, predicate, result=physical_type(physical_target),
                    part=part, role="compute")
                if target != physical_target:
                    value = pto.vbitcast(
                        value, result=physical_type(target), role="view")
                results.append(value)
        return tuple(results)


def _register_signless_group_case(pattern, VReg, N, pto, physical_type,
                                   source, target, suffix, source_layout,
                                   target_layout, mask_pattern, part):
    source_bits = _element_bits(source)
    physical_source = _unsigned_spelling(source)
    physical_target = _unsigned_spelling(target)

    def register(groups):
        name = f"extui_{source}_to_{target}_{suffix}"
        source_spec = VReg[N, source, source_layout.format(groups=groups)]
        result_spec = VReg[N, target, target_layout.format(groups=groups)]

        @pattern("pto.vmi.extui", N=(groups,), name=name)
        def lowering(src: source_spec) -> result_spec:
            predicate = getattr(pto, f"pset_b{source_bits}")(
                pattern=mask_pattern, result=f"!pto.mask<b{source_bits}>",
                role="predicateSetup")
            results = []
            for chunk in src:
                viewed = chunk
                if source != physical_source:
                    viewed = pto.vbitcast(
                        chunk, result=physical_type(physical_source),
                        role="view")
                value = pto.vcvt(
                    viewed, predicate, result=physical_type(physical_target),
                    part=part, role="compute")
                if target != physical_target:
                    value = pto.vbitcast(
                        value, result=physical_type(target), role="view")
                results.append(value)
            return tuple(results)

    for groups in (1, 2, 4, 8):
        register(groups)


def _signless_combinations(source_bits, target_bits):
    """Signless/unsigned pairs not already registered as ui->ui."""
    for source in (f"i{source_bits}", f"ui{source_bits}"):
        for target in (f"i{target_bits}", f"ui{target_bits}"):
            if source.startswith("ui") and target.startswith("ui"):
                continue
            yield source, target


def _register_signless_completion(pattern, VReg, N, pto, physical_type):
    """Zero-extending ExtUI rows whose physical source/result is signless."""
    for source, target, layout_name, source_layout, target_layout, counts, selectors in (
            SPLIT_CASES + LANE_STRIDE_CASES):
        source_bits = _element_bits(source)
        target_bits = _element_bits(target)
        for logical_source, logical_target in _signless_combinations(
                source_bits, target_bits):
            _register_signless_case(
                pattern, VReg, N, pto, physical_type, logical_source,
                logical_target, layout_name, source_layout, target_layout,
                counts, selectors)

    for source, target, suffix, source_layout, target_layout, _, mask_pattern, part in GROUP_SLOT_CASES:
        source_bits = _element_bits(source)
        target_bits = _element_bits(target)
        for logical_source, logical_target in _signless_combinations(
                source_bits, target_bits):
            _register_signless_group_case(
                pattern, VReg, N, pto, physical_type, logical_source,
                logical_target, suffix, source_layout, target_layout,
                mask_pattern, part)


def _register_dense_group_signed(pattern, VReg, N, pto, physical_type,
                                 source, target, steps):
    """One sign-extension carrier chain: every part feeds pto.vsunpack."""
    def register(groups):
        name = f"extsi_{source}_to_{target}_g8s8"
        source_spec = VReg[N, source, DENSE_GROUP_SLOT_LAYOUT.format(groups=groups)]
        result_spec = VReg[N, target, DENSE_GROUP_SLOT_LAYOUT.format(groups=groups)]

        @pattern("pto.vmi.extsi", N=(groups,), name=name)
        def lowering(src: source_spec) -> result_spec:
            zero = pto.constant(value=AttrLiteral("0 : index"),
                                result="index", role="scalar")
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
        register(groups)


def _register_dense_group_unsigned(pattern, VReg, N, pto, physical_type,
                                   source, target, steps):
    """One zero-extension carrier chain: every part feeds pto.vzunpack."""
    def register(groups):
        name = f"extui_{source}_to_{target}_g8s8"
        source_spec = VReg[N, source, DENSE_GROUP_SLOT_LAYOUT.format(groups=groups)]
        result_spec = VReg[N, target, DENSE_GROUP_SLOT_LAYOUT.format(groups=groups)]

        @pattern("pto.vmi.extui", N=(groups,), name=name)
        def lowering(src: source_spec) -> result_spec:
            zero = pto.constant(value=AttrLiteral("0 : index"),
                                result="index", role="scalar")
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
        register(groups)


def register_dense_completion(pattern, VReg, N, pto, physical_type):
    """Register the slots=8 unit-stride carrier-move family."""
    for source, target, steps in DENSE_GROUP_SLOT_SIGNED_CASES:
        _register_dense_group_signed(pattern, VReg, N, pto, physical_type,
                                     source, target, steps)
    for source, target, steps in DENSE_GROUP_SLOT_UNSIGNED_CASES:
        _register_dense_group_unsigned(pattern, VReg, N, pto, physical_type,
                                       source, target, steps)


def register_completion(pattern, VReg, N, pto, physical_type):
    """Register the group-slot extension rows; IDs follow from registration."""
    for root in ("pto.vmi.extsi", "pto.vmi.extui"):
        for source, target, suffix, source_layout, target_layout, _, mask_pattern, part in GROUP_SLOT_CASES:
            _register_group_case(pattern, VReg, N, pto, physical_type, root,
                                 source, target, suffix, source_layout,
                                 target_layout, mask_pattern, part)


def register_signless_completion(pattern, VReg, N, pto, physical_type):
    """Register the signless ExtUI rows outside the dense slots=8 packet."""
    _register_signless_completion(pattern, VReg, N, pto, physical_type)


def register(pattern, VReg, N, pto, physical_type):
    """Register the two extension layout classes for both signedness roots."""
    for root in ("pto.vmi.extsi", "pto.vmi.extui"):
        for source, target, layout_name, source_layout, target_layout, counts, selectors in SPLIT_CASES:
            _register_case(pattern, VReg, N, pto, physical_type, root, source, target,
                           layout_name, source_layout, target_layout, counts, selectors)
        for source, target, layout_name, source_layout, target_layout, counts, selectors in LANE_STRIDE_CASES:
            _register_case(pattern, VReg, N, pto, physical_type, root, source, target,
                           layout_name, source_layout, target_layout, counts, selectors)
    register_completion(pattern, VReg, N, pto, physical_type)
    register_dense_completion(pattern, VReg, N, pto, physical_type)
    register_signless_completion(pattern, VReg, N, pto, physical_type)
