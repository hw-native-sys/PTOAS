# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Floating-to-integer physical graphs for verified VMI conversion signatures."""
from vmipat_framework import VReg
from vmipat_framework import N
from definitions.representations.type_expansion import physical_type as physical_vreg_type

from framework.model.spec_types import MaskGranularity, builtin


from framework.model.spec_layouts import layouts as layout_types
from definitions.patterns.scalar_types import NONCONTIGUOUS_CAST_LAYOUTS


COUNTS = (1, 2, 4, 8, 64, 128, 256)
ROUNDING = ("R", "A", "F", "C", "Z")
FROM_TWO = COUNTS[1:]
FROM_FOUR = COUNTS[2:]
WIDEN_LAYOUTS = (
    ("c_d2", layout_types.contiguous(), layout_types.deinterleaved(2), FROM_TWO, ("EVEN", "ODD")),
    ("d2_d4", layout_types.deinterleaved(2), layout_types.deinterleaved(4), FROM_FOUR, ("EVEN", "ODD")),
    ("ls2_c", layout_types.contiguous(lane_stride=2), layout_types.contiguous(), COUNTS, ("EVEN",)),
)
MERGED_NARROW_LAYOUTS = (
    ("d2_c", layout_types.deinterleaved(2), layout_types.contiguous(), FROM_TWO),
    ("d4_d2", layout_types.deinterleaved(4), layout_types.deinterleaved(2), FROM_FOUR),
)
GROUPS = (1, 2, 4, 8)
SAME_WIDTH_LAYOUTS = NONCONTIGUOUS_CAST_LAYOUTS
GROUP_SLOT_PAIRS = (
    ("pto.vmi.fptosi", builtin.f16, builtin.si32),
    ("pto.vmi.fptosi", builtin.bf16, builtin.si32),
    ("pto.vmi.fptosi", builtin.f32, builtin.si16),
    ("pto.vmi.fptosi", builtin.f16, builtin.si8),
    ("pto.vmi.fptoui", builtin.f16, builtin.ui8),
)


def _register_same_width(pattern, vreg, n, pto, physical_type, source, target,
                         layout=layout_types.contiguous(), layout_name="c_c", counts=COUNTS):
    bits = 32 if source == builtin.f32 else 16
    source_spec = vreg[n, source, layout]
    result_spec = vreg[n, target, layout]
    name = f"fptosi_{source}_to_{target}_{layout_name}"

    def emit(src, rounding, saturate):
        predicate = getattr(pto, f"pset_b{bits}")(
            pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity(bits)),
            role="predicateSetup")
        return tuple(pto.vcvt(
            chunk, predicate, result=physical_type(target),
            rnd=rounding, sat=saturate, role="semantic") for chunk in src)

    @pattern("pto.vmi.fptosi", N=counts,
             attrs={"saturate": ("SAT", "NOSAT")}, name=name + "_default")
    def default(src: source_spec, saturate) -> result_spec:
        return emit(src, "R", saturate)

    @pattern("pto.vmi.fptosi", N=counts,
             attrs={"rounding": ROUNDING, "saturate": ("SAT", "NOSAT")}, name=name)
    def rounded(src: source_spec, rounding, saturate) -> result_spec:
        return emit(src, rounding, saturate)


def _register_widen(pattern, vreg, n, pto, physical_type, source, layout):
    layout_name, source_layout, result_layout, counts, selectors = layout
    source_spec = vreg[n, source, source_layout]
    result_spec = vreg[n, builtin.si32, result_layout]
    name = f"fptosi_{source}_to_si32_{layout_name}"
    requires_sat = source == builtin.bf16

    def emit(src, rounding, saturate):
        predicate = pto.pset_b16(pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity.B16),
                                 role="predicateSetup")
        attrs = {"rnd": rounding}
        if requires_sat:
            attrs["sat"] = saturate
        return tuple(pto.vcvt(
            chunk, predicate, result=physical_type(builtin.si32), part=part,
            role="semantic", **attrs) for part in selectors for chunk in src)

    sat_domain = {"saturate": ("SAT", "NOSAT")} if requires_sat else {}
    rounded_domain = {"rounding": ROUNDING, **sat_domain}

    if requires_sat:
        @pattern("pto.vmi.fptosi", N=counts, attrs=sat_domain, name=name + "_default")
        def default_sat(src: source_spec, saturate) -> result_spec:
            return emit(src, "R", saturate)

        @pattern("pto.vmi.fptosi", N=counts, attrs=rounded_domain, name=name)
        def rounded_sat(src: source_spec, rounding, saturate) -> result_spec:
            return emit(src, rounding, saturate)
    else:
        @pattern("pto.vmi.fptosi", N=counts, name=name + "_default")
        def default(src: source_spec) -> result_spec:
            return emit(src, "R", None)

        @pattern("pto.vmi.fptosi", N=counts, attrs=rounded_domain, name=name)
        def rounded(src: source_spec, rounding) -> result_spec:
            return emit(src, rounding, None)


def _register_narrow_dense(pattern, vreg, n, pto, physical_type, root, source, target):
    bits = 32 if source == builtin.f32 else 16
    source_spec = vreg[n, source, layout_types.contiguous()]
    result_spec = vreg[n, target, layout_types.contiguous(lane_stride=2)]
    name = f"{root.rsplit('.', 1)[-1]}_{source}_to_{target}_c_ls2"

    def emit(src, rounding, saturate):
        predicate = getattr(pto, f"pset_b{bits}")(
            pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity(bits)),
            role="predicateSetup")
        return tuple(pto.vcvt(
            chunk, predicate, result=physical_type(target),
            part="EVEN", rnd=rounding, sat=saturate,
            role="semantic") for chunk in src)

    @pattern(root, N=COUNTS, attrs={"saturate": ("SAT", "NOSAT")},
             name=name + "_default")
    def default(src: source_spec, saturate) -> result_spec:
        return emit(src, "R", saturate)

    @pattern(root, N=COUNTS,
             attrs={"rounding": ROUNDING, "saturate": ("SAT", "NOSAT")}, name=name)
    def rounded(src: source_spec, rounding, saturate) -> result_spec:
        return emit(src, rounding, saturate)


def _register_narrow_merged(pattern, vreg, n, pto, physical_type,
                            root, source, target, layout):
    layout_name, source_layout, result_layout, counts = layout
    source_bits = 32 if source == builtin.f32 else 16
    result_bits = 16 if target.width == 16 else 8
    source_spec = vreg[n, source, source_layout]
    result_spec = vreg[n, target, result_layout]
    result_type = physical_type(target)
    name = f"{root.rsplit('.', 1)[-1]}_{source}_to_{target}_{layout_name}"

    def emit(src, rounding, saturate):
        source_mask = getattr(pto, f"pset_b{source_bits}")(
            pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity(source_bits)),
            role="predicateSetup")
        half = len(src) // 2
        results = []
        for index in range(half):
            result_mask = getattr(pto, f"pset_b{result_bits}")(
                pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity(result_bits)),
                role="predicateSetup")
            even = pto.vcvt(src[index], source_mask, result=result_type,
                            part="EVEN", rnd=rounding, sat=saturate,
                            role="semantic")
            odd = pto.vcvt(src[index + half], source_mask, result=result_type,
                           part="ODD", rnd=rounding, sat=saturate,
                           role="semantic")
            results.append(pto.vor(even, odd, result_mask,
                                   result=result_type, role="merge"))
        return tuple(results)

    @pattern(root, N=counts, attrs={"saturate": ("SAT", "NOSAT")},
             name=name + "_default")
    def default(src: source_spec, saturate) -> result_spec:
        return emit(src, "R", saturate)

    @pattern(root, N=counts,
             attrs={"rounding": ROUNDING, "saturate": ("SAT", "NOSAT")}, name=name)
    def rounded(src: source_spec, rounding, saturate) -> result_spec:
        return emit(src, rounding, saturate)


def _register_group_slot(pattern, vreg, n, pto, physical_type,
                         root, source, target, groups, slots):
    widen = target.width == 32
    source_layout = layout_types.group(groups, slots=slots)
    result_layout = source_layout
    if slots == 8:
        if widen:
            source_layout = source_layout.with_stride(2)
        else:
            result_layout = result_layout.with_stride(2)
    source_spec = vreg[n, source, source_layout]
    result_spec = vreg[n, target, result_layout]
    source_bits = 32 if source == builtin.f32 else 16
    requires_sat = (source, target) != (builtin.f16, builtin.si32)
    name = f"{root.rsplit('.', 1)[-1]}_{source}_to_{target}_g{groups}s{slots}"

    def emit(src, rounding, saturate):
        predicate = getattr(pto, f"pset_b{source_bits}")(
            pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity(source_bits)),
            role="predicateSetup")
        attrs = {"part": "EVEN", "rnd": rounding}
        if requires_sat:
            attrs["sat"] = saturate
        return tuple(pto.vcvt(chunk, predicate, result=physical_type(target),
                              role="semantic", **attrs) for chunk in src)

    sat_domain = {"saturate": ("SAT", "NOSAT")} if requires_sat else {}
    rounded_domain = {"rounding": ROUNDING, **sat_domain}
    if requires_sat:
        @pattern(root, N=(groups,), attrs=sat_domain, name=name + "_default")
        def default_sat(src: source_spec, saturate) -> result_spec:
            return emit(src, "R", saturate)

        @pattern(root, N=(groups,), attrs=rounded_domain, name=name)
        def rounded_sat(src: source_spec, rounding, saturate) -> result_spec:
            return emit(src, rounding, saturate)
    else:
        @pattern(root, N=(groups,), name=name + "_default")
        def default(src: source_spec) -> result_spec:
            return emit(src, "R", None)

        @pattern(root, N=(groups,), attrs=rounded_domain, name=name)
        def rounded(src: source_spec, rounding) -> result_spec:
            return emit(src, rounding, None)


def _register_group_same_width(pattern, vreg, n, pto, physical_type,
                               source, target, groups, slots, stride):
    layout = layout_types.group(groups, slots=slots)
    if stride != 1:
        layout = layout.with_stride(stride)
    suffix = f"g{groups}s{slots}" + (f"_ls{stride}" if stride != 1 else "")
    _register_same_width(pattern, vreg, n, pto, physical_type,
                         source, target, layout, suffix, (groups,))


def _register_same_width_type(pattern, vreg, n, pto, physical_type, source, target):
    _register_same_width(pattern, vreg, n, pto, physical_type, source, target)
    for layout_name, layout in SAME_WIDTH_LAYOUTS:
        _register_same_width(pattern, vreg, n, pto, physical_type,
                             source, target, layout, layout_name, COUNTS)
    for groups in GROUPS:
        for slots in (1, 8):
            for stride in (1, 2, 4):
                _register_group_same_width(pattern, vreg, n, pto,
                                           physical_type, source, target,
                                           groups, slots, stride)


def register(pattern, pto):
    """Register direct conversion graphs over verified type and layout cells."""
    for source, target in ((builtin.f32, builtin.si32), (builtin.f16, builtin.si16)):
        _register_same_width_type(pattern, VReg, N, pto,
                                  physical_vreg_type, source, target)
    for source in (builtin.f16, builtin.bf16):
        for layout in WIDEN_LAYOUTS:
            _register_widen(pattern, VReg, N, pto, physical_vreg_type, source, layout)
    for root, source, target in (("pto.vmi.fptosi", builtin.f32, builtin.si16),
                                 ("pto.vmi.fptosi", builtin.f16, builtin.si8),
                                 ("pto.vmi.fptoui", builtin.f16, builtin.ui8),
                                 ("pto.vmi.fptoui", builtin.f16, builtin.i8)):
        _register_narrow_dense(pattern, VReg, N, pto, physical_vreg_type,
                               root, source, target)
        for layout in MERGED_NARROW_LAYOUTS:
            _register_narrow_merged(pattern, VReg, N, pto, physical_vreg_type,
                                    root, source, target, layout)
    for root, source, target in (*GROUP_SLOT_PAIRS,
                                 ("pto.vmi.fptoui", builtin.f16, builtin.i8)):
        for groups in GROUPS:
            for slots in (1, 8):
                _register_group_slot(pattern, VReg, N, pto, physical_vreg_type,
                                     root, source, target, groups, slots)
