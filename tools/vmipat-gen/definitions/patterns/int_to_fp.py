# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Complete signed-integer-to-float physical graphs for the verified
si32->f32 same-width and si8->f16 widening layout contracts.

The semantic graphs contain only predicate setup and pto.vcvt.  Layout
relocation is never hidden inside a cast; an explicit ensure_layout owns it.
For si8->f16, equal physical arity requires an unpacked lane_stride=2
source. Small contiguous/deinterleaved and slots=1 sources do not satisfy
that contract; physical arity alone cannot determine a valid EVEN selector.
"""
from vmipat_framework import VReg
from vmipat_framework import N
from definitions.representations.type_expansion import physical_type as physical_vreg_type

from framework.model.spec_types import MaskGranularity, builtin


from framework.model.spec_layouts import layouts as layout_types
from definitions.patterns.scalar_types import NONCONTIGUOUS_CAST_LAYOUTS


COUNTS = (1, 2, 4, 8, 64, 128, 256)
SAME_WIDTH_LAYOUTS = (("c", layout_types.contiguous()),) + NONCONTIGUOUS_CAST_LAYOUTS
WIDEN_LAYOUTS = (
    ("c_d2", layout_types.contiguous(), layout_types.deinterleaved(2), COUNTS[1:], ("EVEN", "ODD")),
)
COMPLETION_WIDEN_LAYOUTS = (
    ("d2_d4", layout_types.deinterleaved(2), layout_types.deinterleaved(4), COUNTS[2:], ("EVEN", "ODD")),
    ("ls2_c", layout_types.contiguous(lane_stride=2), layout_types.contiguous(), COUNTS, ("EVEN",)),
)
GROUP_SLOTS = (
    ("g8s8ls2", 8, 2, 'PAT_ALL', "slots = 8"),
)


def _register_same_width(pattern, vreg, n, pto, physical_type, name, layout, counts):
    source_spec = vreg[n, builtin.si32, layout]
    result_spec = vreg[n, builtin.f32, layout]

    @pattern("pto.vmi.sitofp", N=counts, name=f"sitofp_si32_to_f32_{name}")
    def lowering(src: source_spec) -> result_spec:
        predicate = pto.pset_b32(pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity.B32),
                                 role="predicateSetup")
        return tuple(pto.vcvt(chunk, predicate, result=physical_type(builtin.f32),
                              rnd="R", role="semantic") for chunk in src)


def _register_widen(pattern, vreg, n, pto, physical_type, layout):
    name, source_layout, result_layout, counts, selectors = layout
    source_spec = vreg[n, builtin.si8, source_layout]
    result_spec = vreg[n, builtin.f16, result_layout]

    @pattern("pto.vmi.sitofp", N=counts, name=f"sitofp_si8_to_f16_{name}")
    def lowering(src: source_spec) -> result_spec:
        predicate = pto.pset_b8(pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity.B8),
                                role="predicateSetup")
        return tuple(pto.vcvt(chunk, predicate, result=physical_type(builtin.f16),
                              part=part, role="semantic")
                     for part in selectors for chunk in src)


def _register_group_widen(pattern, vreg, n, pto, physical_type, suffix,
                          slots, lane_stride, mask_pattern):
    def register_case(groups):
        source_layout = layout_types.group(groups, slots=slots)
        if lane_stride != 1:
            source_layout = source_layout.with_stride(lane_stride)
        result_layout = layout_types.group(groups, slots=slots)
        source_spec = vreg[n, builtin.si8, source_layout]
        result_spec = vreg[n, builtin.f16, result_layout]

        @pattern("pto.vmi.sitofp", N=(groups,),
                 name=f"sitofp_si8_to_f16_{suffix}")
        def lowering(src: source_spec) -> result_spec:
            predicate = pto.pset_b8(pattern=mask_pattern,
                                    result=pto.mask(granularity=MaskGranularity.B8),
                                    role="predicateSetup")
            return tuple(pto.vcvt(chunk, predicate,
                                  result=physical_type(builtin.f16),
                                  part="EVEN", role="semantic")
                         for chunk in src)

    for groups in (1, 2, 4, 8):
        register_case(groups)


def _register_same_width_group_completion(pattern, vreg, n, pto,
                                          physical_type):
    """Register the group-slot labels without an explicit slots field.

    A ``num_groups`` layout may omit ``slots``; the verifier then stores the
    group packets in one compact physical part.  The source and result keep the
    same label, so the graph is one lane-preserving vcvt per physical part,
    exactly like the explicit-slots same-width rows.
    """
    for groups in (1, 2, 4, 8):
        for stride in (1, 2, 4):
            layout = layout_types.group(groups)
            if stride != 1:
                layout = layout.with_stride(stride)
            name = f"g{groups}" + (f"ls{stride}" if stride != 1 else "")
            _register_same_width(pattern, vreg, n, pto, physical_type,
                                 name, layout, (groups,))


def register_completion(pattern, vreg, n, pto, physical_type):
    """Register same-width groups and widening with valid source carriers."""
    _register_same_width_group_completion(pattern, vreg, n, pto, physical_type)

    for layout in COMPLETION_WIDEN_LAYOUTS:
        _register_widen(pattern, vreg, n, pto, physical_type, layout)

    for suffix, slots, lane_stride, mask_pattern, _ in GROUP_SLOTS:
        _register_group_widen(pattern, vreg, n, pto, physical_type, suffix,
                              slots, lane_stride, mask_pattern)


def _register_group_same_width(pattern, vreg, n, pto, physical_type, groups, slots, stride):
    layout = layout_types.group(groups, slots=slots)
    if stride != 1:
        layout = layout.with_stride(stride)
    name = f"g{groups}s{slots}" + (f"ls{stride}" if stride != 1 else "")
    _register_same_width(pattern, vreg, n, pto, physical_type,
                         name, layout, (groups,))


def register(pattern, pto):
    """Register si32->f32 same-layout and si8->f16 widening graphs."""
    for name, layout in SAME_WIDTH_LAYOUTS:
        _register_same_width(pattern, VReg, N, pto, physical_vreg_type, name, layout, COUNTS)
    for groups in (1, 2, 4, 8):
        for slots in (1, 8):
            for stride in (1, 2, 4):
                _register_group_same_width(pattern, VReg, N, pto,
                                           physical_vreg_type, groups, slots, stride)

    for layout in WIDEN_LAYOUTS:
        _register_widen(pattern, VReg, N, pto, physical_vreg_type, layout)
    register_completion(pattern, VReg, N, pto, physical_vreg_type)
