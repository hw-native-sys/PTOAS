# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Physical graphs for integer narrowing on verified dense and split layout_types."""
from vmipat_framework import VReg
from vmipat_framework import N
from definitions.representations.type_expansion import physical_type as physical_vreg_type

from framework.model.spec_types import MaskGranularity, builtin
from framework.model.spec_layouts import layouts as layout_types

COUNTS = (1, 2, 4, 8, 64, 128, 256)
S32 = (builtin.si32, builtin.ui32, builtin.i32)
S16 = (builtin.si16, builtin.ui16, builtin.i16)
D16 = (builtin.si16, builtin.ui16, builtin.i16)
D8 = (builtin.si8, builtin.ui8, builtin.i8)

# Source parts are channel-major. D4->D2 merges channels 0/2 and 1/3;
# each output chunk takes source chunks separated by the result-part count.
FACTOR_LAYOUTS = (
    ("d2_c", layout_types.deinterleaved(2), layout_types.contiguous(), COUNTS[1:], ("EVEN", "ODD"), True),
    ("d4_d2", layout_types.deinterleaved(4), layout_types.deinterleaved(2), COUNTS[2:], ("EVEN", "ODD"), True),
    ("d4_c", layout_types.deinterleaved(4), layout_types.contiguous(), COUNTS[2:], ("P0", "P1", "P2", "P3"), True),
    ("d2_ls2", layout_types.deinterleaved(2), layout_types.contiguous(lane_stride=2),
     COUNTS[1:], ("P0", "P2"), True),
)
DENSE_CASES = (tuple((source, target, 2) for source in S32 for target in D16) +
               tuple((source, target, 2) for source in S16 for target in D8) +
               tuple((source, target, 4) for source in S32 for target in D8))
FACTOR_CASES = (tuple((source, target, FACTOR_LAYOUTS[:2])
                      for source in S32 for target in D16) +
                tuple((source, builtin.ui8, FACTOR_LAYOUTS[:1]) for source in S16) +
                tuple((source, builtin.ui8, FACTOR_LAYOUTS[2:]) for source in S32) +
                ((builtin.si16, builtin.si8, FACTOR_LAYOUTS[:2]),) +
                ((builtin.si32, builtin.si8, FACTOR_LAYOUTS[2:]),))
GROUP_SLOT_CASES = (
    tuple((source, target, ("SAT", "NOSAT")) for source in S32 for target in D16) +
    tuple((source, builtin.ui8, ("SAT", "NOSAT")) for source in S32) +
    tuple((source, builtin.si8, ("NOSAT",)) for source in S32) +
    tuple((source, builtin.i8, ("NOSAT",)) for source in S32) +
    tuple((source, builtin.ui8, ("SAT", "NOSAT")) for source in S16) +
    tuple((source, builtin.si8, ("NOSAT",)) for source in S16) +
    tuple((source, builtin.i8, ("NOSAT",)) for source in S16)
)


def _register_dense(pattern, vreg, n, pto, physical_type, source, target, stride, saturate):
    source_spec = vreg[n, source, layout_types.contiguous()]
    result_spec = vreg[n, target, layout_types.contiguous(lane_stride=stride)]
    name = f"trunci_{source}_to_{target}_c_ls{stride}_{saturate.lower()}"
    source_bits = source.width
    part = "EVEN" if stride == 2 else "P0"

    @pattern("pto.vmi.trunci", N=COUNTS, attrs={"saturate": saturate}, name=name)
    def lowering(src: source_spec, saturate) -> result_spec:
        if saturate == "NOSAT":
            return tuple(pto.vbitcast(chunk, result=physical_type(target), role="view")
                         for chunk in src)
        predicate = getattr(pto, f"pset_b{source_bits}")(
            pattern='PAT_ALL',
                result=pto.mask(granularity=MaskGranularity(source_bits)),
                role="predicateSetup")
        return tuple(pto.vcvt(chunk, predicate, result=physical_type(target),
                              part=part, sat=saturate, role="semantic") for chunk in src)


def _register_factor(pattern, vreg, n, pto, physical_type, source, target, saturate, layout):
    layout_name, source_layout, result_layout, counts, parts, split_to_dense = layout
    source_spec = vreg[n, source, source_layout]
    result_spec = vreg[n, target, result_layout]
    source_bits = source.width
    target_bits = 16 if target.width == 16 else 8
    alias = target == builtin.si8
    name = f"trunci_{source}_to_{target}_{layout_name}_{saturate.lower()}"

    @pattern("pto.vmi.trunci", N=counts, attrs={"saturate": saturate}, name=name)
    def lowering(src: source_spec, saturate) -> result_spec:
        converted_source = (tuple(pto.vbitcast(chunk, result=physical_type(builtin.unsigned[source_bits]), role="view")
                                  for chunk in src) if alias else src)
        converted_target = builtin.ui8 if alias else target
        source_mask = getattr(pto, f"pset_b{source_bits}")(
            pattern='PAT_ALL',
                result=pto.mask(granularity=MaskGranularity(source_bits)),
                role="predicateSetup")
        result_mask = getattr(pto, f"pset_b{target_bits}")(
            pattern='PAT_ALL',
                result=pto.mask(granularity=MaskGranularity(target_bits)),
                role="predicateSetup")
        result_count = len(src) // len(parts)
        results = []
        for chunk in range(result_count):
            converted = []
            for index, part in enumerate(parts):
                source_index = index * result_count + chunk if split_to_dense else chunk * len(parts) + index
                source_value = converted_source[source_index]
                converted.append(pto.vcvt(
                    source_value, source_mask,
                    result=physical_type(converted_target), part=part,
                    sat="NOSAT" if alias else saturate, role="semantic"))
            merged = converted[0]
            for value in converted[1:]:
                merged = pto.vor(merged, value, result_mask,
                                 result=physical_type(converted_target), role="merge")
            results.append(merged)
        if alias:
            return tuple(pto.vbitcast(chunk, result=physical_type(target), role="view")
                         for chunk in results)
        return tuple(results)


def _register_group_slot_one(pattern, vreg, n, pto, physical_type,
                             source, target, groups, saturate):
    layout = layout_types.group(groups, slots=1)
    source_spec = vreg[n, source, layout]
    result_spec = vreg[n, target, layout]
    source_bits = source.width
    target_bits = 8 if target.width == 8 else 16
    part = "EVEN" if target.width == 16 or source.width == 16 else "P0"
    name = f"trunci_{source}_to_{target}_g{groups}s1_{saturate.lower()}"

    @pattern("pto.vmi.trunci", N=(groups,), attrs={"saturate": saturate}, name=name)
    def lowering(src: source_spec, saturate) -> result_spec:
        if target_bits == 8 and saturate == "NOSAT":
            return tuple(pto.vbitcast(chunk, result=physical_type(target), role="view")
                         for chunk in src)
        predicate = getattr(pto, f"pset_b{source_bits}")(
            pattern='PAT_VL1',
                result=pto.mask(granularity=MaskGranularity(source_bits)),
                role="predicateSetup")
        return tuple(pto.vcvt(chunk, predicate, result=physical_type(target),
                              part=part, sat=saturate, role="semantic") for chunk in src)


def _register_group_slot_eight(pattern, vreg, n, pto, physical_type,
                               source_target, groups, strides, part, saturate):
    source, target = source_target
    source_stride, result_stride = strides
    source_layout = layout_types.group(groups, slots=8)
    if source_stride != 1:
        source_layout = source_layout.with_stride(source_stride)
    result_layout = layout_types.group(groups, slots=8, lane_stride=result_stride)
    source_spec = vreg[n, source, source_layout]
    result_spec = vreg[n, target, result_layout]
    source_bits = source.width
    target_bits = 8 if target.width == 8 else 16
    name = (f"trunci_{source}_to_{target}_g{groups}s8_"
            f"ls{source_stride}_ls{result_stride}_{saturate.lower()}")

    @pattern("pto.vmi.trunci", N=(groups,), attrs={"saturate": saturate}, name=name)
    def lowering(src: source_spec, saturate) -> result_spec:
        if target_bits == 8 and saturate == "NOSAT":
            return tuple(pto.vbitcast(chunk, result=physical_type(target), role="view")
                         for chunk in src)
        active = 8 * source_stride
        predicate = getattr(pto, f"pset_b{source_bits}")(
            pattern=f"PAT_VL{active}", result=pto.mask(granularity=MaskGranularity(source_bits)),
            role="predicateSetup")
        return tuple(pto.vcvt(chunk, predicate, result=physical_type(target),
                              part=part, sat=saturate, role="semantic") for chunk in src)


def _register_factor_layout(pattern, vreg, n, pto, physical_type,
                            source, target, layout):
    for saturation in ("SAT", "NOSAT"):
        if saturation == "SAT" and target in (builtin.i8, builtin.si8):
            continue
        _register_factor(pattern, vreg, n, pto, physical_type,
                         source, target, saturation, layout)


def _register_dense_and_factor(pattern, vreg, n, pto, physical_type):
    """Register the dense and deinterleaved narrowing routes."""
    for source, target, stride in DENSE_CASES:
        for saturation in ("SAT", "NOSAT"):
            # Mainline has no executable signed-byte SAT conversion; keep
            # NOSAT views without introducing a clamp composite.
            if saturation == "SAT" and target in (builtin.i8, builtin.si8):
                continue
            _register_dense(pattern, vreg, n, pto, physical_type,
                            source, target, stride, saturation)

    for source, target, layouts in FACTOR_CASES:
        for layout in layouts:
            _register_factor_layout(pattern, vreg, n, pto, physical_type,
                                    source, target, layout)


def _register_group_slots(pattern, vreg, n, pto, physical_type):
    """Register compact and eight-slot grouped narrowing routes."""
    for source, target, saturations in GROUP_SLOT_CASES:
        for groups in (1, 2, 4, 8):
            for saturation in saturations:
                _register_group_slot_one(pattern, vreg, n, pto, physical_type,
                                         source, target, groups, saturation)

    for source, target, saturations in GROUP_SLOT_CASES:
        source_bits = 16 if source.width == 16 else 32
        target_bits = 8 if target.width == 8 else 16
        strides = (((1, 2), (2, 4)) if source_bits == 16 and target_bits == 8
                   else ((1, source_bits // target_bits),))
        part = "EVEN" if source_bits == 2 * target_bits else "P0"
        for groups in (1, 2, 4, 8):
            for source_stride, result_stride in strides:
                _register_group_slot_eight_modes(
                    pattern, vreg, n, pto, physical_type, (source, target), groups,
                    (source_stride, result_stride), part, saturations)


def _register_group_slot_eight_modes(pattern, vreg, n, pto, physical_type,
                                     source_target, groups, strides, part, saturations):
    for saturation in saturations:
        _register_group_slot_eight(pattern, vreg, n, pto, physical_type,
                                   source_target, groups, strides, part, saturation)


def register(pattern, pto):
    """Register only narrowing signatures with established physical routes."""
    _register_dense_and_factor(pattern, VReg, N, pto, physical_vreg_type)
    _register_group_slots(pattern, VReg, N, pto, physical_vreg_type)
