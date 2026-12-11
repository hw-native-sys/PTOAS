# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Stable physical graphs for VMI elementwise casts."""
from collections import namedtuple

from vmipat_framework import VReg
from vmipat_framework import N
from definitions.representations.type_expansion import physical_type as physical_vreg_type

from framework.model.spec_types import MaskGranularity, NumericAttr, builtin

from framework.model.spec_layouts import layouts as layout_types

from definitions.representations.arity_contract import physical_parts_vreg
from definitions.representations.type_expansion import STORAGE_BITS
from vmipat_framework import FastMath, ODSOps


_CastBuilder = namedtuple("CastBuilder", "pattern vreg n pto physical_type")
_CastPorts = namedtuple("CastPorts", "source target source_layout result_layout")
_CastWidths = namedtuple("CastWidths", "source_bits result_bits")
_CastModes = namedtuple("CastModes", "sat_values round_values default_round")


def _narrowing_attribute_domains(name, roundings, saturations, *, fastmath_alternative=False):
    """Keep the ordinary vcvt row for every mode except fastmath Z/NOSAT."""
    if not fastmath_alternative:
        yield dict(name=name, attrs={"rounding": roundings, "saturate": saturations})
        return

    for rounding in roundings:
        for saturation in saturations:
            state = ()
            if rounding == "Z" and saturation == "NOSAT":
                state = (FastMath(False),)
            yield dict(name=f"{name}_rounding_{rounding.lower()}_saturate_{saturation.lower()}",
                       attrs={"rounding": (rounding,), "saturate": (saturation,)}, state=state)


def _register_extf_completion(pattern, vreg, n, pto, physical_type):
    """Fill the generated extf relations the legacy tables accepted.

    `f8/f4 -> f16/bf16` is deliberately absent: `lookupVcvtContract` only
    admits FP8/HiF8 widening to f32 and the packed f4 pair to bf16x2.  The
    remaining rows are straight physical vcvt leaves whose part selector is
    the source lane relation (EVEN for 16-bit sources).
    """
    def even_widen(src):
        predicate = pto.pset_b16(pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity.B16),
                                 role="predicateSetup")
        return tuple(pto.vcvt(chunk, predicate, result=physical_type(builtin.f32),
                              part="EVEN", role="compute") for chunk in src)

    def register_dense_lane_stride(source):
        @pattern("pto.vmi.extf", N=(1, 2, 4, 8, 64, 128, 256),
                 name=f"extf_{source}_to_f32_ls2_c")
        def ls2_c(src: vreg[n, source, layout_types.contiguous(lane_stride=2)]
                  ) -> vreg[n, builtin.f32, layout_types.contiguous()]:
            return even_widen(src)

    for source in (builtin.f16, builtin.bf16):
        register_dense_lane_stride(source)

    def register_group(source, groups, slots, lane_stride, result_slots):
        source_layout = layout_types.group(groups, slots=slots)
        if lane_stride != 1:
            source_layout = source_layout.with_stride(lane_stride)
        result_layout = layout_types.group(groups, slots=result_slots)
        source_suffix = f"g{groups}s{slots}"
        if lane_stride != 1:
            source_suffix += f"ls{lane_stride}"
        name = (f"extf_{source}_to_f32_{source_suffix}"
                f"_g{groups}s{result_slots}")

        @pattern("pto.vmi.extf", N=(groups,), name=name)
        def group(src: vreg[n, source, source_layout]
                  ) -> vreg[n, builtin.f32, result_layout]:
            return even_widen(src)

    for source in (builtin.f16, builtin.bf16):
        for groups in (1, 2, 4, 8):
            register_group(source, groups, 1, 1, 1)
            register_group(source, groups, 8, 2, 8)

    # BF16 group slots at unit stride carry one group per lane.  The physical
    # bf16->f32 widening is the exact bit placement `vintlv(zero, src)[low]`
    # followed by a view, not a layout conversion: the zero fills the f32 low
    # half and the source bf16 occupies the f32 high half.
    def register_bf16_gs8(groups):
        layout = layout_types.group(groups, slots=8)

        @pattern("pto.vmi.extf", N=(groups,),
                 name=f"extf_bf16_to_f32_g{groups}s8_g{groups}s8")
        def bf16_gs8(src: vreg[n, builtin.bf16, layout]
                     ) -> vreg[n, builtin.f32, layout]:
            predicate = pto.pset_b16(pattern='PAT_ALL',
                result=pto.mask(granularity=MaskGranularity.B16),
                                     role="predicateSetup")
            zero = pto.vdup(ODSOps(pto.graph, pto.schemas, "arith").constant(
                value=NumericAttr(0.0, builtin.bf16),
                result=builtin.bf16, role="scalar"),
                            predicate, result=physical_type(builtin.bf16),
                            role="semantic")
            results = []
            for part in src:
                low, _ = pto.vintlv(zero, part, low=part.type, high=part.type,
                                    role="rearrange")
                results.append(pto.vbitcast(low, result=physical_type(builtin.f32),
                                             role="view"))
            return tuple(results)

    for groups in (2, 4, 8):
        register_bf16_gs8(groups)


def _truncf_emit(pto, physical_type, target, src, rounding, saturate, part=None):
    mask = pto.pset_b16(pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity.B16),
                        role="predicateSetup")
    attrs = {"rnd": rounding}
    if saturate is not None:
        attrs["sat"] = saturate
    if part is not None:
        attrs["part"] = part
    return tuple(pto.vcvt(chunk, mask, result=physical_type(target),
                          role="semantic", **attrs) for chunk in src)


def _register_truncf_same_width(pattern, vreg, n, pto, physical_type):
    """bf16<->f16 same-width rows from the physical vcvt contract."""
    @pattern("pto.vmi.truncf", N=(1, 2, 4, 8, 64, 128, 256),
             attrs={"saturate": ("SAT", "NOSAT")},
             name="truncf_bf16_to_f16_c_c_default")
    def bf16_default(src: vreg[n, builtin.bf16, layout_types.contiguous()], saturate
                     ) -> vreg[n, builtin.f16, layout_types.contiguous()]:
        return _truncf_emit(pto, physical_type, builtin.f16, src, "R", saturate)

    @pattern("pto.vmi.truncf", N=(1, 2, 4, 8, 64, 128, 256),
             attrs={"rounding": ("R", "A", "H", "Z"),
                    "saturate": ("SAT", "NOSAT")},
             name="truncf_bf16_to_f16_c_c")
    def bf16_rounded(src: vreg[n, builtin.bf16, layout_types.contiguous()], rounding, saturate
                     ) -> vreg[n, builtin.f16, layout_types.contiguous()]:
        return _truncf_emit(pto, physical_type, builtin.f16, src, rounding, saturate)

    @pattern("pto.vmi.truncf", N=(1, 2, 4, 8, 64, 128, 256),
             name="truncf_f16_to_bf16_c_c")
    def f16_default(src: vreg[n, builtin.f16, layout_types.contiguous()]
                    ) -> vreg[n, builtin.bf16, layout_types.contiguous()]:
        return _truncf_emit(pto, physical_type, builtin.bf16, src, "R", None)

    @pattern("pto.vmi.truncf", N=(1, 2, 4, 8, 64, 128, 256),
             attrs={"rounding": ("R", "A", "H", "Z")},
             name="truncf_f16_to_bf16_c_c")
    def f16_rounded(src: vreg[n, builtin.f16, layout_types.contiguous()], rounding
                    ) -> vreg[n, builtin.bf16, layout_types.contiguous()]:
        return _truncf_emit(pto, physical_type, builtin.bf16, src, rounding, None)


FP8_TARGETS = (
    builtin.f8E4M3, builtin.f8E4M3FN, builtin.f8E4M3FNUZ,
    builtin.f8E4M3B11FNUZ, builtin.f8E5M2, builtin.f8E5M2FNUZ,
)


def _register_truncf_fp8_c_ls4(pattern, vreg, n, pto, physical_type, target):
    """f32 -> fp8 at lane stride 4: P0 writes the low byte of every 4B group."""
    counts = (1, 2, 4, 8, 64, 128, 256)
    source_spec = vreg[n, builtin.f32, layout_types.contiguous()]
    result_spec = vreg[n, target, layout_types.contiguous(lane_stride=4)]

    @pattern("pto.vmi.truncf", N=counts,
             attrs={"saturate": ("SAT", "NOSAT")},
             name=f"truncf_f32_to_{target}_c_ls4_composite_default")
    def default(src: source_spec, saturate) -> result_spec:
        mask = pto.pset_b32(pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity.B32),
                            role="predicateSetup")
        return tuple(pto.vcvt(chunk, mask, result=physical_type(target),
                              part="P0", rnd="R", sat=saturate,
                              role="semantic") for chunk in src)

    @pattern("pto.vmi.truncf", N=counts,
             attrs={"rounding": ("R", "A", "H", "Z"),
                    "saturate": ("SAT", "NOSAT")},
             name=f"truncf_f32_to_{target}_c_ls4_composite")
    def rounded(src: source_spec, rounding, saturate) -> result_spec:
        mask = pto.pset_b32(pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity.B32),
                            role="predicateSetup")
        return tuple(pto.vcvt(chunk, mask, result=physical_type(target),
                              part="P0", rnd=rounding, sat=saturate,
                              role="semantic") for chunk in src)


def _register_truncf_fp8_d2_ls2(pattern, vreg, n, pto, physical_type, target):
    """f32 deinterleaved=2 -> fp8 lane stride 2: P0 and P2 fill even bytes."""
    counts = (2, 4, 8, 64, 128, 256)
    source_spec = vreg[n, builtin.f32, layout_types.deinterleaved(2)]
    result_spec = vreg[n, target, layout_types.contiguous(lane_stride=2)]

    def emit(src, rounding, saturate):
        source_mask = pto.pset_b32(pattern='PAT_ALL',
                                   result=pto.mask(granularity=MaskGranularity.B32),
                                   role="predicateSetup")
        result_count = len(src) // 2
        outputs = []
        for index in range(result_count):
            result_mask = pto.pset_b8(pattern='PAT_ALL',
                                      result=pto.mask(granularity=MaskGranularity.B8),
                                      role="predicateSetup")
            low = pto.vcvt(src[index], source_mask,
                           result=physical_type(target), part="P0",
                           rnd=rounding, sat=saturate, role="semantic")
            high = pto.vcvt(src[index + result_count], source_mask,
                            result=physical_type(target), part="P2",
                            rnd=rounding, sat=saturate, role="semantic")
            outputs.append(pto.vor(low, high, result_mask,
                                   result=physical_type(target),
                                   role="merge"))
        return tuple(outputs)

    @pattern("pto.vmi.truncf", N=counts,
             attrs={"saturate": ("SAT", "NOSAT")},
             name=f"truncf_f32_to_{target}_d2_ls2_composite_default")
    def default(src: source_spec, saturate) -> result_spec:
        return emit(src, "R", saturate)

    @pattern("pto.vmi.truncf", N=counts,
             attrs={"rounding": ("R", "A", "H", "Z"),
                    "saturate": ("SAT", "NOSAT")},
             name=f"truncf_f32_to_{target}_d2_ls2_composite")
    def rounded(src: source_spec, rounding, saturate) -> result_spec:
        return emit(src, rounding, saturate)


def _register_truncf_fp8_d4_c(pattern, vreg, n, pto, physical_type, target):
    """f32 deinterleaved=4 -> contiguous fp8: P0..P3 fill one 4B group."""
    counts = (4, 8, 64, 128, 256)
    source_spec = vreg[n, builtin.f32, layout_types.deinterleaved(4)]
    result_spec = vreg[n, target, layout_types.contiguous()]

    def emit(src, rounding, saturate):
        source_mask = pto.pset_b32(pattern='PAT_ALL',
                                   result=pto.mask(granularity=MaskGranularity.B32),
                                   role="predicateSetup")
        outputs = []
        for chunk in range(len(src) // 4):
            result_mask = pto.pset_b8(pattern='PAT_ALL',
                                      result=pto.mask(granularity=MaskGranularity.B8),
                                      role="predicateSetup")
            partials = [
                pto.vcvt(src[chunk * 4 + index], source_mask,
                         result=physical_type(target), part=part,
                         rnd=rounding, sat=saturate, role="semantic")
                for index, part in enumerate(("P0", "P1", "P2", "P3"))
            ]
            merged = partials[0]
            for partial in partials[1:]:
                merged = pto.vor(merged, partial, result_mask,
                                 result=physical_type(target), role="merge")
            outputs.append(merged)
        return tuple(outputs)

    @pattern("pto.vmi.truncf", N=counts,
             attrs={"saturate": ("SAT", "NOSAT")},
             name=f"truncf_f32_to_{target}_d4_c_composite_default")
    def default(src: source_spec, saturate) -> result_spec:
        return emit(src, "R", saturate)

    @pattern("pto.vmi.truncf", N=counts,
             attrs={"rounding": ("R", "A", "H", "Z"),
                    "saturate": ("SAT", "NOSAT")},
             name=f"truncf_f32_to_{target}_d4_c_composite")
    def rounded(src: source_spec, rounding, saturate) -> result_spec:
        return emit(src, rounding, saturate)


def _register_truncf_fp8_layouts(pattern, vreg, n, pto, physical_type):
    """Register the three fp8 result carriers as separate physical graphs."""
    for target in FP8_TARGETS:
        _register_truncf_fp8_c_ls4(pattern, vreg, n, pto, physical_type, target)
        _register_truncf_fp8_d2_ls2(pattern, vreg, n, pto, physical_type, target)
        _register_truncf_fp8_d4_c(pattern, vreg, n, pto, physical_type, target)


def _register_truncf_group_slots(pattern, vreg, n, pto, physical_type):
    """f32 group-slot narrowing at the phase-zero result lane stride.

    A 32->16 ``vcvt`` with ``part="EVEN"`` writes source element lane ``i`` to
    result 16-bit slot ``2*i``.  A group-slot source places group ``g`` at
    source lane ``g * source_stride``, so the result layout must place it at
    ``2 * g * source_stride``; the legal result lane stride is therefore
    exactly ``2 * source_stride``.  This is the group-value instance of the
    phase-zero relation in
    ``docs/designs/vmi-group-value-cast-broadcast-generalization.md`` section
    3.1.  A same-stride source/result pair is not a phase-zero cell: declaring
    it would require an embedded compaction, which the cast catalog leaves to
    the explicit ``ensure_layout`` relation.

    ``slots=1`` puts every group at slot lane zero, so ``lane_stride`` is
    physically inert there and the unit-stride spelling is the canonical
    representative of that equivalence class.  For ``slots=8`` the active
    source lanes of a stride-2 source are ``0, 2, ..., 2*(groups-1)``; the
    predicate has to cover all ``2*groups`` source lanes or groups
    ``4..7`` lose their conversion.
    """
    def register_group(target, groups, source_layout, result_layout, suffix,
                       mask_pattern):
        source_spec = vreg[n, builtin.f32, source_layout]
        result_spec = vreg[n, target, result_layout]

        def emit(src, rounding, saturate):
            mask = pto.pset_b32(pattern=mask_pattern,
                                result=pto.mask(granularity=MaskGranularity.B32),
                                role="predicateSetup")
            return tuple(pto.vcvt(
                chunk, mask, result=physical_type(target),
                part="EVEN", rnd=rounding, sat=saturate,
                role="semantic") for chunk in src)

        @pattern("pto.vmi.truncf", N=(groups,),
                 attrs={"saturate": ("SAT", "NOSAT")},
                 name=f"truncf_f32_to_{target}_{suffix}_default")
        def default(src: source_spec, saturate) -> result_spec:
            return emit(src, "R", saturate)

        fastmath_alternative = (target == builtin.bf16 and groups > 1
                                and source_layout == result_layout)

        def register_rounded_case(domain):
            @pattern("pto.vmi.truncf", N=(groups,), **domain)
            def rounded(src: source_spec, rounding, saturate) -> result_spec:
                return emit(src, rounding, saturate)

        for domain in _narrowing_attribute_domains(
                f"truncf_f32_to_{target}_{suffix}", ("R", "A", "Z"), ("SAT", "NOSAT"),
                fastmath_alternative=fastmath_alternative):
            register_rounded_case(domain)

    for target in (builtin.f16, builtin.bf16):
        for groups in (1, 2, 4, 8):
            register_group(target, groups,
                           layout_types.group(groups, slots=1),
                           layout_types.group(groups, slots=1),
                           f"g{groups}s1", 'PAT_VL1')
            register_group(target, groups,
                           layout_types.group(groups, slots=8),
                           layout_types.group(groups, slots=8, lane_stride=2),
                           f"g{groups}s8", 'PAT_VL8')


CONTIGUOUS = layout_types.contiguous()
BF16_ELEMENT = builtin.bf16
F32_ELEMENT = builtin.f32
LS2 = layout_types.contiguous(lane_stride=2)
LS4 = layout_types.contiguous(lane_stride=4)
D2 = layout_types.deinterleaved(2)
D4 = layout_types.deinterleaved(4)
D2LS2 = layout_types.deinterleaved(2, lane_stride=2)
D2LS4 = layout_types.deinterleaved(2, lane_stride=4)
D4LS2 = layout_types.deinterleaved(4, lane_stride=2)
D4LS4 = layout_types.deinterleaved(4, lane_stride=4)


def _cast_arity(count, element, layout):
    """Physical carrier count the generator will use for this port."""
    try:
        return len(physical_parts_vreg(count, element, layout, STORAGE_BITS))
    except (ValueError, KeyError, ZeroDivisionError):
        return 0


def _extf_parts(name, builder, ports, mask_bits, parts, counts,
                packed_view=None):
    """Widen one source part into `len(parts)` physical result parts.

    The graph is deliberately part-major: every selector covers a disjoint
    quarter/eighth of the source lanes, then the next source carrier follows.
    The `physical_type` target is the scalar view for packed result carriers.
    """
    pattern, vreg, n, pto, physical_type = builder
    source, target, source_layout, result_layout = ports
    result_element = packed_view or target
    for count in counts:
        source_arity = _cast_arity(count, source, source_layout)
        result_arity = _cast_arity(count, target, result_layout)
        if source_arity == 0 or result_arity % source_arity != 0:
            continue
        per_source = result_arity // source_arity
        # Mainline requires the complete selector family.  A short logical
        # vector must use a supported lane-stride/group plan instead of a
        # truncated factor expansion.
        if per_source != len(parts):
            continue
        active_parts = parts

        def register_case(count=count, active_parts=active_parts):
            @pattern("pto.vmi.extf", N=(count,), name=name)
            def lowering(src: vreg[count, source, source_layout]
                         ) -> vreg[count, target, result_layout]:
                mask = getattr(pto, f"pset_b{mask_bits}")(
                    pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity(mask_bits)),
                    role="predicateSetup")
                results = []
                for part in active_parts:
                    for chunk in src:
                        value = pto.vcvt(
                            chunk, mask,
                            result=physical_type(result_element),
                            part=part, role="compute")
                        if packed_view is None:
                            results.append(value)
                        else:
                            results.append(pto.vbitcast(
                                value, result=physical_type(target),
                                role="view"))
                return tuple(results)

        register_case()


def _extf_single(name, builder, ports, mask_bits, part, counts,
                 packed_view=None):
    """One vcvt per equal-sized source carrier (lane-stride collapse)."""
    pattern, vreg, n, pto, physical_type = builder
    source, target, source_layout, result_layout = ports
    result_element = packed_view or target

    def register_lowering_case(count):
        source_arity = _cast_arity(count, source, source_layout)
        result_arity = _cast_arity(count, target, result_layout)
        if source_arity == 0 or source_arity != result_arity:
            return

        @pattern("pto.vmi.extf", N=(count,), name=name)
        def lowering(src: vreg[count, source, source_layout]
                     ) -> vreg[count, target, result_layout]:
            mask = getattr(pto, f"pset_b{mask_bits}")(
                pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity(mask_bits)),
                role="predicateSetup")
            results = []
            for chunk in src:
                value = pto.vcvt(chunk, mask,
                                 result=physical_type(result_element),
                                 part=part, role="compute")
                if packed_view is None:
                    results.append(value)
                else:
                    results.append(pto.vbitcast(
                        value, result=physical_type(target), role="view"))
            return tuple(results)

    for count in counts:
        register_lowering_case(count)


def _narrow_part_token(source_bits, result_bits, packed_four=False):
    """Physical part token for one narrow vcvt carrier.

    The VPTO contract uses the packed-four family for 32->8 and for the
    packed bf16x2->f4x2 pair, and the even/odd family for 16->8 and 32->16.
    Using P0 on a 16->8 pair is rejected by the real verifier even though
    the Python contract table accepts the type pair.
    """
    if source_bits == result_bits:
        return None
    if packed_four:
        return "P0"
    ratio = source_bits // result_bits
    if ratio == 4:
        return "P0"
    if ratio == 2:
        return "EVEN"
    raise ValueError(f"unsupported narrowing ratio {source_bits}->{result_bits}")


def _truncf_emit_parts(src, pto, physical_type, target, widths,
                 rounding, saturate, part, mask_pattern='PAT_ALL',
                 packed_source=False):
    source_bits, result_bits = widths
    source_mask = getattr(pto, f"pset_b{source_bits}")(
        pattern=mask_pattern, result=pto.mask(granularity=MaskGranularity(source_bits)),
        role="predicateSetup")
    vcvt_args = {"result": physical_type(target), "part": part,
                 "rnd": rounding, "role": "semantic"}
    if saturate is not None:
        vcvt_args["sat"] = saturate
    results = []
    for chunk in src:
        if packed_source:
            chunk = pto.vbitcast(chunk, result=physical_type(builtin.bf16),
                                 role="view")
        results.append(pto.vcvt(chunk, source_mask, **vcvt_args))
    return tuple(results)


def _register_narrow_modes(name, builder, ports, count, modes, emit, fastmath_alternative=False):
    pattern, vreg, n, pto, physical_type = builder
    source, target, source_layout, result_layout = ports
    sat_values, round_values, default_round = modes
    if sat_values is None:
        @pattern("pto.vmi.truncf", N=(count,),
                 name=f"{name}_default")
        def default(src: vreg[count, source, source_layout]
                    ) -> vreg[count, target, result_layout]:
            return emit(src, default_round, None)

        if round_values:
            @pattern("pto.vmi.truncf", N=(count,),
                     attrs={"rounding": round_values}, name=name)
            def rounded(src: vreg[count, source, source_layout],
                        rounding) -> vreg[count, target, result_layout]:
                return emit(src, rounding, None)
    else:
        @pattern("pto.vmi.truncf", N=(count,),
                 attrs={"saturate": sat_values},
                 name=f"{name}_default")
        def default(src: vreg[count, source, source_layout], saturate
                    ) -> vreg[count, target, result_layout]:
            return emit(src, default_round, saturate)

        if round_values:
            def register_rounded_case(domain):
                @pattern("pto.vmi.truncf", N=(count,), **domain)
                def rounded(src: vreg[count, source, source_layout],
                            rounding, saturate
                            ) -> vreg[count, target, result_layout]:
                    return emit(src, rounding, saturate)

            for domain in _narrowing_attribute_domains(
                    name, round_values, sat_values,
                    fastmath_alternative=fastmath_alternative):
                register_rounded_case(domain)


def _truncf_single(name, builder, ports, widths,
                   counts, modes,
                   mask_pattern='PAT_ALL', packed_source=False,
                   fastmath_alternative=False):
    """One vcvt per carrier, used by lane-stride and group-slot families."""
    pattern, vreg, n, pto, physical_type = builder
    source, target, source_layout, result_layout = ports
    source_bits, result_bits = widths
    sat_values, round_values, default_round = modes
    part = _narrow_part_token(source_bits, result_bits, packed_source)
    for count in counts:
        source_arity = _cast_arity(count, source, source_layout)
        result_arity = _cast_arity(count, target, result_layout)
        if source_arity == 0 or source_arity != result_arity:
            continue

        def register_case(count=count):
            def emit(src, rounding, saturate):
                return _truncf_emit_parts(
                    src, pto, physical_type, target, _CastWidths(source_bits, result_bits),
                    rounding, saturate, part, mask_pattern, packed_source)

            _register_narrow_modes(name, builder, ports, count, modes, emit, fastmath_alternative)

        register_case()


def _truncf_merged(name, builder, ports, widths,
                   parts, result_lane_stride, counts, modes, packed_source=False):
    """Merge `len(parts)//result_lane_stride` source carriers per result part.

    This is the physical contract of the old narrowing plan: `parts` is the
    whole part family for the width ratio and the result layout stride selects
    which subset feeds one result carrier.  Source carriers are channel-major,
    so source index `index*result_arity + chunk` is the chunk'th carrier of
    source channel `index`; that is what makes d4->d2 use channels 0/2 and 1/3
    rather than adjacent 0/1 and 2/3.
    """
    pattern, vreg, n, pto, physical_type = builder
    source, target, source_layout, result_layout = ports
    source_bits, result_bits = widths
    sat_values, round_values, default_round = modes
    if result_lane_stride <= 0 or len(parts) % result_lane_stride:
        raise ValueError("narrow part family does not match result lane stride")
    for count in counts:
        source_arity = _cast_arity(count, source, source_layout)
        result_arity = _cast_arity(count, target, result_layout)
        if source_arity == 0 or result_arity == 0:
            continue
        # The native narrowing plan requires the complete width-ratio family.
        # A short logical vector does not authorize dropping source channels.
        source_factor = len(parts) // result_lane_stride
        if source_arity != source_factor * result_arity:
            continue

        def register_case(count=count, result_arity=result_arity,
                     source_factor=source_factor):
            def emit(src, rounding, saturate):
                source_mask = getattr(pto, f"pset_b{source_bits}")(
                    pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity(source_bits)),
                    role="predicateSetup")
                vcvt_args = {"result": physical_type(target), "rnd": rounding,
                             "role": "semantic"}
                if saturate is not None:
                    vcvt_args["sat"] = saturate
                results = []
                for chunk in range(result_arity):
                    result_mask = (
                        getattr(pto, f"pset_b{result_bits}")(
                            pattern='PAT_ALL',
                            result=pto.mask(granularity=MaskGranularity(result_bits)),
                            role="predicateSetup")
                        if source_factor > 1 else None)
                    partials = []
                    for index in range(source_factor):
                        part = parts[index * result_lane_stride]
                        value = src[index * result_arity + chunk]
                        if packed_source:
                            value = pto.vbitcast(value,
                                                 result=physical_type(builtin.bf16),
                                                 role="view")
                        partials.append(pto.vcvt(value, source_mask, part=part,
                                                 **vcvt_args))
                    merged = partials[0]
                    for partial in partials[1:]:
                        merged = pto.vor(merged, partial, result_mask,
                                         result=physical_type(target),
                                         role="merge")
                    results.append(merged)
                return tuple(results)

            _register_narrow_modes(name, builder, ports, count, modes, emit)

        register_case()


def _extf_bf16_pair(name, pattern, vreg, n, pto, physical_type, counts,
                    layout=CONTIGUOUS):
    """same-layout bf16 -> f32: zero-fill the f32 low half by interleave."""
    for count in counts:
        source_arity = _cast_arity(count, BF16_ELEMENT, layout)
        result_arity = _cast_arity(count, F32_ELEMENT, layout)
        if source_arity == 0 or result_arity % source_arity != 0:
            continue
        per_source = result_arity // source_arity
        if per_source not in (1, 2):
            continue

        def register_case(count=count, per_source=per_source):
            @pattern("pto.vmi.extf", N=(count,), name=name)
            def lowering(src: vreg[count, BF16_ELEMENT, layout]
                         ) -> vreg[count, F32_ELEMENT, layout]:
                mask = pto.pset_b16(pattern='PAT_ALL',
                                    result=pto.mask(granularity=MaskGranularity.B16),
                                    role="predicateSetup")
                zero = pto.vdup(ODSOps(pto.graph, pto.schemas, "arith").constant(
                    value=NumericAttr(0.0, builtin.bf16),
                    result=builtin.bf16, role="scalar"),
                                mask, result=physical_type(builtin.bf16),
                                role="semantic")
                # Match mainline's intrinsic cast cost: BF16 same-layout
                # widening charges one interleave per source carrier.
                interleaved = [pto.vintlv(zero, chunk, low=chunk.type,
                                          high=chunk.type, role="rearrange")
                               for chunk in src]
                results = []
                for low, high in interleaved:
                    for half in range(per_source):
                        carrier = low if half == 0 else high
                        results.append(pto.vbitcast(
                            carrier, result=physical_type(builtin.f32),
                            role="view"))
                return tuple(results)

        register_case()


def _register_truncf_bf16_nan_relaxed_fastmath(pattern, vreg, n, pto,
                                                physical_type, layout, slug, counts):
    """Same-layout high-half extraction, only under fastmath/Z/NOSAT.

    One source per result is paired with zero; two sources per result are
    adjacent physical parts. vdintlv constructs BF16 values from F32 bits.
    The state predicate governs both solver candidates and lowering.
    """
    for count in counts:
        source_arity = _cast_arity(count, builtin.f32, layout)
        result_arity = _cast_arity(count, builtin.bf16, layout)
        if source_arity == 0 or result_arity == 0:
            continue
        if source_arity % result_arity:
            continue
        sources_per_result = source_arity // result_arity
        if sources_per_result not in (1, 2):
            continue

        def register_case(count=count, sources_per_result=sources_per_result,
                     result_arity=result_arity):
            @pattern("pto.vmi.truncf", N=(count,),
                     attrs={"rounding": ("Z",), "saturate": ("NOSAT",)},
                     state=(FastMath(True),),
                     name=f"truncf_f32_to_bf16_{slug}_nan_relaxed")
            def nan_relaxed(src: vreg[n, builtin.f32, layout]
                            ) -> vreg[n, builtin.bf16, layout]:
                # F32[64] -> I16[128]: every 32-bit lane becomes a low/high
                # 16-bit pair.  The high pair is the BF16 truncation.  An
                # equal-arity (K=1) result needs a zero RHS so the high stream
                # carries BF16 values followed by zero padding; a 2:1 result
                # pairs two adjacent source carriers and has no padding.
                zero = None
                if sources_per_result == 1:
                    mask = pto.pset_b16(pattern='PAT_ALL',
                                        result=pto.mask(granularity=MaskGranularity.B16),
                                        role="predicateSetup")
                    zero_scalar = pto.constant(value=NumericAttr(0, builtin.i16),
                                               result=builtin.i16, role="scalar")
                    zero = pto.vdup(zero_scalar, mask,
                                    result=physical_type(builtin.i16),
                                    role="semantic")
                results = []
                for result_index in range(result_arity):
                    first = src[result_index * sources_per_result]
                    first_halves = pto.vbitcast(
                        first, result=physical_type(builtin.i16), role="view")
                    if sources_per_result == 2:
                        second = src[result_index * sources_per_result + 1]
                        second_operand = pto.vbitcast(
                            second, result=physical_type(builtin.i16),
                            role="view")
                    else:
                        second_operand = zero
                    # Extracting the F32 high halves constructs BF16 values.
                    # This is the cast's semantic operation, not a layout
                    # conversion; keep the same baseline role as native vcvt.
                    _, high = pto.vdintlv(
                        first_halves, second_operand,
                        low=physical_type(builtin.i16),
                        high=physical_type(builtin.i16),
                        role="semantic")
                    results.append(pto.vbitcast(
                        high, result=physical_type(builtin.bf16), role="view"))
                return tuple(results)

        register_case()


def _register_truncf_bf16_paired(pattern, vreg, n, pto, physical_type, layout, slug, counts):
    """Strict same-layout narrowing with two source parts per result.

    Convert adjacent sources into EVEN lanes, then join their converted low
    streams. Only Z/NOSAT is disabled under fastmath, where high-half extraction applies.
    """
    for count in counts:
        source_arity = _cast_arity(count, builtin.f32, layout)
        result_arity = _cast_arity(count, builtin.bf16, layout)
        if source_arity != 2 * result_arity:
            continue

        def register_case(count=count, result_arity=result_arity):
            def emit(src, rounding, saturate):
                mask = pto.pset_b32(pattern='PAT_ALL',
                                    result=pto.mask(granularity=MaskGranularity.B32),
                                    role="predicateSetup")
                results = []
                for result_index in range(result_arity):
                    carriers = []
                    for source_offset in range(2):
                        converted = pto.vcvt(
                            src[2 * result_index + source_offset], mask,
                            result=physical_type(builtin.bf16), part="EVEN",
                            rnd=rounding, sat=saturate, role="semantic")
                        carriers.append(pto.vbitcast(
                            converted, result=physical_type(builtin.i16),
                            role="view"))
                    low, _ = pto.vdintlv(
                        carriers[0], carriers[1],
                        low=physical_type(builtin.i16),
                        high=physical_type(builtin.i16),
                        role="deinterleave")
                    results.append(pto.vbitcast(
                        low, result=physical_type(builtin.bf16), role="view"))
                return tuple(results)

            @pattern("pto.vmi.truncf", N=(count,),
                     attrs={"saturate": ("SAT", "NOSAT")},
                     name=f"truncf_f32_to_bf16_{slug}_paired_default")
            def default(src: vreg[n, builtin.f32, layout], saturate
                        ) -> vreg[n, builtin.bf16, layout]:
                return emit(src, "R", saturate)

            def register_rounded_case(domain):
                @pattern("pto.vmi.truncf", N=(count,), **domain)
                def rounded(src: vreg[n, builtin.f32, layout], rounding, saturate
                            ) -> vreg[n, builtin.bf16, layout]:
                    return emit(src, rounding, saturate)

            for domain in _narrowing_attribute_domains(
                    f"truncf_f32_to_bf16_{slug}_paired", ("R", "A", "Z"),
                    ("SAT", "NOSAT"), fastmath_alternative=True):
                register_rounded_case(domain)

        register_case()


def _register_extf_16_completion(pattern, vreg, n, pto, physical_type, all_counts):
    # --- ExtF: 16-bit -> f32 deinterleaved source -------------------------
    for source in (builtin.f16, builtin.bf16):
        _extf_parts(f"extf_{source}_to_f32_d2_d4", _CastBuilder(pattern, vreg, n, pto,
                    physical_type), _CastPorts(source, builtin.f32, D2, D4), 16,
                    ("EVEN", "ODD"), all_counts)
    _extf_bf16_pair("extf_bf16_to_f32_c_c", pattern, vreg, n, pto,
                    physical_type, all_counts)
    for layout, slug in ((LS2, "ls2"), (LS4, "ls4"), (D2, "d2"), (D4, "d4"),
                         (D2LS2, "d2ls2"), (D2LS4, "d2ls4"),
                         (D4LS2, "d4ls2"), (D4LS4, "d4ls4")):
        _extf_bf16_pair(f"extf_bf16_to_f32_{slug}", pattern, vreg, n, pto,
                        physical_type, all_counts, layout)


def _register_extf_8_completion(pattern, vreg, n, pto, physical_type, all_counts):
    # --- ExtF: 8-bit dense -> f32 ----------------------------------------
    for source in (builtin.f8E4M3, builtin.f8E4M3FN, builtin.f8E4M3FNUZ, builtin.f8E4M3B11FNUZ,
                   builtin.f8E5M2, builtin.f8E5M2FNUZ, pto.hif8):
        slug = str(source).removeprefix("!pto.")
        _extf_parts(f"extf_{slug}_to_f32_c_d4", _CastBuilder(pattern, vreg, n, pto,
                    physical_type), _CastPorts(source, builtin.f32, CONTIGUOUS, D4), 8,
                    ("P0", "P1", "P2", "P3"), all_counts)
        if source == pto.hif8:
            _extf_parts(f"extf_{slug}_to_f32_ls2_d2", _CastBuilder(pattern, vreg, n, pto,
                        physical_type), _CastPorts(source, builtin.f32, LS2, D2), 8,
                        ("P0", "P2"), all_counts)
        _extf_single(f"extf_{slug}_to_f32_ls4_c", _CastBuilder(pattern, vreg, n, pto,
                     physical_type), _CastPorts(source, builtin.f32, LS4, CONTIGUOUS), 8,
                     "P0", all_counts)
        for groups in (1, 2, 4, 8):
            slot = layout_types.group(groups, slots=1)
            _extf_single(f"extf_{slug}_to_f32_g{groups}s1_g{groups}s1",
                         _CastBuilder(pattern, vreg, n, pto, physical_type), _CastPorts(source, builtin.f32,
                         slot, slot), 8, "P0", (groups,))
            source_slot = (layout_types.group(groups, slots=8, lane_stride=4))
            result_slot = layout_types.group(groups, slots=8)
            _extf_single(
                f"extf_{slug}_to_f32_g{groups}s8ls4_g{groups}s8ls1",
                _CastBuilder(pattern, vreg, n, pto, physical_type), _CastPorts(source, builtin.f32,
                source_slot, result_slot), 8, "P0", (groups,))


def _register_extf_f4_completion(pattern, vreg, n, pto, physical_type, all_counts):
    # --- ExtF: packed f4 pair -> bf16x2 ---------------------------------
    for source in (pto.f4E1M2x2, pto.f4E2M1x2):
        slug = str(source).removeprefix("!pto.")
        _extf_parts(f"extf_{slug}_to_bf16x2_c_d4", _CastBuilder(pattern, vreg, n, pto,
                    physical_type), _CastPorts(source, pto.bf16x2, CONTIGUOUS, D4), 8,
                    ("P0", "P1", "P2", "P3"), all_counts,
                    packed_view=builtin.bf16)
        _extf_parts(f"extf_{slug}_to_bf16x2_ls2_d2", _CastBuilder(pattern, vreg, n, pto,
                    physical_type), _CastPorts(source, pto.bf16x2, LS2, D2), 8,
                    ("P0", "P2"), all_counts, packed_view=builtin.bf16)
        for groups in (1, 2, 4, 8):
            slot = layout_types.group(groups, slots=1)
            _extf_single(f"extf_{slug}_to_bf16x2_g{groups}s1_g{groups}s1",
                         _CastBuilder(pattern, vreg, n, pto, physical_type), _CastPorts(source,
                         pto.bf16x2, slot, slot), 8, "P0", (groups,),
                         packed_view=builtin.bf16)
            source_slot = (layout_types.group(groups, slots=8, lane_stride=4))
            result_slot = layout_types.group(groups, slots=8)
            _extf_single(
                f"extf_{slug}_to_bf16x2_g{groups}s8ls4_g{groups}s8ls1",
                _CastBuilder(pattern, vreg, n, pto, physical_type), _CastPorts(source,
                pto.bf16x2, source_slot, result_slot), 8, "P0",
                (groups,), packed_view=builtin.bf16)


def _register_truncf_16_completion(pattern, vreg, n, pto, physical_type, all_counts):
    # --- TruncF: f32 -> f16/bf16 ----------------------------------------
    for target in (builtin.f16, builtin.bf16):
        _truncf_merged(f"truncf_f32_to_{target}_d2_c", _CastBuilder(pattern, vreg, n, pto,
                       physical_type), _CastPorts(builtin.f32, target, D2, CONTIGUOUS), _CastWidths(32, 16),
                       ("EVEN", "ODD"), 1, all_counts,
                       _CastModes(("SAT", "NOSAT"), ("R", "A", "Z"), "R"))
        _truncf_merged(f"truncf_f32_to_{target}_d4_d2", _CastBuilder(pattern, vreg, n, pto,
                       physical_type), _CastPorts(builtin.f32, target, D4, D2), _CastWidths(32, 16),
                       ("EVEN", "ODD"), 1,
                       all_counts, _CastModes(("SAT", "NOSAT"),
                       ("R", "A", "Z"), "R"))

    # f16/bf16 -> FP8 is expanded by VMILowerUnifiedToLegacy into an
    # exact extf to f32 followed by truncf to FP8 before layout assignment.
    # There is no physical direct 16-bit -> FP8 vcvt; do not advertise
    # truncf relations that emit this unsupported instruction.


def _register_truncf_hif8_completion(pattern, vreg, n, pto, physical_type, all_counts):
    # --- TruncF: f32 -> hif8 (rounding A/H only) ------------------------
    _truncf_single("truncf_f32_to_hif8_c_ls4", _CastBuilder(pattern, vreg, n, pto,
                   physical_type), _CastPorts(builtin.f32, pto.hif8, CONTIGUOUS, LS4),
                   _CastWidths(32, 8), all_counts, _CastModes(("SAT", "NOSAT"), ("A", "H"), "A"))
    _truncf_merged("truncf_f32_to_hif8_d2_ls2", _CastBuilder(pattern, vreg, n, pto,
                   physical_type), _CastPorts(builtin.f32, pto.hif8, D2, LS2), _CastWidths(32, 8),
                   ("P0", "P1", "P2", "P3"), 2,
                   all_counts, _CastModes(("SAT", "NOSAT"), ("A", "H"), "A"))
    _truncf_merged("truncf_f32_to_hif8_d4_c", _CastBuilder(pattern, vreg, n, pto,
                   physical_type), _CastPorts(builtin.f32, pto.hif8, D4, CONTIGUOUS), _CastWidths(32, 8),
                   ("P0", "P1", "P2", "P3"), 1,
                   all_counts, _CastModes(("SAT", "NOSAT"), ("A", "H"), "A"))
    for groups in (1, 2, 4, 8):
        slot = layout_types.group(groups, slots=1)
        _truncf_single(f"truncf_f32_to_hif8_g{groups}s1", _CastBuilder(pattern, vreg, n,
                       pto, physical_type), _CastPorts(builtin.f32, pto.hif8, slot, slot),
                       _CastWidths(32, 8), (groups,), _CastModes(("SAT", "NOSAT"),
                       ("A", "H"), "A"), mask_pattern='PAT_VL1')
        source_slot = layout_types.group(groups, slots=8)
        result_slot = (layout_types.group(groups, slots=8, lane_stride=4))
        _truncf_single(f"truncf_f32_to_hif8_g{groups}s8ls4", _CastBuilder(pattern, vreg,
                       n, pto, physical_type), _CastPorts(builtin.f32, pto.hif8,
                       source_slot, result_slot), _CastWidths(32, 8), (groups,),
                       _CastModes(("SAT", "NOSAT"), ("A", "H"), "A"),
                       mask_pattern='PAT_VL8')


def _register_truncf_fp8_completion(pattern, vreg, n, pto, physical_type, all_counts):
    # --- TruncF: f32 -> dense fp8 group slots ---------------------------
    for target in FP8_TARGETS:
        slug = str(target).removeprefix("!pto.")
        for groups in (1, 2, 4, 8):
            slot = layout_types.group(groups, slots=1)
            _truncf_single(f"truncf_f32_to_{slug}_g{groups}s1", _CastBuilder(pattern, vreg,
                           n, pto, physical_type), _CastPorts(builtin.f32, target, slot, slot),
                           _CastWidths(32, 8), (groups,), _CastModes(("SAT", "NOSAT"),
                           ("R", "A", "H", "Z"), "R"), mask_pattern='PAT_VL1')
            source_slot = layout_types.group(groups, slots=8)
            result_slot = (layout_types.group(groups, slots=8, lane_stride=4))
            _truncf_single(f"truncf_f32_to_{slug}_g{groups}s8ls4", _CastBuilder(pattern,
                           vreg, n, pto, physical_type), _CastPorts(builtin.f32, target,
                           source_slot, result_slot), _CastWidths(32, 8),
                           (groups,), _CastModes(("SAT", "NOSAT"),
                           ("R", "A", "H", "Z"), "R"), mask_pattern='PAT_VL8')


def _register_truncf_bf16_completion(pattern, vreg, n, pto, physical_type, all_counts):
    # Same-layout BF16 families use the same physical recipe at every stride
    # and deinterleave factor. Only the physical source/result ratio varies.
    for layout, slug in ((CONTIGUOUS, "c_c"), (LS2, "ls2"), (LS4, "ls4"),
                         (D2, "d2"), (D2LS2, "d2ls2"), (D2LS4, "d2ls4"),
                         (D4, "d4"), (D4LS2, "d4ls2"), (D4LS4, "d4ls4")):
        _register_truncf_bf16_nan_relaxed_fastmath(
            pattern, vreg, n, pto, physical_type, layout, slug, all_counts)
        _register_truncf_bf16_paired(
            pattern, vreg, n, pto, physical_type, layout, slug, all_counts)
        # N=1 has only lane zero: EVEN vcvt is already a same-layout value.
        # Mainline excludes this shape from the dense fastmath requirement.
        _truncf_single(f"truncf_f32_to_bf16_{slug}_scalar", _CastBuilder(pattern, vreg,
                       n, pto, physical_type), _CastPorts(builtin.f32, builtin.bf16, layout, layout),
                       _CastWidths(32, 16), (1,), _CastModes(("SAT", "NOSAT"), ("R", "A", "Z"), "R"),
                       fastmath_alternative=True)


def _register_truncf_bf16_group_completion(pattern, vreg, n, pto, physical_type, all_counts):
    # Mainline same-layout group narrowing uses one zero-paired extraction
    # per carrier. N=G keeps one value per logical group; G=1 is handled by
    # the ordinary scalar conversion instead of this fastmath family.
    for groups in (2, 4, 8):
        for slots in (1, 8):
            for stride in (1, 2, 4):
                _register_truncf_bf16_group_row(
                    pattern, vreg, n, pto, physical_type, groups, slots, stride)


def _register_truncf_bf16_group_row(pattern, vreg, n, pto, physical_type,
                                    groups, slots, stride):
    layout = layout_types.group(groups, slots=slots)
    if stride != 1:
        layout = layout.with_stride(stride)
    slug = f"g{groups}s{slots}ls{stride}"
    _register_truncf_bf16_nan_relaxed_fastmath(
        pattern, vreg, n, pto, physical_type, layout, slug, (groups,))


def _register_truncf_f16_hif8_completion(pattern, vreg, n, pto, physical_type, all_counts):
    # --- TruncF: f16 -> hif8 --------------------------------------------
    _truncf_single("truncf_f16_to_hif8_c_ls2", _CastBuilder(pattern, vreg, n, pto,
                   physical_type), _CastPorts(builtin.f16, pto.hif8, CONTIGUOUS, LS2),
                   _CastWidths(16, 8), all_counts, _CastModes(("SAT", "NOSAT"), ("A", "H"), "A"))
    _truncf_merged("truncf_f16_to_hif8_d2_c", _CastBuilder(pattern, vreg, n, pto,
                   physical_type), _CastPorts(builtin.f16, pto.hif8, D2, CONTIGUOUS), _CastWidths(16, 8),
                   ("EVEN", "ODD"), 1, all_counts,
                   _CastModes(("SAT", "NOSAT"), ("A", "H"), "A"))
    _truncf_merged("truncf_f16_to_hif8_d4_d2", _CastBuilder(pattern, vreg, n, pto,
                   physical_type), _CastPorts(builtin.f16, pto.hif8, D4, D2), _CastWidths(16, 8),
                   ("EVEN", "ODD"), 1, all_counts,
                   _CastModes(("SAT", "NOSAT"), ("A", "H"), "A"))


def _register_truncf_f4_completion(pattern, vreg, n, pto, physical_type, all_counts):
    # --- TruncF: packed bf16x2 -> f4 pair -------------------------------
    for target in (pto.f4E1M2x2, pto.f4E2M1x2):
        slug = str(target).removeprefix("!pto.")
        _truncf_single(f"truncf_bf16x2_to_{slug}_c_ls4", _CastBuilder(pattern, vreg, n,
                       pto, physical_type), _CastPorts(pto.bf16x2, target,
                       CONTIGUOUS, LS4), _CastWidths(16, 8), all_counts,
                       _CastModes(None, ("R", "A", "F", "C", "Z"), "R"),
                       packed_source=True)
        _truncf_merged(f"truncf_bf16x2_to_{slug}_d2_ls2", _CastBuilder(pattern, vreg, n,
                       pto, physical_type), _CastPorts(pto.bf16x2, target, D2, LS2),
                       _CastWidths(16, 8), ("P0", "P1", "P2", "P3"), 2,
                       all_counts, _CastModes(None,
                       ("R", "A", "F", "C", "Z"), "R"), packed_source=True)
        _truncf_merged(f"truncf_bf16x2_to_{slug}_d4_c", _CastBuilder(pattern, vreg, n,
                       pto, physical_type), _CastPorts(pto.bf16x2, target, D4,
                       CONTIGUOUS), _CastWidths(16, 8), ("P0", "P1", "P2", "P3"), 1,
                       all_counts, _CastModes(None,
                       ("R", "A", "F", "C", "Z"), "R"), packed_source=True)


def _register_float_cast_completion(pattern, vreg, n, pto, physical_type):
    """Register finite ExtF/TruncF physical domains in their original order."""
    all_counts = (1, 2, 4, 8, 64, 128, 256)
    _register_extf_16_completion(pattern, vreg, n, pto, physical_type, all_counts)
    _register_extf_8_completion(pattern, vreg, n, pto, physical_type, all_counts)
    _register_extf_f4_completion(pattern, vreg, n, pto, physical_type, all_counts)
    _register_truncf_16_completion(pattern, vreg, n, pto, physical_type, all_counts)
    _register_truncf_hif8_completion(pattern, vreg, n, pto, physical_type, all_counts)
    _register_truncf_fp8_completion(pattern, vreg, n, pto, physical_type, all_counts)
    _register_truncf_bf16_completion(pattern, vreg, n, pto, physical_type, all_counts)
    _register_truncf_bf16_group_completion(pattern, vreg, n, pto, physical_type, all_counts)
    _register_truncf_f16_hif8_completion(pattern, vreg, n, pto, physical_type, all_counts)
    _register_truncf_f4_completion(pattern, vreg, n, pto, physical_type, all_counts)


def _register_deinterleave_extf(pattern, vreg, pto, physical_type):
    """Mainline fused BF16 split/widen: exactly N=128/256, c or d2 to c."""
    def register_count(count):
        channel = vreg[count // 2, builtin.f32, layout_types.contiguous()]

        @pattern("pto.vmi.deinterleave_extf", N=(count,),
                 name="deinterleave_extf_c")
        def packed(src: vreg[count, builtin.bf16, layout_types.contiguous()]) -> (channel, channel):
            mask = pto.pset_b16(pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity.B16),
                                role="predicateSetup")
            even = tuple(pto.vcvt(part, mask, result=physical_type(builtin.f32),
                                  part="EVEN", role="compute") for part in src)
            odd = tuple(pto.vcvt(part, mask, result=physical_type(builtin.f32),
                                 part="ODD", role="compute") for part in src)
            return even + odd

        @pattern("pto.vmi.deinterleave_extf", N=(count,),
                 name="deinterleave_extf_d2")
        def separated(src: vreg[count, builtin.bf16, layout_types.deinterleaved(2)]
                      ) -> (channel, channel):
            mask = pto.pset_b16(pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity.B16),
                                role="predicateSetup")
            zero = pto.vdup(ODSOps(pto.graph, pto.schemas, "arith").constant(
                value=NumericAttr(0.0, builtin.bf16),
                result=builtin.bf16, role="scalar"),
                            mask, result=physical_type(builtin.bf16), role="semantic")
            results = []
            for part in src:
                pair = pto.vintlv(zero, part, low=part.type, high=part.type,
                                   role="rearrange")
                for widened in pair[:count // 128]:
                    results.append(pto.vbitcast(widened, result=physical_type(builtin.f32),
                                                 role="view"))
            return tuple(results)

    for count in (128, 256):
        register_count(count)


def register_completion(pattern, vreg, n, pto, physical_type):
    """Register the cast-completion rows whose IDs are derived from registration."""
    _register_deinterleave_extf(pattern, vreg, pto, physical_type)
    _register_extf_completion(pattern, vreg, n, pto, physical_type)
    _register_truncf_same_width(pattern, vreg, n, pto, physical_type)
    _register_truncf_fp8_layouts(pattern, vreg, n, pto, physical_type)
    _register_truncf_group_slots(pattern, vreg, n, pto, physical_type)
    _register_float_cast_completion(pattern, vreg, n, pto, physical_type)


def _register_composite_casts(pattern, vreg, n, pto, physical_type, narrow_counts):
    """Register composite narrow and widen carrier recipes."""
    # A composite narrow value keeps each wide chunk in its own physical
    # carrier.  Both directions are ordinary graphs: the solver can choose
    # them for a single cast, a round trip, or a value with other consumers.
    composite_layouts = (
        ("d2", layout_types.deinterleaved(2), narrow_counts),
        ("d4", layout_types.deinterleaved(4), narrow_counts),
    )
    f8_elements = (
        builtin.f8E4M3, builtin.f8E4M3FN, builtin.f8E4M3FNUZ, builtin.f8E4M3B11FNUZ,
        builtin.f8E5M2, builtin.f8E5M2FNUZ,
    )
    composite_elements = tuple((element, 16, "EVEN") for element in (builtin.f16, builtin.bf16)) + tuple(
        (element, 8, "P0") for element in f8_elements
    )

    def register_composite(layout_name, wide_layout, counts, narrow, bits, part):
        narrow_layout = wide_layout.with_stride(32 // bits)
        source_spec = vreg[n, builtin.f32, wide_layout]
        result_spec = vreg[n, narrow, narrow_layout]

        @pattern("pto.vmi.truncf", N=counts,
                 attrs={"saturate": ("SAT", "NOSAT")},
                 name=f"truncf_f32_to_{narrow}_{layout_name}_composite_default")
        def trunc_default(src: source_spec, saturate) -> result_spec:
            predicate = pto.pset_b32(pattern='PAT_ALL',
                result=pto.mask(granularity=MaskGranularity.B32),
                                     role="predicateSetup")
            return tuple(pto.vcvt(chunk, predicate, result=physical_type(narrow),
                                  part=part, rnd="R", sat=saturate,
                                  role="semantic") for chunk in src)

        @pattern("pto.vmi.truncf", N=counts,
                 attrs={"rounding": (("R", "A", "Z") if bits == 16
                                     else ("R", "A", "H", "Z")),
                        "saturate": ("SAT", "NOSAT")},
                 name=f"truncf_f32_to_{narrow}_{layout_name}_composite")
        def trunc_rounded(src: source_spec, rounding, saturate) -> result_spec:
            predicate = pto.pset_b32(pattern='PAT_ALL',
                result=pto.mask(granularity=MaskGranularity.B32),
                                     role="predicateSetup")
            return tuple(pto.vcvt(chunk, predicate, result=physical_type(narrow),
                                  part=part, rnd=rounding, sat=saturate,
                                  role="semantic") for chunk in src)

    for layout_name, wide_layout, layout_counts in composite_layouts:
        for narrow, bits, part in composite_elements:
            register_composite(layout_name, wide_layout, layout_counts, narrow, bits, part)
        _truncf_single(f"truncf_f32_to_hif8_{layout_name}_composite",
                       _CastBuilder(pattern, vreg, n, pto, physical_type), _CastPorts(builtin.f32, pto.hif8,
                       wide_layout, wide_layout.with_stride(4)),
                       _CastWidths(32, 8), layout_counts, _CastModes(("SAT", "NOSAT"), ("A", "H"), "A"))

    # Composite widening is one vcvt per carrier even when N is smaller
    # than the layout factor.  Unlike factor expansion, no trailing result
    # selectors are omitted.  HiF8 uses the same P0 widening contract.
    for layout_name, wide_layout, _ in composite_layouts:
        for narrow, bits, part in (*composite_elements, (pto.hif8, 8, "P0")):
            narrow_layout = wide_layout.with_stride(32 // bits)
            slug = str(narrow).removeprefix("!pto.")
            _extf_single(f"extf_{slug}_to_f32_{layout_name}_composite",
                         _CastBuilder(pattern, vreg, n, pto, physical_type), _CastPorts(narrow, builtin.f32,
                         narrow_layout, wide_layout), bits, part, narrow_counts)

    # Packed float4 widens into the scalar bf16 view of a bf16x2 carrier.
    def register_packed_widen_case(source):
        source_spec = vreg[n, source, layout_types.contiguous(lane_stride=4)]
        result_spec = vreg[n, pto.bf16x2, layout_types.contiguous()]

        @pattern("pto.vmi.extf", N=narrow_counts,
                 name=f"extf_{str(source).removeprefix('!pto.')}_to_bf16x2_ls4_c")
        def packed_widen(src: source_spec) -> result_spec:
            predicate = pto.pset_b8(pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity.B8),
                                    role="predicateSetup")
            results = []
            for part in src:
                view = pto.vcvt(part, predicate, result=physical_type(builtin.bf16),
                                part="P0", role="compute")
                results.append(pto.vbitcast(view, result=physical_type(pto.bf16x2),
                                             role="view"))
            return tuple(results)

    for source in (pto.f4E1M2x2, pto.f4E2M1x2):
        register_packed_widen_case(source)

    # LS2 occupies byte lanes 0,2,4,...; P0 and P2 form the two f32 channels.
    def register_fp8_split_case(source):
        source_spec = vreg[n, source, layout_types.contiguous(lane_stride=2)]
        result_spec = vreg[n, builtin.f32, layout_types.deinterleaved(2)]

        @pattern("pto.vmi.extf", N=(2, 4, 8, 64, 128, 256),
                 name=f"extf_{source}_to_f32_ls2_d2")
        def fp8_split(src: source_spec) -> result_spec:
            predicate = pto.pset_b8(pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity.B8),
                                    role="predicateSetup")
            even = tuple(pto.vcvt(part, predicate, result=physical_type(builtin.f32),
                                  part="P0", role="compute") for part in src)
            odd = tuple(pto.vcvt(part, predicate, result=physical_type(builtin.f32),
                                 part="P2", role="compute") for part in src)
            return even + odd

    for source in (builtin.f8E4M3, builtin.f8E4M3FN, builtin.f8E4M3FNUZ, builtin.f8E4M3B11FNUZ,
                   builtin.f8E5M2, builtin.f8E5M2FNUZ):
        register_fp8_split_case(source)


def register(pattern, pto):
    """Register cast graphs whose physical order is fixed by the VPTO contract."""
    counts = (2, 4, 8, 64, 128, 256)
    source_layout = layout_types.contiguous()
    result_layout = layout_types.deinterleaved(2)

    def widen_f16_like(src):
        predicate = pto.pset_b16(pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity.B16),
                                 role="predicateSetup")
        even = tuple(pto.vcvt(part, predicate, result=physical_vreg_type(builtin.f32),
                              part="EVEN", role="compute") for part in src)
        odd = tuple(pto.vcvt(part, predicate, result=physical_vreg_type(builtin.f32),
                             part="ODD", role="compute") for part in src)
        return even + odd

    def register_extf_case(source):
        @pattern("pto.vmi.extf", N=counts,
                 name=f"extf_{source}_to_f32_c_d2")
        def extf(src: VReg[N, source, source_layout]) -> VReg[N, builtin.f32, result_layout]:
            return widen_f16_like(src)

    for source in (builtin.f16, builtin.bf16):
        register_extf_case(source)

    def narrow_f32(src, target, rounding, saturate):
        predicate = pto.pset_b32(pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity.B32),
                                 role="predicateSetup")
        return tuple(pto.vcvt(part, predicate, result=physical_vreg_type(target),
                              part="EVEN", rnd=rounding, sat=saturate,
                              role="semantic") for part in src)

    narrow_counts = (1, 2, 4, 8, 64, 128, 256)
    narrow_layout = layout_types.contiguous(lane_stride=2)

    def register_narrow(target):
        @pattern("pto.vmi.truncf", N=narrow_counts,
                 attrs={"saturate": ("SAT", "NOSAT")},
                 name=f"truncf_f32_to_{target}_c_ls2_default")
        def truncf_default(src: VReg[N, builtin.f32, source_layout], saturate
                           ) -> VReg[N, target, narrow_layout]:
            return narrow_f32(src, target, "R", saturate)

        @pattern("pto.vmi.truncf", N=narrow_counts,
                 attrs={"rounding": ("R", "A", "Z"),
                        "saturate": ("SAT", "NOSAT")},
                 name=f"truncf_f32_to_{target}_c_ls2")
        def truncf_rounded(src: VReg[N, builtin.f32, source_layout], rounding,
                           saturate) -> VReg[N, target, narrow_layout]:
            return narrow_f32(src, target, rounding, saturate)

    for target in (builtin.f16, builtin.bf16):
        register_narrow(target)

    _register_composite_casts(pattern, VReg, N, pto, physical_vreg_type, narrow_counts)

    register_completion(pattern, VReg, N, pto, physical_vreg_type)
