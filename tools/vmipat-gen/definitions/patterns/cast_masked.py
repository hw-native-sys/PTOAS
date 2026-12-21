# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Predicated casts: source predicates follow the authored data flow.

Direct widening is part-major. Same-layout BF16 widening interleaves data and
predicate together and returns source-major halves. Keep these recipes separate.
"""
from vmipat_framework import VReg
from vmipat_framework import N

from framework.model.spec_types import MaskGranularity, NumericAttr, builtin

from framework.model.spec_layouts import layouts as layout_types
from definitions.representations.arity_contract import physical_parts_vreg
from definitions.representations.type_expansion import STORAGE_BITS, physical_type
from vmipat_framework import Mask, ODSOps

COUNTS = (1, 2, 4, 8, 64, 128, 256)
FP8 = (builtin.f8E4M3, builtin.f8E4M3FN, builtin.f8E4M3FNUZ, builtin.f8E4M3B11FNUZ,
       builtin.f8E5M2, builtin.f8E5M2FNUZ)
C = layout_types.contiguous()
D2 = layout_types.deinterleaved(2)
D4 = layout_types.deinterleaved(4)


def _slug(text):
    return str(text).replace("!pto.", "").replace(" = ", "_").replace(", ", "_")


def _register_direct(pattern, vreg, n, pto, source_target,
                     source_layout, result_layout, counts, parts):
    source, target = source_target
    bits = STORAGE_BITS[source]
    mask_type = pto.mask(granularity=MaskGranularity(bits))
    converted = builtin.bf16 if target == pto.bf16x2 else target

    @pattern("pto.vmi.extf", N=counts,
             name=f"masked_extf_{_slug(source)}_{_slug(source_layout)}_to_{_slug(result_layout)}")
    def masked_widen(src: vreg[n, source, source_layout],
                     pred: Mask[n, MaskGranularity(bits), source_layout]
                     ) -> vreg[n, target, result_layout]:
        masks = tuple(pto.pbitcast(mask, result=mask_type, role="view")
                      if mask.type != mask_type else mask for mask in pred)
        results = []
        for part in parts:
            for value, mask in zip(src, masks):
                result = pto.vcvt(value, mask, part=part,
                                  result=physical_type(converted), role="compute")
                if converted != target:
                    result = pto.vbitcast(result, result=physical_type(target),
                                          role="view")
                results.append(result)
        return tuple(results)


def _register_pair(pattern, vreg, n, pto, layout, count):
    source_arity = len(physical_parts_vreg(count, builtin.bf16, layout, STORAGE_BITS))
    result_arity = len(physical_parts_vreg(count, builtin.f32, layout, STORAGE_BITS))
    halves = result_arity // source_arity
    if halves not in (1, 2) or result_arity % source_arity:
        raise ValueError("BF16 predicate interleave requires one or two halves")

    @pattern("pto.vmi.extf", N=(count,),
             name=f"masked_extf_bf16_pair_{_slug(layout)}")
    def masked_bf16_pair(src: vreg[n, builtin.bf16, layout],
                         pred: Mask[n, MaskGranularity.B16, layout]
                         ) -> vreg[n, builtin.f32, layout]:
        full = pto.pset_b16(pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity.B16),
                            role="predicateSetup")
        scalar = ODSOps(pto.graph, pto.schemas, "arith").constant(
            value=NumericAttr(0.0, builtin.bf16), result=builtin.bf16,
                              role="scalar")
        zero = pto.vdup(scalar, full, result=physical_type(builtin.bf16), role="semantic")
        interleaved = [pto.vintlv(zero, value, low=value.type, high=value.type,
                                  role="rearrange") for value in src]
        paired_masks = []
        for mask in pred:
            if mask.type != pto.mask(granularity=MaskGranularity.B16):
                mask = pto.pbitcast(mask, result=pto.mask(granularity=MaskGranularity.B16), role="view")
            false = pto.pset_b16(pattern='PAT_ALLF', result=pto.mask(granularity=MaskGranularity.B16),
                                 role="predicateSetup")
            paired_masks.append(pto.pintlv_b16(
                false, mask,
                    low=pto.mask(granularity=MaskGranularity.B16),
                    high=pto.mask(granularity=MaskGranularity.B16),
                role="interleave"))
        results = []
        for data_pair, mask_pair in zip(interleaved, paired_masks):
            for data, predicate in tuple(zip(data_pair, mask_pair))[:halves]:
                results.append(pto.vcvt(data, predicate, part="ODD",
                                        result=physical_type(builtin.f32), role="compute"))
        return tuple(results)


def _register_same_width_sitofp(pattern, vreg, n, pto, layout, counts):
    # Mainline lowerSameWidth consumes each source's own predicate, without
    # prefix clipping. Strided masked carriers are not executable there.
    @pattern("pto.vmi.sitofp", N=counts,
             name=f"masked_sitofp_si32_to_f32_{_slug(layout)}")
    def masked_sitofp(src: vreg[n, builtin.si32, layout],
                      pred: Mask[n, MaskGranularity.B32, layout]
                      ) -> vreg[n, builtin.f32, layout]:
        return tuple(pto.vcvt(value, mask, rnd="R",
                              result=physical_type(builtin.f32), role="semantic")
                     for value, mask in zip(src, pred))


def _register_same_width_fptosi(pattern, vreg, n, pto, bits, layout, counts):
    source = vreg[n, builtin.floats[bits], layout]
    predicate = Mask[n, MaskGranularity(bits), layout]
    result = vreg[n, builtin.signed[bits], layout]
    mask_type = pto.mask(granularity=MaskGranularity(bits))
    name = f"masked_fptosi_f{bits}_si{bits}_{_slug(layout)}"

    def convert(src, pred, rounding, saturate):
        masks = tuple(pto.pbitcast(mask, result=mask_type, role="view")
                      if mask.type != mask_type else mask for mask in pred)
        return tuple(pto.vcvt(value, mask, rnd=rounding, sat=saturate,
                              result=physical_type(builtin.signed[bits]), role="semantic")
                     for value, mask in zip(src, masks))

    @pattern("pto.vmi.fptosi", N=counts, name=f"{name}_default",
             attrs={"saturate": ("SAT", "NOSAT")})
    def default(src: source, pred: predicate, saturate) -> result:
        return convert(src, pred, "R", saturate)

    @pattern("pto.vmi.fptosi", N=counts, name=name,
             attrs={"rounding": ("R", "A", "F", "C", "Z"),
                    "saturate": ("SAT", "NOSAT")})
    def rounded(src: source, pred: predicate, rounding, saturate) -> result:
        return convert(src, pred, rounding, saturate)


def _register_widen_fptosi(pattern, vreg, n, pto, element, source_layout,
                           result_layout, counts, parts):
    source = vreg[n, element, source_layout]
    predicate = Mask[n, MaskGranularity.B16, source_layout]
    result = vreg[n, builtin.si32, result_layout]
    name = f"masked_fptosi_{element}_si32_{_slug(source_layout)}_to_{_slug(result_layout)}"

    def convert(src, pred, rounding, controls):
        masks = tuple(pto.pbitcast(mask, result=pto.mask(granularity=MaskGranularity.B16), role="view")
                      if mask.type != pto.mask(granularity=MaskGranularity.B16) else mask for mask in pred)
        return tuple(pto.vcvt(value, mask, rnd=rounding, part=part,
                              result=physical_type(builtin.si32), role="semantic", **controls)
                     for part in parts for value, mask in zip(src, masks))

    if element == builtin.f16:
        @pattern("pto.vmi.fptosi", N=counts, name=f"{name}_default")
        def default(src: source, pred: predicate) -> result:
            return convert(src, pred, "R", {})

        @pattern("pto.vmi.fptosi", N=counts, name=name,
                 attrs={"rounding": ("R", "A", "F", "C", "Z")})
        def rounded(src: source, pred: predicate, rounding) -> result:
            return convert(src, pred, rounding, {})
    else:
        @pattern("pto.vmi.fptosi", N=counts, name=f"{name}_default",
                 attrs={"saturate": ("SAT", "NOSAT")})
        def default_sat(src: source, pred: predicate, saturate) -> result:
            return convert(src, pred, "R", {"sat": saturate})

        @pattern("pto.vmi.fptosi", N=counts, name=name,
                 attrs={"rounding": ("R", "A", "F", "C", "Z"),
                        "saturate": ("SAT", "NOSAT")})
        def rounded_sat(src: source, pred: predicate, rounding, saturate) -> result:
            return convert(src, pred, rounding, {"sat": saturate})


def _register_narrow_fptoint(pattern, vreg, n, pto, root, element_target,
                             source_layout, result_layout, counts, merge):
    element, target = element_target
    bits = STORAGE_BITS[element]
    result_bits = STORAGE_BITS[target]
    source = vreg[n, element, source_layout]
    predicate = Mask[n, MaskGranularity(bits), source_layout]
    result = vreg[n, target, result_layout]
    name = f"masked_{root}_{element}_{target}_{_slug(source_layout)}_to_{_slug(result_layout)}"

    def convert(src, pred, rounding, saturate):
        mask_type = pto.mask(granularity=MaskGranularity(bits))
        masks = tuple(pto.pbitcast(mask, result=mask_type, role="view")
                      if mask.type != mask_type else mask for mask in pred)
        if not merge:
            return tuple(pto.vcvt(value, mask, part="EVEN", rnd=rounding,
                                  sat=saturate, result=physical_type(target),
                                  role="semantic") for value, mask in zip(src, masks))
        full = getattr(pto, f"pset_b{result_bits}")(
            pattern='PAT_ALL',
                result=pto.mask(granularity=MaskGranularity(result_bits)),
                role="predicateSetup")
        arity = len(src) // 2
        results = []
        for index in range(arity):
            even = pto.vcvt(src[index], masks[index], part="EVEN", rnd=rounding,
                            sat=saturate, result=physical_type(target), role="semantic")
            odd = pto.vcvt(src[index + arity], masks[index + arity], part="ODD",
                           rnd=rounding, sat=saturate,
                           result=physical_type(target), role="semantic")
            results.append(pto.vor(even, odd, full, result=physical_type(target),
                                   role="merge"))
        return tuple(results)

    @pattern(f"pto.vmi.{root}", N=counts, name=f"{name}_default",
             attrs={"saturate": ("SAT", "NOSAT")})
    def default(src: source, pred: predicate, saturate) -> result:
        return convert(src, pred, "R", saturate)

    @pattern(f"pto.vmi.{root}", N=counts, name=name,
             attrs={"rounding": ("R", "A", "F", "C", "Z"),
                    "saturate": ("SAT", "NOSAT")})
    def rounded(src: source, pred: predicate, rounding, saturate) -> result:
        return convert(src, pred, rounding, saturate)


def _register_integer_widen(pattern, vreg, n, pto, root, source_target,
                            layouts, counts, parts, active_slots=None):
    source, target = source_target
    source_layout, result_layout = layouts
    bits = STORAGE_BITS[source]
    result_bits = STORAGE_BITS[target]
    signedness = "si" if root == "extsi" else "ui"
    types_by_width = builtin.signed if signedness == "si" else builtin.unsigned
    source_type = physical_type(types_by_width[bits])
    result_type = physical_type(types_by_width[result_bits])
    mask_type = pto.mask(granularity=MaskGranularity(bits))
    name = f"masked_{root}_{source}_{target}_{_slug(source_layout)}_to_{_slug(result_layout)}"

    @pattern(f"pto.vmi.{root}", N=counts, name=name)
    def extend(src: vreg[n, source, source_layout],
               pred: Mask[n, MaskGranularity(bits), source_layout]
               ) -> vreg[n, target, result_layout]:
        masks = tuple(pto.pbitcast(mask, result=mask_type, role="view")
                      if mask.type != mask_type else mask for mask in pred)
        if active_slots is not None:
            prefix = getattr(pto, f"pset_b{bits}")(
                pattern=f"PAT_VL{active_slots}", result=mask_type, role="predicateSetup")
            full = getattr(pto, f"pset_b{bits}")(
                pattern='PAT_ALL', result=mask_type, role="predicateSetup")
            masks = tuple(pto.pand(mask, prefix, full, result=mask_type,
                                   role="predicateSetup") for mask in masks)
        values = tuple(pto.vbitcast(value, result=source_type, role="view")
                       if value.type != source_type else value for value in src)
        results = []
        for part in parts:
            for value, mask in zip(values, masks):
                converted = pto.vcvt(value, mask, part=part,
                                      result=result_type, role="compute")
                if result_type != physical_type(target):
                    converted = pto.vbitcast(converted, result=physical_type(target),
                                             role="view")
                results.append(converted)
        return tuple(results)


def _register_integer_narrow(pattern, vreg, n, pto, source_target,
                             layouts, counts, parts, saturation, options=None):
    source, target = source_target
    source_layout, result_layout = layouts
    active_slots, adjacent, unsigned_view = options or (None, False, False)
    bits = STORAGE_BITS[source]
    result_bits = STORAGE_BITS[target]
    conversion_source = physical_type(builtin.unsigned[bits] if unsigned_view else source)
    conversion_result = physical_type(builtin.unsigned[result_bits] if unsigned_view else target)
    mask_type = pto.mask(granularity=MaskGranularity(bits))
    name = f"masked_trunci_{source}_{target}_{_slug(source_layout)}_to_{_slug(result_layout)}"

    @pattern("pto.vmi.trunci", N=counts, name=name,
             attrs={"saturate": saturation})
    def narrow(src: vreg[n, source, source_layout],
               pred: Mask[n, MaskGranularity(bits), source_layout], saturate
               ) -> vreg[n, target, result_layout]:
        masks = tuple(pto.pbitcast(mask, result=mask_type, role="view")
                      if mask.type != mask_type else mask for mask in pred)
        values = tuple(pto.vbitcast(value, result=conversion_source, role="view")
                       if value.type != conversion_source else value for value in src)
        if active_slots is not None:
            prefix = getattr(pto, f"pset_b{bits}")(
                pattern=f"PAT_VL{active_slots}", result=mask_type, role="predicateSetup")
            full = getattr(pto, f"pset_b{bits}")(
                pattern='PAT_ALL', result=mask_type, role="predicateSetup")
            masks = tuple(pto.pand(mask, prefix, full, result=mask_type,
                                   role="predicateSetup") for mask in masks)
        merge_mask = None
        if len(parts) > 1:
            merge_mask = getattr(pto, f"pset_b{result_bits}")(
                pattern='PAT_ALL',
                    result=pto.mask(granularity=MaskGranularity(result_bits)),
                    role="predicateSetup")
        arity = len(values) // len(parts)
        results = []
        for index in range(arity):
            partials = []
            for offset, part in enumerate(parts):
                source_index = index * len(parts) + offset if adjacent else offset * arity + index
                partials.append(pto.vcvt(values[source_index], masks[source_index],
                                         part=part, sat=saturate,
                                         result=conversion_result, role="semantic"))
            merged = partials[0]
            for partial in partials[1:]:
                merged = pto.vor(merged, partial, merge_mask,
                                  result=conversion_result, role="merge")
            results.append(merged)
        if unsigned_view:
            return tuple(pto.vbitcast(value, result=physical_type(target), role="view")
                         for value in results)
        return tuple(results)


def _narrow_single(pto, src, pred, rounding, saturate, target, part="EVEN"):
    return tuple(pto.vcvt(value, mask, part=part, rnd=rounding,
                          sat=saturate, result=physical_type(target),
                          role="semantic") for value, mask in zip(src, pred))


def _narrow_pairs(pto, src, pred, rounding, saturate, target,
                  parts=("EVEN", "ODD")):
    # Channels are part-major: output j combines source j and source j+arity.
    arity = len(src) // 2
    result_bits = STORAGE_BITS[target]
    result_mask_type = pto.mask(granularity=MaskGranularity(result_bits))
    full = getattr(pto, f"pset_b{result_bits}")(
        pattern='PAT_ALL', result=result_mask_type, role="predicateSetup")
    results = []
    for index in range(arity):
        even = pto.vcvt(src[index], pred[index], part=parts[0], rnd=rounding,
                        sat=saturate, result=physical_type(target), role="semantic")
        odd = pto.vcvt(src[index + arity], pred[index + arity], part=parts[1],
                       rnd=rounding, sat=saturate,
                       result=physical_type(target), role="semantic")
        results.append(pto.vor(even, odd, full, result=physical_type(target),
                               role="merge"))
    return tuple(results)


def _narrow_quads(pto, src, pred, rounding, saturate, target):
    # One result carrier per four adjacent source carriers; every conversion
    # consumes the predicate belonging to its own source chunk.
    result_bits = STORAGE_BITS[target]
    result_mask_type = pto.mask(granularity=MaskGranularity(result_bits))
    full = getattr(pto, f"pset_b{result_bits}")(
        pattern='PAT_ALL', result=result_mask_type, role="predicateSetup")
    results = []
    for chunk in range(len(src) // 4):
        partials = [
            pto.vcvt(src[chunk * 4 + index], pred[chunk * 4 + index], part=part,
                     rnd=rounding, sat=saturate, result=physical_type(target),
                     role="semantic")
            for index, part in enumerate(("P0", "P1", "P2", "P3"))
        ]
        merged = partials[0]
        for partial in partials[1:]:
            merged = pto.vor(merged, partial, full,
                             result=physical_type(target), role="merge")
        results.append(merged)
    return tuple(results)


def _narrow_fp8_single(pto, src, pred, rounding, saturate, target):
    return _narrow_single(pto, src, pred, rounding, saturate, target,
                          part="P0")


def _narrow_fp8_pairs(pto, src, pred, rounding, saturate, target):
    return _narrow_pairs(pto, src, pred, rounding, saturate, target,
                         parts=("P0", "P2"))


def _narrow_group(pto, src, pred, rounding, saturate, slots, target, part):
    prefix = pto.pset_b32(pattern=f"PAT_VL{slots}",
        result=pto.mask(granularity=MaskGranularity.B32),
                          role="predicateSetup")
    full = pto.pset_b32(pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity.B32),
                        role="predicateSetup")
    masks = tuple(pto.pand(mask, prefix, full, result=pto.mask(granularity=MaskGranularity.B32),
                           role="predicateSetup") for mask in pred)
    return _narrow_single(pto, src, masks, rounding, saturate, target,
                          part=part)


def _register_narrow_float(pattern, vreg, n, pto, target, source_layout,
                           result_layout, counts, emit, roundings=("R", "A", "Z")):
    source = vreg[n, builtin.f32, source_layout]
    predicate = Mask[n, MaskGranularity.B32, source_layout]
    result = vreg[n, target, result_layout]
    name = (f"masked_truncf_f32_{_slug(target)}_"
            f"{_slug(source_layout)}_to_{_slug(result_layout)}")

    @pattern("pto.vmi.truncf", N=counts, name=f"{name}_default",
             attrs={"saturate": ("SAT", "NOSAT")})
    def default(src: source, pred: predicate, saturate) -> result:
        return emit(pto, src, pred, "R", saturate, target)

    @pattern("pto.vmi.truncf", N=counts, name=name,
             attrs={"rounding": roundings,
                    "saturate": ("SAT", "NOSAT")})
    def rounded(src: source, pred: predicate, rounding, saturate) -> result:
        return emit(pto, src, pred, rounding, saturate, target)


def _register_narrow_group(pattern, vreg, n, pto, target, groups, slots,
                           roundings=("R", "A", "Z")):
    source_layout = layout_types.group(groups, slots=slots)
    result_bits = STORAGE_BITS[target]
    stride = 32 // result_bits
    part = "P0" if result_bits == 8 else "EVEN"
    result_layout = (source_layout if slots == 1
                     else source_layout.with_stride(stride))

    def emit(pto, src, pred, rounding, saturate, target):
        return _narrow_group(pto, src, pred, rounding, saturate, slots, target,
                             part)

    _register_narrow_float(pattern, vreg, n, pto, target, source_layout,
                           result_layout, (groups,), emit, roundings=roundings)


def _register_direct_rows(pattern, vreg, n, pto):
    # The mask granularity equals the logical source width; strided carriers
    # are viewed at that width before conversion, exactly as in native lowering.
    elements = ((builtin.f16, builtin.f32), (builtin.bf16, builtin.f32)) + tuple(
        (element, builtin.f32) for element in FP8 + (pto.hif8,)
    ) + ((pto.f4E1M2x2, pto.bf16x2),
         (pto.f4E2M1x2, pto.bf16x2))
    for source, target in elements:
        bits = STORAGE_BITS[source]
        stride = 32 // bits
        first = "EVEN" if bits == 16 else "P0"
        rows = [(C.with_stride(stride), C, COUNTS, (first,))]
        if bits == 16:
            rows += [(C, D2, COUNTS[1:], ("EVEN", "ODD")),
                     (D2, D4, COUNTS[2:], ("EVEN", "ODD"))]
        else:
            rows += [(C, D4, COUNTS[2:], ("P0", "P1", "P2", "P3")),
                     (C.with_stride(2), D2, COUNTS[1:], ("P0", "P2"))]
        if source in (builtin.f16, builtin.bf16) + FP8:
            rows += [(layout.with_stride(stride), layout, counts, (first,))
                     for layout, counts in ((D2, COUNTS[1:]), (D4, COUNTS[2:]))]
        for groups in (1, 2, 4, 8):
            compact = layout_types.group(groups, slots=1)
            packet = layout_types.group(groups, slots=8)
            rows += [(compact, compact, (groups,), (first,)),
                     (packet.with_stride(stride), packet, (groups,), (first,))]
        for source_layout, result_layout, counts, parts in rows:
            _register_direct(pattern, vreg, n, pto, (source, target),
                             source_layout, result_layout, counts, parts)


def _register_float_rows(pattern, vreg, n, pto):
    for layout in (C, D2, D4):
        for stride in (1, 2):
            spelling = layout if stride == 1 else layout.with_stride(2)
            for count in COUNTS:
                _register_pair(pattern, vreg, n, pto, spelling, count)
    for groups in (2, 4, 8):
        _register_pair(pattern, vreg, n, pto,
                       layout_types.group(groups, slots=8), groups)

    for layout in (C, D2, D4, layout_types.block_deinterleaved(2),
                   layout_types.block_deinterleaved(4)):
        _register_same_width_sitofp(pattern, vreg, n, pto, layout, COUNTS)
    for groups in (1, 2, 4, 8):
        for slots in (None, 1, 8):
            _register_same_width_sitofp(
                pattern, vreg, n, pto, layout_types.group(groups, slots=slots), (groups,))

    for target in (builtin.f16, builtin.bf16):
        for layout in (C, D2, D4):
            _register_narrow_float(pattern, vreg, n, pto, target, layout,
                                   layout.with_stride(2), COUNTS, _narrow_single)
        for source_layout, result_layout, counts in (
                (D2, C, COUNTS[1:]), (D4, D2, COUNTS[2:])):
            _register_narrow_float(pattern, vreg, n, pto, target, source_layout,
                                   result_layout, counts, _narrow_pairs)
        for groups in (1, 2, 4, 8):
            for slots in (1, 8):
                _register_narrow_group(pattern, vreg, n, pto, target, groups, slots)

    for target in FP8:
        roundings = ("R", "A", "H", "Z")
        _register_narrow_float(pattern, vreg, n, pto, target, C,
                               C.with_stride(4), COUNTS, _narrow_fp8_single,
                               roundings=roundings)
        _register_narrow_float(pattern, vreg, n, pto, target, D2,
                               C.with_stride(2), COUNTS[1:], _narrow_fp8_pairs,
                               roundings=roundings)
        _register_narrow_float(pattern, vreg, n, pto, target, D4,
                               C, COUNTS[2:], _narrow_quads,
                               roundings=roundings)
        for groups in (1, 2, 4, 8):
            for slots in (1, 8):
                _register_narrow_group(pattern, vreg, n, pto, target, groups,
                                       slots, roundings=roundings)


def _register_same_width_rows(pattern, vreg, n, pto):
    # Same-width conversions preserve each chunk and its authored predicate.
    # Mask carriers can represent b16 at stride 2, but not b32 at stride 2.
    for bits in (16, 32):
        for layout in (C, D2, D4, layout_types.block_deinterleaved(2),
                       layout_types.block_deinterleaved(4)):
            _register_same_width_fptosi(pattern, vreg, n, pto, bits,
                                        layout, COUNTS)
        if bits == 16:
            for layout in (C, D2, D4):
                _register_same_width_fptosi(
                    pattern, vreg, n, pto, bits,
                    layout.with_stride(2), COUNTS)
        for groups in (1, 2, 4, 8):
            for slots in (None, 1, 8):
                _register_same_width_group_row(pattern, vreg, n, pto,
                                               bits, groups, slots)


def _register_same_width_group_row(pattern, vreg, n, pto, bits, groups, slots):
    layout = layout_types.group(groups, slots=slots)
    _register_same_width_fptosi(pattern, vreg, n, pto, bits, layout, (groups,))
    if bits == 16:
        _register_same_width_group_stride(pattern, vreg, n, pto, bits, layout, groups)


def _register_same_width_group_stride(pattern, vreg, n, pto, bits, layout, groups):
    _register_same_width_fptosi(
        pattern, vreg, n, pto, bits,
        layout.with_stride(2), (groups,))


def _register_float_integer_rows(pattern, vreg, n, pto):
    for element in (builtin.f16, builtin.bf16):
        for source_layout, result_layout, counts, parts in (
                (C.with_stride(2), C, COUNTS, ("EVEN",)),
                (C, D2, COUNTS[1:], ("EVEN", "ODD")),
                (D2, D4, COUNTS[2:], ("EVEN", "ODD"))):
            _register_widen_fptosi(pattern, vreg, n, pto, element,
                                   source_layout, result_layout, counts, parts)
        for groups in (1, 2, 4, 8):
            compact = layout_types.group(groups, slots=1)
            packet = layout_types.group(groups, slots=8)
            _register_widen_fptosi(pattern, vreg, n, pto, element,
                                   compact, compact, (groups,), ("EVEN",))
            _register_widen_fptosi(pattern, vreg, n, pto, element,
                                   packet.with_stride(2), packet,
                                   (groups,), ("EVEN",))

    for root, element, target in (("fptosi", builtin.f32, builtin.si16),
                                  ("fptosi", builtin.f16, builtin.si8),
                                  ("fptoui", builtin.f16, builtin.ui8),
                                  ("fptoui", builtin.f16, builtin.i8)):
        for source_layout, result_layout, counts, merge in (
                (C, C.with_stride(2), COUNTS, False),
                (D2, C, COUNTS[1:], True),
                (D4, D2, COUNTS[2:], True)):
            _register_narrow_fptoint(pattern, vreg, n, pto, root, (element, target),
                                     source_layout, result_layout, counts, merge)
        for groups in (1, 2, 4, 8):
            compact = layout_types.group(groups, slots=1)
            packet = layout_types.group(groups, slots=8)
            _register_narrow_fptoint(pattern, vreg, n, pto, root, (element, target),
                                     compact, compact, (groups,), False)
            _register_narrow_fptoint(pattern, vreg, n, pto, root, (element, target),
                                     packet, packet.with_stride(2),
                                     (groups,), False)


def _register_integer_widen_rows(pattern, vreg, n, pto):
    for source_bits, result_bits in ((8, 16), (8, 32), (16, 32)):
        ratio = result_bits // source_bits
        first = "EVEN" if ratio == 2 else "P0"
        rows = [(C.with_stride(ratio), C, COUNTS, (first,))]
        if ratio == 2:
            rows += [(C, D2, COUNTS[1:], ("EVEN", "ODD")),
                     (D2, D4, COUNTS[2:], ("EVEN", "ODD"))]
        else:
            rows += [(C, D4, COUNTS[2:], ("P0", "P1", "P2", "P3")),
                     (C.with_stride(2), D2, COUNTS[1:], ("P0", "P2"))]
        spellings = [("extsi", builtin.signed, builtin.signed)] + [
            ("extui", src, dst) for src in (builtin.unsigned, builtin.signless)
            for dst in (builtin.unsigned, builtin.signless)]
        for root, src_type, dst_type in spellings:
            source, target = src_type[source_bits], dst_type[result_bits]
            for source_layout, result_layout, counts, parts in rows:
                _register_integer_widen(pattern, vreg, n, pto, root, (source, target),
                                         (source_layout, result_layout), counts, parts)
            for groups in (1, 2, 4, 8):
                compact = layout_types.group(groups, slots=1)
                packet = layout_types.group(groups, slots=8)
                _register_integer_widen(pattern, vreg, n, pto, root, (source, target),
                                         (compact, compact), (groups,), (first,), 1)
                _register_integer_widen(
                    pattern, vreg, n, pto, root, (source, target),
                    (packet.with_stride(ratio), packet), (groups,),
                    (first,), 8 * ratio)

    # Native signedness pairs and the signed NOSAT byte-view route are
    # distinct contracts. Forwarding NOSAT routes cannot carry a mask.


def _register_integer_narrow_rows(pattern, vreg, n, pto):
    for source_bits, result_bits in ((16, 8), (32, 8), (32, 16)):
        ratio = source_bits // result_bits
        parts = ("EVEN", "ODD") if ratio == 2 else ("P0", "P1", "P2", "P3")
        spellings = [(builtin.signed, builtin.signed, ("NOSAT",), True)] if result_bits == 8 else []
        if result_bits == 8:
            spellings += [(prefix, builtin.unsigned, ("SAT", "NOSAT"), False)
                          for prefix in (builtin.signed, builtin.unsigned, builtin.signless)]
        else:
            spellings += [(src, dst, ("SAT", "NOSAT"), False)
                          for src in (builtin.signed, builtin.unsigned, builtin.signless)
                            for dst in (builtin.signed, builtin.unsigned, builtin.signless)]
        for src_type, dst_type, saturation, alias in spellings:
            source, target = src_type[source_bits], dst_type[result_bits]
            rows = [(D2, C, COUNTS[1:], parts, False),
                    (D4, D2, COUNTS[2:], parts, True)] if ratio == 2 else [
                        (D4, C, COUNTS[2:], parts, False),
                        (D2, C.with_stride(2), COUNTS[1:], ("P0", "P2"), False)]
            for src_layout, dst_layout, counts, selectors, adjacent in rows:
                _register_integer_narrow(
                    pattern, vreg, n, pto, (source, target), (src_layout, dst_layout),
                    counts, selectors, saturation, options=(None, adjacent, alias))
            if alias:
                continue
            _register_integer_narrow(pattern, vreg, n, pto, (source, target),
                                      (C, C.with_stride(ratio)), COUNTS,
                                      (parts[0],), ("SAT",))
            group_saturation = ("SAT",) if result_bits == 8 else saturation
            for groups in (1, 2, 4, 8):
                _register_integer_narrow_group_row(
                    pattern, vreg, n, pto, (source, target), groups, parts[0],
                    ratio, group_saturation, source_bits)


def _register_integer_narrow_group_row(pattern, vreg, n, pto, source_target,
                                       groups, part, ratio, saturation, source_bits):
    source, target = source_target
    compact = layout_types.group(groups, slots=1)
    packet = layout_types.group(groups, slots=8)
    _register_integer_narrow(pattern, vreg, n, pto, (source, target),
                              (compact, compact), (groups,), (part,), saturation,
                              options=(1, False, False))
    _register_integer_narrow(
        pattern, vreg, n, pto, (source, target),
        (packet, packet.with_stride(ratio)), (groups,),
        (part,), saturation, options=(8, False, False))
    if source_bits == 16:
        _register_integer_narrow_group_stride(
            pattern, vreg, n, pto, source, target, packet, groups)


def _register_integer_narrow_group_stride(pattern, vreg, n, pto,
                                          source, target, packet, groups):
    _register_integer_narrow(
        pattern, vreg, n, pto, (source, target),
        (packet.with_stride(2), packet.with_stride(4)),
        (groups,), ("EVEN",), ("SAT",), options=(16, False, False))


def register(pattern, pto):
    _register_direct_rows(pattern, VReg, N, pto)
    _register_float_rows(pattern, VReg, N, pto)
    _register_same_width_rows(pattern, VReg, N, pto)
    _register_float_integer_rows(pattern, VReg, N, pto)
    _register_integer_widen_rows(pattern, VReg, N, pto)
    _register_integer_narrow_rows(pattern, VReg, N, pto)
