# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Explicit vintlv/vdintlv graphs for the complete interleave layout contract.

These roots permute whole lanes and preserve the element type. They differ from
the width-changing vzip/vunzip roots. The old C++ relation table had five rows
per root: a single dense carrier, a single wider strided carrier, and register
forwarding across C/D2/D4. This module reproduces that executable domain
exactly for the current verifier (8/16/32-bit storage elements and lane counts
1/2/4/8/64/128/256); the old 64-bit rows are unreachable because
``VMIVRegType::verify`` rejects 64-bit predicate-maskable elements. Dense
lane-stride rows exist only while ``element_bits * lane_stride <= 32`` and the
payload stays in one physical carrier, which is the old row's
``maxPhysicalParts = 1`` predicate.

Result predication is explicit: the input-layout mask is reordered to the output
layout, then each result selects its bits or zero. As on mainline, statically
all-active logical masks skip this selection; partial and dynamic masks retain
it. Production registration enables both layout and lowering; the catalog is the
only relation, cost and lowering source, so a missing signature fails instead
of falling back to the removed C++ tables.
"""
from vmipat_framework import VReg
from vmipat_framework import Mask

from framework.model.spec_types import MaskGranularity, NumericAttr, builtin
from definitions.representations.type_expansion import PHYSICAL_VREG_BITS

from framework.model.spec_layouts import layouts as layout_types
from definitions.patterns.iota import _constant
from definitions.representations.type_expansion import LEGAL_ELEMENT_COUNTS, STORAGE_BITS, physical_type
from vmipat_framework import AllActiveMask, NotProvenAllActiveMask, ODSOps


def _slug(element):
    return str(element).removeprefix("!pto.").replace(".", "_")


def _select_zero(outputs, masks, bits, pto):
    results = []
    for index, output in enumerate(outputs):
        element = output.type.element
        scalar_type = element
        carrier = output.type
        if scalar_type.kind == "float":
            arith = ODSOps(pto.graph, pto.schemas, "arith")
            scalar = arith.constant(value=NumericAttr(0.0, scalar_type),
                                    result=scalar_type, role="scalar")
        else:
            scalar = _constant(pto, scalar_type, 0)
        full = getattr(pto, f"pset_b{bits}")(
            pattern='PAT_ALL',
                result=pto.mask(granularity=MaskGranularity(bits)),
                role="predicateSetup")
        zero = pto.vdup(scalar, full, result=carrier, role="semantic")
        value = output if output.type == carrier else pto.vbitcast(output, result=carrier, role="view")
        selected = pto.vsel(value, zero, masks[index % len(masks)], result=carrier, role="semantic")
        results.append(selected if output.type == carrier else
                       pto.vbitcast(selected, result=output.type, role="view"))
    return tuple(results)


def _split_mask(active, factor, bits, pto):
    split = {8: pto.pdintlv_b8, 16: pto.pdintlv_b16, 32: pto.pdintlv_b32}[bits]
    chunks = len(active) // factor
    lows, highs = [], []
    for group in range(factor):
        for index in range(0, chunks, 2):
            left, right = active[group * chunks + index:group * chunks + index + 2]
            low, high = split(left, right, low=left.type, high=right.type, role="deinterleave")
            lows.append(low)
            highs.append(high)
    return tuple(lows + highs)


def _merge_mask(active, factor, bits, pto):
    merge = {8: pto.pintlv_b8, 16: pto.pintlv_b16, 32: pto.pintlv_b32}[bits]
    chunks = len(active) // (factor * 2)
    results = []
    for group in range(factor):
        for index in range(chunks):
            left = active[group * chunks + index]
            right = active[(group + factor) * chunks + index]
            low, high = merge(left, right, low=left.type, high=right.type, role="interleave")
            results.extend((low, high))
    return tuple(results)


def _convert_mask(active, source_factor, result_factor, bits, pto):
    """Follow native mask conversion through contiguous for every relation."""
    factor = source_factor
    while factor > 1:
        factor //= 2
        active = _merge_mask(active, factor, bits, pto)
    factor = 1
    while factor < result_factor:
        active = _split_mask(active, factor, bits, pto)
        factor *= 2
    return active


def _prefix(pto, bits, count):
    mask_type = pto.mask(granularity=MaskGranularity(bits))
    if count in (0, 1, 2, 3, 4, 8, 16, 32, 64, 128, 256):
        token = 'PAT_ALLF' if count == 0 else f"PAT_VL{count}"
        if count == PHYSICAL_VREG_BITS // bits:
            token = 'PAT_ALL'
        return getattr(pto, f"pset_b{bits}")(
            pattern=token, result=mask_type, role="predicateSetup")
    scalar = _constant(pto, builtin.i32, count)
    return getattr(pto, f"plt_b{bits}")(
        scalar, mask=mask_type, scalar_out=builtin.i32, role="predicateSetup")[0]


def _short_interleave(pto, low, high, ramp, full, bits, count):
    carrier = ramp.type
    offset = _constant(pto, builtin.signless[bits], count)
    wrap = _constant(pto, builtin.signless[bits], PHYSICAL_VREG_BITS // bits - 1)
    prefix = _prefix(pto, bits, PHYSICAL_VREG_BITS // bits - count)
    index = pto.vadds(ramp, offset, full, result=carrier, role="semantic")
    limit = pto.vdup(wrap, full, result=carrier, role="semantic")
    index = pto.vand(index, limit, full, result=carrier, role="semantic")
    first = pto.vselr(low, index, result=carrier, role="semantic")
    second = pto.vselr(high, index, result=carrier, role="semantic")
    return low, pto.vsel(first, second, prefix, result=carrier, role="semantic")


def _short_results(pto, low, high, bits, count, deinterleave):
    """Match native short contiguous repacking, before output predication."""
    original = low.type
    carrier = physical_type(builtin.signless[bits])
    if original != carrier:
        low = pto.vbitcast(low, result=carrier, role="view")
        high = pto.vbitcast(high, result=carrier, role="view")
    full = getattr(pto, f"pset_b{bits}")(
        pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity(bits)), role="predicateSetup")
    zero = _constant(pto, builtin.signless[bits], 0)
    ramp = pto.vci(zero, result=carrier, role="semantic")
    if deinterleave:
        offset = _constant(pto, builtin.signless[bits], (PHYSICAL_VREG_BITS // bits - count) // 2)
        prefix = _prefix(pto, bits, count // 2)
        shifted = pto.vadds(ramp, offset, full, result=carrier, role="semantic")
        index = pto.vsel(ramp, shifted, prefix, result=carrier, role="semantic")
        low = pto.vselr(low, index, result=carrier, role="semantic")
        high = pto.vselr(high, index, result=carrier, role="semantic")
    else:
        low, high = _short_interleave(pto, low, high, ramp, full, bits, count)
    if original != carrier:
        low = pto.vbitcast(low, result=original, role="view")
        high = pto.vbitcast(high, result=original, role="view")
    return low, high


def _register_dense(pattern, vreg, mask_type, pto, element, count, stride, all_active=False):
    bits = STORAGE_BITS[element]
    layout = (layout_types.contiguous().with_stride(stride) if stride != 1 else layout_types.contiguous())
    vector = vreg[count, element, layout]
    mask = mask_type[count, MaskGranularity(bits), layout]
    carrier = physical_type(element if stride == 1 else builtin.unsigned[bits * stride])
    suffix = f"{_slug(element)}_ls{stride}" + ("_all_active" if all_active else "")
    conditions = {"mask": AllActiveMask() if all_active else NotProvenAllActiveMask()}

    @pattern("pto.vmi.vintlv", N=(count,), name=f"vintlv_{suffix}", where=conditions)
    def interleave(lhs: vector, rhs: vector, active: mask) -> (vector, vector):
        left, right = lhs[0], rhs[0]
        if stride != 1:
            left = pto.vbitcast(left, result=carrier, role="view")
            right = pto.vbitcast(right, result=carrier, role="view")
        low, high = pto.vintlv(left, right, low=carrier, high=carrier, role="interleave")
        if stride == 1 and count * bits < PHYSICAL_VREG_BITS:
            low, high = _short_results(pto, low, high, bits, count, False)
        if not all_active:
            low, high = _select_zero((low, high), active, bits * stride, pto)
        if stride != 1:
            low = pto.vbitcast(low, result=lhs[0].type, role="view")
            high = pto.vbitcast(high, result=rhs[0].type, role="view")
        return low, high

    @pattern("pto.vmi.vdintlv", N=(count,), name=f"vdintlv_{suffix}", where=conditions)
    def deinterleave(lhs: vector, rhs: vector, active: mask) -> (vector, vector):
        left, right = lhs[0], rhs[0]
        if stride != 1:
            left = pto.vbitcast(left, result=carrier, role="view")
            right = pto.vbitcast(right, result=carrier, role="view")
        low, high = pto.vdintlv(left, right, low=carrier, high=carrier, role="deinterleave")
        if stride == 1 and count * bits < PHYSICAL_VREG_BITS:
            low, high = _short_results(pto, low, high, bits, count, True)
        if not all_active:
            low, high = _select_zero((low, high), active, bits * stride, pto)
        if stride != 1:
            low = pto.vbitcast(low, result=lhs[0].type, role="view")
            high = pto.vbitcast(high, result=rhs[0].type, role="view")
        return low, high


def _register_forwarding(pattern, vreg, mask_type, pto, element, count, factor, all_active=False):
    source_layout = layout_types.contiguous() if factor == 1 else layout_types.deinterleaved(factor)
    result_layout = layout_types.deinterleaved(factor * 2)
    source = vreg[count, element, source_layout]
    result = vreg[count, element, result_layout]
    source_mask = mask_type[count, MaskGranularity(STORAGE_BITS[element]), source_layout]
    result_mask = mask_type[count, MaskGranularity(STORAGE_BITS[element]), result_layout]
    suffix = f"{_slug(element)}_d{factor}_d{factor * 2}" + ("_all_active" if all_active else "")
    conditions = {"mask": AllActiveMask() if all_active else NotProvenAllActiveMask()}

    @pattern("pto.vmi.vintlv", N=(count,), name=f"vintlv_{suffix}", where=conditions)
    def interleave(lhs: source, rhs: source, active: source_mask) -> (result, result):
        chunks = len(lhs) // factor
        half = chunks // 2
        outputs = []
        for side in (0, half):
            for group in range(factor):
                start = group * chunks + side
                outputs.extend(lhs[start:start + half])
                outputs.extend(rhs[start:start + half])
        if all_active:
            return tuple(outputs)
        predicates = (_convert_mask(active, factor, factor * 2, STORAGE_BITS[element], pto) +
                      _convert_mask(active, factor, factor * 2, STORAGE_BITS[element], pto))
        return _select_zero(outputs, predicates, STORAGE_BITS[element], pto)

    @pattern("pto.vmi.vdintlv", N=(count,), name=f"vdintlv_{suffix}", where=conditions)
    def deinterleave(lhs: result, rhs: result, active: result_mask) -> (source, source):
        chunks = len(lhs) // (factor * 2)
        outputs = []
        for side in (0, 1):
            for group in range(factor):
                start = (2 * group + side) * chunks
                outputs.extend(lhs[start:start + chunks])
                outputs.extend(rhs[start:start + chunks])
        if all_active:
            return tuple(outputs)
        predicates = (_convert_mask(active, factor * 2, factor, STORAGE_BITS[element], pto) +
                      _convert_mask(active, factor * 2, factor, STORAGE_BITS[element], pto))
        return _select_zero(outputs, predicates, STORAGE_BITS[element], pto)


def register(pattern, pto):
    """Expand accepted relations without adding implicit layout conversions."""
    for all_active in (False, True):
        _register_mask_mode(pattern, VReg, Mask, pto, all_active)


def _register_mask_mode(pattern, vreg, mask_type, pto, all_active):
    for element, bits in STORAGE_BITS.items():
        # Native predication constructs vdup in the result element type.
        # f8/custom/tf32 have no executable zero-vector contract there.
        zero_supported = element in (builtin.f16, builtin.bf16, builtin.f32) or element.kind == "integer"
        if not all_active and not zero_supported:
            continue
        lanes = PHYSICAL_VREG_BITS // bits
        _register_element_modes(pattern, vreg, mask_type, pto, element, bits, lanes, all_active)


def _register_element_modes(pattern, vreg, mask_type, pto, element, bits, lanes, all_active):
    for count in sorted(LEGAL_ELEMENT_COUNTS):
        # Native identity mask conversion requires the physical predicate
        # type to match the payload; widened lane-stride masks do not.
        for stride in ((1, 2, 4) if all_active else (1,)):
            if bits * stride <= 32 and count * stride <= lanes:
                _register_dense(pattern, vreg, mask_type, pto, element, count, stride, all_active)
        if count // lanes in (2, 4) and count % lanes == 0:
            _register_forwarding(pattern, vreg, mask_type, pto, element, count, 1, all_active)
        if count == 4 * lanes:
            _register_forwarding(pattern, vreg, mask_type, pto, element, count, 2, all_active)
