# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Direct integer vcvt: preserve both signednesses through physical conversion.

The seven widening pairs and twelve narrowing pairs follow IntegerVcvtContract.
Layouts are explicit recipes; no legacy-root alias may change a native type pair.
"""
from vmipat_framework import VReg
from vmipat_framework import N

from framework.model.spec_types import MaskGranularity, NumericAttr, builtin

from framework.model.spec_layouts import layouts as layout_types
from vmipat_framework import Mask
from definitions.representations.type_expansion import physical_type, STORAGE_BITS

COUNTS = (1, 2, 4, 8, 64, 128, 256)
C = layout_types.contiguous()
D2 = layout_types.deinterleaved(2)
D4 = layout_types.deinterleaved(4)
WIDEN = (
    (builtin.ui8, builtin.ui16),
    (builtin.si8, builtin.si16),
    (builtin.ui8, builtin.ui32),
    (builtin.si8, builtin.si32),
    (builtin.ui16, builtin.ui32),
    (builtin.si16, builtin.ui32),
    (builtin.si16, builtin.si32),
)
NARROW = tuple(
    (src, dst) for src in (builtin.ui16, builtin.si16) for dst in (builtin.ui8, builtin.si8)
) + tuple(
    (src, dst)
    for src in (builtin.ui32, builtin.si32)
    for dst in (builtin.ui16, builtin.si16, builtin.ui8, builtin.si8)
)


def spellings(element):
    return (element, element.with_signedness("signless")) if element.signedness == "unsigned" else (element,)


def layouts(source_bits, result_bits):
    widening = source_bits < result_bits
    ratio = max(source_bits, result_bits) // min(source_bits, result_bits)
    parts = ("EVEN", "ODD") if ratio == 2 else ("P0", "P1", "P2", "P3")
    rows = [(C.with_stride(ratio), C, COUNTS, parts[:1], None)]
    if ratio == 2:
        rows += [(C, D2, COUNTS[1:], parts, None), (D2, D4, COUNTS[2:], parts, None)]
    else:
        rows += [(C, D4, COUNTS[2:], parts, None),
                 (C.with_stride(2), D2, COUNTS[1:], ("P0", "P2"), None)]
    for groups in (1, 2, 4, 8):
        compact = layout_types.group(groups, slots=1)
        packet = layout_types.group(groups, slots=8)
        rows += [(compact, compact, (groups,), parts[:1], 1),
                 (packet.with_stride(ratio), packet, (groups,), parts[:1], 8)]
    for narrow, wide, counts, selectors, active in rows:
        if widening:
            yield narrow, wide, counts, selectors, None if active is None else (1 if active == 1 else active * ratio)
        else:
            yield wide, narrow, counts, selectors, active


def register_case(pattern, vreg, n, pto, source, target, row, masked, saturation,
                  root="pto.vmi.vcvt"):
    source_layout, result_layout, counts, selectors, active = row
    bits, result_bits = STORAGE_BITS[source], STORAGE_BITS[target]
    widening = bits < result_bits
    # Narrowing keeps the physical signedness, including signless carriers,
    # as the native TruncI lowering does; widening chooses an extension kind.
    native_source = (source if not widening or source.signedness in ("signed", "unsigned")
                     else source.with_signedness("unsigned"))
    native_target = (target if not widening or target.signedness in ("signed", "unsigned")
                     else target.with_signedness("unsigned"))
    alias = native_target == builtin.si8
    if alias:
        native_source, native_target = builtin.unsigned[bits], builtin.ui8
    source_type, result_type = physical_type(native_source), physical_type(native_target)
    mask_type = pto.mask(granularity=MaskGranularity(bits))
    source_spec = vreg[n, source, source_layout]
    result_spec = vreg[n, target, result_layout]
    attributes = {} if widening else {"saturate": saturation}
    # Dense NOSAT and group byte views preserve the source carrier. Its
    # predicate must clear inactive lanes before the view is forwarded.
    forwarding = (not widening and saturation == "NOSAT" and len(selectors) == 1
                  and (source_layout == C or result_bits == 8))

    def prepare_masks(src, pred):
        """Build the source predicate and optional active-lane prefix."""
        need_full = ((masked and (forwarding or active is not None)) or
                     (not masked and not forwarding and active is None))
        full = getattr(pto, f"pset_b{bits}")(
            pattern='PAT_ALL', result=mask_type, role="predicateSetup") if need_full else None
        masks = tuple(pto.pbitcast(value, result=mask_type, role="view")
                      if value.type != mask_type else value for value in pred) if masked else (full,) * len(src)
        if active is not None and not forwarding:
            prefix = getattr(pto, f"pset_b{bits}")(
                pattern=f"PAT_VL{active}", result=mask_type, role="predicateSetup")
            masks = tuple(pto.pand(value, prefix, full, result=mask_type,
                                   role="predicateSetup") for value in masks) if masked else (prefix,) * len(src)
        return full, masks

    def emit(src, pred):
        full, masks = prepare_masks(src, pred)
        if forwarding:
            values = src
            if masked:
                scalar = pto.constant(
                    value=NumericAttr(0, builtin.signless[bits]), result=builtin.signless[bits], role="scalar")
                zero = pto.vdup(scalar, full, result=physical_type(source), role="semantic")
                values = tuple(pto.vsel(value, zero, mask, result=value.type,
                                        role="semantic") for value, mask in zip(src, masks))
            return tuple(pto.vbitcast(value, result=physical_type(target), role="view") for value in values)
        values = tuple(pto.vbitcast(value, result=source_type, role="view")
                       if value.type != source_type else value for value in src)
        attrs = {} if widening else {"sat": saturation}
        if widening:
            results = tuple(pto.vcvt(value, mask, part=part, result=result_type,
                                     role="compute", **attrs)
                            for part in selectors for value, mask in zip(values, masks))
        else:
            arity = len(values) // len(selectors)
            results = []
            merge = getattr(pto, f"pset_b{result_bits}")(
                pattern='PAT_ALL',
                    result=pto.mask(granularity=MaskGranularity(result_bits)),
                    role="predicateSetup"
            ) if len(selectors) > 1 else None
            for index in range(arity):
                indices = [j * arity + index for j in range(len(selectors))]
                partials = [pto.vcvt(values[i], masks[i], part=part,
                                     result=result_type, role="semantic", **attrs)
                            for i, part in zip(indices, selectors)]
                value = partials[0]
                for partial in partials[1:]:
                    value = pto.vor(value, partial, merge, result=result_type, role="merge")
                results.append(value)
        return tuple(pto.vbitcast(value, result=physical_type(target), role="view")
                     if value.type != physical_type(target) else value for value in results)

    name = f"{root.rsplit('.', 1)[-1]}_{source}_{target}_{source_layout}_{result_layout}_{masked}_{saturation}"
    name = name.replace(" = ", "_").replace(", ", "_")
    if masked:
        @pattern(root, N=counts, attrs=attributes, name=name)
        def predicated(src: source_spec, pred: Mask[n, MaskGranularity(bits), source_layout]) -> result_spec:
            return emit(src, pred)
    else:
        @pattern(root, N=counts, attrs=attributes, name=name)
        def unpredicated(src: source_spec) -> result_spec:
            return emit(src, ())


def register(pattern, pto):
    for native_source, native_target in WIDEN + NARROW:
        for source in spellings(native_source):
            for target in spellings(native_target):
                _register_type_pair(pattern, VReg, N, pto, source, target)


def _register_type_pair(pattern, vreg, n, pto, source, target):
    widening = STORAGE_BITS[source] < STORAGE_BITS[target]
    modes = (None,) if widening else (("NOSAT",) if target in (builtin.si8, builtin.i8) else ("SAT", "NOSAT"))
    for row in layouts(STORAGE_BITS[source], STORAGE_BITS[target]):
        for masked in (False, True):
            for saturation in modes:
                _register_mode(pattern, vreg, n, pto, source, target, row, masked, saturation)


def _register_mode(pattern, vreg, n, pto, source, target, row, masked, saturation):
    register_case(pattern, vreg, n, pto, source, target, row, masked, saturation)
    extra_trunci = masked and saturation == "NOSAT" and len(row[3]) == 1
    if extra_trunci and (row[0] == C or STORAGE_BITS[target] == 8):
        register_case(pattern, vreg, n, pto, source, target, row,
                      masked, saturation, root="pto.vmi.trunci")
