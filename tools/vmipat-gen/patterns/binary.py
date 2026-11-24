# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Binary VMI patterns.

Each root has explicit legal cases and adjacent unmasked/masked physical data
flows. Register cases in catalog order to keep generated output stable.
"""

from arity_contract import physical_arity, physical_parts_mask
from vmipat_framework import carrier_compute_role

from patterns.broadcast import compact_group_layouts
from patterns.predicate_alignment import align
from patterns.vdiv_compensated import compensated_divide
from patterns.vdiv_ieee754 import ieee754_divide
from vmipat_framework import AttrLiteral, EnumAttributeEquals


LEGAL_COUNTS = (1, 2, 4, 8, 64, 128, 256)
ALL_TYPES = (
    ("i8", 8), ("si8", 8), ("ui8", 8),
    ("i16", 16), ("si16", 16), ("ui16", 16),
    ("i32", 32), ("si32", 32), ("ui32", 32),
    ("f16", 16), ("bf16", 16), ("f32", 32),
)
WIDE_TYPES = tuple(item for item in ALL_TYPES if item[1] >= 16)
FLOAT_DIV_TYPES = (("f16", 16), ("f32", 32))
COMPACT_GROUP_LAYOUTS = tuple(
    (layout, (groups,))
    for groups in (1, 2, 4, 8)
    for layout, _ in compact_group_layouts(groups)
)
COMMON_LAYOUTS = (
    *((layout, LEGAL_COUNTS) for layout in (
        "contiguous", "deinterleaved = 2", "deinterleaved = 4",
        "block_deinterleaved = 2", "block_deinterleaved = 4")),
    *((f"{layout}, lane_stride = {stride}", LEGAL_COUNTS)
      for layout in ("contiguous", "deinterleaved = 2", "deinterleaved = 4")
      for stride in (2, 4)),
    *((f"num_groups = {groups}, slots = {slots}" +
       (f", lane_stride = {stride}" if stride != 1 else ""), (groups,))
      for groups in (1, 2, 4, 8) for slots in (1, 8) for stride in (1, 2, 4)),
    *COMPACT_GROUP_LAYOUTS,
)


def _layout_slug(layout):
    return (layout.replace(" = ", "_")
                  .replace(", ", "_")
                  .replace(",", "_")
                  .replace(" ", ""))


def _mask_counts(element_bits, layout, counts):
    """Keep counts whose data and predicate have the same physical arity."""
    result = []
    for count in counts:
        try:
            data_parts = physical_arity(count, 2048 // element_bits, layout)
            mask_parts = len(physical_parts_mask(count, f"b{element_bits}", layout))
        except ValueError:
            continue
        if data_parts == mask_parts:
            result.append(count)
    return tuple(result)


VADD_COMMON_CASES = ((ALL_TYPES, COMMON_LAYOUTS, True),)

def _register_vadd_unmasked(pattern, VReg, N, pto, element, bits, layout, counts):
    logical = VReg[N, element, layout]
    suffix = _layout_slug(layout)

    @pattern("pto.vmi.vadd", N=counts, name=f"vadd_{element}_{suffix}")
    def vadd(lhs: logical, rhs: logical) -> logical:
        if len(lhs) != len(rhs):
            raise ValueError("vadd source groups have different physical arity")
        results = []
        for left, right in zip(lhs, rhs):
            predicate = getattr(pto, f"pset_b{bits}")(
                pattern="PAT_ALL", result=f"!pto.mask<b{bits}>",
                role="predicateSetup")
            results.append(pto.vadd(left, right, predicate,
                                    result=left.type, role=carrier_compute_role(len(results), bits)))
        return tuple(results)


def _register_vadd_masked(pattern, VReg, Mask, N, pto, element, bits,
                         layout, count):
    logical = VReg[N, element, layout]
    suffix = _layout_slug(layout)
    predicate = Mask[N, f"b{bits}", layout]

    @pattern("pto.vmi.vadd", N=(count,),
             name=f"vadd_{element}_masked_{suffix}")
    def vadd_masked(lhs: logical, rhs: logical, mask: predicate) -> logical:
        aligned = align(mask, count, bits, layout, pto)
        if len(lhs) != len(rhs) or len(lhs) != len(aligned):
            raise ValueError("vadd data and predicate groups have different physical arity")
        results = []
        for left, right, part_mask in zip(lhs, rhs, aligned):
            results.append(pto.vadd(left, right, part_mask,
                                    result=left.type, role=carrier_compute_role(len(results), bits)))
        return tuple(results)


VSUB_COMMON_CASES = ((ALL_TYPES, COMMON_LAYOUTS, True),)


def _register_vsub_unmasked(pattern, VReg, N, pto, element, bits, layout, counts):
    logical = VReg[N, element, layout]
    suffix = _layout_slug(layout)

    @pattern("pto.vmi.vsub", N=counts, name=f"vsub_{element}_{suffix}")
    def lower(lhs: logical, rhs: logical) -> logical:
        if len(lhs) != len(rhs):
            raise ValueError("binary source groups have different physical arity")
        results = []
        for left, right in zip(lhs, rhs):
            predicate = getattr(pto, f"pset_b{bits}")(
                pattern="PAT_ALL", result=f"!pto.mask<b{bits}>",
                role="predicateSetup")
            results.append(pto.vsub(left, right, predicate,
                                    result=left.type, role=carrier_compute_role(len(results), bits)))
        return tuple(results)


def _register_vsub_masked(pattern, VReg, Mask, N, pto, element, bits,
                         layout, count):
    logical = VReg[N, element, layout]
    suffix = _layout_slug(layout)
    predicate = Mask[N, f"b{bits}", layout]

    @pattern("pto.vmi.vsub", N=(count,),
             name=f"vsub_{element}_masked_{suffix}")
    def masked(lhs: logical, rhs: logical, mask: predicate) -> logical:
        aligned = align(mask, count, bits, layout, pto)
        if len(lhs) != len(rhs) or len(lhs) != len(aligned):
            raise ValueError("binary data and predicate groups have different physical arity")
        results = []
        for left, right, part_mask in zip(lhs, rhs, aligned):
            results.append(pto.vsub(left, right, part_mask,
                                    result=left.type, role=carrier_compute_role(len(results), bits)))
        return tuple(results)


VMUL_COMMON_CASES = ((WIDE_TYPES, COMMON_LAYOUTS, True),)


def _register_vmul_unmasked(pattern, VReg, N, pto, element, bits, layout, counts):
    logical = VReg[N, element, layout]
    suffix = _layout_slug(layout)

    @pattern("pto.vmi.vmul", N=counts, name=f"vmul_{element}_{suffix}")
    def lower(lhs: logical, rhs: logical) -> logical:
        if len(lhs) != len(rhs):
            raise ValueError("binary source groups have different physical arity")
        results = []
        for left, right in zip(lhs, rhs):
            predicate = getattr(pto, f"pset_b{bits}")(
                pattern="PAT_ALL", result=f"!pto.mask<b{bits}>",
                role="predicateSetup")
            results.append(pto.vmul(left, right, predicate,
                                    result=left.type, role=carrier_compute_role(len(results), bits)))
        return tuple(results)


def _register_vmul_masked(pattern, VReg, Mask, N, pto, element, bits,
                         layout, count):
    logical = VReg[N, element, layout]
    suffix = _layout_slug(layout)
    predicate = Mask[N, f"b{bits}", layout]

    @pattern("pto.vmi.vmul", N=(count,),
             name=f"vmul_{element}_masked_{suffix}")
    def masked(lhs: logical, rhs: logical, mask: predicate) -> logical:
        aligned = align(mask, count, bits, layout, pto)
        if len(lhs) != len(rhs) or len(lhs) != len(aligned):
            raise ValueError("binary data and predicate groups have different physical arity")
        results = []
        for left, right, part_mask in zip(lhs, rhs, aligned):
            results.append(pto.vmul(left, right, part_mask,
                                    result=left.type, role=carrier_compute_role(len(results), bits)))
        return tuple(results)


VMIN_COMMON_CASES = ((ALL_TYPES, COMMON_LAYOUTS, True),)


def _register_vmin_unmasked(pattern, VReg, N, pto, element, bits, layout, counts):
    logical = VReg[N, element, layout]
    suffix = _layout_slug(layout)

    @pattern("pto.vmi.vmin", N=counts, name=f"vmin_{element}_{suffix}")
    def lower(lhs: logical, rhs: logical) -> logical:
        if len(lhs) != len(rhs):
            raise ValueError("binary source groups have different physical arity")
        results = []
        for left, right in zip(lhs, rhs):
            predicate = getattr(pto, f"pset_b{bits}")(
                pattern="PAT_ALL", result=f"!pto.mask<b{bits}>",
                role="predicateSetup")
            results.append(pto.vmin(left, right, predicate,
                                    result=left.type, role=carrier_compute_role(len(results), bits)))
        return tuple(results)


def _register_vmin_masked(pattern, VReg, Mask, N, pto, element, bits,
                         layout, count):
    logical = VReg[N, element, layout]
    suffix = _layout_slug(layout)
    predicate = Mask[N, f"b{bits}", layout]

    @pattern("pto.vmi.vmin", N=(count,),
             name=f"vmin_{element}_masked_{suffix}")
    def masked(lhs: logical, rhs: logical, mask: predicate) -> logical:
        aligned = align(mask, count, bits, layout, pto)
        if len(lhs) != len(rhs) or len(lhs) != len(aligned):
            raise ValueError("binary data and predicate groups have different physical arity")
        results = []
        for left, right, part_mask in zip(lhs, rhs, aligned):
            results.append(pto.vmin(left, right, part_mask,
                                    result=left.type, role=carrier_compute_role(len(results), bits)))
        return tuple(results)


VMAX_COMMON_CASES = ((ALL_TYPES, COMMON_LAYOUTS, True),)


def _register_vmax_unmasked(pattern, VReg, N, pto, element, bits, layout, counts):
    logical = VReg[N, element, layout]
    suffix = _layout_slug(layout)

    @pattern("pto.vmi.vmax", N=counts, name=f"vmax_{element}_{suffix}")
    def lower(lhs: logical, rhs: logical) -> logical:
        if len(lhs) != len(rhs):
            raise ValueError("binary source groups have different physical arity")
        results = []
        for left, right in zip(lhs, rhs):
            predicate = getattr(pto, f"pset_b{bits}")(
                pattern="PAT_ALL", result=f"!pto.mask<b{bits}>",
                role="predicateSetup")
            results.append(pto.vmax(left, right, predicate,
                                    result=left.type, role=carrier_compute_role(len(results), bits)))
        return tuple(results)


def _register_vmax_masked(pattern, VReg, Mask, N, pto, element, bits,
                         layout, count):
    logical = VReg[N, element, layout]
    suffix = _layout_slug(layout)
    predicate = Mask[N, f"b{bits}", layout]

    @pattern("pto.vmi.vmax", N=(count,),
             name=f"vmax_{element}_masked_{suffix}")
    def masked(lhs: logical, rhs: logical, mask: predicate) -> logical:
        aligned = align(mask, count, bits, layout, pto)
        if len(lhs) != len(rhs) or len(lhs) != len(aligned):
            raise ValueError("binary data and predicate groups have different physical arity")
        results = []
        for left, right, part_mask in zip(lhs, rhs, aligned):
            results.append(pto.vmax(left, right, part_mask,
                                    result=left.type, role=carrier_compute_role(len(results), bits)))
        return tuple(results)


VDIV_COMMON_CASES = ((FLOAT_DIV_TYPES, COMMON_LAYOUTS, True),)
VDIV_INTEGER_CASES = (((
    ("i16", 16), ("si16", 16), ("ui16", 16),
    ("i32", 32), ("si32", 32), ("ui32", 32),
), COMMON_LAYOUTS, True),)
VDIV_F16_CASES = (((("f16", 16),), COMMON_LAYOUTS, True),)
VDIV_F32_SOFTWARE_CASES = (((("f32", 32),), COMMON_LAYOUTS, True),)
VDIV_INTRINSIC = "intrinsic"
VDIV_NATIVE_SELECTORS = (VDIV_INTRINSIC, "precision_1ulp_ftz_true")
VDIV_DEFAULT_CASE = VDIV_INTRINSIC
# Both selectors share the upstream compensated physical algorithm.
VDIV_COMPENSATED_SELECTORS = ("diff_compensation", "precision_0ulp_ftz_true")
# The IEEE FTZ-false variants differ only in the normalized seed rounding.
VDIV_IEEE754_SELECTOR_CASES = (
    ("precision_0ulp_ftz_false", True),
    ("precision_1ulp_ftz_false", False),
)


def _vdiv_selector_contract(selector):
    """Return the root predicate and fragment attribute for one selector.

    The native ``intrinsic`` graph is the default native divide, so its
    fragment elides the attribute and absent input also matches. Every other
    selector is explicit and must propagate.
    """
    predicate = EnumAttributeEquals(
        "div_precision", selector, VDIV_DEFAULT_CASE)
    fragment_attr = (None if selector == VDIV_INTRINSIC
                     else AttrLiteral(f"#pto<div_precision {selector}>"))
    return predicate, fragment_attr


def _vdiv_software_condition(selector):
    """Require exactly one software selector spelling.

    The accepted set contains only ``selector``.  An absent attribute is read
    as the native ``intrinsic`` default and is therefore rejected; no legacy
    or numeric spelling is accepted as an alias.
    """
    return EnumAttributeEquals("div_precision", selector, VDIV_DEFAULT_CASE)


def _vdiv_pattern_name(selector, element, masked, suffix):
    stem = "vdiv" if selector == VDIV_INTRINSIC else f"vdiv_{selector}"
    if masked:
        return f"{stem}_{element}_masked_{suffix}"
    return f"{stem}_{element}_{suffix}"


def _register_vdiv_unmasked(pattern, VReg, N, pto, element, bits, layout, counts,
                            *, selector):
    logical = VReg[N, element, layout]
    suffix = _layout_slug(layout)
    condition, fragment_attr = _vdiv_selector_contract(selector)
    attributes = {} if fragment_attr is None else {"precisionType": fragment_attr}

    @pattern("pto.vmi.vdiv", N=counts,
             name=_vdiv_pattern_name(selector, element, False, suffix),
             attribute_conditions={"precisionType": condition})
    def lower(lhs: logical, rhs: logical) -> logical:
        if len(lhs) != len(rhs):
            raise ValueError("binary source groups have different physical arity")
        results = []
        for left, right in zip(lhs, rhs):
            predicate = getattr(pto, f"pset_b{bits}")(
                pattern="PAT_ALL", result=f"!pto.mask<b{bits}>",
                role="predicateSetup")
            results.append(pto.vdiv(left, right, predicate,
                                    result=left.type, role=carrier_compute_role(len(results), bits),
                                    **attributes))
        return tuple(results)


def _register_vdiv_masked(pattern, VReg, Mask, N, pto, element, bits,
                          layout, count, *, selector):
    logical = VReg[N, element, layout]
    suffix = _layout_slug(layout)
    predicate = Mask[N, f"b{bits}", layout]
    condition, fragment_attr = _vdiv_selector_contract(selector)
    attributes = {} if fragment_attr is None else {"precisionType": fragment_attr}

    @pattern("pto.vmi.vdiv", N=(count,),
             name=_vdiv_pattern_name(selector, element, True, suffix),
             attribute_conditions={"precisionType": condition})
    def masked(lhs: logical, rhs: logical, mask: predicate) -> logical:
        aligned = align(mask, count, bits, layout, pto)
        if len(lhs) != len(rhs) or len(lhs) != len(aligned):
            raise ValueError("binary data and predicate groups have different physical arity")
        results = []
        for left, right, part_mask in zip(lhs, rhs, aligned):
            results.append(pto.vdiv(left, right, part_mask,
                                    result=left.type, role=carrier_compute_role(len(results), bits),
                                    **attributes))
        return tuple(results)


def _register_vdiv_compensated_unmasked(pattern, VReg, N, pto, element, bits,
                                        layout, counts, *, selector):
    logical = VReg[N, element, layout]
    suffix = _layout_slug(layout)

    @pattern("pto.vmi.vdiv", N=counts,
             name=_vdiv_pattern_name(selector, element, False, suffix),
             attribute_conditions={
                 "precisionType": _vdiv_software_condition(selector)})
    def lower(lhs: logical, rhs: logical) -> logical:
        if len(lhs) != len(rhs):
            raise ValueError("binary source groups have different physical arity")
        results = []
        for left, right in zip(lhs, rhs):
            predicate = getattr(pto, f"pset_b{bits}")(
                pattern="PAT_ALL", result=f"!pto.mask<b{bits}>",
                role="predicateSetup")
            results.append(compensated_divide(
                pto, left, right, predicate,
                result_role=carrier_compute_role(len(results), bits)))
        return tuple(results)


def _register_vdiv_compensated_masked(pattern, VReg, Mask, N, pto, element,
                                      bits, layout, count, *, selector):
    logical = VReg[N, element, layout]
    suffix = _layout_slug(layout)
    predicate = Mask[N, f"b{bits}", layout]

    @pattern("pto.vmi.vdiv", N=(count,),
             name=_vdiv_pattern_name(selector, element, True, suffix),
             attribute_conditions={
                 "precisionType": _vdiv_software_condition(selector)})
    def masked(lhs: logical, rhs: logical, mask: predicate) -> logical:
        aligned = align(mask, count, bits, layout, pto)
        if len(lhs) != len(rhs) or len(lhs) != len(aligned):
            raise ValueError(
                "binary data and predicate groups have different physical arity")
        results = []
        for left, right, part_mask in zip(lhs, rhs, aligned):
            compute_mask = pto.pset_b32(
                pattern="PAT_ALL", result="!pto.mask<b32>", role="predicateSetup")
            converted = compensated_divide(pto, left, right, compute_mask)
            zero = pto.constant(value=AttrLiteral("0.0 : f32"),
                                result="f32", role="scalar")
            zero_vector = pto.vdup(zero, compute_mask, result=left.type,
                                   role="semantic")
            results.append(pto.vsel(converted, zero_vector, part_mask,
                                    result=left.type, role=carrier_compute_role(len(results), bits)))
        return tuple(results)


def _register_vdiv_ieee754_unmasked(pattern, VReg, N, pto, element, bits,
                                    layout, counts, *, selector, ulp0):
    logical = VReg[N, element, layout]
    suffix = _layout_slug(layout)

    @pattern("pto.vmi.vdiv", N=counts,
             name=_vdiv_pattern_name(selector, element, False, suffix),
             attribute_conditions={
                 "precisionType": _vdiv_software_condition(selector)})
    def lower(lhs: logical, rhs: logical) -> logical:
        if len(lhs) != len(rhs):
            raise ValueError("binary source groups have different physical arity")
        results = []
        for left, right in zip(lhs, rhs):
            predicate = getattr(pto, f"pset_b{bits}")(
                pattern="PAT_ALL", result=f"!pto.mask<b{bits}>",
                role="predicateSetup")
            results.append(ieee754_divide(pto, left, right, predicate,
                                          ulp0=ulp0,
                                          result_role=carrier_compute_role(len(results), bits)))
        return tuple(results)


def _register_vdiv_ieee754_masked(pattern, VReg, Mask, N, pto, element, bits,
                                  layout, count, *, selector, ulp0):
    logical = VReg[N, element, layout]
    suffix = _layout_slug(layout)
    predicate = Mask[N, f"b{bits}", layout]

    @pattern("pto.vmi.vdiv", N=(count,),
             name=_vdiv_pattern_name(selector, element, True, suffix),
             attribute_conditions={
                 "precisionType": _vdiv_software_condition(selector)})
    def masked(lhs: logical, rhs: logical, mask: predicate) -> logical:
        aligned = align(mask, count, bits, layout, pto)
        if len(lhs) != len(rhs) or len(lhs) != len(aligned):
            raise ValueError(
                "binary data and predicate groups have different physical arity")
        results = []
        for left, right, part_mask in zip(lhs, rhs, aligned):
            compute_mask = pto.pset_b32(
                pattern="PAT_ALL", result="!pto.mask<b32>", role="predicateSetup")
            converted = ieee754_divide(pto, left, right, compute_mask, ulp0=ulp0)
            zero = pto.constant(value=AttrLiteral("0.0 : f32"),
                                result="f32", role="scalar")
            zero_vector = pto.vdup(zero, compute_mask, result=left.type,
                                   role="semantic")
            results.append(pto.vsel(converted, zero_vector, part_mask,
                                    result=left.type, role=carrier_compute_role(len(results), bits)))
        return tuple(results)


def _rows(cases):
    """Expand a case table in its declared type/layout/count order."""
    for elements, layouts, masked in cases:
        for element, bits in elements:
            for layout, counts in layouts:
                for count in counts:
                    yield element, bits, layout, count, masked


def register(pattern, VReg, Mask, N, pto):
    """Register root-local cases in the existing catalog order."""
    def add(cases, unmasked, masked, *, selector=None):
        kwargs = {"selector": selector} if selector is not None else {}
        for element, bits, layout, count, has_mask in _rows(cases):
            unmasked(pattern, VReg, N, pto, element, bits, layout, (count,),
                     **kwargs)
            if has_mask and _mask_counts(bits, layout, (count,)):
                masked(pattern, VReg, Mask, N, pto, element, bits, layout,
                       count, **kwargs)

    def add_software(cases, unmasked, masked, *, selector, ulp0=None):
        kwargs = {"selector": selector}
        if ulp0 is not None:
            kwargs["ulp0"] = ulp0
        for element, bits, layout, count, has_mask in _rows(cases):
            unmasked(pattern, VReg, N, pto, element, bits, layout, (count,),
                     **kwargs)
            if has_mask and _mask_counts(bits, layout, (count,)):
                masked(pattern, VReg, Mask, N, pto, element, bits, layout,
                       count, **kwargs)

    add(VADD_COMMON_CASES, _register_vadd_unmasked, _register_vadd_masked)
    add(VSUB_COMMON_CASES, _register_vsub_unmasked, _register_vsub_masked)
    add(VMUL_COMMON_CASES, _register_vmul_unmasked, _register_vmul_masked)
    add(VMIN_COMMON_CASES, _register_vmin_unmasked, _register_vmin_masked)
    add(VMAX_COMMON_CASES, _register_vmax_unmasked, _register_vmax_masked)
    for selector in VDIV_NATIVE_SELECTORS:
        add(VDIV_COMMON_CASES, _register_vdiv_unmasked, _register_vdiv_masked,
            selector=selector)
    add(VDIV_INTEGER_CASES, _register_vdiv_unmasked, _register_vdiv_masked,
        selector=VDIV_INTRINSIC)
    add(VDIV_F16_CASES, _register_vdiv_unmasked, _register_vdiv_masked,
        selector="diff_compensation")
    for selector in VDIV_COMPENSATED_SELECTORS:
        add_software(VDIV_F32_SOFTWARE_CASES,
                     _register_vdiv_compensated_unmasked,
                     _register_vdiv_compensated_masked,
                     selector=selector)
    for selector, ulp0 in VDIV_IEEE754_SELECTOR_CASES:
        add_software(VDIV_F32_SOFTWARE_CASES,
                     _register_vdiv_ieee754_unmasked,
                     _register_vdiv_ieee754_masked,
                     selector=selector, ulp0=ulp0)
