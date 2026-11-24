# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Unary VMI patterns over the complete finite layout domain.

Ordinary roots share one unmasked and one masked physical recurrence.  bf16
absolute value has a separate pair of graphs because a native bf16 physical
``vabs`` is unavailable: it views each carrier as signless i16, builds a
``0x7fff`` sign mask, and clears the sign bit with ``vand``.
"""

from vmipat_framework import carrier_compute_role

from patterns.broadcast import layouts_with_compact_groups
from patterns.predicate_alignment import align, masked_counts
from type_expansion import LEGAL_ELEMENT_COUNTS
from vmipat_framework import AttrLiteral


ELEMENT_BITS = {
    "f16": 16, "f32": 32,
    "i8": 8, "si8": 8, "ui8": 8,
    "i16": 16, "si16": 16, "ui16": 16,
    "i32": 32, "si32": 32, "ui32": 32,
}


def _register_unmasked(pattern, VReg, N, pto, root, target, physical,
                       element, bits, count, layout, suffix):
    logical = VReg[N, element, layout]

    @pattern(root, N=(count,), name=f"{target}_{element}_{suffix}")
    def lower(source: logical) -> logical:
        results = []
        for part in source:
            predicate = getattr(pto, f"pset_b{bits}")(
                pattern="PAT_ALL", result=f"!pto.mask<b{bits}>",
                role="predicateSetup")
            results.append(physical(part, predicate, result=part.type,
                                    role=carrier_compute_role(len(results), bits)))
        return tuple(results)


def _register_masked(pattern, VReg, Mask, N, pto, root, target, physical,
                     element, bits, count, layout, suffix):
    logical = VReg[N, element, layout]
    predicate = Mask[N, f"b{bits}", layout]

    @pattern(root, N=(count,), name=f"{target}_{element}_{suffix}_masked")
    def masked(source: logical, mask: predicate) -> logical:
        aligned = align(mask, count, bits, layout, pto)
        if len(source) != len(aligned):
            raise ValueError("unary data and predicate groups have different physical arity")
        results = []
        for part, part_mask in zip(source, aligned):
            results.append(physical(part, part_mask, result=part.type,
                                    role=carrier_compute_role(len(results), bits)))
        return tuple(results)


def _register_bf16_abs_unmasked(pattern, VReg, N, pto, count, layout, suffix):
    logical = VReg[N, "bf16", layout]
    native = f"!pto.vreg<{2048 // 16}xi16>"

    @pattern("pto.vmi.vabs", N=(count,), name=f"vabs_bf16_{suffix}")
    def lower(source: logical) -> logical:
        results = []
        for part in source:
            bits = pto.vbitcast(part, result=native, role="view")
            constant = pto.constant(value=AttrLiteral("32767 : i16"),
                                    result="i16", role="scalar")
            predicate = pto.pset_b16(pattern="PAT_ALL",
                                     result="!pto.mask<b16>",
                                     role="predicateSetup")
            signmask = pto.vdup(constant, predicate, result=native,
                                role="semantic")
            value = pto.vand(bits, signmask, predicate, result=native,
                             role=carrier_compute_role(len(results), 16))
            results.append(pto.vbitcast(value, result=part.type, role="view"))
        return tuple(results)


def _register_bf16_abs_masked(pattern, VReg, Mask, N, pto, count, layout,
                              suffix):
    logical = VReg[N, "bf16", layout]
    predicate = Mask[N, "b16", layout]
    native = f"!pto.vreg<{2048 // 16}xi16>"

    @pattern("pto.vmi.vabs", N=(count,), name=f"vabs_bf16_{suffix}_masked")
    def masked(source: logical, mask: predicate) -> logical:
        aligned = align(mask, count, 16, layout, pto)
        if len(source) != len(aligned):
            raise ValueError("unary data and predicate groups have different physical arity")
        results = []
        for part, part_mask in zip(source, aligned):
            bits = pto.vbitcast(part, result=native, role="view")
            constant = pto.constant(value=AttrLiteral("32767 : i16"),
                                    result="i16", role="scalar")
            all_mask = pto.pset_b16(pattern="PAT_ALL",
                                    result="!pto.mask<b16>",
                                    role="predicateSetup")
            signmask = pto.vdup(constant, all_mask, result=native,
                                role="semantic")
            value = pto.vand(bits, signmask, part_mask, result=native,
                             role=carrier_compute_role(len(results), 16))
            results.append(pto.vbitcast(value, result=part.type, role="view"))
        return tuple(results)


def register(pattern, VReg, Mask, N, pto):
    cases = (
        ("pto.vmi.vabs", "vabs", pto.vabs,
         ("si8", "si16", "si32", "f16", "f32")),
        ("pto.vmi.vneg", "vneg", pto.vneg,
         ("i8", "si8", "ui8", "i16", "si16", "ui16", "i32", "si32",
          "ui32", "f16", "f32")),
        ("pto.vmi.vrelu", "vrelu", pto.vrelu, ("si32", "f16", "f32")),
        ("pto.vmi.vsqrt", "vsqrt", pto.vsqrt, ("f16", "f32")),
        ("pto.vmi.vexp", "vexp", pto.vexp, ("f16", "f32")),
        ("pto.vmi.vln", "vln", pto.vln, ("f16", "f32")),
        ("pto.vmi.not", "vnot", pto.vnot,
         ("i8", "si8", "ui8", "i16", "si16", "ui16", "i32", "si32",
          "ui32")),
    )
    for root, target, physical, elements in cases:
        for element in elements:
            bits = ELEMENT_BITS[element]
            for count in sorted(LEGAL_ELEMENT_COUNTS):
                for layout, suffix in layouts_with_compact_groups(count):
                    _register_unmasked(pattern, VReg, N, pto, root, target,
                                       physical, element, bits, count, layout,
                                       suffix)
                    counts = masked_counts(count, bits, layout)
                    if counts:
                        _register_masked(pattern, VReg, Mask, N, pto, root,
                                         target, physical, element, bits,
                                         count, layout, suffix)

    for count in sorted(LEGAL_ELEMENT_COUNTS):
        for layout, suffix in layouts_with_compact_groups(count):
            _register_bf16_abs_unmasked(pattern, VReg, N, pto, count, layout,
                                        suffix)
            counts = masked_counts(count, 16, layout)
            if counts:
                _register_bf16_abs_masked(pattern, VReg, Mask, N, pto, count,
                                          layout, suffix)
