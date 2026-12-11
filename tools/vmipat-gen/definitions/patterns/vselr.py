# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Generic contiguous VMI dynamic-lane-select patterns.

``pto.vmi.vselr`` is a logical gather: for every result lane ``i``,
``result[i] = source[index[i]]``.  The verifier is the source of truth for the
shape contract: the index and result lane counts must match, but the source
lane count is independent, and every legal VMI lane count (1, 2, 4, 8, 64,
128, 256) is accepted.  The original operation example is a 64-lane source
with a 4-lane index and result, so a same-count-only pattern table is not the
complete semantics.

The physical ``pto.vselr`` contract is narrower: one instruction consumes one
source physical part, one integer index part, and one result physical part, and
all three physical part types must be identical.  A VMI value is expanded to
one or more full 2048-bit parts.  Consequently:

* when the source fits in one physical part, a single ``vselr`` is the whole
  graph, regardless of how many logical lanes the source or result has;
* when the source spans several physical parts, every result part gathers from
  each source part with a local index and the parts are merged by an index-part
  predicate.  Index part selection is ``index >> log2(lanesPerPart)`` and the
  local lane is ``index & (lanesPerPart - 1)`` for a contiguous layout.

Only the documented Category C contiguous representation (lane_stride = 1) is
registered.  Non-contiguous layouts are a separate layout-boundary question:
the VMI ISA says compilation may materialize the contiguous representation, so
this module does not invent a second, layout-specific vselr semantics.

Index values are only defined for logical source lanes in ``[0, sourceN)``.
An out-of-range value is unspecified by the VMI contract; this module neither
zeroes nor clamps it.  The graph still uses only in-bounds physical lane
addresses (the local lane is masked), so an invalid value can only produce an
unobserved or unspecified result lane, never an out-of-bounds physical read.
Padding lanes of a short index/result part are unobservable for the same
reason; their arbitrary values are never interpreted as a defined result.
"""
from itertools import product

from vmipat_framework import VReg
from vmipat_framework import N

from framework.model.spec_types import MaskGranularity, NumericAttr, builtin

from framework.model.spec_layouts import layouts as layout_types

from definitions.representations.type_expansion import LEGAL_ELEMENT_COUNTS, PHYSICAL_VREG_BITS


LEGAL_COUNTS = tuple(sorted(LEGAL_ELEMENT_COUNTS))


def _id_element(element):
    return str(element).removeprefix("!pto.")


def _name(source_element, index_element, source_count, result_count):
    stem = f"vselr_{_id_element(source_element)}_{index_element}"
    if source_count == result_count:
        return stem
    # The pattern decorator appends ``_<result_count>``, so the final id reads
    # ``vselr_<element>_<index>_s<source_count>_<result_count>``.
    return f"{stem}_s{source_count}"


class _Emitter:
    """Cache the predicate and scalar constants shared by all result parts."""

    def __init__(self, pto, bits):
        self.pto = pto
        self.bits = bits
        self.lanes = PHYSICAL_VREG_BITS // bits
        self.carrier = pto.vreg(elementCount=self.lanes, elementType=builtin.unsigned[bits])
        # A signless carrier preserves low-precision payload bits without emitting an instruction.
        self.data_carrier = pto.vreg(elementCount=self.lanes, elementType=builtin.signless[bits])
        self.mask_type = pto.mask(granularity=MaskGranularity(bits))
        self._all_mask = None
        self._shift = None
        self._lane_mask = None
        self._part_scalars = {}

    @property
    def all_mask(self):
        if self._all_mask is None:
            pset = {8: self.pto.pset_b8, 16: self.pto.pset_b16,
                    32: self.pto.pset_b32}[self.bits]
            self._all_mask = pset(pattern='PAT_ALL', result=self.mask_type,
                                  role="predicateSetup")
        return self._all_mask

    @property
    def shift(self):
        if self._shift is None:
            # The only legal multi-part carriers are 16-bit (128 lanes/part)
            # and 32-bit (64 lanes/part); 8-bit always fits one part.
            self._shift = self._scalar(
                (self.lanes - 1).bit_length(), builtin.i16)
        return self._shift

    @property
    def lane_mask(self):
        if self._lane_mask is None:
            scalar = self._scalar(self.lanes - 1, builtin.signless[self.bits])
            self._lane_mask = self.pto.vdup(
                scalar, self.all_mask, result=self.carrier, role="semantic")
        return self._lane_mask

    def part_scalar(self, part):
        if part not in self._part_scalars:
            self._part_scalars[part] = self._scalar(part, builtin.signless[self.bits])
        return self._part_scalars[part]

    def unsigned_index(self, index):
        if index.type == self.carrier:
            return index
        return self.pto.vbitcast(index, result=self.carrier, role="view")

    def part(self, index):
        return self.pto.vshrs(index, self.shift, self.all_mask,
                              result=self.carrier, role="semantic")

    def local_lane(self, index):
        return self.pto.vand(index, self.lane_mask, self.all_mask,
                             result=self.carrier, role="semantic")

    def part_mask(self, part_vector, part):
        return self.pto.vcmps(part_vector, self.part_scalar(part),
                              self.all_mask, cmp_mode='eq',
                              result=self.mask_type, role="semantic")

    def _scalar(self, value, typ):
        return self.pto.constant(value=NumericAttr(value, typ),
                                 result=typ, role="scalar")


def _build(src, idx, pto, bits):
    """Build one graph for the fixed physical arity of a concrete rule."""
    if not src or not idx:
        raise ValueError("vselr needs one or more physical source/index parts")
    results = []
    if len(src) == 1:
        # Any logical source/result count that fits one physical part lowers
        # to the original 1:1 instruction.  The source and result types are
        # identical full-carrier types, even when their logical counts differ.
        for index in idx:
            results.append(pto.vselr(src[0], index, result=src[0].type,
                                     role="semantic"))
        return tuple(results)

    emitter = _Emitter(pto, bits)
    carrier = emitter.data_carrier
    sources = tuple(
        source if source.type == carrier else
        pto.vbitcast(source, result=carrier, role="view")
        for source in src)
    for index in idx:
        index_u = emitter.unsigned_index(index)
        part = emitter.part(index_u)
        local = emitter.local_lane(index_u)
        accumulator = pto.vselr(sources[0], local, result=carrier,
                                role="semantic")
        for source_part in range(1, len(sources)):
            mask = emitter.part_mask(part, source_part)
            selected = pto.vselr(sources[source_part], local, result=carrier,
                                 role="semantic")
            accumulator = pto.vsel(selected, accumulator, mask,
                                   result=carrier, role="semantic")
        results.append(accumulator if accumulator.type == src[0].type else
                       pto.vbitcast(accumulator, result=src[0].type,
                                    role="view"))
    return tuple(results)


def _add(pattern, vreg, n, pto, source_count, result_count,
         source_element, index_element, bits):
    source_spec = vreg[source_count, source_element, layout_types.contiguous()]
    index_spec = vreg[n, index_element, layout_types.contiguous()]
    result_spec = vreg[n, source_element, layout_types.contiguous()]

    @pattern("pto.vmi.vselr", N=(result_count,),
             name=_name(source_element, index_element, source_count,
                        result_count))
    def lower(src: source_spec, idx: index_spec) -> result_spec:
        return _build(src, idx, pto, bits)

    return lower


def register(pattern, pto):
    integer_by_bits = {
        8: (builtin.i8, builtin.si8, builtin.ui8),
        16: (builtin.i16, builtin.si16, builtin.ui16),
        32: (builtin.i32, builtin.si32, builtin.ui32),
    }
    source_by_bits = {
        # Every listed source has an 8/16/32-bit physical carrier accepted by
        # the VPTO vselr verifier.  Keep bf16x2/f8E8M0 out: the VMI verifier
        # explicitly rejects those conversion-only payloads.
        8: (
            builtin.f8E4M3, builtin.f8E4M3FN, builtin.f8E4M3FNUZ, builtin.f8E4M3B11FNUZ,
            builtin.f8E5M2, builtin.f8E5M2FNUZ, pto.hif8, pto.f4E1M2x2, pto.f4E2M1x2,
            builtin.i8, builtin.si8, builtin.ui8,
        ),
        16: (builtin.f16, builtin.bf16, pto.hif8x2, builtin.i16, builtin.si16, builtin.ui16),
        32: (builtin.f32, builtin.tf32, builtin.i32, builtin.si32, builtin.ui32),
    }

    for bits, source_elements in source_by_bits.items():
        if bits not in integer_by_bits:
            raise ValueError("vselr source width has no index type")
        for source_element, index_element, source_count, result_count in product(
                source_elements, integer_by_bits[bits], LEGAL_COUNTS, LEGAL_COUNTS):
            _add(pattern, VReg, N, pto, source_count,
                 result_count, source_element, index_element, bits)
