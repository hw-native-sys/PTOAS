# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared physical lane coordinates and VPTO lane-selection construction.

Used by layout conversion and memory patterns; this module registers no op.
"""
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple, Optional
import re

from framework.model.spec_types import MaskGranularity, NumericAttr, pto as pto_types, builtin

from framework.model.spec_layouts import layouts as layout_types, LayoutKind

from definitions.representations.arity_contract import layout_fields, physical_arity
from definitions.representations.type_expansion import STORAGE_BITS
from vmipat_framework import Value


from definitions.representations.type_expansion import PHYSICAL_VREG_BITS
CARRIER_ELEMENTS = {8: builtin.i8, 16: builtin.i16, 32: builtin.i32}
INDEX_CARRIER_ELEMENTS = {8: builtin.ui8, 16: builtin.ui16, 32: builtin.ui32}
SUPPORTED_BITS = frozenset(CARRIER_ELEMENTS)
UNSIGNED = pto_types.attrs.signedness.unsigned
LEGAL_GROUP_COUNTS = (1, 2, 4, 8)
LEGAL_GROUP_SLOTS = (1, 8)
LEGAL_STRIDES = (1, 2, 4)


class _Shape(NamedTuple):
    bits: int
    lanes: int
    factor: int
    block: int
    stride: int
    slots: Optional[int]


class Unsupported(ValueError):
    """The requested physical coordinate mapping is unsupported."""


@dataclass(frozen=True)
class Signature:
    """Source and result coordinates for physical lane selection.

    The source and result layouts are independent layout attributes of the VMI
    types.  ``result_layout`` defaults to the source layout for same-layout mappings.
    """

    source_count: int
    result_count: int
    element: str
    source_layout: str
    result_layout: str = None

    def __post_init__(self):
        if self.result_layout is None:
            object.__setattr__(self, "result_layout", self.source_layout)
        if not self.source_layout or not self.result_layout:
            raise ValueError("lane selection needs concrete source/result layouts")

    @property
    def layouts(self):
        return (self.source_layout, self.result_layout)


def _slug(text):
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")


@lru_cache(maxsize=None)
def _shape(count, element, layout):
    """Return the Python mirror of the C++ VMILayoutDims tuple."""
    kind, factor, stride, slots = layout_fields(layout)
    bits = STORAGE_BITS[element]
    lanes = PHYSICAL_VREG_BITS // bits
    if kind == LayoutKind.GROUP:
        # Group slots keep their own packet mapping.  A slots=0 layout is the
        # historical contiguous alias and carries no group stride: it follows
        # the dense path with lane stride 1 (C++ getDenseLaneStride does the
        # same for non-dense layouts).  A slots>0 layout carries the
        # authoritative (i % S) * LS lane placement.
        group_stride = stride if slots > 0 else 1
        return _Shape(bits, lanes, 1, 1, group_stride, (slots if slots > 0 else None))
    block = lanes // 8 if kind == LayoutKind.BLOCK_DEINTERLEAVED else 1
    dense_factor = factor if kind in (LayoutKind.DEINTERLEAVED, LayoutKind.BLOCK_DEINTERLEAVED) else 1
    lane_stride = stride
    return _Shape(bits, lanes, dense_factor, block, lane_stride, None)


@lru_cache(maxsize=None)
def _logical_to_physical(count, element, layout, logical_lane):
    """Mirror pto::mapLogicalLaneToPhysical plus the authoritative group stride.

    For group slots the contract is ``(part 0, chunk i / S, lane (i % S) * LS)``
    (``include/PTO/Transforms/VMILayoutSupport.h``), not the unstrided legacy
    C++ mapper.  The generic graph must implement the contract the lowering
    advertises.
    """
    bits, lanes, factor, block, stride, group_slots = _shape(
        count, element, layout)
    del bits
    if logical_lane < 0 or logical_lane >= count:
        raise Unsupported("logical lane is out of range")
    if group_slots is not None:
        lane = (logical_lane % group_slots) * stride
        if lane >= lanes:
            raise Unsupported("group-slot lane exceeds physical capacity")
        return 0, logical_lane // group_slots, lane
    block_index = logical_lane // block
    part = block_index % factor
    part_block = block_index // factor
    index_in_part = part_block * block + logical_lane % block
    physical_index = index_in_part * stride
    return part, physical_index // lanes, physical_index % lanes


@lru_cache(maxsize=None)
def _lanes_in_part(count, element, layout, part):
    """Mirror getDenseLogicalLanesInPart / the group-slot slot count."""
    _, _, _, _, _, group_slots = _shape(count, element, layout)
    if group_slots is not None:
        return min(group_slots, count)
    _, lanes, _, _, stride, _ = _shape(count, element, layout)
    highest = -1
    for logical in range(count):
        lane_part, chunk, lane = _logical_to_physical(
            count, element, layout, logical)
        if lane_part == part:
            index_in_part = (chunk * lanes + lane) // stride
            highest = max(highest, index_in_part)
    return highest + 1


def _part_arity(count, element, layout, part):
    """Actual physical parts in one layout part (the arity-contract formula)."""
    _, lanes, factor, _, stride, group_slots = _shape(count, element, layout)
    if part < 0 or part >= factor:
        return 0
    if group_slots is not None:
        return (count + group_slots - 1) // group_slots if part == 0 else 0
    logical = _lanes_in_part(count, element, layout, part)
    occupied = 0 if logical == 0 else (logical - 1) * stride + 1
    return (occupied + lanes - 1) // lanes


@lru_cache(maxsize=None)
def _arity(count, element, layout):
    _, lanes, _, _, _, _ = _shape(count, element, layout)
    try:
        return physical_arity(count, lanes, layout)
    except ValueError as error:
        raise Unsupported(str(error)) from error


@lru_cache(maxsize=None)
def _flat_parts(count, element, layout):
    """Physical parts in the actual layout-part-major/chunk-minor order."""
    _, _, factor, _, _, _ = _shape(count, element, layout)
    parts = []
    for part in range(factor):
        for chunk in range(_part_arity(count, element, layout, part)):
            parts.append((part, chunk))
    if len(parts) != _arity(count, element, layout):
        raise Unsupported("physical arity disagrees with part enumeration")
    return tuple(parts)


def _is_power_of_two(value):
    return value > 0 and value & (value - 1) == 0


def _log2(value):
    if not _is_power_of_two(value):
        raise Unsupported("layout arithmetic requires a power of two")
    return value.bit_length() - 1


class _GenericEmitter:
    """Emit the explicit arbitrary-index graph for one signature.

    ``coordinate_role`` is the cost role of this emitter's vector arithmetic.
    It defaults to data semantics.  A layout conversion passes
    ``layoutRearrangement`` so coordinate construction is charged as layout
    work instead of compute, without the planner guessing from the root.
    """

    def __init__(self, signature, pto, coordinate_role="semantic"):
        self.signature = signature
        self.pto = pto
        self.coordinate_role = coordinate_role
        self.bits = STORAGE_BITS[signature.element]
        if self.bits not in SUPPORTED_BITS:
            raise Unsupported("lane selection needs an 8/16/32-bit storage carrier")
        self.lanes = PHYSICAL_VREG_BITS // self.bits
        self.carrier_element = CARRIER_ELEMENTS[self.bits]
        self.carrier = pto.vreg(elementCount=self.lanes, elementType=self.carrier_element)
        # Index arithmetic uses the unsigned spelling so the backend lowers
        # pto.vshrs as a logical shift even for i8 indices 128..255.
        self.index_carrier_element = INDEX_CARRIER_ELEMENTS[self.bits]
        self.index_carrier = (
            pto.vreg(elementCount=self.lanes, elementType=self.index_carrier_element))
        self.mask_type = pto.mask(granularity=MaskGranularity(self.bits))
        (_, self.source_lanes, self.source_factor, self.source_block,
         self.source_stride, self.source_group_slots) = _shape(
            signature.source_count, signature.element,
            signature.source_layout)
        (_, self.result_lanes, self.result_factor, self.result_block,
         self.result_stride, self.result_group_slots) = _shape(
            signature.result_count, signature.element,
            signature.result_layout)
        self.source_arity = _arity(
            signature.source_count, signature.element, signature.source_layout)
        self.result_arity = _arity(
            signature.result_count, signature.element, signature.result_layout)
        self.tag_shift = (max(1, (self.source_arity - 1).bit_length())
                          if self.source_arity > 1 else 0)
        self._all_mask = None
        self._zero_scalar = None
        self._zero_vector = None
        self._lane_index = None
        self._vector_constants = {}
        self._shift_amounts = {}
        self._i64_constants = {}

    @property
    def all_mask(self):
        if self._all_mask is None:
            pset = {8: self.pto.pset_b8, 16: self.pto.pset_b16,
                    32: self.pto.pset_b32}[self.bits]
            self._all_mask = pset(pattern='PAT_ALL', result=self.mask_type,
                                  role="predicateSetup")
        return self._all_mask

    @property
    def zero_scalar(self):
        if self._zero_scalar is None:
            self._zero_scalar = self.pto.constant(
                value=NumericAttr(0, builtin.signless[self.bits]),
                result=builtin.signless[self.bits], role="scalar")
        return self._zero_scalar

    @property
    def zero_vector(self):
        if self._zero_vector is None:
            self._zero_vector = self.pto.vdup(
                self.zero_scalar, self.all_mask, result=self.index_carrier,
                role=self.coordinate_role)
        return self._zero_vector

    @property
    def lane_index(self):
        if self._lane_index is None:
            self._lane_index = self.pto.vci(
                self.zero_scalar, result=self.index_carrier,
                role=self.coordinate_role)
        return self._lane_index

    def narrow(self, value):
        """Return an ``i<bits>`` scalar value; i64 bounds need an explicit trunc."""
        target = builtin.signless[self.bits]
        if isinstance(value, int):
            if value == 0:
                return self.zero_scalar
            value = self._scalar_i64(value)
        if not isinstance(value, Value):
            raise TypeError("lane-selection scalar must be an SSA value or int")
        if value.type == target:
            return value
        return self.pto.trunci(value, dst=target, role="scalar")

    def vector_const(self, value):
        if value == 0:
            return self.zero_vector
        if value not in self._vector_constants:
            self._vector_constants[value] = self.pto.vdup(
                self.narrow(value), self.all_mask, result=self.index_carrier,
                role=self.coordinate_role)
        return self._vector_constants[value]

    def shift_amount(self, amount):
        if amount not in self._shift_amounts:
            self._shift_amounts[amount] = self.pto.constant(
                value=NumericAttr(amount, builtin.i16), result=builtin.i16,
                role="scalar")
        return self._shift_amounts[amount]

    def shift_right(self, value, amount):
        if amount == 0:
            return value
        if amount >= self.bits:
            return self.zero_vector
        return self.pto.vshrs(value, self.shift_amount(amount), self.all_mask,
                              result=self.index_carrier,
                              role=self.coordinate_role)

    def shift_left(self, value, amount):
        if amount == 0:
            return value
        return self.pto.vshls(value, self.shift_amount(amount), self.all_mask,
                              result=self.index_carrier,
                              role=self.coordinate_role)

    def bit_and(self, lhs, rhs):
        return self.pto.vand(lhs, rhs, self.all_mask, result=self.index_carrier,
                             role=self.coordinate_role)

    def bit_or(self, lhs, rhs):
        return self.pto.vor(lhs, rhs, self.all_mask, result=self.index_carrier,
                            role=self.coordinate_role)

    def full_mask(self, value):
        return value == (1 << self.bits) - 1

    def tag_value(self, part, chunk):
        value = (part * (1 << self.tag_shift) + chunk
                 if self.source_factor > 1 else chunk)
        if value >= 1 << self.bits:
            raise Unsupported("lane-selection chunk tag does not fit the carrier")
        return value

    def carrier_source(self, source):
        if source.type == self.carrier:
            return source
        return self.pto.vbitcast(source, result=self.carrier, role="view")

    def result_value(self, value, result_type):
        if value.type == result_type:
            return value
        return self.pto.vbitcast(value, result=result_type, role="view")

    def _scalar_i64(self, value):
        if value not in self._i64_constants:
            self._i64_constants[value] = self.pto.constant(
                value=NumericAttr(value, builtin.i64), result=builtin.i64,
                role="scalar")
        return self._i64_constants[value]


def layout_reachable(count, element, layout):
    """True when every logical lane and physical part has a coherent mapping."""
    try:
        arity = _arity(count, element, layout)
        for logical in range(count):
            _logical_to_physical(count, element, layout, logical)
        _, _, factor, _, _, _ = _shape(count, element, layout)
        parts = sum(_part_arity(count, element, layout, part)
                    for part in range(factor))
    except (Unsupported, ValueError):
        return False
    return arity > 0 and parts == arity


def generic_layout_candidates(count, *, group_slots=True):
    """All layout families the generic graph registers.

    The dense families are finite.  Group layouts are emitted only inside the
    confirmed contract: ``num_groups`` equals the logical count and must be one
    of ``1/2/4/8``, slots are ``1/8``, and lane strides are ``1/2/4``.  A
    no-slots ``num_groups`` is the historical contiguous alias: its legal
    lane-stride spellings do not change the compact physical placement.
    Arbitrary slots remain buildable by the white-box builder but
    are deliberately not enumerated or reported as supported.
    """
    yield layout_types.contiguous()
    for stride in (2, 4):
        yield layout_types.contiguous(lane_stride=stride)
    for factor in (2, 4):
        yield layout_types.deinterleaved(factor)
        for stride in (2, 4):
            yield layout_types.deinterleaved(factor, lane_stride=stride)
        yield layout_types.block_deinterleaved(factor)
    if count not in LEGAL_GROUP_COUNTS:
        return
    for stride in LEGAL_STRIDES:
        layout = layout_types.group(count)
        if stride != 1:
            layout = layout.with_stride(stride)
        yield layout
    if not group_slots:
        return
    for slots in LEGAL_GROUP_SLOTS:
        for stride in LEGAL_STRIDES:
            layout = layout_types.group(count, slots=slots)
            if stride != 1:
                layout = layout.with_stride(stride)
            yield layout
