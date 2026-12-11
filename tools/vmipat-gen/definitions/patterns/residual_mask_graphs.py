# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Explicit sparse predicate SSA graphs; staged until the contract switches."""
from framework.model.spec_types import MaskGranularity, NumericAttr, builtin
from definitions.representations.type_expansion import PHYSICAL_VREG_BITS

from framework.model.spec_layouts import layouts as layout_types
from definitions.representations.arity_contract import (data_windows, mask_carrier, mask_windows,
                            physical_parts_mask)
from definitions.patterns.ensure_masks import _all_false, _extract_lanes, _place_lane, _por


def _convert_lane_width(leaf, width, result_bits, pto):
    while width < result_bits:
        width *= 2
        leaf = pto.punpack(leaf, part='LOWER',
            result=pto.mask(granularity=MaskGranularity(width)),
            role="unpack")
    while width > result_bits:
        width //= 2
        leaf = pto.ppack(leaf, part='LOWER',
            result=pto.mask(granularity=MaskGranularity(width)),
            role="pack")
    return leaf


def transfer(parts, source_bits, source_windows, result_bits, result_windows, pto):
    """Move logical predicate bits and zero every nonlogical destination lane."""
    source_type = pto.mask(granularity=MaskGranularity(source_bits))
    result_type = pto.mask(granularity=MaskGranularity(result_bits))
    if len(parts) != len(source_windows) or any(part.type != source_type for part in parts):
        raise ValueError("predicate transfer source shape mismatch")
    source_zero = _all_false(source_type, pto)
    target_zero = source_zero if source_bits == result_bits else None

    def get_target_zero():
        nonlocal target_zero
        if target_zero is None:
            target_zero = _all_false(result_type, pto)
        return target_zero
    depth = (PHYSICAL_VREG_BITS // source_bits).bit_length() - 1
    leaves = {}
    for value, window in zip(parts, source_windows):
        extracted = _extract_lanes(value, [lane for _, lane in window], 0, depth,
                                   source_zero, source_type, pto)
        for logical, lane in window:
            leaf = _convert_lane_width(extracted[lane], source_bits, result_bits, pto)
            if logical in leaves:
                raise ValueError("duplicate logical predicate source")
            leaves[logical] = leaf
    results = []
    cache = {}
    used = set()
    for window in result_windows:
        merged = None
        for logical, lane in window:
            if logical not in leaves or logical in used:
                raise ValueError("predicate transfer logical domain mismatch")
            used.add(logical)
            value = (_place_lane(leaves[logical], lane, get_target_zero(), result_type, pto)
                     if lane else leaves[logical])
            merged = value if merged is None else _por(merged, value, result_type, pto, cache)
        results.append(get_target_zero() if merged is None else merged)
    if used != leaves.keys():
        raise ValueError("predicate transfer dropped logical lanes")
    return tuple(results)


def ensure(parts, count, source_granularity, source_layout,
           result_granularity, result_layout, pto):
    source = mask_carrier(source_granularity, source_layout)
    result = mask_carrier(result_granularity, result_layout)
    source_map = mask_windows(count, source_granularity, source_layout)
    result_map = mask_windows(count, result_granularity, result_layout)
    if source.bits == result.bits and source_map == result_map:
        return tuple(parts)
    return transfer(parts, source.bits, source_map, result.bits, result_map, pto)


def prefix(active, count, granularity, layout, pto):
    """Generate dynamic logical prefix, then scatter with false holes."""
    signed = pto.attrs.signedness.signed
    unsigned = pto.attrs.signedness.unsigned

    def constant(value, typ):
        return pto.constant(value=NumericAttr(value, typ), result=typ, role="scalar")

    bounded = pto.maxi(
        active, constant(0, builtin.index), signedness=signed, result=builtin.index, role="scalar"
    )
    bounded = pto.mini(
        bounded, constant(count, builtin.index), signedness=unsigned, result=builtin.index, role="scalar"
    )
    remaining = pto.index_cast(bounded, signedness=signed, dst=builtin.i32, role="scalar")
    parts = []
    for _ in physical_parts_mask(count, MaskGranularity.B32, layout_types.contiguous()):
        value, remaining = pto.plt_b32(
            remaining, mask=pto.mask(granularity=MaskGranularity.B32), scalar_out=builtin.i32, role="predicateSetup"
        )
        parts.append(value)
    # Always transfer, including contiguous output, to prove padding is false.
    target = mask_carrier(granularity, layout)
    return transfer(parts, 32, mask_windows(count, MaskGranularity.B32, layout_types.contiguous()), target.bits,
                    mask_windows(count, granularity, layout), pto)


def constant_mask(values, count, granularity, layout, pto):
    """Generate an arbitrary logical constant with zero holes and padding."""
    if len(values) != count or any(value not in (0, 1) for value in values):
        raise ValueError("constant predicate payload must contain exactly count bits")
    target = mask_carrier(granularity, layout)
    typ = pto.mask(granularity=MaskGranularity(target.bits))
    zero = None
    one = None

    def get_zero():
        nonlocal zero
        if zero is None:
            zero = _all_false(typ, pto)
        return zero

    def get_one():
        nonlocal one
        if one is None:
            one = getattr(pto, f"pset_b{target.bits}")(pattern='PAT_VL1',
                result=typ, role="predicateSetup")
        return one
    results = []
    cache = {}
    for window in mask_windows(count, granularity, layout):
        merged = None
        for logical, lane in window:
            if values[logical]:
                value = _place_lane(get_one(), lane, get_zero(), typ, pto) if lane else get_one()
                merged = value if merged is None else _por(merged, value, typ, pto, cache)
        results.append(get_zero() if merged is None else merged)
    return tuple(results)


def data_mask_windows(count, bits, layout):
    """Same register byte positions as data, expressed at data bit width."""
    carrier = mask_carrier(MaskGranularity(bits), layout)
    return tuple(tuple((logical, lane * carrier.bits // bits) for logical, lane in window)
                 for window in mask_windows(count, MaskGranularity(bits), layout))


def compare_bridge(parts, count, bits, layout, pto):
    """Move compare results from data lanes onto the declared mask carrier.

    Dense layouts already place each predicate bit at the same register bit as
    its data lane, so widening the carrier with ``pbitcast`` is the exact view
    and keeps the existing cheap graph.  The compact no-slots group alias is
    the exception: data stays at lane ``i`` while the mask carrier can spell a
    residual stride, so that case needs the shared explicit transfer.
    """
    target = mask_carrier(MaskGranularity(bits), layout)
    data = data_windows(count, bits, layout)
    if data == data_mask_windows(count, bits, layout):
        expected = pto.mask(granularity=MaskGranularity(target.bits))
        return tuple(part if part.type == expected else
                     pto.pbitcast(part, result=expected, role="view")
                     for part in parts)
    return transfer(parts, bits, data, target.bits,
                    mask_windows(count, MaskGranularity(bits), layout), pto)


def select_bridge(parts, count, bits, layout, pto):
    source = mask_carrier(MaskGranularity(bits), layout)
    return transfer(parts, source.bits, mask_windows(count, MaskGranularity(bits), layout), bits,
                    data_mask_windows(count, bits, layout), pto)
