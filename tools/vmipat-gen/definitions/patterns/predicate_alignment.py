# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Data-aligned physical predicate views for masked VMI graphs.

A masked VMI operation applies its logical predicate to the logical data lanes.
The predicate carrier, however, is allowed to be wider than the data element
width and to keep a residual lane stride.  Forwarding that carrier as if its
physical lane number were the data lane number is only valid when both maps
coincide; every other layout needs an explicit predicate transfer.

The transfer itself is the shared, already-tested
``residual_mask_graphs.transfer`` contract: it extracts each logical predicate
bit, normalizes its carrier width with ``ppack``/``punpack``, places it at the
data-side physical lane, and fills every nonlogical destination lane with
false.  This module only derives the source and destination windows from the
two existing layout contracts; it contains no per-root special cases.

Dense and explicit-slots layouts place data lane ``i`` at the same physical
carrier position as the predicate, so their existing ``pbitcast`` view is
kept.  A no-slots compact group is the exception: its data stays dense at lane
``i`` even when the predicate carrier spells ``lane_stride`` 2 or 4.  That
combination always uses the explicit transfer, including the one-lane case
where the surviving valid lane happens to coincide.
"""
from framework.model.spec_types import MaskGranularity

from framework.model.spec_layouts import LayoutKind

from definitions.representations.arity_contract import data_windows, mask_carrier, mask_windows, layout_fields
from definitions.patterns import residual_mask_graphs


def windows(count, bits, layout):
    """Return ``(source_bits, source_windows, target_windows)``.

    ``source_windows`` is where the incoming VMI predicate carrier stores each
    logical bit; ``target_windows`` is where the data physical parts read the
    same logical bit.  Both are derived from the assigned layout, so a no-slots
    compact group correctly keeps the data at lane ``i`` even when the mask
    carrier spells a larger residual stride.
    """
    source_bits = mask_carrier(MaskGranularity(bits), layout).bits
    source = mask_windows(count, MaskGranularity(bits), layout)
    target = data_windows(count, bits, layout)
    return source_bits, source, target


def needs_transfer(layout):
    """Whether a compact no-slots spelling moves data away from its carrier."""
    kind, _, stride, slots = layout_fields(layout)
    return kind == LayoutKind.GROUP and slots == 0 and stride != 1


def align(parts, count, bits, layout, pto):
    """Return the predicate group consumed by the physical data parts."""
    source_bits, source_windows, target_windows = windows(count, bits, layout)
    if len(parts) != len(source_windows):
        raise ValueError("predicate alignment source arity mismatch")
    if needs_transfer(layout):
        # transfer isolates logical lanes; carrier padding needs no clear.
        return residual_mask_graphs.transfer(parts, source_bits, source_windows,
                                             bits, target_windows, pto)
    if source_bits == bits:
        return tuple(parts)
    expected = pto.mask(granularity=MaskGranularity(bits))
    return tuple(pto.pbitcast(part, result=expected, role="view")
                 for part in parts)


def masked_counts(count, bits, layout):
    """Registration guard: keep a legal signature only if alignment is defined."""
    try:
        windows(count, bits, layout)
    except ValueError:
        return ()
    return (count,)


def unalign(parts, count, bits, layout, pto):
    """Convert a data-aligned predicate result back to its declared carrier.

    Carry roots produce a predicate result in the same VMI layout as their
    active mask.  The physical instruction writes it at the data lanes, so a
    compact group with a strided carrier needs the inverse transfer; every
    other layout already coincides.
    """
    if not needs_transfer(layout):
        return tuple(parts)
    source_bits, source_windows, target_windows = windows(count, bits, layout)
    return residual_mask_graphs.transfer(parts, bits, target_windows,
                                         source_bits, source_windows, pto)
