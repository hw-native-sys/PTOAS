# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. See LICENSE in the root of the software repository.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared exact packet-scatter body for element-aligned masked stores.

A ``pto.vscatter`` request is element-indexed, so a destination that is only
element aligned (not 32-byte aligned) can still be written exactly: active
request ``i`` writes one storage element at ``destination + offset + addrs[i]``
and inactive requests do not write.  This module owns that shared physical body
for every non-group layout family.  It emits only existing VPTO operations:
``addptr``/``castptr``, ``vbitcast``, ``vzunpack``, ``punpack``, ``pset_b*``,
``plt_b*``, ``pand``, ``vci`` and ``vscatter``.

The caller supplies one 2048-bit carrier whose logical lanes are in ascending
logical order and the matching element-granularity predicate at those lanes.
For b8 both 128-request halves are emitted; for b16/b32 the single request
group is emitted.  Low-precision storage is transported through a same-width
integer view (8-bit -> ``ui8``, ``hif8x2`` -> ``ui16``, ``bf16x2`` -> ``i32``)
and the pointer is cast to the same transport element type, because the
physical scatter verifier requires value and destination element types to
match.

``addresses`` is optional.  Without it each request lane ``j`` writes logical
element ``j`` of the packet (a zero lane ramp), which is the contiguous
materialisation used by dense/deinterleaved/combined families.  With it the
caller supplies the exact per-request element offsets relative to
``destination + offset``: one ``i16``/``i32`` carrier for b16/b32, or a
``(LOWER, HIGHER)`` pair of 128-lane ``i16`` carriers for b8.  Address vectors
must be injective on active request lanes; the independent oracle checks that
invariant from the layout coordinates.
"""

from type_expansion import physical_type
from vmipat_framework import AttrLiteral


_VL_LANES = frozenset((1, 2, 4, 8, 16, 32, 64, 128, 256))


def element_aligned(bits):
    """Address class of an element-aligned but not proven 32B-aligned store."""
    return (("not_aligned32",) if bits == 8 else
            (f"aligned{bits // 8}", "not_aligned32"))


def _constant(pto, value, type_name):
    return pto.constant(value=AttrLiteral(f"{value} : {type_name}"),
                        result=type_name, role="scalar")


def _all_mask(pto, bits):
    return getattr(pto, f"pset_b{bits}")(
        pattern="PAT_ALL", result=f"!pto.mask<b{bits}>",
        role="predicateSetup")


def _prefix(pto, bits, live):
    lanes = 2048 // bits
    if live >= lanes:
        return _all_mask(pto, bits)
    if live in _VL_LANES:
        return getattr(pto, f"pset_b{bits}")(
            pattern=f"PAT_VL{live}", result=f"!pto.mask<b{bits}>",
            role="predicateSetup")
    return getattr(pto, f"plt_b{bits}")(
        _constant(pto, live, "i32"), mask=f"!pto.mask<b{bits}>",
        scalar_out="i32", role="predicateSetup")[0]


def _bound(pto, mask, bits, live):
    """Intersect an exact predicate with the live request prefix."""
    lanes = 2048 // bits
    if live >= lanes:
        return mask
    return pto.pand(mask, _prefix(pto, bits, live), _all_mask(pto, bits),
                    result=f"!pto.mask<b{bits}>", role="predicateSetup")


def _view(pto, value, target):
    return value if value.type == target else pto.vbitcast(
        value, result=target, role="view")


def _transport(element, bits):
    """Return ``(pointer_type, value_type)`` for the physical request ABI."""
    if bits == 8:
        return "!pto.ptr<ui8, ub>", physical_type("ui8")
    if element == "!pto.hif8x2":
        return "!pto.ptr<ui16, ub>", physical_type("ui16")
    if element == "!pto.bf16x2":
        return "!pto.ptr<i32, ub>", physical_type("i32")
    return None, physical_type(element)


def index_type(bits):
    """Physical request index carrier type for one packet width."""
    if bits == 32:
        return "!pto.vreg<64xi32>"
    return "!pto.vreg<128xi16>"


def index_scalar_type(bits):
    return "i32" if bits == 32 else "i16"


def emit_packet_scatter(pto, *, element, bits, count, destination, offset,
                        data, mask, addresses=None):
    """Emit exact element-aligned writes for one logical packet.

    ``count`` is the number of live logical lanes in the packet (``1`` through
    ``2048 // bits``).  ``data`` and ``mask`` are already in ascending logical
    lane order.  ``addresses`` is either ``None`` (contiguous logical order) or
    the explicit request-offset carriers described in the module docstring.
    """
    lanes = 2048 // bits
    if not 1 <= count <= lanes:
        raise ValueError(f"packet count {count} outside 1..{lanes}")
    base = pto.addptr(destination, offset, result=destination.type,
                      role="scalar")
    pointer_type, value_type = _transport(element, bits)
    if bits == 8:
        pointer = (base if base.type == pointer_type else
                   pto.castptr(base, result=pointer_type, role="scalar"))
        raw = _view(pto, data, value_type)
        for half in (0, 1):
            half_live = min(128, max(0, count - half * 128))
            if half_live <= 0:
                continue
            slots = pto.vzunpack(
                raw, _constant(pto, half, "index"),
                result=physical_type("ui16"), role="unpack")
            view = _view(pto, slots, physical_type("ui8"))
            request_mask = pto.punpack(
                mask, part="LOWER" if half == 0 else "HIGHER",
                result="!pto.mask<b16>", role="unpack")
            request_mask = _bound(pto, request_mask, 16, half_live)
            if addresses is None:
                half_base = (pointer if half == 0 else
                             pto.addptr(pointer, _constant(pto, 128, "index"),
                                        result=pointer.type, role="scalar"))
                offsets = pto.vci(_constant(pto, 0, "i16"),
                                  result=index_type(16), role="semantic")
            else:
                half_base = pointer
                offsets = addresses[half]
            pto.vscatter(view, half_base, offsets, request_mask,
                         role="memoryWrite")
        return

    request_mask = _bound(pto, mask, bits, count)
    if pointer_type is None:
        pointer = base
        view = data
    else:
        pointer = pto.castptr(base, result=pointer_type, role="scalar")
        view = _view(pto, data, value_type)
    scalar = index_scalar_type(bits)
    offsets = (pto.vci(_constant(pto, 0, scalar), result=index_type(bits),
                       role="semantic") if addresses is None else addresses)
    pto.vscatter(view, pointer, offsets, request_mask, role="memoryWrite")
