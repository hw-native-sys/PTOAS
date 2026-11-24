# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Group-slot broadcast, following mainline lowerGroupBroadcastParts.

Single source element: vdup LOWEST regardless of source slots or lane stride.
slots=8 with multiple source elements: vselr using shared ramp or constant indices.
slots=1: vdup LOWEST from each participating source chunk, then vsel merges.
Mainline prices the whole broadcast as semantic, including vselr and its
index construction. Keep both slot implementations on that same baseline;
charging only vselr changes layout selection in favor of uncharged vdup/vsel.
The layout rows below choose the supported pairs; output windows define the
actual lane mapping. Unsupported physical payload types use same-width bit views.
"""

from patterns.reductions import COUNTS, _prefix, _range_mask, source_windows
from type_expansion import STORAGE_BITS
from vmipat_framework import AttrLiteral, ODSOps


def _positions_mask(pto, bits, positions):
    """Union consecutive position runs, including strided output holes."""
    if len(positions) > 1:
        stride = positions[1] - positions[0]
        if stride in (2, 4) and bits * stride <= 32:
            interval = _range_mask(pto, bits, positions[0], positions[-1] + 1)
            sparse = _prefix(pto, bits * stride, 2048 // (bits * stride))
            sparse = pto.pbitcast(sparse, result=interval.type, role="view")
            return pto.pand(interval, sparse, _prefix(pto, bits, 2048 // bits),
                             result=interval.type, role="semantic")
    if len(positions) > 1 and positions[1] - positions[0] > 1:
        stride = positions[1] - positions[0]
        physical = f"!pto.vreg<{2048 // bits}xui{bits}>"
        zero = pto.constant(value=AttrLiteral(f"0 : i{bits}"),
                            result=f"i{bits}", role="scalar")
        index = pto.vci(zero, result=physical, role="semantic")
        low = pto.constant(value=AttrLiteral(f"{stride - 1} : i{bits}"),
                           result=f"i{bits}", role="scalar")
        all_mask = _prefix(pto, bits, 2048 // bits)
        low = pto.vdup(low, all_mask, result=physical, role="semantic")
        remainder = pto.vand(index, low, all_mask, result=physical, role="semantic")
        interval = _range_mask(pto, bits, positions[0], positions[-1] + 1)
        return pto.vcmps(remainder, zero, interval, cmp_mode="eq",
                         result=interval.type, role="semantic")
    return _range_mask(pto, bits, positions[0], positions[-1] + 1)


def _register_case(pattern, VReg, pto, element, bits, count, groups, slots,
                   source_stride, result_layout, suffix):
    source_layout = f"num_groups = {groups}"
    if slots:
        source_layout += f", slots = {slots}"
    if source_stride != 1:
        source_layout += f", lane_stride = {source_stride}"
    source_type = VReg[groups, element, source_layout]
    result_type = VReg[count, element, result_layout]
    slug = element.removeprefix("!pto.")

    @pattern("pto.vmi.group_broadcast", N=(count,), attrs={"num_groups": groups},
             name=f"group_broadcast_{slug}_g{groups}s{slots}ls{source_stride}_to_{suffix}")
    def lower(source: source_type) -> result_type:
        return emit_group_broadcast(pto, source, element, bits, count, groups,
                                    slots, source_stride, result_layout, suffix)


def emit_group_broadcast(pto, source, element, bits, count, groups, slots,
                         source_stride, result_layout, suffix, *, preserve_payload=False):
    """Shared physical broadcast graph for standalone and fused memory roots."""
    physical = f"!pto.vreg<{2048 // bits}x{element}>"
    # Retain the existing bit-view support for payloads the physical ops do
    # not accept directly (custom storage types and non-f16/bf16/f32 floats).
    native = element.startswith(("i", "si", "ui")) or element in ("f16", "bf16", "f32")
    payload = physical if native or preserve_payload else f"!pto.vreg<{2048 // bits}xui{bits}>"
    windows = source_windows(count, bits, result_layout)
    group_size = count // groups
    lanes = 2048 // bits
    # Mainline classifies compact first, even when a group fills one carrier.
    constant = count > lanes and group_size % lanes == 0
    result_stride = {"ls2": 2, "ls4": 4}.get(suffix, 1)
    period = group_size * result_stride if suffix in ("c", "ls2", "ls4") else 256 // bits
    _check_mapping(windows, group_size, period, constant, slots)
    # A single group always reads source lane zero, including slots=8 layouts.
    # Reuse the direct broadcast instead of constructing an all-zero index vector.
    if slots == 1 or groups == 1:
        source = tuple(_view(pto, part, payload) for part in source)
        all_mask = _prefix(pto, bits, lanes)
        outputs = []
        for window in windows:
            active_groups = sorted({logical // group_size for logical, _ in window})
            packet = pto.vdup(source[active_groups[0]], all_mask,
                              position="LOWEST", result=payload, role="semantic")
            for group in active_groups[1:]:
                positions = [lane for logical, lane in window if logical // group_size == group]
                active = _positions_mask(pto, bits, positions)
                splat = pto.vdup(source[group], all_mask, position="LOWEST",
                                 result=payload, role="semantic")
                packet = pto.vsel(splat, packet, active, result=payload, role="semantic")
            outputs.append(packet)
        return tuple(_view(pto, value, physical) for value in outputs)

    source = tuple(_view(pto, part, payload) for part in source)
    index_type = f"!pto.vreg<{lanes}xui{bits}>"
    needs_mask = constant or period > 1 or source_stride > 1 or any(
        (window[0][0] // group_size) % slots for window in windows)
    all_mask = _prefix(pto, bits, lanes) if needs_mask else None
    ramp = None
    if not constant:
        zero = _scalar(pto, 0, bits)
        ramp = pto.vci(zero, result=index_type, role="semantic")
        if period > 1:
            shift = _scalar(pto, period.bit_length() - 1, 16)
            ramp = pto.vshrs(ramp, shift, all_mask, result=index_type, role="semantic")
        if source_stride > 1:
            shift = _scalar(pto, source_stride.bit_length() - 1, 16)
            ramp = pto.vshls(ramp, shift, all_mask, result=index_type, role="semantic")
    indices_by_base = {}
    outputs = []
    for window in windows:
        first_group = window[0][0] // group_size
        base = (first_group % slots) * source_stride
        if base not in indices_by_base:
            indices = ramp
            if constant:
                scalar = _scalar(pto, base, bits)
                indices = pto.vdup(scalar, all_mask, result=index_type, role="semantic")
            elif base:
                scalar = _scalar(pto, base, bits)
                indices = pto.vadds(ramp, scalar, all_mask, result=index_type, role="semantic")
            indices_by_base[base] = indices
        outputs.append(pto.vselr(source[first_group // slots], indices_by_base[base],
                                 result=payload, role="semantic"))
    return tuple(_view(pto, value, physical) for value in outputs)


def _view(pto, value, result):
    if value.type == result:
        return value
    return pto.vbitcast(value, result=result, role="view")


def _scalar(pto, value, bits):
    arith = ODSOps(pto.graph, pto.schemas, "arith")
    return arith.constant(value=AttrLiteral(f"{value} : i{bits}"),
                          result=f"i{bits}", role="scalar")


def _check_mapping(windows, group_size, period, constant, slots):
    """Check mainline's per-live-lane contract during generation, not at runtime."""
    if period <= 0 or period & (period - 1):
        raise ValueError("group broadcast requires a power-of-two index period")
    for window in windows:
        first_group = window[0][0] // group_size
        for logical, lane in window:
            actual = logical // group_size
            expected = first_group if constant else first_group + lane // period
            if actual != expected or (slots == 8 and actual // slots != first_group // slots):
                raise ValueError("group broadcast layout does not match its index mapping")


def _layout_pairs(element, bits, count, groups, *, fused_load=False):
    """Mainline group-broadcast pairs, with duplicate shape matches coalesced."""
    # Mainline's table defaults include 64, but validateGroupBroadcastSources
    # rejects it: there is no executable 64-bit index contract to migrate.
    if bits not in (8, 16, 32):
        return
    size, block, lanes = count // groups, 256 // bits, 2048 // bits
    compact = bits in (8, 16, 32) and count <= lanes
    integer = element.startswith(("i", "si", "ui"))
    # Each row states (shape, source slots, source stride, output layout).
    rows = [
        (compact, 8, 1, "c"), (compact, 1, 1, "c"),
        (size * 4 == block, 8, 1, "ls4"),
        (size * 2 == block, 8, 1, "ls2"),
        (size == block, 8, 1, "c"), (size == block, 8, 1, "ls2"),
        (size == block, 8, 2, "c"), (size == block, 8, 4, "c"),
        (size == 2 * block, 8, 1, "c"), (size == 2 * block, 8, 1, "d2"),
        (size == 2 * block, 8, 1, "bd2"), (size == 2 * block, 1, 1, "c"),
        (size == 4 * block, 8, 1, "c"), (size == 4 * block, 8, 1, "ls2"),
        (size == 4 * block, 8, 1, "d4"), (size == 4 * block, 8, 1, "bd4"),
        (size == 4 * block, 1, 1, "c"),
        (size % lanes == 0, 8, 1, "c"), (size % lanes == 0, 1, 1, "c"),
        (size % (2 * lanes) == 0, 1, 1, "d2"),
        (size % (4 * lanes) == 0, 1, 1, "d4"),
    ]
    if integer and bits == 8:
        rows.extend(((compact, 8, 2, "c"), (compact, 8, 4, "c")))
    if integer and bits == 16:
        rows.extend((
            (compact, 8, 2, "c"),
            (size * 4 == block, 8, 2, "ls4"), (size * 2 == block, 8, 2, "ls2"),
            (size == block, 8, 2, "ls2"), (size % lanes == 0, 8, 2, "c"),
        ))
        for factor in (2, 4):
            rows.extend((size == factor * block, 8, 2, suffix)
                        for suffix in ("c", f"d{factor}", f"bd{factor}"))
    layouts = {
        "c": "contiguous", "ls2": "contiguous, lane_stride = 2",
        "ls4": "contiguous, lane_stride = 4",
        "d2": "deinterleaved = 2", "d4": "deinterleaved = 4",
        "bd2": "block_deinterleaved = 2", "bd4": "block_deinterleaved = 4",
    }
    for slots, stride, suffix in dict.fromkeys((slots, stride, suffix)
                                              for match, slots, stride, suffix in rows if match):
        # Noncompact, nonstrided rows must fill every physical output chunk
        # unless a split layout has a verified chunk-local selector plan.
        # Compact only matches C.
        # Match the first applicable mainline table row: the general one-block
        # stride-two row precedes the integer16 compact extension.
        compact_source = stride == 1 or (integer and bits == 8) or (
            integer and bits == 16 and stride == 2 and size != block)
        compact_row = compact and suffix == "c" and compact_source
        if suffix.startswith("bd"):
            result_factor = int(suffix[2:])
        elif suffix.startswith("d"):
            result_factor = int(suffix[1:])
        else:
            result_factor = 1
        block_fragment = (suffix.startswith("bd") and size < lanes and
                          lanes % block == 0)
        deinterleaved_fragment = (
            suffix.startswith("d") and size < lanes and
            size >= result_factor and size % result_factor == 0 and
            lanes % (size // result_factor) == 0)
        chunk_local_selector = block_fragment or deinterleaved_fragment
        if (not fused_load and not compact_row and suffix not in ("ls2", "ls4")
                and not chunk_local_selector):
            if any(len(window) != lanes for window in source_windows(count, bits, layouts[suffix])):
                continue
        yield slots, stride, layouts[suffix], suffix


def register(pattern, VReg, N, pto):
    """Register supported group-slot pairs without expanding their product."""
    for element, bits in STORAGE_BITS.items():
        for count in COUNTS:
            for groups in (1, 2, 4, 8):
                if count % groups:
                    continue
                for slots, stride, layout, suffix in _layout_pairs(element, bits, count, groups):
                    _register_case(pattern, VReg, pto, element, bits, count, groups,
                                   slots, stride, layout, suffix)
