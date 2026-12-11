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
from vmipat_framework import VReg

from framework.model.spec_types import NumericAttr, builtin

from definitions.representations.type_expansion import PHYSICAL_VREG_BITS
from framework.model.spec_layouts import layouts as layout_types, LayoutKind
from definitions.patterns.reductions import COUNTS, _prefix, _range_mask, source_windows
from definitions.representations.type_expansion import STORAGE_BITS
from vmipat_framework import ODSOps


def _positions_mask(pto, bits, positions):
    """Union consecutive position runs, including strided output holes."""
    if len(positions) > 1:
        stride = positions[1] - positions[0]
        if stride in (2, 4) and bits * stride <= 32:
            interval = _range_mask(pto, bits, positions[0], positions[-1] + 1)
            sparse = _prefix(pto, bits * stride, PHYSICAL_VREG_BITS // (bits * stride))
            sparse = pto.pbitcast(sparse, result=interval.type, role="view")
            return pto.pand(interval, sparse, _prefix(pto, bits, PHYSICAL_VREG_BITS // bits),
                             result=interval.type, role="semantic")
    if len(positions) > 1 and positions[1] - positions[0] > 1:
        stride = positions[1] - positions[0]
        physical = pto.vreg(elementCount=PHYSICAL_VREG_BITS // bits, elementType=builtin.unsigned[bits])
        zero = pto.constant(value=NumericAttr(0, builtin.signless[bits]),
                            result=builtin.signless[bits], role="scalar")
        index = pto.vci(zero, result=physical, role="semantic")
        low = pto.constant(value=NumericAttr(stride - 1, builtin.signless[bits]),
                           result=builtin.signless[bits], role="scalar")
        all_mask = _prefix(pto, bits, PHYSICAL_VREG_BITS // bits)
        low = pto.vdup(low, all_mask, result=physical, role="semantic")
        remainder = pto.vand(index, low, all_mask, result=physical, role="semantic")
        interval = _range_mask(pto, bits, positions[0], positions[-1] + 1)
        return pto.vcmps(remainder, zero, interval, cmp_mode='eq',
                         result=interval.type, role="semantic")
    return _range_mask(pto, bits, positions[0], positions[-1] + 1)


def _layout_tag(layout):
    if layout.kind == LayoutKind.CONTIGUOUS:
        return "c" if layout.lane_stride is None else f"ls{layout.lane_stride}"
    prefix = "d" if layout.kind == LayoutKind.DEINTERLEAVED else "bd"
    return f"{prefix}{layout.factor}"


def _register_case(pattern, vreg, pto, element_bits, count, groups, slots,
                   source_stride, result_layout):
    element, bits = element_bits
    source_layout = layout_types.group(groups)
    if slots:
        source_layout = source_layout.with_slots(slots)
    if source_stride != 1:
        source_layout = source_layout.with_stride(source_stride)
    source_type = vreg[groups, element, source_layout]
    result_type = vreg[count, element, result_layout]
    slug = str(element).removeprefix("!pto.")

    @pattern("pto.vmi.group_broadcast", N=(count,), attrs={"num_groups": groups},
             name=f"group_broadcast_{slug}_g{groups}s{slots}ls{source_stride}_to_{_layout_tag(result_layout)}")
    def lower(source: source_type) -> result_type:
        return emit_group_broadcast(pto, source, (element, bits), count, groups,
                                    slots, source_stride, result_layout)


def _broadcast_splats(pto, source, windows, group_size, bits, payload):
    """Broadcast from slot one and merge each output window in group order."""
    all_mask = _prefix(pto, bits, PHYSICAL_VREG_BITS // bits)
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
    return tuple(outputs)


def _broadcast_index(pto, ramp, base, bits, constant, all_mask, index_type):
    if constant:
        scalar = _scalar(pto, base, bits)
        return pto.vdup(scalar, all_mask, result=index_type, role="semantic")
    if base:
        scalar = _scalar(pto, base, bits)
        return pto.vadds(ramp, scalar, all_mask, result=index_type, role="semantic")
    return ramp


def _broadcast_selected(pto, source, windows, group_size, bits, slots,
                        source_stride, constant, period, payload):
    """Select source slots with a shared ramp or constant index vector."""
    lanes = PHYSICAL_VREG_BITS // bits
    index_type = pto.vreg(elementCount=lanes, elementType=builtin.unsigned[bits])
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
            indices_by_base[base] = _broadcast_index(
                pto, ramp, base, bits, constant, all_mask, index_type)
        outputs.append(pto.vselr(source[first_group // slots], indices_by_base[base],
                                 result=payload, role="semantic"))
    return tuple(outputs)


def emit_group_broadcast(pto, source, element_bits, count, groups, slots,
                         source_stride, result_layout, *, preserve_payload=False):
    """Shared physical broadcast graph for standalone and fused memory roots."""
    element, bits = element_bits
    physical = pto.vreg(elementCount=PHYSICAL_VREG_BITS // bits, elementType=element)
    native = element.kind == "integer" or element in (builtin.f16, builtin.bf16, builtin.f32)
    payload = (physical if native or preserve_payload else
               pto.vreg(elementCount=PHYSICAL_VREG_BITS // bits, elementType=builtin.unsigned[bits]))
    windows = source_windows(count, bits, result_layout)
    group_size = count // groups
    lanes = PHYSICAL_VREG_BITS // bits
    constant = count > lanes and group_size % lanes == 0
    period = (group_size * result_layout.stride
              if result_layout.kind == LayoutKind.CONTIGUOUS else 256 // bits)
    _check_mapping(windows, group_size, period, constant, slots)
    source = tuple(_view(pto, part, payload) for part in source)
    if slots == 1 or groups == 1:
        outputs = _broadcast_splats(pto, source, windows, group_size, bits, payload)
    else:
        outputs = _broadcast_selected(pto, source, windows, group_size, bits, slots,
                                      source_stride, constant, period, payload)
    return tuple(_view(pto, value, physical) for value in outputs)


def _view(pto, value, result):
    if value.type == result:
        return value
    return pto.vbitcast(value, result=result, role="view")


def _scalar(pto, value, bits):
    arith = ODSOps(pto.graph, pto.schemas, "arith")
    return arith.constant(value=NumericAttr(value, builtin.signless[bits]),
                          result=builtin.signless[bits], role="scalar")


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


def _broadcast_rows(element, bits, count, groups):
    """Ordered shape rows from the mainline broadcast table."""
    size, block, lanes = count // groups, 256 // bits, PHYSICAL_VREG_BITS // bits
    compact = bits in (8, 16, 32) and count <= lanes
    integer = element.kind == "integer"
    # Each row states (shape, source slots, source stride, output layout).
    contiguous = layout_types.contiguous()
    rows = [
        (compact, 8, 1, contiguous), (compact, 1, 1, contiguous),
        (size * 4 == block, 8, 1, layout_types.contiguous(lane_stride=4)),
        (size * 2 == block, 8, 1, layout_types.contiguous(lane_stride=2)),
        (size == block, 8, 1, contiguous),
        (size == block, 8, 1, layout_types.contiguous(lane_stride=2)),
        (size == block, 8, 2, contiguous), (size == block, 8, 4, contiguous),
        (size == 2 * block, 8, 1, contiguous),
        (size == 2 * block, 8, 1, layout_types.deinterleaved(2)),
        (size == 2 * block, 8, 1, layout_types.block_deinterleaved(2)),
        (size == 2 * block, 1, 1, contiguous),
        (size == 4 * block, 8, 1, contiguous),
        (size == 4 * block, 8, 1, layout_types.contiguous(lane_stride=2)),
        (size == 4 * block, 8, 1, layout_types.deinterleaved(4)),
        (size == 4 * block, 8, 1, layout_types.block_deinterleaved(4)),
        (size == 4 * block, 1, 1, contiguous),
        (size % lanes == 0, 8, 1, contiguous), (size % lanes == 0, 1, 1, contiguous),
        (size % (2 * lanes) == 0, 1, 1, layout_types.deinterleaved(2)),
        (size % (4 * lanes) == 0, 1, 1, layout_types.deinterleaved(4)),
    ]
    if integer and bits == 8:
        rows.extend(((compact, 8, 2, contiguous), (compact, 8, 4, contiguous)))
    if integer and bits == 16:
        rows.extend((
            (compact, 8, 2, contiguous),
            (size * 4 == block, 8, 2, layout_types.contiguous(lane_stride=4)),
            (size * 2 == block, 8, 2, layout_types.contiguous(lane_stride=2)),
            (size == block, 8, 2, layout_types.contiguous(lane_stride=2)),
            (size % lanes == 0, 8, 2, contiguous),
        ))
        for factor in (2, 4):
            layouts = (contiguous, layout_types.deinterleaved(factor), layout_types.block_deinterleaved(factor))
            rows.extend((size == factor * block, 8, 2, layout) for layout in layouts)
    return rows, (compact, integer), (size, block, lanes)


def _broadcast_chunk_local(size, block, lanes, layout):
    """Recognize split layouts whose selector is local to each carrier."""
    block_fragment = (
        layout.kind == LayoutKind.BLOCK_DEINTERLEAVED and size < lanes and lanes % block == 0)
    deinterleaved_fragment = (
        layout.kind == LayoutKind.DEINTERLEAVED and size < lanes and
        size >= layout.factor and size % layout.factor == 0 and
        lanes % (size // layout.factor) == 0)
    return block_fragment or deinterleaved_fragment


def _broadcast_row_supported(count_bits, shape, flags, row, fused_load):
    """Check whether a selected row has a complete physical output window."""
    count, bits = count_bits
    size, block, lanes = shape
    compact, integer = flags
    slots, stride, layout = row
    compact_source = stride == 1 or (integer and bits == 8) or (
        integer and bits == 16 and stride == 2 and size != block)
    compact_row = compact and layout == layout_types.contiguous() and compact_source
    strided = layout.kind == LayoutKind.CONTIGUOUS and layout.stride in (2, 4)
    needs_complete_window = not fused_load and not compact_row and not strided
    if needs_complete_window and not _broadcast_chunk_local(size, block, lanes, layout):
        return not any(len(window) != lanes for window in source_windows(count, bits, layout))
    return True


def _layout_pairs(element, bits, count, groups, *, fused_load=False):
    """Mainline group-broadcast pairs, with duplicate shape matches coalesced."""
    if bits not in (8, 16, 32):
        return
    rows, (compact, integer), (size, block, lanes) = _broadcast_rows(element, bits, count, groups)
    for slots, stride, layout in dict.fromkeys((slots, stride, layout)
                                               for match, slots, stride, layout in rows if match):
        if not _broadcast_row_supported((count, bits), (size, block, lanes),
                                        (compact, integer), (slots, stride, layout), fused_load):
            continue
        yield slots, stride, layout


def register(pattern, pto):
    """Register supported group-slot pairs without expanding their product."""
    for element, bits in STORAGE_BITS.items():
        for count in COUNTS:
            for groups in (1, 2, 4, 8):
                _register_group_rows(pattern, VReg, pto, element, bits, count, groups)


def _register_group_rows(pattern, vreg, pto, element, bits, count, groups):
    if count % groups:
        return
    for slots, stride, layout in _layout_pairs(element, bits, count, groups):
        _register_case(pattern, vreg, pto, (element, bits), count, groups,
                       slots, stride, layout)
