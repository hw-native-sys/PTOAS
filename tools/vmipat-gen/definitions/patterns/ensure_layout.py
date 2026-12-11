# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Explicit bit-preserving layout conversions over the finite VReg domain.

Each signature has one lowering. Use a gather only for mappings without
a direct alias, interleave or pack implementation. Layout arithmetic reuses the generic storage-coordinate helpers;
the root graph itself contains the actual selectors, merges, and return aliases.
Every node declares its physical cost role: coordinate arithmetic and lane
selection are ``layoutRearrangement``, payload joins are ``merge``, and the
pack/interleave families keep their explicit ``pack``, ``unpack``,
``interleave``, and ``deinterleave`` roles.
"""
from collections import defaultdict

from vmipat_framework import VReg

from framework.model.spec_types import MaskGranularity, NumericAttr, builtin

from definitions.representations.type_expansion import PHYSICAL_VREG_BITS
from framework.model.spec_layouts import layouts as layout_types, LayoutKind
from definitions.representations.arity_contract import layout_fields, physical_parts_vreg
from definitions.patterns.lane_mapping import (Signature, _GenericEmitter, _flat_parts,
                              _logical_to_physical, _log2, _shape, _slug,
                              generic_layout_candidates, layout_reachable)
from definitions.representations.type_expansion import LEGAL_ELEMENT_COUNTS, STORAGE_BITS, physical_type
from vmipat_framework import LAYOUT_REARRANGEMENT_ROLE, MERGE_ROLE, ODSOps


def _dense_pair(count, bits, left, right):
    """Supported conversions among dense and deinterleaved layout_types."""
    c = (LayoutKind.CONTIGUOUS, 1, 1, 0)
    d2 = (LayoutKind.DEINTERLEAVED, 2, 1, 0)
    d4 = (LayoutKind.DEINTERLEAVED, 4, 1, 0)
    ls2 = (LayoutKind.CONTIGUOUS, 1, 2, 0)
    ls4 = (LayoutKind.CONTIGUOUS, 1, 4, 0)
    pair = frozenset((left, right))
    if pair == frozenset((c, d2)):
        return bits in (16, 32) and count in (128, 256)
    if pair == frozenset((c, d4)):
        return (bits == 16 and count == 256 or
                bits == 32 and count in (128, 256))
    if left == d2 and right == d4:
        # Native D2 -> D4 needs four full physical parts. The reverse has
        # a separate compact N128 implementation; its domain is asymmetric.
        return bits == 32 and count == 256
    if left == d4 and right == d2:
        return bits == 32 and count in (128, 256)
    if pair == frozenset((c, ls2)):
        return bits in (8, 16)
    if pair in (frozenset((c, ls4)), frozenset((ls2, ls4))):
        return bits == 8
    if pair == frozenset((d2, ls2)):
        return bits == 16 and count == 256
    return None


def _dense_group_pair(bits, left, right):
    """Supported dense to group packet relations in either direction."""
    c = (LayoutKind.CONTIGUOUS, 1, 1, 0)
    ls2 = (LayoutKind.CONTIGUOUS, 1, 2, 0)
    ls4 = (LayoutKind.CONTIGUOUS, 1, 4, 0)
    for dense, packet in ((left, right), (right, left)):
        kind, groups, stride, slots = packet
        if kind != LayoutKind.GROUP or slots not in (1, 8):
            continue
        if groups <= slots and groups * stride <= PHYSICAL_VREG_BITS // bits:
            if stride == 1 and dense == c:
                return True
            if stride == 1 and dense == ls2 and bits in (8, 16):
                return True
            if stride == 1 and dense == ls4 and bits == 8:
                return True
            if stride == 2 and dense in (c, ls2) and bits in (8, 16):
                return True
            if stride == 4 and dense in (c, ls4) and bits == 8:
                return True
    return False


def _group_pair(bits, left, right):
    """Supported group packet stride changes."""
    if (left[0] == right[0] == "num_groups" and
            left[1] == right[1] and left[3] == right[3] == 8):
        strides = frozenset((left[2], right[2]))
        return (bits in (8, 16) and strides == frozenset((1, 2)) or
                bits == 8 and strides in (frozenset((1, 4)), frozenset((2, 4))))
    return False


def _supported_pair(count, bits, source, result):
    """Conversion domain from the mainline ensure-layout table."""
    left = layout_fields(source)
    right = layout_fields(result)
    if left == right:
        return True
    dense = _dense_pair(count, bits, left, right)
    return (_dense_group_pair(bits, left, right) or _group_pair(bits, left, right)
            if dense is None else dense)


def _result_signatures(count, element, layouts, source):
    for result in layouts:
        if _supported_pair(count, STORAGE_BITS[element], source, result):
            yield Signature(count, count, element, source, result)


def signatures():
    for element in STORAGE_BITS:
        for count in sorted(LEGAL_ELEMENT_COUNTS):
            layouts = tuple(layout for layout in generic_layout_candidates(count)
                            if layout_reachable(count, element, layout))
            for source in layouts:
                yield from _result_signatures(count, element, layouts, source)


def part_aliases(signature):
    """Find complete physical-part aliases from active logical coordinates."""
    source_flat = _flat_parts(signature.source_count, signature.element,
                              signature.source_layout)
    result_flat = _flat_parts(signature.result_count, signature.element,
                              signature.result_layout)
    aliases = {}
    for logical in range(signature.source_count):
        source = _logical_to_physical(signature.source_count, signature.element,
                                      signature.source_layout, logical)
        result = _logical_to_physical(signature.result_count, signature.element,
                                      signature.result_layout, logical)
        if source[2] != result[2]:
            return None
        if result[:2] in aliases and aliases[result[:2]] != source[:2]:
            return None
        aliases[result[:2]] = source[:2]
    if any(part not in aliases for part in result_flat):
        return None
    return tuple(source_flat.index(aliases.get(part)) for part in result_flat)


def _logical_coordinates(emitter, part, chunk):
    """Inverse destination mapping using constant power-of-two arithmetic."""
    _, lanes, factor, block, stride, slots = _shape(
        emitter.signature.result_count, emitter.signature.element,
        emitter.signature.result_layout)
    local = emitter.shift_right(emitter.lane_index, _log2(stride))
    start = chunk * (slots if slots is not None else lanes // stride)
    if start:
        local = emitter.bit_or(local, emitter.vector_const(start))
    if slots is not None or factor == 1:
        return local
    in_block = (emitter.bit_and(local, emitter.vector_const(block - 1))
                if block > 1 else None)
    block_index = emitter.shift_right(local, _log2(block))
    logical = emitter.shift_left(block_index, _log2(factor))
    if part:
        logical = emitter.bit_or(logical, emitter.vector_const(part))
    logical = emitter.shift_left(logical, _log2(block))
    return emitter.bit_or(logical, in_block) if in_block is not None else logical


def _source_coordinates(emitter, logical):
    """Decode the source lane and source-part tag from logical coordinates."""
    if emitter.source_group_slots is None:
        block = emitter.source_block
        factor = emitter.source_factor
        block_index = emitter.shift_right(logical, _log2(block))
        part_block = emitter.shift_right(block_index, _log2(factor))
        index = emitter.shift_left(part_block, _log2(block))
        if block > 1:
            in_block = emitter.bit_and(logical, emitter.vector_const(block - 1))
            index = emitter.bit_or(index, in_block)
        positions = emitter.source_lanes // emitter.source_stride
        lane = (index if emitter.full_mask(positions - 1) else
                emitter.bit_and(index, emitter.vector_const(positions - 1)))
        lane = emitter.shift_left(lane, _log2(emitter.source_stride))
        if emitter.source_arity == 1:
            return lane, None
        tag = emitter.shift_right(index, _log2(positions))
        if factor > 1:
            part = emitter.bit_and(block_index, emitter.vector_const(factor - 1))
            tag = emitter.bit_or(emitter.shift_left(part, emitter.tag_shift), tag)
        return lane, tag
    slots = emitter.source_group_slots
    lane = (emitter.zero_vector if slots == 1 else
            emitter.bit_and(logical, emitter.vector_const(slots - 1)))
    lane = emitter.shift_left(lane, _log2(emitter.source_stride))
    tag = (emitter.shift_right(logical, _log2(slots))
           if emitter.source_arity > 1 else None)
    return lane, tag


def _register_mapping(pattern, vreg, pto, signature):
    source_type = vreg[signature.source_count, signature.element, signature.source_layout]
    result_type = vreg[signature.result_count, signature.element, signature.result_layout]
    result_types = physical_parts_vreg(signature.result_count, signature.element,
                                       signature.result_layout, STORAGE_BITS)
    aliases = part_aliases(signature)
    suffix = (f"{_slug(signature.element)}_{_slug(signature.source_layout)}_to_"
              f"{_slug(signature.result_layout)}")
    if aliases is not None:
        @pattern("pto.vmi.ensure_layout", N=(signature.result_count,),
                 name=f"ensure_layout_alias_{suffix}")
        def alias(value: source_type) -> result_type:
            return tuple(value[index] for index in aliases)
        return

    @pattern("pto.vmi.ensure_layout", N=(signature.result_count,),
             name=f"ensure_layout_gather_{suffix}")
    def gather(value: source_type) -> result_type:
        arithmetic = _GenericEmitter(
            signature, pto, coordinate_role=LAYOUT_REARRANGEMENT_ROLE)
        source_flat = _flat_parts(signature.source_count, signature.element,
                                  signature.source_layout)
        result_flat = _flat_parts(signature.result_count, signature.element,
                                  signature.result_layout)
        sources = tuple(arithmetic.carrier_source(part) for part in value)
        results = []
        for (part, chunk), result in zip(result_flat, result_types):
            logical = _logical_coordinates(arithmetic, part, chunk)
            lane, tag = _source_coordinates(arithmetic, logical)
            selected = pto.vselr(sources[0], lane, result=arithmetic.carrier,
                                  role=LAYOUT_REARRANGEMENT_ROLE)
            for index, (source_part, source_chunk) in enumerate(source_flat[1:], 1):
                mask = pto.vcmps(tag,
                    arithmetic.narrow(arithmetic.tag_value(source_part, source_chunk)),
                    arithmetic.all_mask, cmp_mode='eq', result=arithmetic.mask_type,
                    role=LAYOUT_REARRANGEMENT_ROLE)
                candidate = pto.vselr(sources[index], lane, result=arithmetic.carrier,
                                       role=LAYOUT_REARRANGEMENT_ROLE)
                selected = pto.vsel(candidate, selected, mask,
                                     result=arithmetic.carrier, role=MERGE_ROLE)
            results.append(arithmetic.result_value(selected, result))
        return tuple(results)


def _register_interleave(pattern, vreg, pto, signature):
    families = {layout_types.contiguous(): 1, layout_types.deinterleaved(2): 2, layout_types.deinterleaved(4): 4}
    before = families.get(signature.source_layout)
    after = families.get(signature.result_layout)
    if before is None or after is None or before == after:
        return False
    count = signature.source_count
    if count < max(before, after):
        return False
    unsupported_short_d4 = (before == 1 and after == 4
                            and count == 2 * (PHYSICAL_VREG_BITS // STORAGE_BITS[signature.element]))
    if unsupported_short_d4 and signature.element not in (
        builtin.f16,
        builtin.bf16,
        builtin.f32,
        builtin.i16,
        builtin.si16,
        builtin.ui16,
        builtin.i32,
        builtin.si32,
        builtin.ui32,
    ):
        # Native short C->D4 needs createZeroVector with scalar/vdup support.
        # Packed custom carriers and tf32 cannot materialize this padding.
        return False
    source_type = vreg[count, signature.element, signature.source_layout]
    result_type = vreg[count, signature.element, signature.result_layout]
    suffix = f"{_slug(signature.element)}_d{before}_to_d{after}"

    @pattern("pto.vmi.ensure_layout", N=(count,),
             name=f"ensure_layout_interleave_{suffix}")
    def interleave(value: source_type) -> result_type:
        return _emit_interleave(pto, signature, value)

    return True


def _pad_short_interleave(pto, signature, value, banks, carrier):
    """Supply the two absent carriers in the compact C to D4 recipe."""
    element = signature.element
    arith = ODSOps(pto.graph, pto.schemas, "arith")
    literal = 0.0 if element in (builtin.f16, builtin.bf16, builtin.f32) else 0
    scalar_type = element.with_signedness("signless") if element.kind == "integer" else element
    zero = arith.constant(value=NumericAttr(literal, scalar_type),
                          result=scalar_type, role="scalar")
    if scalar_type != element:
        builtin_ops = ODSOps(pto.graph, pto.schemas, "builtin")
        zero = builtin_ops.unrealized_conversion_cast(
            (zero,), outputs=(element,), role="scalar")
    bits = STORAGE_BITS[element]
    mask = getattr(pto, f"pset_b{bits}")(
        pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity(bits)), role="predicateSetup")
    padding = pto.vdup(zero, mask, result=carrier, role="semantic")
    banks[0].extend((padding, padding))


def _emit_interleave(pto, signature, value):
    families = {layout_types.contiguous(): 1, layout_types.deinterleaved(2): 2, layout_types.deinterleaved(4): 4}
    if signature.source_layout not in families or signature.result_layout not in families:
        raise ValueError("interleave needs a supported dense layout")
    before = families[signature.source_layout]
    after = families[signature.result_layout]
    count = signature.source_count
    # Lane permutations accept the payload type directly, as in native lowering.
    # Integer views are needed by index arithmetic, not by this network.
    carrier = physical_type(signature.element)
    lanes = PHYSICAL_VREG_BITS // STORAGE_BITS[signature.element]
    banks = defaultdict(list)
    source_flat = _flat_parts(count, signature.element, signature.source_layout)
    for (part, _), source in zip(source_flat, value):
        banks[part].append(source)
    # Native short C->D4 pads two carriers before the four-way network.
    if before == 1 and after == 4 and len(value) == 2:
        _pad_short_interleave(pto, signature, value, banks, carrier)
    factor = before
    while factor < after:
        split = defaultdict(list)
        for part in range(factor):
            sequence = banks[part]
            for index in range(0, len(sequence), 2):
                left = sequence[index]
                right = sequence[index + 1] if index + 1 < len(sequence) else left
                even, odd = pto.vdintlv(left, right, low=carrier,
                                        high=carrier,
                                        role="deinterleave")
                split[part].append(even)
                split[part + factor].append(odd)
        banks = split
        factor *= 2
    while factor > after:
        merged = defaultdict(list)
        half = factor // 2
        needed = (count // half + lanes - 1) // lanes
        for part in range(half):
            for left, right in zip(banks[part], banks[part + half]):
                low, high = pto.vintlv(left, right, low=carrier,
                                        high=carrier, role="interleave")
                merged[part].extend((low, high))
            merged[part] = merged[part][:needed]
        banks = merged
        factor = half
    return tuple(value for part in range(after) for value in banks[part])


def _register_pack(pattern, vreg, pto, signature):
    source_kind, _, source_stride, source_slots = layout_fields(signature.source_layout)
    result_kind, _, result_stride, result_slots = layout_fields(signature.result_layout)
    compact_source = source_kind == LayoutKind.CONTIGUOUS or source_kind == LayoutKind.GROUP and source_slots in (0, 8)
    compact_result = result_kind == LayoutKind.CONTIGUOUS or result_kind == LayoutKind.GROUP and result_slots in (0, 8)
    # Group layouts without slots use compact data lanes regardless of the
    # lane_stride spelling. Pack/unpack must follow physical placement.
    if source_kind == LayoutKind.GROUP and source_slots == 0:
        source_stride = 1
    if result_kind == LayoutKind.GROUP and result_slots == 0:
        result_stride = 1
    bits = STORAGE_BITS[signature.element]
    if not compact_source or not compact_result or source_stride == result_stride:
        return False
    if bits * max(source_stride, result_stride) > 32:
        return False
    if source_kind == result_kind == LayoutKind.CONTIGUOUS and min(source_stride, result_stride) > 1:
        # Native LS2↔LS4 goes through the unit-stride carrier.
        return False
    source_type = vreg[signature.source_count, signature.element, signature.source_layout]
    result_type = vreg[signature.result_count, signature.element, signature.result_layout]
    suffix = (f"{_slug(signature.element)}_{_slug(signature.source_layout)}_to_"
              f"{_slug(signature.result_layout)}")

    @pattern("pto.vmi.ensure_layout", N=(signature.result_count,),
             name=f"ensure_layout_pack_{suffix}")
    def pack(value: source_type) -> result_type:
        return _emit_pack(pto, signature, value)

    return True


def _pack_dense_level(pto, level, width):
    narrow = physical_type(builtin.unsigned[width])
    packed = []
    for part in range(0, len(level), 2):
        low = pto.vpack(level[part], part='LOWER', result=narrow, role="pack")
        if part + 1 < len(level):
            high = pto.vpack(level[part + 1], part='HIGHER', result=narrow, role="pack")
            mask = getattr(pto, f"pset_b{width}")(
                pattern='PAT_ALL',
                    result=pto.mask(granularity=MaskGranularity(width)),
                    role="predicateSetup")
            low = pto.vor(low, high, mask, result=narrow, role=MERGE_ROLE)
        packed.append(low)
    return packed


def pack_dense_parts(pto, value, bits, stride, result_types):
    """Pack each dense result independently, retaining native carrier order."""
    results = []
    carrier = physical_type(builtin.unsigned[bits * stride])
    for index, result in enumerate(result_types):
        sources = value[index * stride:(index + 1) * stride]
        level = [source if source.type == carrier else
                 pto.vbitcast(source, result=carrier, role="view") for source in sources]
        width = bits * stride
        while width > bits:
            width //= 2
            level = _pack_dense_level(pto, level, width)
        current = level[0]
        results.append(current if current.type == result else
                       pto.vbitcast(current, result=result, role="view"))
    return tuple(results)


def _expand_dense_parts(pto, value, bits, result_stride, result_types, arith):
    """Build each dense output carrier's native unpack chain."""
    results = []
    carrier = physical_type(builtin.unsigned[bits])
    for index, result in enumerate(result_types):
        source = value[index // result_stride]
        current = source if source.type == carrier else pto.vbitcast(
            source, result=carrier, role="view")
        width = bits
        divisor = result_stride
        while divisor > 1:
            divisor //= 2
            half = (index % result_stride) // divisor % 2
            selector = arith.constant(value=NumericAttr(half, builtin.index),
                                      result=builtin.index, role="scalar")
            width *= 2
            current = pto.vzunpack(current, selector,
                                  result=physical_type(builtin.unsigned[width]), role="unpack")
        results.append(current if current.type == result else
                       pto.vbitcast(current, result=result, role="view"))
    return tuple(results)


def _change_single_stride(pto, current, width, target_width, result, arith):
    """Change a compact packet's lane stride within one carrier."""
    while width > target_width:
        width //= 2
        current = pto.vpack(current, part='LOWER',
                            result=physical_type(builtin.unsigned[width]), role="pack")
    while width < target_width:
        half = arith.constant(value=NumericAttr(0, builtin.index), result=builtin.index, role="scalar")
        width *= 2
        current = pto.vzunpack(current, half,
                              result=physical_type(builtin.unsigned[width]), role="unpack")
    return (current if current.type == result else
            pto.vbitcast(current, result=result, role="view"),)


def _normalized_strides(signature):
    source_kind, _, source_stride, source_slots = layout_fields(signature.source_layout)
    result_kind, _, result_stride, result_slots = layout_fields(signature.result_layout)
    if source_kind == LayoutKind.GROUP and source_slots == 0:
        source_stride = 1
    if result_kind == LayoutKind.GROUP and result_slots == 0:
        result_stride = 1
    return source_kind, source_stride, result_kind, result_stride


def _unpack_level(pto, level, width, needed, arith):
    wider = physical_type(builtin.unsigned[width * 2])
    next_level = []
    for source in level:
        for half in (0, 1):
            if len(next_level) == needed:
                break
            part = arith.constant(value=NumericAttr(half, builtin.index), result=builtin.index, role="scalar")
            next_level.append(pto.vzunpack(source, part, result=wider, role="unpack"))
    return next_level


def _emit_pack(pto, signature, value):
    source_kind, source_stride, result_kind, result_stride = _normalized_strides(signature)
    bits = STORAGE_BITS[signature.element]
    result_types = physical_parts_vreg(signature.result_count, signature.element,
                                       signature.result_layout, STORAGE_BITS)
    if source_kind == result_kind == LayoutKind.CONTIGUOUS and result_stride == 1:
        return pack_dense_parts(pto, value, bits, source_stride, result_types)
    arith = ODSOps(pto.graph, pto.schemas, "arith")
    if source_kind == result_kind == LayoutKind.CONTIGUOUS and source_stride == 1:
        return _expand_dense_parts(pto, value, bits, result_stride, result_types, arith)
    carrier = physical_type(builtin.unsigned[bits * source_stride])
    level = [part if part.type == carrier else
             pto.vbitcast(part, result=carrier, role="view") for part in value]
    width = bits * source_stride
    # A short packet stays in one carrier. Change its stride directly,
    # preserving the legacy one-step pack/unpack candidates.
    if len(level) == 1 and len(result_types) == 1:
        return _change_single_stride(pto, level[0], width, bits * result_stride,
                                     result_types[0], arith)
    while width > bits:
        level = _pack_dense_level(pto, level, width // 2)
        width //= 2
    while width < bits * result_stride:
        lanes = PHYSICAL_VREG_BITS // bits
        needed = (signature.result_count * (width * 2 // bits) + lanes - 1) // lanes
        level = _unpack_level(pto, level, width, needed, arith)
        width *= 2
    return tuple(part if part.type == result else
                 pto.vbitcast(part, result=result, role="view")
                 for part, result in zip(level, result_types))


def _register_composed(pattern, vreg, pto, signature):
    pair = frozenset((signature.source_layout, signature.result_layout))
    d2 = layout_types.deinterleaved(2)
    ls2 = layout_types.contiguous(lane_stride=2)
    ls4 = layout_types.contiguous(lane_stride=4)
    if pair not in (frozenset((d2, ls2)), frozenset((ls2, ls4))):
        return False
    first = Signature(signature.source_count, signature.result_count,
                      signature.element, signature.source_layout, layout_types.contiguous())
    second = Signature(signature.source_count, signature.result_count,
                       signature.element, layout_types.contiguous(), signature.result_layout)
    source_type = vreg[signature.source_count, signature.element, signature.source_layout]
    result_type = vreg[signature.result_count, signature.element, signature.result_layout]
    suffix = f"{_slug(signature.element)}_{_slug(signature.source_layout)}_to_{_slug(signature.result_layout)}"

    @pattern("pto.vmi.ensure_layout", N=(signature.result_count,),
             name=f"ensure_layout_composed_{suffix}")
    def composed(value: source_type) -> result_type:
        dense = (_emit_interleave(pto, first, value) if first.source_layout == d2
                 else _emit_pack(pto, first, value))
        return (_emit_interleave(pto, second, dense) if second.result_layout == d2
                else _emit_pack(pto, second, dense))

    return True


def register(pattern, pto):
    for signature in signatures():
        # Native stride changes pack or unpack even when only lane zero is live.
        # Their graphs also supply the materialization cost to layout assignment.
        if _register_interleave(pattern, VReg, pto, signature):
            continue
        if _register_pack(pattern, VReg, pto, signature):
            continue
        if _register_composed(pattern, VReg, pto, signature):
            continue
        _register_mapping(pattern, VReg, pto, signature)
