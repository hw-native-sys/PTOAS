# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Explicit ensure_mask_layout / ensure_mask_granularity physical graphs.

The two roots are internal materialization helpers: their result must preserve
the logical predicate value while changing only the physical predicate carrier
layout and/or granularity.  Graphs are written with the predicate rearrange,
pack/unpack, pattern-mask and merge operations that the ISA defines; no
root-name dispatch and no data-vector op is involved.

The contiguous <-> block-deinterleaved b32 rows use the mainline vector
encoding/gather recipe, with explicit Compute roles. Other bijections use the
finite predicate extract/place/merge graph below.

The explicit rows bound the supported conversion domain. Residual registration
fills recipes in that domain whose physical mask carrier needs extra handling;
it does not introduce additional layout or granularity pairs.
"""
from vmipat_framework import Mask

from framework.model.spec_types import MaskGranularity, NumericAttr, pto as pto_types, builtin
from definitions.representations.type_expansion import PHYSICAL_VREG_BITS
from framework.model.spec_layouts import layouts as layout_types, LayoutKind
from definitions.representations.arity_contract import layout_fields, physical_parts_mask
from definitions.representations.type_expansion import LEGAL_ELEMENT_COUNTS


_PSET = {8: "pset_b8", 16: "pset_b16", 32: "pset_b32"}


def _bits(granularity):
    if not isinstance(granularity, MaskGranularity):
        raise TypeError("mask granularity must be a MaskGranularity, not text")
    return granularity.bits


def _physical_bits(granularity, layout):
    """Dense recipe width; values above 32 defer to residual registration."""
    return _bits(granularity) * layout_fields(layout)[2]


def _mask_type(granularity):
    return pto_types.mask(granularity=MaskGranularity(_bits(granularity)))


def _mask_types(count, granularity, layout):
    return physical_parts_mask(count, granularity, layout)


def _pset(mask_type, pattern, pto, role="predicateSetup"):
    op = getattr(pto, _PSET[mask_type.bits])
    return op(pattern=pattern, result=mask_type, role=role)


def _punpack(value, result_type, part, pto):
    return pto.punpack(value, part=part, result=result_type, role="unpack")


def _ppack(value, result_type, part, pto):
    return pto.ppack(value, part=part, result=result_type, role="pack")


def _pintlv(lhs, rhs, result_types, pto):
    granularity = MaskGranularity(result_types[0].bits)
    op = getattr(pto, f"pintlv_{granularity.ods_value}")
    return op(lhs, rhs, low=result_types[0], high=result_types[1],
              role="interleave")


def _pdintlv(lhs, rhs, result_types, pto):
    granularity = MaskGranularity(result_types[0].bits)
    op = getattr(pto, f"pdintlv_{granularity.ods_value}")
    return op(lhs, rhs, low=result_types[0], high=result_types[1],
              role="deinterleave")


def _por(lhs, rhs, mask_type, pto, cache):
    full = cache.get(mask_type)
    if full is None:
        full = _pset(mask_type, 'PAT_ALL', pto)
        cache[mask_type] = full
    return pto.por(lhs, rhs, full, result=mask_type, role="merge")


def _all_false(mask_type, pto):
    return _pset(mask_type, 'PAT_ALLF', pto)


def _physical_lane_map(count, granularity, layout):
    """Map each logical mask lane to its physical (part, lane) carrier.

    This follows the same layout fields as the data-layout contract: for
    ``block_deinterleaved`` one 32B block holds ``lanes_per_part / 8`` logical
    lanes, consecutive blocks are assigned round-robin to the layout parts, and
    each part packs its blocks densely.
    """
    kind, factor, stride, slots = layout_fields(layout)
    lanes = PHYSICAL_VREG_BITS // _physical_bits(granularity, layout)
    if kind == LayoutKind.GROUP and slots:
        return lambda lane: (lane // slots, lane % slots)
    if kind not in (LayoutKind.DEINTERLEAVED, LayoutKind.BLOCK_DEINTERLEAVED):
        factor = 1
    block = lanes // 8 if kind == LayoutKind.BLOCK_DEINTERLEAVED else 1
    arities = [(max(0, (count + factor - 1 - part) // factor) + lanes - 1) //
               lanes for part in range(factor)]
    offsets = [0]
    for arity in arities:
        offsets.append(offsets[-1] + arity)

    def mapping(lane):
        block_index = lane // block
        in_block = lane % block
        part = block_index % factor
        part_block = block_index // factor
        index_in_part = part_block * block + in_block
        return offsets[part] + index_in_part // lanes, index_in_part % lanes

    return mapping


def _extract_lanes(value, lanes, shift, depth, zero, mask_type, pto):
    """Compact every requested physical lane to position 0 of its own register.

    ``pdintlv * zero`` splits the current residue class by the next index bit:
    even positions stay in the low result, odd positions in the high result.
    Descending ``depth = log2(part width)`` times leaves exactly one lane per
    register, at position 0.
    """
    if shift == depth:
        if len(lanes) != 1:
            raise ValueError("mask lane extraction did not isolate one lane")
        return {lanes[0]: value}
    low, high = _pdintlv(value, zero, (mask_type, mask_type), pto)
    lower = [lane for lane in lanes if ((lane >> shift) & 1) == 0]
    upper = [lane for lane in lanes if (lane >> shift) & 1]
    extracted = {}
    if lower:
        extracted.update(_extract_lanes(low, lower, shift + 1, depth, zero,
                                        mask_type, pto))
    if upper:
        extracted.update(_extract_lanes(high, upper, shift + 1, depth, zero,
                                        mask_type, pto))
    return extracted


def _place_lane(value, destination, zero, mask_type, pto):
    """Move a lane-0 value to ``destination`` with a ``pintlv`` bit chain.

    One ``pintlv * zero`` maps a position ``p`` to ``2p`` (value first) or
    ``2p + 1`` (zero first), so consuming the destination index from the most
    significant bit builds that exact index.
    """
    current = value
    for shift in range(destination.bit_length() - 1, -1, -1):
        if (destination >> shift) & 1:
            current = _pintlv(zero, current, (mask_type, mask_type), pto)[0]
        else:
            current = _pintlv(current, zero, (mask_type, mask_type), pto)[0]
    return current


def _required_lane_map(count, granularity, source_layout, result_layout):
    """Return destination -> source physical positions for one relation."""
    source_map = _physical_lane_map(count, granularity, source_layout)
    result_map = _physical_lane_map(count, granularity, result_layout)
    destination_source = {}
    used_source = set()
    for lane in range(count):
        source = source_map(lane)
        destination = result_map(lane)
        if destination in destination_source and destination_source[destination] != source:
            raise ValueError("mask layout is not an injective lane map")
        destination_source[destination] = source
        used_source.add(source)
    return destination_source, used_source


def _assemble_permutation(source_parts, result_types, destination_source,
                          used_source, lanes, mask_type, pto, cache):
    """Extract, place and merge the pieces of one explicit lane permutation."""
    depth = lanes.bit_length() - 1
    zero = _all_false(mask_type, pto)
    leaves = {}
    for source_part in sorted({part for part, _ in used_source}):
        if source_part >= len(source_parts):
            raise ValueError("mask permutation source arity mismatch")
        extracted = _extract_lanes(
            source_parts[source_part],
            sorted(lane for part, lane in used_source if part == source_part),
            0, depth, zero, mask_type, pto)
        leaves.update({(source_part, lane): value
                       for lane, value in extracted.items()})
    pieces = [[] for _ in result_types]
    for destination, source in sorted(destination_source.items()):
        destination_part, destination_lane = destination
        if destination_part >= len(pieces):
            raise ValueError("mask permutation destination arity mismatch")
        if source not in leaves:
            raise ValueError("mask permutation source lane is missing")
        pieces[destination_part].append(_place_lane(
            leaves[source], destination_lane, zero, mask_type, pto))
    results = []
    for result_type, part_pieces in zip(result_types, pieces):
        if not part_pieces:
            results.append(_all_false(result_type, pto))
            continue
        result = part_pieces[0]
        for piece in part_pieces[1:]:
            result = _por(result, piece, result_type, pto, cache)
        results.append(result)
    return tuple(results)


def _permute_parts(source_parts, result_types, count, granularity, source_layout,
                   result_layout, pto, cache):
    """Realize an arbitrary same-granularity mask lane permutation.

    The map is derived only from the two layout contracts.  Every source lane is
    extracted to position 0, placed at its destination lane, and the per-part
    pieces are merged.  This is a finite explicit register graph; it never
    forwards a carrier.
    """
    lanes = PHYSICAL_VREG_BITS // _physical_bits(granularity, source_layout)
    if lanes != PHYSICAL_VREG_BITS // _physical_bits(granularity, result_layout):
        raise ValueError("mask permutation needs equal physical part widths")
    mask_type = result_types[0]
    if any(result_type != mask_type for result_type in result_types):
        raise ValueError("mask permutation result types disagree")
    destination_source, used_source = _required_lane_map(
        count, granularity, source_layout, result_layout)
    return _assemble_permutation(source_parts, result_types,
                                 destination_source, used_source, lanes,
                                 mask_type, pto, cache)


def _deinterleaved_to_contiguous(source_parts, result_types, pto):
    if len(source_parts) == 1:
        return tuple(source_parts)
    groups = len(source_parts) // 2
    results = []
    for group in range(groups):
        first = _factor4_result_type(result_types, len(results))
        second = _factor4_result_type(result_types, len(results) + 1)
        low, high = _pintlv(source_parts[group], source_parts[groups + group],
                            (first, second), pto)
        results.extend((low, high))
        if len(results) >= len(result_types):
            break
    return tuple(results[:len(result_types)])


def _contiguous_to_deinterleaved(source_parts, result_types, pto):
    if len(result_types) == 1:
        return tuple(source_parts)
    groups = len(result_types) // 2
    part0, part1 = [], []
    for group in range(groups):
        source_index = 2 * group
        lhs = source_parts[source_index]
        if source_index + 1 < len(source_parts):
            rhs = source_parts[source_index + 1]
        else:
            rhs = _all_false(result_types[group], pto)
        low, high = _pdintlv(lhs, rhs, (result_types[group],
                                        result_types[groups + group]), pto)
        part0.append(low)
        part1.append(high)
    return tuple(part0 + part1)


def _factor4_result_type(result_types, offset):
    return result_types[min(offset, len(result_types) - 1)]


def _deinterleaved4_to_contiguous(source_parts, result_types, pto):
    if len(source_parts) == 1:
        return tuple(source_parts)
    if len(source_parts) == 2:
        return _deinterleaved_to_contiguous(source_parts, result_types, pto)
    groups = len(source_parts) // 4
    results = []
    for group in range(groups):
        if len(results) >= len(result_types):
            break
        sources = [source_parts[part * groups + group] for part in range(4)]
        even_low, even_high = _pintlv(
            sources[0], sources[2],
            (_factor4_result_type(result_types, len(results)),
             _factor4_result_type(result_types, len(results) + 1)), pto)
        odd_low, odd_high = _pintlv(
            sources[1], sources[3],
            (_factor4_result_type(result_types, len(results)),
             _factor4_result_type(result_types, len(results) + 1)), pto)
        low = _pintlv(
            even_low, odd_low,
            (_factor4_result_type(result_types, len(results)),
             _factor4_result_type(result_types, len(results) + 1)), pto)
        results.extend(low)
        if len(results) >= len(result_types):
            break
        high = _pintlv(
            even_high, odd_high,
            (_factor4_result_type(result_types, len(results)),
             _factor4_result_type(result_types, len(results) + 1)), pto)
        results.extend(high)
    return tuple(results[:len(result_types)])


def _contiguous_to_deinterleaved4(source_parts, result_types, pto):
    if len(result_types) == 1:
        return tuple(source_parts)
    if len(result_types) == 2:
        return _contiguous_to_deinterleaved(source_parts, result_types, pto)
    groups = len(result_types) // 4
    parts = [[] for _ in range(4)]
    for group in range(groups):
        sources = []
        for lane in range(4):
            index = group * 4 + lane
            if index < len(source_parts):
                sources.append(source_parts[index])
            else:
                sources.append(_all_false(result_types[group], pto))
        low = _pdintlv(sources[0], sources[1],
                       (result_types[group], result_types[groups + group]), pto)
        high = _pdintlv(sources[2], sources[3],
                        (result_types[2 * groups + group],
                         result_types[3 * groups + group]), pto)
        even = _pdintlv(
            low[0], high[0],
            (result_types[group], result_types[2 * groups + group]), pto)
        odd = _pdintlv(
            low[1], high[1],
            (result_types[groups + group],
             result_types[3 * groups + group]), pto)
        for part, value in enumerate((even[0], odd[0], even[1], odd[1])):
            parts[part].append(value)
    return tuple(value for part in parts for value in part)


def _lane_stride_unpack(source_parts, result_types, source_granularity, stride,
                        pto):
    results = []
    for result_index, result_type in enumerate(result_types):
        source = source_parts[result_index // stride]
        part = result_index % stride
        first_part = 'HIGHER' if (part >= 2 if stride == 4 else part == 1) else 'LOWER'
        if stride == 4:
            first_type = _mask_type(MaskGranularity(_bits(source_granularity) * 2))
            current = _punpack(source, first_type, first_part, pto)
            current = _punpack(current, result_type,
                               'LOWER' if part % 2 == 0 else 'HIGHER', pto)
        else:
            current = _punpack(source, result_type, first_part, pto)
        results.append(current)
    return tuple(results)


def _lane_stride_pack(source_parts, result_types, stride, result_granularity,
                      pto, cache):
    if stride == 2:
        pair_type = result_types[0]
    else:
        pair_type = _mask_type(MaskGranularity(_bits(result_granularity) * 2))

    def pack_pair(low, high):
        packed = _ppack(low, pair_type, 'LOWER', pto)
        if high is None:
            return packed
        higher = _ppack(high, pair_type, 'HIGHER', pto)
        return _por(packed, higher, pair_type, pto, cache)

    results = []
    for result_index, result_type in enumerate(result_types):
        base = result_index * stride
        if base >= len(source_parts):
            break
        low_half = pack_pair(source_parts[base],
                             source_parts[base + 1] if base + 1 < len(source_parts) else None)
        if stride != 4:
            results.append(low_half)
            continue
        current = _ppack(low_half, result_type, 'LOWER', pto)
        if base + 2 >= len(source_parts):
            results.append(current)
            continue
        high_half = pack_pair(source_parts[base + 2],
                              source_parts[base + 3] if base + 3 < len(source_parts) else None)
        higher = _ppack(high_half, result_type, 'HIGHER', pto)
        results.append(_por(current, higher, result_type, pto, cache))
    return tuple(results)


def _block_mask_parts(source_parts, result_types, factor, to_block, pto):
    """Mainline block permutation: encode predicates, gather words, compare.

    Every vector action is charged Compute. Predicate/scalar setup is free;
    this keeps both emitted dataflow and solver pricing with the original path.
    """
    word = pto.vreg(elementCount=64, elementType=builtin.i32)
    mask = pto.mask(granularity=MaskGranularity.B32)
    if len(source_parts) != factor or tuple(result_types) != (mask,) * factor:
        raise ValueError("block mask permutation requires factor b32 carriers")
    full = pto.pset_b32(pattern='PAT_ALL', result=mask, role="predicateSetup")

    constants = {}

    def scalar(value, typ=builtin.i32):
        key = (value, typ)
        if key not in constants:
            constants[key] = pto.constant(
                value=NumericAttr(value, typ), result=typ, role="scalar")
        return constants[key]

    def shr(value, amount):
        return pto.vshrs(value, scalar(amount, builtin.i16), full, result=word, role="compute")

    def shl(value, amount):
        return pto.vshls(value, scalar(amount, builtin.i16), full, result=word, role="compute")

    def remainder(value, shift):
        return pto.vsub(value, shl(shr(value, shift), shift), full, result=word, role="compute")

    zero = scalar(0)
    zeros = pto.vdup(zero, full, result=word, role="compute")
    ones = pto.vdup(scalar(1), full, result=word, role="compute")
    encoded = tuple(pto.vsel(ones, zeros, part, result=word, role="compute") for part in source_parts)
    results = []
    shift = 4 if factor == 2 else 5
    for part in range(factor):
        logical = pto.vci(scalar(0 if to_block else part * 64), result=word, role="compute")
        if to_block:
            block_base = shl(shr(logical, 3), shift)
            logical = pto.vadd(block_base, remainder(logical, 3), full, result=word, role="compute")
            if part:
                logical = pto.vadds(logical, scalar(part * 8), full, result=word, role="compute")
            source_part = shr(logical, 6)
            source_lane = remainder(logical, 6)
        else:
            source_part = remainder(shr(logical, 3), 1 if factor == 2 else 2)
            row_base = shl(shr(logical, shift), 3)
            source_lane = pto.vadd(row_base, remainder(logical, 3), full, result=word, role="compute")
        result = pto.vselr(encoded[0], source_lane, result=word, role="compute")
        for index in range(1, factor):
            selected = pto.vselr(encoded[index], source_lane, result=word, role="compute")
            membership = pto.vcmps(source_part, scalar(index), full, cmp_mode='eq',
                result=mask, role="compute")
            result = pto.vsel(selected, result, membership, result=word, role="compute")
        results.append(pto.vcmps(result, zero, full, cmp_mode='ne', result=mask, role="compute"))
    return tuple(results)


def _dense_mask_conversion(source_parts, result_types, granularity, left, right, pto, cache):
    source_kind, source_factor, source_stride, _ = left
    result_kind, result_factor, result_stride, _ = right
    if source_kind == result_kind == LayoutKind.CONTIGUOUS:
        if source_stride == 1 and result_stride in (2, 4):
            return _lane_stride_unpack(source_parts, result_types,
                                       granularity, result_stride, pto)
        if source_stride in (2, 4) and result_stride == 1:
            return _lane_stride_pack(source_parts, result_types, source_stride,
                                     granularity, pto, cache)
        raise ValueError("unsupported dense mask lane_stride relation")
    return None


def _split_mask_conversion(source_parts, result_types, granularity, left, right, pto):
    source_kind, source_factor, source_stride, _ = left
    result_kind, result_factor, result_stride, _ = right
    if source_stride != 1 or result_stride != 1:
        return None
    if granularity == MaskGranularity.B32:
        if source_kind == LayoutKind.CONTIGUOUS and result_kind == LayoutKind.BLOCK_DEINTERLEAVED:
            return _block_mask_parts(source_parts, result_types, result_factor, True, pto)
        if source_kind == LayoutKind.BLOCK_DEINTERLEAVED and result_kind == LayoutKind.CONTIGUOUS:
            return _block_mask_parts(source_parts, result_types, source_factor, False, pto)
    if source_kind == LayoutKind.DEINTERLEAVED and source_factor == 2 and result_kind == LayoutKind.CONTIGUOUS:
        return _deinterleaved_to_contiguous(source_parts, result_types, pto)
    if source_kind == LayoutKind.CONTIGUOUS and result_kind == LayoutKind.DEINTERLEAVED and result_factor == 2:
        return _contiguous_to_deinterleaved(source_parts, result_types, pto)
    if source_kind == LayoutKind.DEINTERLEAVED and source_factor == 4 and result_kind == LayoutKind.CONTIGUOUS:
        return _deinterleaved4_to_contiguous(source_parts, result_types, pto)
    if source_kind == LayoutKind.CONTIGUOUS and result_kind == LayoutKind.DEINTERLEAVED and result_factor == 4:
        return _contiguous_to_deinterleaved4(source_parts, result_types, pto)
    return None


def _layout_convert(source_parts, result_types, count, source_granularity,
                    source_layout, result_layout, pto, cache):
    """Materialize one same-granularity mask layout relation."""
    if source_layout == result_layout:
        return tuple(source_parts)
    left, right = layout_fields(source_layout), layout_fields(result_layout)
    dense = _dense_mask_conversion(source_parts, result_types, source_granularity,
                                   left, right, pto, cache)
    if dense is not None:
        return dense
    split = _split_mask_conversion(source_parts, result_types, source_granularity,
                                   left, right, pto)
    if split is not None:
        return split
    source_kind, result_kind = left[0], right[0]
    if source_kind == result_kind == LayoutKind.GROUP:
        raise ValueError("group-slot mask layout pair needs an identity carrier")
    # The remaining same-granularity relations (notably C<->BD) are explicit
    # lane permutations rather than carrier forwarding.
    if source_kind != LayoutKind.GROUP and result_kind != LayoutKind.GROUP:
        return _permute_parts(source_parts, result_types, count,
                              source_granularity, source_layout, result_layout,
                              pto, cache)
    raise ValueError(f"unsupported mask layout relation {source_layout} -> "
                     f"{result_layout}")


def _chunks(logical_lanes, lanes_per_part):
    return (logical_lanes + lanes_per_part - 1) // lanes_per_part


def _widen_mask_chunks(source_parts, result_types, source_offset, source_chunks,
                       result_chunks, results, pto):
    produced = 0
    for chunk in range(source_chunks):
        if produced >= result_chunks:
            break
        source = source_parts[source_offset + chunk]
        results.append(_punpack(source, result_types[len(results)], 'LOWER', pto))
        produced += 1
        if produced < result_chunks:
            results.append(_punpack(source, result_types[len(results)], 'HIGHER', pto))
            produced += 1
    if produced != result_chunks:
        raise ValueError("widening mask granularity arity mismatch")


def _narrow_mask_chunks(source_parts, result_types, source_offset, source_chunks,
                        result_chunks, results, pto):
    consumed = 0
    part_cache = {}
    for _ in range(result_chunks):
        if consumed >= source_chunks:
            raise ValueError("narrowing mask granularity ran out of source chunks")
        lower_source = source_parts[source_offset + consumed]
        consumed += 1
        result_type = result_types[len(results)]
        packed = _ppack(lower_source, result_type, 'LOWER', pto)
        if consumed >= source_chunks:
            results.append(packed)
            continue
        higher_source = source_parts[source_offset + consumed]
        consumed += 1
        higher = _ppack(higher_source, result_type, 'HIGHER', pto)
        results.append(_por(packed, higher, result_type, pto, part_cache))
    if consumed != source_chunks:
        raise ValueError("narrowing mask granularity left unused source chunks")


def _granularity_step(source_parts, count, source_granularity,
                      result_granularity, layout, pto, cache):
    """One adjacent b8/b16/b32 predicate width conversion at a fixed layout."""
    source_bits = _bits(source_granularity)
    result_bits = _bits(result_granularity)
    kind, factor, _, slots = layout_fields(layout)
    result_types = _mask_types(count, result_granularity, layout)
    if source_bits == result_bits:
        return tuple(source_parts)
    source_lanes = PHYSICAL_VREG_BITS // source_bits
    result_lanes = PHYSICAL_VREG_BITS // result_bits
    group_layout = kind == LayoutKind.GROUP and slots > 0
    if group_layout and len(source_parts) == len(result_types) > 1:
        return tuple(
            _punpack(part, result_types[index], 'LOWER', pto)
            if result_bits > source_bits else
            _ppack(part, result_types[index], 'LOWER', pto)
            for index, part in enumerate(source_parts))
    factor = factor if kind in (LayoutKind.DEINTERLEAVED, LayoutKind.BLOCK_DEINTERLEAVED) else 1
    widening = result_bits > source_bits
    results = []
    source_offset = 0
    for part in range(factor):
        logical_lanes = (count + factor - 1 - part) // factor
        source_chunks = _chunks(logical_lanes, source_lanes)
        result_chunks = _chunks(logical_lanes, result_lanes)
        if widening:
            _widen_mask_chunks(source_parts, result_types, source_offset,
                               source_chunks, result_chunks, results, pto)
        else:
            _narrow_mask_chunks(source_parts, result_types, source_offset,
                                source_chunks, result_chunks, results, pto)
        source_offset += source_chunks
    if len(results) != len(result_types):
        raise ValueError("mask granularity result arity mismatch")
    return tuple(results)


def _physical_layout(layout):
    kind, factor, _, slots = layout_fields(layout)
    if kind == LayoutKind.CONTIGUOUS:
        return layout_types.contiguous()
    if kind == LayoutKind.DEINTERLEAVED:
        return layout_types.deinterleaved(factor)
    if kind == LayoutKind.BLOCK_DEINTERLEAVED:
        return layout_types.block_deinterleaved(factor)
    return layout_types.group(factor, slots=slots)


def _granularity_to(source_parts, count, source_granularity,
                    result_granularity, layout, pto, cache):
    rank = {value: value.rank for value in MaskGranularity}
    if source_granularity not in rank or result_granularity not in rank:
        raise ValueError("unsupported mask granularity")
    current = source_granularity
    parts = tuple(source_parts)
    while current != result_granularity:
        step = 1 if rank.get(current) < rank.get(result_granularity) else -1
        current = MaskGranularity(_bits(current) * 2 if step > 0 else _bits(current) // 2)
        parts = _granularity_step(parts, count, source_granularity, current,
                                  layout, pto, cache)
        source_granularity = current
    return parts


def _lower_granularity(source_parts, count, source_granularity, source_layout,
                       result_granularity, result_layout, pto):
    cache = {}
    source_bits = _physical_bits(source_granularity, source_layout)
    result_bits = _physical_bits(result_granularity, result_layout)
    physical_source_layout = _physical_layout(source_layout)
    physical_result_layout = _physical_layout(result_layout)
    if source_bits == result_bits and \
            physical_source_layout == physical_result_layout:
        return tuple(source_parts)
    if physical_source_layout == physical_result_layout:
        return _granularity_to(source_parts, count, MaskGranularity(source_bits),
                               MaskGranularity(result_bits), physical_source_layout, pto,
                               cache)
    parts = _granularity_to(source_parts, count, MaskGranularity(source_bits),
                            MaskGranularity(result_bits), physical_source_layout, pto,
                            cache)
    result_types = _mask_types(count, MaskGranularity(result_bits),
                               physical_result_layout)
    try:
        return _layout_convert(parts, result_types, count, MaskGranularity(result_bits),
                               physical_source_layout, physical_result_layout,
                               pto, cache)
    except ValueError:
        # A dense-split -> dense-split granularity row (D2 <-> D4) is not a
        # single mask layout relation.  The shared contract decomposes it
        # through the contiguous form, exactly like the old materializer did.
        if not (layout_fields(physical_source_layout)[0] in
                (LayoutKind.DEINTERLEAVED, LayoutKind.BLOCK_DEINTERLEAVED) and
                layout_fields(physical_result_layout)[0] in
                (LayoutKind.DEINTERLEAVED, LayoutKind.BLOCK_DEINTERLEAVED)):
            raise
        contiguous_types = _mask_types(count, MaskGranularity(result_bits), layout_types.contiguous())
        middle = _layout_convert(parts, contiguous_types, count,
                                 MaskGranularity(result_bits), physical_source_layout,
                                 layout_types.contiguous(), pto, cache)
        return _layout_convert(middle, result_types, count, MaskGranularity(result_bits),
                               layout_types.contiguous(), physical_result_layout, pto,
                               cache)


def _layout_pair(key):
    """Stable, readable suffix for one layout pair."""
    return str(key).replace(" = ", "_").replace(", ", "_").replace(" ", "")


def _register_layout(pattern, mask_type, pto, count, granularity, source_layout,
                     result_layout):
    source = mask_type[count, granularity, source_layout]
    result = mask_type[count, granularity, result_layout]
    name = (f"ensure_mask_layout_{granularity.ods_value}_{_layout_pair(source_layout)}"
            f"_to_{_layout_pair(result_layout)}_{count}")

    @pattern("pto.vmi.ensure_mask_layout", N=(count,), name=name)
    def lower(source_parts: source) -> result:
        result_types = _mask_types(count, granularity, result_layout)
        results = _layout_convert(source_parts, result_types, count,
                                  granularity, source_layout, result_layout,
                                  pto, {})
        if len(results) != len(result_types):
            raise ValueError(f"ensure_mask_layout arity mismatch: {name}")
        return results

    return lower


def _register_granularity(pattern, mask_type, pto, count, source_granularity,
                          result_granularity, source_layout, result_layout):
    source = mask_type[count, source_granularity, source_layout]
    result = mask_type[count, result_granularity, result_layout]
    name = (f"ensure_mask_granularity_{source_granularity.ods_value}_{_layout_pair(source_layout)}"
            f"_to_{result_granularity.ods_value}_{_layout_pair(result_layout)}_{count}")

    @pattern("pto.vmi.ensure_mask_granularity", N=(count,), name=name)
    def lower(source_parts: source) -> result:
        result_types = _mask_types(count, result_granularity, result_layout)
        results = _lower_granularity(source_parts, count, source_granularity,
                                     source_layout, result_granularity,
                                     result_layout, pto)
        if len(results) != len(result_types):
            raise ValueError(f"ensure_mask_granularity arity mismatch: {name}")
        return results

    return lower


# Specialized layout recipe seeds, historically derived from the removed
# kEnsureMaskLayoutPatterns. Residual registration completes the legal domain.
_LAYOUT_ROWS = (
    (MaskGranularity.B32, (1, 2, 4, 8, 64), layout_types.contiguous(), layout_types.contiguous(lane_stride=2)),
    (MaskGranularity.B32, (1, 2, 4, 8, 64), layout_types.contiguous(lane_stride=2), layout_types.contiguous()),
    (MaskGranularity.B16, (1, 2, 4, 8), layout_types.contiguous(), layout_types.contiguous(lane_stride=4)),
    (MaskGranularity.B16, (1, 2, 4, 8), layout_types.contiguous(lane_stride=4), layout_types.contiguous()),
    (MaskGranularity.B32, (1, 2, 4, 8), layout_types.contiguous(), layout_types.contiguous(lane_stride=4)),
    (MaskGranularity.B32, (1, 2, 4, 8), layout_types.contiguous(lane_stride=4), layout_types.contiguous()),
    (MaskGranularity.B16, (128, 256), layout_types.contiguous(), layout_types.deinterleaved(2)),
    (MaskGranularity.B32, (128, 256), layout_types.contiguous(), layout_types.deinterleaved(2)),
    (MaskGranularity.B32, (128,), layout_types.contiguous(), layout_types.block_deinterleaved(2)),
    (MaskGranularity.B16, (128, 256), layout_types.deinterleaved(2), layout_types.contiguous()),
    (MaskGranularity.B32, (128, 256), layout_types.deinterleaved(2), layout_types.contiguous()),
    (MaskGranularity.B32, (128,), layout_types.block_deinterleaved(2), layout_types.contiguous()),
    (MaskGranularity.B32, (256,), layout_types.contiguous(), layout_types.deinterleaved(4)),
    (MaskGranularity.B16, (256,), layout_types.contiguous(), layout_types.deinterleaved(4)),
    (MaskGranularity.B32, (256,), layout_types.contiguous(), layout_types.block_deinterleaved(4)),
    (MaskGranularity.B32, (256,), layout_types.deinterleaved(4), layout_types.contiguous()),
    (MaskGranularity.B16, (256,), layout_types.deinterleaved(4), layout_types.contiguous()),
    (MaskGranularity.B32, (256,), layout_types.block_deinterleaved(4), layout_types.contiguous()),
    (MaskGranularity.B8, (1, 2, 4, 8, 64, 128), layout_types.contiguous(),
     layout_types.contiguous(lane_stride=2)),
    (MaskGranularity.B16, (1, 2, 4, 8, 64), layout_types.contiguous(), layout_types.contiguous(lane_stride=2)),
    (MaskGranularity.B8, (1, 2, 4, 8, 64, 128), layout_types.contiguous(lane_stride=2),
     layout_types.contiguous()),
    (MaskGranularity.B16, (1, 2, 4, 8, 64), layout_types.contiguous(lane_stride=2), layout_types.contiguous()),
    (MaskGranularity.B8, (1, 2, 4, 8, 64), layout_types.contiguous(), layout_types.contiguous(lane_stride=4)),
    (MaskGranularity.B8, (1, 2, 4, 8, 64), layout_types.contiguous(lane_stride=4), layout_types.contiguous()),
)


# Specialized granularity recipe seeds expressed as (source
# granularity, result granularity, source layout, result layout).  A layout
# containing ``num_groups`` is instantiated per logical group count.
_GRANULARITY_ROWS = (
    (MaskGranularity.B8, MaskGranularity.B16, layout_types.contiguous(), layout_types.deinterleaved(2)),
    (MaskGranularity.B8, MaskGranularity.B16, layout_types.contiguous(lane_stride=2), layout_types.contiguous()),
    (MaskGranularity.B8, MaskGranularity.B16, layout_types.deinterleaved(2), layout_types.deinterleaved(4)),
    (MaskGranularity.B16, MaskGranularity.B32, layout_types.contiguous(), layout_types.deinterleaved(2)),
    (MaskGranularity.B16, MaskGranularity.B32, layout_types.contiguous(lane_stride=2), layout_types.contiguous()),
    (MaskGranularity.B16, MaskGranularity.B32, layout_types.deinterleaved(2), layout_types.deinterleaved(4)),
    (MaskGranularity.B16, MaskGranularity.B8, layout_types.deinterleaved(2), layout_types.contiguous()),
    (MaskGranularity.B16, MaskGranularity.B8, layout_types.contiguous(), layout_types.contiguous(lane_stride=2)),
    (MaskGranularity.B16, MaskGranularity.B8, layout_types.deinterleaved(4), layout_types.deinterleaved(2)),
    (MaskGranularity.B32, MaskGranularity.B16, layout_types.contiguous(), layout_types.contiguous()),
    (MaskGranularity.B32, MaskGranularity.B16, layout_types.deinterleaved(2), layout_types.contiguous()),
    (MaskGranularity.B32, MaskGranularity.B16, layout_types.contiguous(), layout_types.contiguous(lane_stride=2)),
    (MaskGranularity.B32, MaskGranularity.B16, layout_types.deinterleaved(4), layout_types.deinterleaved(2)),
    (MaskGranularity.B8, MaskGranularity.B32, layout_types.contiguous(), layout_types.deinterleaved(4)),
    (MaskGranularity.B8, MaskGranularity.B32, layout_types.contiguous(lane_stride=2), layout_types.deinterleaved(2)),
    (MaskGranularity.B8, MaskGranularity.B32, layout_types.contiguous(lane_stride=4), layout_types.contiguous()),
    (MaskGranularity.B32, MaskGranularity.B8, layout_types.deinterleaved(4), layout_types.contiguous()),
    (MaskGranularity.B32, MaskGranularity.B8, layout_types.contiguous(), layout_types.contiguous(lane_stride=4)),
    (MaskGranularity.B32, MaskGranularity.B8, layout_types.deinterleaved(2), layout_types.contiguous(lane_stride=2)),
)

_GROUP_ROWS = (
    (MaskGranularity.B8, MaskGranularity.B16, 1, 1),
    (MaskGranularity.B8, MaskGranularity.B16, 8, 2, 8, 1),
    (MaskGranularity.B16, MaskGranularity.B32, 1, 1),
    (MaskGranularity.B16, MaskGranularity.B32, 8, 2, 8, 1),
    (MaskGranularity.B8, MaskGranularity.B32, 1, 1),
    (MaskGranularity.B8, MaskGranularity.B32, 8, 4, 8, 1),
    (MaskGranularity.B16, MaskGranularity.B8, 1, 1),
    (MaskGranularity.B16, MaskGranularity.B8, 8, 1, 8, 2),
    (MaskGranularity.B16, MaskGranularity.B8, 8, 2, 8, 4),
    (MaskGranularity.B32, MaskGranularity.B16, 1, 1),
    (MaskGranularity.B32, MaskGranularity.B16, 8, 1, 8, 2),
    (MaskGranularity.B32, MaskGranularity.B8, 1, 1),
    (MaskGranularity.B32, MaskGranularity.B8, 8, 1, 8, 4),
)


def _identity_layouts(count):
    layouts = [
        layout_types.contiguous(),
        layout_types.contiguous(lane_stride=2),
        layout_types.contiguous(lane_stride=4),
        layout_types.deinterleaved(2),
        layout_types.deinterleaved(4),
        layout_types.block_deinterleaved(2),
        layout_types.block_deinterleaved(4),
    ]
    for factor in (2, 4):
        for stride in (2, 4):
            layouts.append(layout_types.deinterleaved(factor, lane_stride=stride))
    if count not in (1, 2, 4, 8):
        return layouts
    for slots in (1, 8):
        for stride in (1, 2, 4):
            layouts.append(layout_types.group(count, slots=slots, lane_stride=stride))
    return layouts


def _register_layout_relation(pattern, mask_type, pto, seen_layout,
                              granularity, counts, source_layout, result_layout):
    if _physical_bits(granularity, source_layout) not in (8, 16, 32) or \
            _physical_bits(granularity, result_layout) not in (8, 16, 32):
        return
    for count in counts:
        key = (granularity, source_layout, result_layout, count)
        if key in seen_layout:
            continue
        seen_layout.add(key)
        _register_layout(pattern, mask_type, pto, count, granularity,
                         source_layout, result_layout)


def _register_layout_relation_identities(pattern, mask_type, pto, seen_layout,
                                         granularity, counts, source_layout, result_layout):
    if _physical_bits(granularity, source_layout) not in (8, 16, 32) or \
            _physical_bits(granularity, result_layout) not in (8, 16, 32):
        return
    for count in counts:
        for layout in (source_layout, result_layout):
            key = (granularity, layout, layout, count)
            if key in seen_layout:
                continue
            seen_layout.add(key)
            _register_layout(pattern, mask_type, pto, count, granularity,
                             layout, layout)


def _register_layout_rows(pattern, mask_type, pto):
    """Register explicit layout relations before identity completions."""
    seen_layout = set()
    for granularity, counts, source_layout, result_layout in _LAYOUT_ROWS:
        _register_layout_relation(pattern, mask_type, pto, seen_layout,
                                  granularity, counts, source_layout, result_layout)

    for granularity, counts, source_layout, result_layout in _LAYOUT_ROWS:
        _register_layout_relation_identities(pattern, mask_type, pto, seen_layout,
                                             granularity, counts, source_layout, result_layout)

    return seen_layout


def _register_layout_identity_count(pattern, mask_type, pto, seen_layout, count, granularity):
    for layout in _identity_layouts(count):
        if _physical_bits(granularity, layout) not in (8, 16, 32):
            continue
        key = (granularity, layout, layout, count)
        if key in seen_layout:
            continue
        seen_layout.add(key)
        _register_layout(pattern, mask_type, pto, count, granularity,
                         layout, layout)


def _register_layout_identities(pattern, mask_type, pto, seen_layout):
    for count in sorted(LEGAL_ELEMENT_COUNTS):
        for granularity in (MaskGranularity.B8, MaskGranularity.B16, MaskGranularity.B32):
            _register_layout_identity_count(pattern, mask_type, pto, seen_layout, count, granularity)


def _register_granularity_identity_count(pattern, mask_type, pto, seen_granularity,
                                         count, granularity):
    for layout in _identity_layouts(count):
        if _physical_bits(granularity, layout) not in (8, 16, 32):
            continue
        key = (granularity, granularity, layout, count)
        if key in seen_granularity:
            continue
        seen_granularity.add(key)
        _register_granularity(pattern, mask_type, pto, count, granularity,
                              granularity, layout, layout)


def _register_granularity_identities(pattern, mask_type, pto):
    seen_granularity = set()
    for count in sorted(LEGAL_ELEMENT_COUNTS):
        for granularity in (MaskGranularity.B8, MaskGranularity.B16, MaskGranularity.B32):
            _register_granularity_identity_count(pattern, mask_type, pto,
                                                 seen_granularity, count, granularity)

    return seen_granularity


def _register_granularity_rows(pattern, mask_type, pto, seen_granularity):
    for source_granularity, result_granularity, source_layout, result_layout \
            in _GRANULARITY_ROWS:
        for count in sorted(LEGAL_ELEMENT_COUNTS):
            if _physical_bits(source_granularity, source_layout) not in \
                    (8, 16, 32) or _physical_bits(result_granularity,
                                                  result_layout) not in \
                    (8, 16, 32):
                continue
            key = (source_granularity, result_granularity, source_layout,
                   result_layout, count)
            if key in seen_granularity:
                continue
            seen_granularity.add(key)
            _register_granularity(pattern, mask_type, pto, count,
                                  source_granularity, result_granularity,
                                  source_layout, result_layout)


def _register_group_rows(pattern, mask_type, pto, seen_granularity):
    for row in _GROUP_ROWS:
        if len(row) == 4:
            source_granularity, result_granularity, source_slots, source_stride = row
            result_slots, result_stride = source_slots, source_stride
        else:
            (source_granularity, result_granularity, source_slots,
             source_stride, result_slots, result_stride) = row
        for count in (1, 2, 4, 8):
            source = layout_types.group(count, slots=source_slots, lane_stride=source_stride)
            result = layout_types.group(count, slots=result_slots, lane_stride=result_stride)
            if _physical_bits(source_granularity, source) not in (8, 16, 32) \
                    or _physical_bits(result_granularity, result) not in \
                    (8, 16, 32):
                continue
            key = (source_granularity, result_granularity, source, result,
                   count)
            if key in seen_granularity:
                continue
            seen_granularity.add(key)
            _register_granularity(pattern, mask_type, pto, count,
                                  source_granularity, result_granularity,
                                  source, result)


def register(pattern, pto):
    """Register the layout/granularity graph families, including C<->BD."""
    seen_layout = _register_layout_rows(pattern, Mask, pto)
    _register_layout_identities(pattern, Mask, pto, seen_layout)
    seen_granularity = _register_granularity_identities(pattern, Mask, pto)
    _register_granularity_rows(pattern, Mask, pto, seen_granularity)
    _register_group_rows(pattern, Mask, pto, seen_granularity)
