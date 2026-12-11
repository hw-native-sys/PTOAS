# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Iota ramps over every finite legal dense and group-slot physical layout.

The VMI ``pto.vmi.iota`` contract is one scalar base plus an optional ASC/DESC
order.  A lowering must place ``base + i`` (ASC) or ``base - i`` (DESC) on
every *valid* physical lane of the assigned layout; padding lanes are fill.
The lane map is the one used by the VMI layout contract, not a per-family
approximation:

* dense layouts first map a logical lane through the block/deinterleave
  split and then multiply the in-part index by ``lane_stride``:

  ``block = i // B`` (B = 1 except block_deinterleaved, where B is the
  32-byte block width), ``part = block % F``,
  ``indexInPart = (block / F) * B + i % B``,
  ``physicalIndex = indexInPart * lane_stride``,
  ``chunk = physicalIndex / L``, ``lane = physicalIndex % L``.

* ``num_groups = N, slots = S, lane_stride = s`` puts logical group ``i`` at
  ``{part 0, chunk i / S, lane (i % S) * s}``.

Contiguous, lane-stride and ordinary deinterleaved cases retain mainline's
chunk recipes, including the rounding of a floating chunk base before the
vector addition. Floating lane-strided and group-slot ramps use float VCI
and a reciprocal lane-stride scale, without an integer-to-float conversion.
Other layouts use the same explicit integer lane-index recurrence.  For a dense part ``p`` and chunk ``c`` with physical
lane ``t``:

  ``u = floor(t / lane_stride)``
  ``i = p * B + u % B + (u / B) * F * B + c * (L / lane_stride) * F``

and for a group-slot chunk ``c``:

  ``i = c * S + floor(t / lane_stride)``.

The recurrence is built from ``vci(0)``, integer shifts, one vector subtract,
and vector/scalar adds.  Integer bases add through ``vadds`` in the result
element type, so two's-complement wraparound is explicit.
Floating recipes retain per-instruction rounding; reassociating a
chunk-base adjustment with the final vector addition changes observable bits.
The generic block/strided-deinterleaved lane maps still convert their integer
indices with ``vcvt``; their mainline-equivalence audit is separate.
Non-sampled/padding lanes are intentionally unspecified.

Constants use signless ``i<width>`` storage, as required by ``pto.constant``.
Standard builtin conversion casts bridge explicit ``si*``/``ui*`` scalars for
chunk-base arithmetic; the physical result keeps the declared signedness.  The grouped ``group_iota``
root is a separate contract and is not registered here.
"""
from itertools import product

from vmipat_framework import VReg as vreg
from vmipat_framework import Scalar as scalar_type
from definitions.representations.type_expansion import physical_type as physical_vreg_type

from framework.model.spec_types import MaskGranularity, NumericAttr, builtin

from definitions.representations.type_expansion import PHYSICAL_VREG_BITS
from framework.model.spec_layouts import layouts as layout_types

from definitions.patterns.scalar_types import (
    is_float, is_explicit_signedness, signless, element_bits, integer_literal,
)

from definitions.representations.arity_contract import physical_arity
from vmipat_framework import ODSOps


# The VMI iota verifier accepts 8/16/32-bit integers in every signedness
# spelling, plus f16/f32; bf16 is rejected by the verifier.  ``result`` is the logical element type.
ELEMENTS = (
    (builtin.i8, 8), (builtin.si8, 8), (builtin.ui8, 8),
    (builtin.i16, 16), (builtin.si16, 16), (builtin.ui16, 16),
    (builtin.f16, 16),
    (builtin.i32, 32), (builtin.si32, 32), (builtin.ui32, 32), (builtin.f32, 32),
)
COUNTS = (1, 2, 4, 8, 64, 128, 256)
ORDERS = ((None, ""), ("ASC", "_asc"), ("DESC", "_desc"))

# (layout spelling, file-name suffix, builder kind, factor, lane stride,
# group slots).  These five tuples are the originally integrated family; their
# names remain stable when a new layout is added.
LEGACY_LAYOUTS = (
    (layout_types.contiguous(), "c", "contiguous", 1, 1, 0),
    (layout_types.contiguous(lane_stride=2), "ls2", "lane_stride", 1, 2, 0),
    (layout_types.contiguous(lane_stride=4), "ls4", "lane_stride", 1, 4, 0),
    (layout_types.deinterleaved(2), "d2", "deinterleaved_legacy", 2, 1, 0),
    (layout_types.deinterleaved(4), "d4", "deinterleaved_legacy", 4, 1, 0),
)

# Deinterleaved layouts whose lane_stride was previously ignored by the old
# formula.  All counts are covered, including N < factor.
STRIDED_DEINTERLEAVED_LAYOUTS = (
    (layout_types.deinterleaved(2, lane_stride=2), "d2ls2", "deinterleaved", 2, 2, 0),
    (layout_types.deinterleaved(2, lane_stride=4), "d2ls4", "deinterleaved", 2, 4, 0),
    (layout_types.deinterleaved(4, lane_stride=2), "d4ls2", "deinterleaved", 4, 2, 0),
    (layout_types.deinterleaved(4, lane_stride=4), "d4ls4", "deinterleaved", 4, 4, 0),
)

# block_deinterleaved has a 32-byte block width and forces lane_stride = 1.
BLOCK_DEINTERLEAVED_LAYOUTS = (
    (layout_types.block_deinterleaved(2), "bd2", "block", 2, 1, 0),
    (layout_types.block_deinterleaved(4), "bd4", "block", 4, 1, 0),
)


def _scalar_type_view(pto, value, typ):
    """Use the standard MLIR bridge for equal-width integer signedness."""
    if value.type == typ:
        return value
    builtin_ops = ODSOps(pto.graph, pto.schemas, "builtin")
    return builtin_ops.unrealized_conversion_cast(
        (value,), outputs=(typ,), role="scalar")


def _constant(pto, typ, value):
    """Create a legal signless constant, then restore explicit signedness."""
    storage = signless(typ)
    if is_float(typ):
        text = float(value)
    else:
        text = integer_literal(value, element_bits(typ))
    arith = ODSOps(pto.graph, pto.schemas, "arith")
    result = arith.constant(value=NumericAttr(text, storage), result=storage, role="scalar")
    return _scalar_type_view(pto, result, typ)


def _all_true(pto, bits):
    return getattr(pto, f"pset_b{bits}")(
        pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity(bits)), role="predicateSetup")


def _chunk_base(pto, base, base_element, offset, order):
    """Mainline scalar chunk base, with modular integer add/sub before VCI."""
    if offset == 0:
        return base
    arith = ODSOps(pto.graph, pto.schemas, "arith")
    if is_float(base_element):
        offset_scalar = _constant(pto, base_element, offset)
        if order == "DESC":
            return arith.subf(base, offset_scalar, result=base_element, role="scalar")
        return arith.addf(base, offset_scalar, result=base_element, role="scalar")
    storage = signless(base_element)
    scalar = _scalar_type_view(pto, base, storage)
    offset_scalar = _constant(pto, storage, offset)
    operation = arith.subi if order == "DESC" else arith.addi
    adjusted = operation(scalar, offset_scalar, result=storage, role="scalar")
    return _scalar_type_view(pto, adjusted, base_element)


def _descending_chunk(pto, base, base_element, physical, bits, offset):
    """Build logical base-offset-lane without the hardware DESC bias."""
    predicate = _all_true(pto, bits)
    zero = _constant(pto, base_element, 0)
    ramp = pto.vci(zero, result=physical, role="semantic")
    chunk_base = _chunk_base(pto, base, base_element, offset, "DESC")
    if is_float(base_element):
        scale = _constant(pto, base_element, -1)
        ramp = pto.vmuls(ramp, scale, predicate, result=physical, role="semantic")
    else:
        ramp = pto.vneg(ramp, predicate, result=physical, role="semantic")
    return pto.vadds(ramp, chunk_base, predicate, result=physical, role="semantic")


def _float_strided_chunk(pto, base, element, physical, bits, stride, offset, order):
    """Mainline float VCI(0) * signed reciprocal stride + rounded chunk base."""
    predicate = _all_true(pto, bits)
    zero = _constant(pto, element, 0)
    ramp = pto.vci(zero, result=physical, role="semantic")
    chunk_base = _chunk_base(pto, base, element, offset, order)
    if stride != 1 or order == "DESC":
        factor = _constant(pto, element, (-1 if order == "DESC" else 1) / stride)
        ramp = pto.vmuls(ramp, factor, predicate, result=physical, role="semantic")
    return pto.vadds(ramp, chunk_base, predicate, result=physical, role="semantic")


# ---------------------------------------------------------------------------
# Lane-map recurrences for the layouts added after the first family.


def _log2_power_of_two(value):
    if value <= 0 or value & (value - 1):
        raise ValueError(f"lane-map constant is not a power of two: {value}")
    return value.bit_length() - 1


def _index_carrier(physical_type, result_element, bits):
    """Integer carrier used to compute a logical lane index.

    Integer results use an unsigned view so an i8 carrier's indices 128..255
    do not sign-fill through ``vshrs``.  Float results use a signed carrier
    because they are converted with the s16/s32 -> float ``vcvt`` rows.
    """
    if is_float(result_element):
        element = builtin.i16 if bits == 16 else builtin.i32
    else:
        element = builtin.unsigned[bits]
    return element, physical_type(element)


def _shift(pto, value, index_type, amount, predicate, *, left=False):
    """One integer lane shift; a zero shift is the identity."""
    if amount == 0:
        return value
    scalar = _constant(pto, builtin.i16, amount)
    operation = pto.vshls if left else pto.vshrs
    return operation(value, scalar, predicate, result=index_type,
                     role="semantic")


def _index_offset(pto, value, index_type, bits, offset, predicate):
    """Add a constant logical lane offset in the signless scalar spelling."""
    if offset == 0:
        return value
    return pto.vadds(value, _constant(pto, builtin.signless[bits], offset), predicate,
                     result=index_type, role="semantic")


def _dense_lane_ramp(pto, index_type, factor, block, lane_stride, predicate,
                     bits):
    """Physical-lane ramp ``i - (part * B + chunk * (L / s) * F)``.

    With ``u = floor(t / lane_stride)`` the dense lane map reduces to

      ``ramp = (u / B) * F * B + u % B``     (B = 1 for plain deinterleaved)
      ``ramp = u * F``.

    ``u / B`` and ``u % B`` are produced with shifts/subtract rather than a
    vector constant so the whole recurrence is visible in the physical graph.
    """
    zero = _constant(pto, builtin.signless[bits], 0)
    raw = pto.vci(zero, result=index_type, role="semantic")
    u = _shift(pto, raw, index_type, _log2_power_of_two(lane_stride),
               predicate)
    if block == 1:
        # Plain deinterleaved lanes use the factor to scale the local index.
        return _shift(pto, u, index_type, _log2_power_of_two(factor),
                      predicate, left=True)
    # Block deinterleaving splits the index into block and in-block positions.
    high = _shift(pto, u, index_type, _log2_power_of_two(block), predicate)
    low = _shift(pto, high, index_type, _log2_power_of_two(block), predicate,
                 left=True)
    remainder = pto.vsub(u, low, predicate, result=index_type,
                         role="semantic")
    scaled = _shift(pto, high, index_type,
                    _log2_power_of_two(factor * block), predicate, left=True)
    return pto.vadd(scaled, remainder, predicate, result=index_type,
                    role="semantic")


def _finish_lane_index(pto, physical_type, index, index_type, result_element,
                       bits, base, physical, predicate, order):
    """Turn an integer logical lane index into typed ``base +/- i``.

    Integer and float paths sit next to each other so the different rounding
    contracts stay visible: integers wrap modulo 2**bits, while floats convert
    the exact small integer index and then round once in the result element
    type.
    """
    if is_float(result_element):
        # Negate the exact integer index before conversion.
        if order == "DESC":
            index = pto.vneg(index, predicate, result=index_type, role="semantic")
        value = pto.vcvt(index, predicate, rnd="R", result=physical,
                         role="semantic")
        return pto.vadds(value, base, predicate, result=physical,
                         role="semantic")

    if index_type != physical:
        index = pto.vbitcast(index, result=physical, role="view")
    if order == "DESC":
        index = pto.vneg(index, predicate, result=physical, role="semantic")
    return pto.vadds(index, base, predicate, result=physical,
                     role="semantic")


def _dense_part_chunks(count, factor, block, lane_stride, lanes):
    """Physical chunk count per layout part, matching ``physical_arity``.

    The VMI helper's in-part logical lane count is the largest mapped
    ``indexInPart`` plus one; ``(logicalLanes - 1) * lane_stride + 1`` lanes are
    occupied and the physical arity is the ceiling over one carrier.
    """
    chunks = []
    for part in range(factor):
        last_index = -1
        for logical in range(count):
            block_index = logical // block
            if block_index % factor != part:
                continue
            index_in_part = (block_index // factor) * block + logical % block
            last_index = max(last_index, index_in_part)
        logical_lanes = last_index + 1
        occupied = (0 if logical_lanes == 0
                    else (logical_lanes - 1) * lane_stride + 1)
        chunks.append((occupied + lanes - 1) // lanes if occupied else 0)
    return tuple(chunks)


def _build_dense_lane_map(pto, physical_type, base, order, result_element,
                          element_shape, layout_shape, physical, arity):
    bits, count = element_shape
    factor, block, lane_stride = layout_shape
    lanes = PHYSICAL_VREG_BITS // bits
    if lanes % lane_stride:
        raise ValueError("lane_stride does not divide physical lane capacity")
    part_chunks = _dense_part_chunks(count, factor, block, lane_stride, lanes)
    if sum(part_chunks) != arity:
        raise ValueError(
            f"dense lane map arity {sum(part_chunks)} != contract {arity} "
            f"(N={count} F={factor} B={block} s={lane_stride})")
    _, index_type = _index_carrier(physical_type, result_element, bits)
    parts = []
    for part, chunks in enumerate(part_chunks):
        for chunk in range(chunks):
            predicate = _all_true(pto, bits)
            index = _dense_lane_ramp(pto, index_type, factor, block,
                                     lane_stride, predicate, bits)
            offset = (chunk * (lanes // lane_stride) * factor + part * block)
            index = _index_offset(pto, index, index_type, bits, offset,
                                  predicate)
            parts.append(_finish_lane_index(
                pto, physical_type, index, index_type, result_element, bits,
                base, physical, predicate, order))
    return tuple(parts)


def _build_group_lane_map(pto, physical_type, base, order, result_element,
                          element_shape, group_shape, physical, arity):
    bits, count = element_shape
    slots, lane_stride = group_shape
    expected = (count + slots - 1) // slots
    if arity != expected:
        raise ValueError(
            f"group-slot arity {arity} != ceil({count}/{slots})")
    _, index_type = _index_carrier(physical_type, result_element, bits)
    parts = []
    for chunk in range(arity):
        predicate = _all_true(pto, bits)
        zero = _constant(pto, builtin.signless[bits], 0)
        index = pto.vci(zero, result=index_type, role="semantic")
        index = _shift(pto, index, index_type,
                       _log2_power_of_two(lane_stride), predicate)
        index = _index_offset(pto, index, index_type, bits, chunk * slots,
                              predicate)
        parts.append(_finish_lane_index(
            pto, physical_type, index, index_type, result_element, bits, base,
            physical, predicate, order))
    return tuple(parts)


def _layout_cases(count):
    """All finite layout tuples registered for one logical lane count."""
    cases = []
    for layout, suffix, kind, factor, lane_stride, slots in LEGACY_LAYOUTS:
        if factor > 1 and count < factor:
            # N < factor is covered below by the generic lane-map builder.
            continue
        cases.append((layout, suffix, kind, factor, lane_stride, slots))
    for factor in (2, 4):
        if count < factor:
            cases.append((layout_types.deinterleaved(factor), f"d{factor}",
                          "deinterleaved", factor, 1, 0))
    cases.extend(STRIDED_DEINTERLEAVED_LAYOUTS)
    cases.extend(BLOCK_DEINTERLEAVED_LAYOUTS)
    if count not in (1, 2, 4, 8):
        return tuple(cases)
    for slots in (1, 8):
        # Mainline lowerSingleCarrierGroupSlotsIota requires one carrier.
        if count > slots:
            continue
        for lane_stride in (1, 2, 4):
            layout = layout_types.group(count, slots=slots)
            suffix = f"g{count}s{slots}"
            if lane_stride != 1:
                layout = layout.with_stride(lane_stride)
                suffix += f"ls{lane_stride}"
            cases.append((layout, suffix, "group", 1, lane_stride, slots))
    return tuple(cases)


def register(pattern, pto):
    """Register the finite iota family for the given finite-count domain."""

    def register_case(result_element, base_element, bits, count, layout,
                      layout_suffix, kind, factor, lane_stride, slots):
        result = vreg[count, result_element, layout]
        scalar = scalar_type[base_element]
        physical = physical_vreg_type(result_element)
        lanes = PHYSICAL_VREG_BITS // bits
        arity = physical_arity(count, lanes, layout)
        # Mainline lowerDeinterleavedIota requires equal chunks per part.
        if factor > 1 and arity % factor:
            return
        zero_type = base_element
        stem = f"iota_{result_element}_from_{base_element}_{layout_suffix}"

        def build_contiguous(base, order):
            parts = []
            # ASC chunks use vci(base + p*L). DESC uses an ASC zero ramp
            # followed by negation: hardware DESC has an upper-end bias.
            for part in range(arity):
                offset = part * lanes
                if order == "DESC":
                    index = _descending_chunk(pto, base, base_element, physical, bits, offset)
                else:
                    chunk_base = _chunk_base(pto, base, base_element,
                                             offset, order)
                    index = pto.vci(chunk_base, order=order,
                                    result=physical, role="semantic")
                parts.append(index)
            return tuple(parts)

        def build_integer_strided(base, order):
            parts = []
            # Lane-strided dense chunk.  Only every lane_stride-th
            # physical lane is sampled; the rest are layout fill.
            shift = lane_stride.bit_length() - 1
            lanes_per_chunk = lanes // lane_stride
            for part in range(arity):
                offset = part * lanes_per_chunk
                predicate = _all_true(pto, bits)

                # Integer ramp: logical right shift on the unsigned view
                # so wide i8 carriers do not sign-fill.
                zero = _constant(pto, zero_type, 0)
                index = pto.vci(zero, result=physical, role="semantic")
                shift_scalar = _constant(pto, builtin.i16, shift)
                if result_element.signedness == "unsigned":
                    shifted = pto.vshrs(index, shift_scalar, predicate,
                                        result=physical, role="semantic")
                    value = shifted
                else:
                    unsigned = physical_vreg_type(builtin.unsigned[bits])
                    viewed = pto.vbitcast(index, result=unsigned,
                                          role="view")
                    shifted = pto.vshrs(viewed, shift_scalar, predicate,
                                        result=unsigned, role="semantic")
                    value = pto.vbitcast(shifted, result=physical,
                                         role="view")
                if order == "DESC":
                    value = pto.vneg(value, predicate, result=physical,
                                     role="semantic")
                chunk_base = _chunk_base(pto, base, base_element, offset, order)
                value = pto.vadds(value, chunk_base, predicate,
                                  result=physical, role="semantic")
                parts.append(value)
            return tuple(parts)

        def build_legacy_channels(base, order):
            parts = []
            # The legacy deinterleaved path handles unit lane stride. Each
            # chunk begins at its part's logical offset; the vector index
            # supplies the remaining lanes within that part.
            chunks_per_part = arity // factor
            for part in range(factor):
                for chunk in range(chunks_per_part):
                    offset = part + factor * chunk * lanes
                    predicate = _all_true(pto, bits)
                    zero = _constant(pto, zero_type, 0)
                    factor_scalar = _constant(pto, zero_type, factor)
                    local = pto.vci(zero, result=physical,
                                    role="semantic")
                    scaled = pto.vmuls(local, factor_scalar, predicate,
                                       result=physical, role="semantic")
                    chunk_base = _chunk_base(pto, base, base_element, offset, order)
                    if order == "DESC":
                        base_vector = pto.vdup(chunk_base, predicate,
                                               result=physical, role="semantic")
                        value = pto.vsub(base_vector, scaled, predicate,
                                         result=physical, role="semantic")
                    else:
                        value = pto.vadds(scaled, chunk_base, predicate,
                                          result=physical, role="semantic")
                    parts.append(value)
            return tuple(parts)


        def build(base, order):

            if is_float(result_element) and kind in ("lane_stride", "group"):
                return tuple(_float_strided_chunk(
                    pto, base, result_element, physical, bits, lane_stride,
                    part * (lanes // lane_stride), order) for part in range(arity))

            if kind == "contiguous":
                return build_contiguous(base, order)

            if kind == "lane_stride":
                return build_integer_strided(base, order)

            if kind == "deinterleaved_legacy":
                return build_legacy_channels(base, order)
            if kind == "deinterleaved":
                block = 1
                return _build_dense_lane_map(
                    pto, physical_vreg_type, base, order, result_element, (bits, count),
                    (factor, block, lane_stride), physical, arity)

            if kind == "block":
                block = lanes // 8
                if block <= 0:
                    raise ValueError("block layout needs eight physical lanes")
                return _build_dense_lane_map(
                    pto, physical_vreg_type, base, order, result_element, (bits, count),
                    (factor, block, lane_stride), physical, arity)

            if kind == "group":
                return _build_group_lane_map(
                    pto, physical_vreg_type, base, order, result_element, (bits, count),
                    (slots, lane_stride), physical, arity)

            raise ValueError(f"unknown iota layout builder: {kind}")

        def make_lowering(order):
            def lowering(base: scalar) -> result:
                return build(base[0], order)
            return lowering

        for order, order_suffix in ORDERS:
            lowering = make_lowering(order)
            if order is None:
                pattern("pto.vmi.iota", N=(count,), name=stem)(lowering)
            else:
                pattern("pto.vmi.iota", N=(count,), attrs={"order": order},
                        name=f"{stem}{order_suffix}")(lowering)

    for result_element, bits in ELEMENTS:
        base_elements = (result_element,)
        if is_explicit_signedness(result_element):
            base_elements += (signless(result_element),)
        for base_element, count in product(base_elements, COUNTS):
            for layout, suffix, kind, factor, lane_stride, slots in _layout_cases(count):
                register_case(result_element, base_element, bits, count,
                              layout, suffix, kind, factor, lane_stride, slots)
