# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Group-periodic ramps over unit-stride contiguous layout_types.

For logical length N and group count G, lane i contains base +/- (i % (N/G)).
The verifier requires N/G to divide or be a multiple of the physical lane
count. All valid groups in the finite N domain are registered, including
16/32/64/128/256; this group attribute is independent of layout num_groups.

Integer cases retain compact vci and bit-mask recipes. Floating cases use
mainline's float chunk bases and, for sub-VL groups, a full ramp adjusted by
each group's offset under a lane-range mask. Both intermediate roundings are
observable; an integer remainder followed by vcvt is not equivalent.
Repeated physical chunks share the same SSA result at the same group offset.
The verifier permits f16/f32, but rejects bf16.
Contiguous integer DESC chunks share iota's ascending-zero-ramp recipe;
physical VCI DESC is not the logical base-minus-index operation.

Integer scalar constants use signless storage. Nonzero chunk offsets use
scalar arithmetic through the same builtin signedness bridges as ordinary
iota; repeated offsets still share one physical chunk.
"""
from itertools import product

from vmipat_framework import VReg as vreg
from vmipat_framework import Scalar as scalar_type
from definitions.representations.type_expansion import physical_type

from framework.model.spec_types import MaskGranularity, NumericAttr, builtin

from definitions.representations.type_expansion import PHYSICAL_VREG_BITS
from framework.model.spec_layouts import layouts as layout_types

from definitions.patterns.scalar_types import (
    is_float, is_explicit_signedness, signless, element_bits, integer_literal,
)

from definitions.representations.arity_contract import physical_arity
from vmipat_framework import ODSOps
from definitions.patterns.iota import _chunk_base, _descending_chunk
from definitions.patterns.reductions import _range_mask


ELEMENTS = (
    (builtin.i8, 8), (builtin.si8, 8), (builtin.ui8, 8),
    (builtin.i16, 16), (builtin.si16, 16), (builtin.ui16, 16),
    (builtin.f16, 16),
    (builtin.i32, 32), (builtin.si32, 32), (builtin.ui32, 32), (builtin.f32, 32),
)
COUNTS = (1, 2, 4, 8, 64, 128, 256)
GROUPS = (2, 4, 8, 16, 32, 64, 128, 256)
ORDERS = ((None, ""), ("ASC", "_asc"), ("DESC", "_desc"))
LAYOUT = layout_types.contiguous()


def _constant(pto, typ, value):
    """One scalar constant with the exact type required by the ODS contract."""
    if is_float(typ):
        text = float(value)
    else:
        text = integer_literal(value, element_bits(typ))
    arith = ODSOps(pto.graph, pto.schemas, "arith")
    return arith.constant(value=NumericAttr(text, typ), result=typ, role="scalar")


def _all_true(pto, bits):
    return getattr(pto, f"pset_b{bits}")(
        pattern='PAT_ALL', result=pto.mask(granularity=MaskGranularity(bits)), role="predicateSetup")


def _subvl_chunk(pto, base, base_element, physical, bits, lanes, group_size,
                 order):
    """One shared physical chunk for group size S < physical lanes."""
    all_true = _all_true(pto, bits)
    if group_size == 1:
        return pto.vdup(base, all_true, result=physical, role="semantic")

    # Integer sub-VL: the finite domain makes S a power of two.  Keep the
    # constants signless so an explicitly signed/unsigned base stays valid.
    zero = _constant(pto, builtin.signless[bits], 0)
    mask_scalar = _constant(pto, builtin.signless[bits], group_size - 1)
    lane_ids = pto.vci(zero, result=physical, role="semantic")
    mask_vector = pto.vdup(mask_scalar, all_true, result=physical,
                           role="semantic")
    remainder = pto.vand(lane_ids, mask_vector, all_true, result=physical,
                         role="semantic")
    if order == "DESC":
        base_vector = pto.vdup(base, all_true, result=physical,
                               role="semantic")
        return pto.vsub(base_vector, remainder, all_true, result=physical,
                        role="semantic")
    return pto.vadds(remainder, base, all_true, result=physical,
                     role="semantic")


def _float_contiguous_chunk(pto, base, element, physical, bits, offset, order):
    if order == "DESC":
        return _descending_chunk(pto, base, element, physical, bits, offset)
    chunk_base = _chunk_base(pto, base, element, offset, order)
    return pto.vci(chunk_base, order=order, result=physical, role="semantic")


def _float_subvl_chunk(pto, base, element, physical, bits, group_size, order):
    """Mainline residual sub-VL recipe: float full ramp, group bias, lane select."""
    predicate = _all_true(pto, bits)
    if group_size == 1:
        return pto.vdup(base, predicate, result=physical, role="semantic")
    full = _float_contiguous_chunk(pto, base, element, physical, bits, 0, order)
    zero = _constant(pto, element, 0)
    result = pto.vdup(zero, predicate, result=physical, role="semantic")
    for begin in range(0, PHYSICAL_VREG_BITS // bits, group_size):
        adjusted = full
        if begin:
            offset = _constant(pto, element, begin if order == "DESC" else -begin)
            adjusted = pto.vadds(full, offset, predicate, result=physical, role="semantic")
        active = _range_mask(pto, bits, begin, begin + group_size, role="predicateSetup")
        result = pto.vsel(adjusted, result, active, result=physical, role="semantic")
    return result


def _floating_parts(pto, base, order, element, bits, group_size, physical, arity):
    lanes = PHYSICAL_VREG_BITS // bits
    if group_size < lanes:
        chunk = _float_subvl_chunk(pto, base, element, physical, bits, group_size, order)
        return (chunk,) * arity
    chunks = {}
    results = []
    for part in range(arity):
        offset = (part * lanes) % group_size
        if offset not in chunks:
            chunks[offset] = _float_contiguous_chunk(pto, base, element, physical, bits, offset, order)
        results.append(chunks[offset])
    return tuple(results)


def register(pattern, pto):
    """Register the finite group_iota family for the given count domain."""

    def register_case(result_element, base_element, bits, count, group):
        lanes = PHYSICAL_VREG_BITS // bits
        group_size = count // group
        compatible = group_size % lanes == 0 or lanes % group_size == 0
        if not compatible:
            # The VMIGroupIotaOp verifier rejects this shape.
            return
        if group_size > 1 and group_size < lanes and \
                group_size & (group_size - 1):
            # Counts and groups in this finite domain are powers of two.
            raise ValueError("group_iota sub-VL group_size must be a power of "
                             "two")
        result = vreg[count, result_element, LAYOUT]
        scalar = scalar_type[base_element]
        physical = physical_type(result_element)
        arity = physical_arity(count, lanes, LAYOUT)
        stem = f"group_iota_{result_element}_from_{base_element}_c_g{group}"

        def build(base, order):
            if is_float(result_element):
                return _floating_parts(pto, base, order, result_element, bits,
                                       group_size, physical, arity)
            if group_size < lanes:
                chunk = _subvl_chunk(pto, base, base_element, physical, bits,
                                     lanes, group_size, order)
                return tuple(chunk for _ in range(arity))

            # Contiguous chunks with S >= lanes.  Memoize by chunk bias so a
            # repeated bias reuses one SSA ramp, exactly like sharedChunks.
            chunks = {}
            results = []
            for part in range(arity):
                offset = (part * lanes) % group_size
                if offset not in chunks:
                    if order == "DESC":
                        chunks[offset] = _descending_chunk(
                            pto, base, base_element, physical, bits, offset)
                    else:
                        chunk_base = _chunk_base(
                            pto, base, base_element, offset, order)
                        chunks[offset] = pto.vci(chunk_base, order=order,
                                                 result=physical,
                                                 role="semantic")
                results.append(chunks[offset])
            return tuple(results)

        def make_lowering(order):
            def lowering(base: scalar) -> result:
                return build(base[0], order)
            return lowering

        for order, order_suffix in ORDERS:
            attributes = {"group": group}
            if order is not None:
                attributes["order"] = order
            pattern("pto.vmi.group_iota", N=(count,), attrs=attributes,
                    name=f"{stem}{order_suffix}")(make_lowering(order))

    for result_element, bits in ELEMENTS:
        base_elements = (result_element,)
        if is_explicit_signedness(result_element):
            base_elements += (signless(result_element),)
        for base_element, count, group in product(base_elements, COUNTS, GROUPS):
            if count % group:
                continue
            # Mainline getGroupIotaLayoutFacts only admits contiguous.
            register_case(result_element, base_element, bits, count, group)
