# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Group prefixes: constant true runs and dynamic vector index arithmetic.

Every positive divisor of the lane count is a legal logical group count,
independent of the layout group axis. Mask producers are lane-wise predicates
and do not use group-slot layouts, so more than eight logical groups are
allowed on every supported mask layout; they are not subject to the
contiguous-only gate of grouped data operations. Runtime prefixes compare lane
positions in the destination layout. Dynamic active counts still follow the
legacy layout domain (unit lane stride and, for sub-b32 widths, no group
layouts), while other layouts register compile-time active counts only. Narrow
flat layouts compare in the destination width when the position fits. Other
layouts use b32 comparisons and pack to the requested predicate width. New
groups beyond eight reuse the comparison path for partially active constants;
empty and full prefixes stay direct.
"""
from itertools import product

from vmipat_framework import Mask
from vmipat_framework import Scalar

from framework.model.spec_types import MaskGranularity, NumericAttr, builtin
from definitions.representations.type_expansion import PHYSICAL_VREG_BITS, operation_group_counts

from framework.model.spec_layouts import LayoutKind
from vmipat_framework import NonConstant

from definitions.representations.arity_contract import (
    block_elems, layout_fields, physical_parts_mask, mask_carrier,
    mask_windows as contract_windows,
)
from definitions.patterns.broadcast import layouts_with_compact_groups
from definitions.patterns.reductions import COUNTS, _prefix, _range_mask
from vmipat_framework import ConstantRange, ODSOps
from definitions.patterns.ensure_masks import _lane_stride_pack


def mask_windows(count, bits, layout):
    return mask_carrier(MaskGranularity(bits), layout).bits, contract_windows(count, MaskGranularity(bits), layout)


def _constant_parts(pto, windows, width, group_size, active):
    """Materialize consecutive true runs, including empty and full prefixes."""
    typ = pto.mask(granularity=MaskGranularity(width))
    outputs = []
    for window in windows:
        lanes = [lane for logical, lane in window if logical % group_size < active]
        runs = []
        for lane in lanes:
            if runs and runs[-1][1] == lane:
                runs[-1] = (runs[-1][0], lane + 1)
            else:
                runs.append((lane, lane + 1))
        # Native constant-mask lowering shares one predicate across all runs
        # of a non-prefix chunk, including the first run when it starts at 0.
        all_mask = None
        if runs and (len(runs) > 1 or runs[0][0] != 0):
            all_mask = _prefix(pto, width, PHYSICAL_VREG_BITS // width)
        merged = None
        for begin, end in runs:
            value = _range_mask(pto, width, begin, end,
                                role="predicateSetup", all_mask=all_mask)
            merged = value if merged is None else pto.por(
                merged, value, all_mask,
                result=typ, role="predicateSetup")
        outputs.append(_prefix(pto, width, 0) if merged is None else merged)
    return tuple(outputs)


def _constant(arith, value, typ=builtin.i32):
    return arith.constant(value=NumericAttr(value, typ), result=typ, role="scalar")


def _narrow_compare(pto, arith, active, bits, group_size, factor, part, first, full):
    """Lane j in this part represents logical lane j * factor + part."""
    stride = min(factor, group_size)
    if stride > 1:
        bias = stride - 1 - (part % stride)
        active = arith.addi(active, _constant(arith, bias), result=builtin.i32, role="scalar")
        active = arith.shrui(active, _constant(arith, stride.bit_length() - 1),
                             result=builtin.i32, role="scalar")

    part_group_size = group_size // stride
    limit = part_group_size - 1
    elem = builtin.signless[bits]
    vector = pto.vreg(elementCount=PHYSICAL_VREG_BITS // bits, elementType=elem)
    indices = pto.vci(_constant(arith, first & limit, elem), result=vector, role="semantic")
    low_bits = pto.vdup(_constant(arith, limit, elem), full, result=vector, role="semantic")
    positions = pto.vand(indices, low_bits, full, result=vector, role="semantic")

    # A full count of 128 cannot be represented as signed i8, but last index
    # 127 and the empty group's last index -1 both fit.
    inclusive = part_group_size == 1 << (bits - 1)
    if inclusive:
        active = arith.subi(active, _constant(arith, 1), result=builtin.i32, role="scalar")
    narrowed = arith.trunci(active, out=elem, role="scalar")
    return pto.vcmps(positions, narrowed, full,
                     cmp_mode='le' if inclusive else 'lt',
                     result=pto.mask(granularity=MaskGranularity(bits)), role="semantic")


def _b32_compare(pto, arith, active, group_size, factor, block, part, first, full=None):
    vector = pto.vreg(elementCount=64, elementType=builtin.i32)
    if full is None:
        full = _prefix(pto, 32, 64)

    def shift(value, amount, left=False):
        op = pto.vshls if left else pto.vshrs
        return op(value, _constant(arith, amount, builtin.i16), full, result=vector, role="semantic")

    if group_size == 1:
        position = pto.vdup(_constant(arith, 0), full, result=vector, role="semantic")
    else:
        index = pto.vci(_constant(arith, first), result=vector, role="semantic")
        block_shift = block.bit_length() - 1
        local_block = shift(index, block_shift) if block > 1 else index
        if block > 1:
            within = pto.vsub(index, shift(local_block, block_shift, True), full,
                              result=vector, role="semantic")
        logical = pto.vmuls(local_block, _constant(arith, factor), full,
                            result=vector, role="semantic")
        if part:
            logical = pto.vadds(logical, _constant(arith, part), full, result=vector, role="semantic")
        if block > 1:
            logical = pto.vadd(shift(logical, block_shift, True), within, full,
                               result=vector, role="semantic")
        amount = group_size.bit_length() - 1
        position = pto.vsub(logical, shift(shift(logical, amount), amount, True),
                            full, result=vector, role="semantic")
    return pto.vcmps(position, active, full, cmp_mode='lt',
                     result=pto.mask(granularity=MaskGranularity.B32), role="semantic")


def _dynamic_parts(pto, active, count, bits, layout, group_size):
    arith = ODSOps(pto.graph, pto.schemas, "arith")
    # Clamp in the full index width before narrowing; clamping after an i32
    # truncation would turn a large positive count into a small or zero value.
    active = arith.maxsi(active, _constant(arith, 0, builtin.index),
                         result=builtin.index, role="scalar")
    active = arith.minui(active, _constant(arith, group_size, builtin.index),
                         result=builtin.index, role="scalar")
    active = arith.index_cast(active, out=builtin.i32, role="scalar")

    kind, factor, _, _ = layout_fields(layout)
    factor = factor if kind in (LayoutKind.DEINTERLEAVED, LayoutKind.BLOCK_DEINTERLEAVED) else 1
    capacity = PHYSICAL_VREG_BITS // bits
    block = block_elems(capacity, kind)
    mask_type = pto.mask(granularity=MaskGranularity(bits))
    direct = (kind in (LayoutKind.CONTIGUOUS, LayoutKind.DEINTERLEAVED) and bits < 32 and
              group_size <= 1 << (bits - 1))
    results = []
    for window in contract_windows(count, MaskGranularity(bits), layout):
        # Invert the block round-robin for this chunk's first logical lane.
        # For slot packets factor=block=1 and first is the packet's logical base.
        first_logical = window[0][0]
        local_block, part = divmod(first_logical // block, factor)
        first = local_block * block + first_logical % block
        full = _prefix(pto, bits, capacity) if direct or len(window) < capacity else None
        if direct:
            predicate = _narrow_compare(pto, arith, active, bits, group_size, factor, part, first, full)
        else:
            words = [_b32_compare(pto, arith, active, group_size, factor, block, part, first + offset,
                                  full if bits == 32 else None)
                     for offset in range(0, capacity, 64)]
            predicate = (words[0] if bits == 32 else
                         _lane_stride_pack(words, (mask_type,), 32 // bits, MaskGranularity(bits), pto, {})[0])
        if len(window) < capacity:
            valid = _prefix(pto, bits, len(window))
            predicate = pto.pand(predicate, valid, full, result=mask_type, role="predicateSetup")
        results.append(predicate)
    return tuple(results)


def _register_dynamic_case(pattern, mask_type, scalar_type, pto, count, bits, layout, suffix, groups):
    result = mask_type[count, MaskGranularity(bits), layout]
    source = scalar_type[builtin.index]
    group_size = count // groups

    @pattern("pto.vmi.create_group_mask", N=(count,),
             attrs={"num_groups": groups, "group_size": NumericAttr(group_size, builtin.i64)},
             name=f"create_group_mask_b{bits}_{suffix}_g{groups}",
             where={"active_elems_per_group": NonConstant()})
    def lower(active: source) -> result:
        return _dynamic_parts(pto, active[0], count, bits, layout, group_size)


_LEGACY_GROUP_COUNTS = (1, 2, 4, 8)


def _register_case(pattern, mask_type, scalar_type, pto, count, bits, layout, suffix, groups):
    result = mask_type[count, MaskGranularity(bits), layout]
    source = scalar_type[builtin.index]
    width, windows = mask_windows(count, bits, layout)
    group_size = count // groups

    def register_constant(active, condition, name_suffix):
        @pattern("pto.vmi.create_group_mask", N=(count,),
                 attrs={"num_groups": groups, "group_size": NumericAttr(group_size, builtin.i64)},
                 name=f"create_group_mask_b{bits}_{suffix}_g{groups}_{name_suffix}",
                 where={"active_elems_per_group": condition})
        def constant(active_elems: source) -> result:
            if active is None:
                return _dynamic_parts(pto, active_elems[0], count, bits, layout, group_size)
            return _constant_parts(pto, windows, width, group_size, active)

    if groups not in _LEGACY_GROUP_COUNTS and _dynamic_case_enabled(bits, layout):
        # Newly supported groups share one comparison rule for partially active
        # constants: the lowering reads the constant from its scalar operand, so
        # the graph does not depend on the pattern-time value.  Empty and full
        # prefixes keep their direct all-false/all-true lowering.
        register_constant(0, ConstantRange(-(2**63), 0), "active0")
        if group_size > 1:
            register_constant(None, ConstantRange(1, group_size - 1), "active_partial")
        register_constant(group_size, ConstantRange(group_size, 2**63 - 1),
                          f"active{group_size}")
    else:
        for active in range(group_size + 1):
            condition = (ConstantRange(-(2**63), 0) if active == 0 else
                         ConstantRange(group_size, 2**63 - 1) if active == group_size else active)
            register_constant(active, condition, f"active{active}")


def _group_mask_domains():
    for count, bits in product(COUNTS, (8, 16, 32)):
        for layout, suffix in layouts_with_compact_groups(count):
            # Native masks support b8/b16/b32 after applying lane stride.
            if bits * layout_fields(layout)[2] > 32:
                continue
            try:
                physical_parts_mask(count, MaskGranularity(bits), layout)
            except ValueError:
                continue
            yield count, bits, layout, suffix


def _dynamic_case_enabled(bits, layout):
    kind, _, stride, _ = layout_fields(layout)
    return stride == 1 and (bits == 32 or kind != LayoutKind.GROUP)


def register(pattern, pto):
    for count, bits, layout, suffix in _group_mask_domains():
        for groups in operation_group_counts(count):
            if _dynamic_case_enabled(bits, layout):
                _register_dynamic_case(pattern, Mask, Scalar, pto, count,
                                       bits, layout, suffix, groups)
            _register_case(pattern, Mask, Scalar, pto, count, bits, layout, suffix, groups)
