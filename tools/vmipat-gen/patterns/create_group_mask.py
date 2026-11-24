# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Group prefixes: constant true runs and dynamic vector index arithmetic.

Mainline b32 layouts use vci and explicit C-to-D predicate conversion.
Dynamic candidates follow the native b32/stride1 domain. Static prefixes
retain their independent predicate-run lowering.
"""

from arity_contract import parse_layout, physical_parts_mask, mask_carrier, mask_windows as contract_windows
from patterns.broadcast import layouts_with_compact_groups
from patterns.reductions import COUNTS, _prefix, _range_mask
from vmipat_framework import AttrLiteral, ConstantRange, ODSOps
from patterns.ensure_masks import _layout_convert


def mask_windows(count, bits, layout):
    return mask_carrier(f"b{bits}", layout).bits, contract_windows(count, f"b{bits}", layout)


def _constant_parts(pto, windows, width, group_size, active):
    """Materialize consecutive true runs, including empty and full prefixes."""
    typ = f"!pto.mask<b{width}>"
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
            all_mask = _prefix(pto, width, 2048 // width)
        merged = None
        for begin, end in runs:
            value = _range_mask(pto, width, begin, end,
                                role="predicateSetup", all_mask=all_mask)
            merged = value if merged is None else pto.por(
                merged, value, all_mask,
                result=typ, role="predicateSetup")
        outputs.append(_prefix(pto, width, 0) if merged is None else merged)
    return tuple(outputs)


def _dynamic_b32(pto, active, count, layout, group_size):
    """Mirror native chunk indexing; deinterleaved masks use a C bridge."""
    kind, factor, _, _ = parse_layout(layout)
    generation = "contiguous" if kind == "deinterleaved" else layout
    _, windows = mask_windows(count, 32, generation)
    arith = ODSOps(pto.graph, pto.schemas, "arith")

    def constant(value, typ="i32"):
        return arith.constant(value=AttrLiteral(f"{value} : {typ}"),
                              result=typ, role="scalar")

    active32 = arith.index_cast(active, out="i32", role="scalar")
    positive = arith.maxsi(active32, constant(0), result="i32", role="scalar")
    bounded = arith.minui(positive, constant(group_size), result="i32", role="scalar")
    typ = "!pto.vreg<64xi32>"
    mask_type = "!pto.mask<b32>"
    outputs = []
    channels = factor if kind == "block_deinterleaved" else 1
    chunks = len(windows) // channels
    for ordinal, window in enumerate(windows):
        channel, chunk = divmod(ordinal, chunks)
        full = _prefix(pto, 32, 64)

        def shift(value, amount, left=False):
            operation = pto.vshls if left else pto.vshrs
            return operation(value, constant(amount, "i16"), full,
                             result=typ, role="semantic")

        if group_size == 1:
            position = pto.vdup(constant(0), full, result=typ, role="semantic")
        else:
            index = pto.vci(constant(chunk * 64), result=typ, role="semantic")
            block = shift(index, 3) if channels != 1 else index
            within = (pto.vsub(index, shift(block, 3, True), full,
                               result=typ, role="semantic") if channels != 1 else None)
            logical = pto.vmuls(block, constant(channels), full,
                                result=typ, role="semantic")
            if channel:
                logical = pto.vadds(logical, constant(channel), full,
                                    result=typ, role="semantic")
            if within is not None:
                logical = pto.vadd(shift(logical, 3, True), within, full,
                                   result=typ, role="semantic")
            amount = group_size.bit_length() - 1
            position = pto.vsub(logical, shift(shift(logical, amount), amount, True),
                                full, result=typ, role="semantic")
        mask = pto.vcmps(position, bounded, full, cmp_mode="lt",
                         result=mask_type, role="semantic")
        if len(window) < 64:
            valid = _constant_parts(pto, (window,), 32, count, count)[0]
            mask = pto.pand(mask, valid, full, result=mask_type, role="predicateSetup")
        outputs.append(mask)
    if kind == "deinterleaved":
        types = (mask_type,) * len(physical_parts_mask(count, "b32", layout))
        return _layout_convert(outputs, types, count, "b32", "contiguous", layout, pto, {})
    return tuple(outputs)


def _register_dynamic_case(pattern, Mask, Scalar, pto, count, bits, layout, suffix, groups):
    result = Mask[count, f"b{bits}", layout]
    source = Scalar["index"]
    group_size = count // groups

    @pattern("pto.vmi.create_group_mask", N=(count,),
             attrs={"num_groups": groups, "group_size": f"{group_size} : i64"},
             name=f"create_group_mask_b{bits}_{suffix}_g{groups}",
             where={"active_elems_per_group": "nonconstant"})
    def lower(active: source) -> result:
        return _dynamic_b32(pto, active[0], count, layout, group_size)



def _register_case(pattern, Mask, Scalar, pto, count, bits, layout, suffix, groups):
    result = Mask[count, f"b{bits}", layout]
    source = Scalar["index"]
    width, windows = mask_windows(count, bits, layout)
    group_size = count // groups

    def register_constant(active):
        condition = (ConstantRange(-(2**63), 0) if active == 0 else
                     ConstantRange(group_size, 2**63 - 1) if active == group_size else active)

        @pattern("pto.vmi.create_group_mask", N=(count,),
                 attrs={"num_groups": groups, "group_size": f"{group_size} : i64"},
                 name=f"create_group_mask_b{bits}_{suffix}_g{groups}_active{active}",
                 where={"active_elems_per_group": condition})
        def constant(active_elems: source) -> result:
            return _constant_parts(pto, windows, width, group_size, active)

    for active in range(group_size + 1):
        register_constant(active)


def register(pattern, Mask, Scalar, N, pto):
    for count in COUNTS:
        for bits in (8, 16, 32):
            for layout, suffix in layouts_with_compact_groups(count):
                # Native constant-mask chunks only support b8/b16/b32.
                # Lane stride widens the predicate granularity before lowering.
                if bits * parse_layout(layout)[2] > 32:
                    continue
                try:
                    physical_parts_mask(count, f"b{bits}", layout)
                except ValueError:
                    continue
                for groups in (1, 2, 4, 8):
                    if count % groups == 0:
                        kind, factor, stride, _ = parse_layout(layout)
                        dynamic = (bits == 32 and stride == 1 and
                                   (kind not in ("deinterleaved", "block_deinterleaved") or
                                    (kind == "deinterleaved" and count >= factor * 64) or
                                    (kind == "block_deinterleaved" and count >= 64)))
                        if dynamic:
                            _register_dynamic_case(pattern, Mask, Scalar, pto, count,
                                                   bits, layout, suffix, groups)
                        _register_case(pattern, Mask, Scalar, pto, count, bits, layout, suffix, groups)
