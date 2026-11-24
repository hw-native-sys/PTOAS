# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Logical prefix masks, with explicit per-part active-lane arithmetic."""

from arity_contract import parse_layout, physical_parts_mask, mask_carrier, mask_windows
from patterns.ensure_masks import _all_false, _place_lane, _por
from patterns import residual_mask_graphs
from patterns.broadcast import layouts_with_compact_groups
from type_expansion import LEGAL_ELEMENT_COUNTS
from vmipat_framework import AttrLiteral, ConstantRange, ODSOps

SIGNED = AttrLiteral("#pto.signedness<signed>")
UNSIGNED = AttrLiteral("#pto.signedness<unsigned>")


def register(pattern, Mask, Scalar, N, pto):
    def constant(value, typ="i32"):
        return pto.constant(value=AttrLiteral(f"{value} : {typ}"),
                            result=typ, role="scalar")

    def clamp(value, maximum, typ="i32"):
        positive = pto.maxi(value, constant(0, typ), signedness=SIGNED,
                            result=typ, role="scalar")
        return pto.mini(positive, constant(maximum, typ), signedness=UNSIGNED,
                        result=typ, role="scalar")

    def active_i32(value, count):
        # Native clampDynamicActiveLanes casts before clamping in i32.
        arith = ODSOps(pto.graph, pto.schemas, "arith")
        active = arith.index_cast(value, out="i32", role="scalar")
        zero = arith.constant(value=AttrLiteral("0 : i32"), result="i32", role="scalar")
        positive = arith.maxsi(active, zero, result="i32", role="scalar")
        maximum = arith.constant(value=AttrLiteral(f"{count} : i32"), result="i32", role="scalar")
        return arith.minui(positive, maximum, result="i32", role="scalar")

    def register_case(count, bits, layout, suffix):
        kind, factor, stride, slots = parse_layout(layout)
        physical_bits = min(bits * stride, 32)
        capacity = 2048 // (bits * stride)
        mask = Mask[count, f"b{bits}", layout]
        scalar = Scalar["index"]
        mask_type = f"!pto.mask<b{physical_bits}>"
        dense_factor = factor if kind in ("deinterleaved", "block_deinterleaved") else 1
        block = capacity // 8 if kind == "block_deinterleaved" else 1

        @pattern("pto.vmi.create_mask", N=(count,),
                 name=f"create_mask_b{bits}_{suffix}",
                 where={"active_lanes": "nonconstant"})
        def prefix(active: scalar) -> mask:
            if bits * stride > 32:
                granularity = f"b{bits}"
                remaining = active_i32(active[0], count)
                parts = []
                for _ in physical_parts_mask(count, "b32", "contiguous"):
                    value, remaining = pto.plt_b32(remaining, mask="!pto.mask<b32>",
                                                   scalar_out="i32", role="predicateSetup")
                    parts.append(value)
                # Always transfer, including contiguous output, to prove padding is false.
                target = mask_carrier(granularity, layout)
                return residual_mask_graphs.transfer(parts, 32, mask_windows(count, "b32", "contiguous"), target.bits,
                                mask_windows(count, granularity, layout), pto)
            active32 = active_i32(active[0], count)
            results = []
            if kind == "num_groups" and slots:
                for begin in range(0, count, slots):
                    remaining = pto.subi(active32, constant(begin),
                                          result="i32", role="scalar")
                    live = clamp(remaining, min(slots, count - begin))
                    result, _ = getattr(pto, f"plt_b{physical_bits}")(
                        live, mask=mask_type, scalar_out="i32", role="predicateSetup")
                    results.append(result)
                return tuple(results)

            for part in range(dense_factor):
                cycle = dense_factor * block
                logical = (count // cycle * block
                           + max(0, min(block, count % cycle - part * block)))
                if not logical:
                    continue
                if dense_factor == 1:
                    remaining = active32
                elif block == 1:
                    biased = active32
                    bias = dense_factor - 1 - part
                    if bias:
                        biased = pto.addi(active32, constant(bias), result="i32", role="scalar")
                    remaining = pto.divi(biased, constant(dense_factor), signedness=UNSIGNED,
                                         result="i32", role="scalar")
                else:
                    full = pto.divi(active32, constant(cycle), signedness=UNSIGNED,
                                     result="i32", role="scalar")
                    full = pto.muli(full, constant(block), result="i32", role="scalar")
                    tail = pto.remi(active32, constant(cycle), signedness=UNSIGNED,
                                     result="i32", role="scalar")
                    tail = pto.subi(tail, constant(part * block), result="i32", role="scalar")
                    tail = clamp(tail, block)
                    remaining = pto.addi(full, tail, result="i32", role="scalar")
                for _ in range((logical + capacity - 1) // capacity):
                    result, remaining = getattr(pto, f"plt_b{physical_bits}")(
                        remaining, mask=mask_type, scalar_out="i32", role="predicateSetup")
                    results.append(result)
            return tuple(results)

    def register_constant(count, bits, layout, suffix, active):
        kind, factor, stride, slots = parse_layout(layout)
        capacity = 2048 // (bits * stride)
        mask_type = f"!pto.mask<b{bits * stride}>"
        result = Mask[count, f"b{bits}", layout]
        scalar = Scalar["index"]
        if active == 0:
            condition = ConstantRange(-(2**63), 0)
        elif active == count:
            condition = ConstantRange(count, 2**63 - 1)
        else:
            condition = active
        live_counts = []
        if kind == "num_groups" and slots:
            live_counts = [max(0, min(slots, active - begin))
                           for begin in range(0, count, slots)]
        else:
            factor = factor if kind in ("deinterleaved", "block_deinterleaved") else 1
            block = capacity // 8 if kind == "block_deinterleaved" else 1
            for part in range(factor):
                logical = [lane for lane in range(count) if lane // block % factor == part]
                live_counts.extend(sum(lane < active for lane in logical[begin:begin + capacity])
                                   for begin in range(0, len(logical), capacity))

        @pattern("pto.vmi.create_mask", N=(count,),
                 name=f"create_mask_b{bits}_{suffix}_active{active}",
                 where={"active_lanes": condition})
        def constant_prefix(active_lanes: scalar) -> result:
            if bits * stride > 32:
                values = tuple(int(lane < active) for lane in range(count))
                granularity = f"b{bits}"
                target = mask_carrier(granularity, layout)
                typ = f"!pto.mask<b{target.bits}>"
                zero = None
                one = None

                def get_zero():
                    nonlocal zero
                    if zero is None:
                        zero = _all_false(typ, pto)
                    return zero

                def get_one():
                    nonlocal one
                    if one is None:
                        one = getattr(pto, f"pset_b{target.bits}")(pattern="PAT_VL1", result=typ, role="predicateSetup")
                    return one
                results = []
                cache = {}
                for window in mask_windows(count, granularity, layout):
                    merged = None
                    for logical, lane in window:
                        if values[logical]:
                            value = _place_lane(get_one(), lane, get_zero(), typ, pto) if lane else get_one()
                            merged = value if merged is None else _por(merged, value, typ, pto, cache)
                    results.append(get_zero() if merged is None else merged)
                return tuple(results)
            results = []
            for live in live_counts:
                token = None
                if live == 0:
                    token = "PAT_ALLF"
                elif live == capacity:
                    token = "PAT_ALL"
                elif live in (1, 2, 3, 4, 8, 16, 32, 64, 128):
                    token = f"PAT_VL{live}"
                if token is not None:
                    mask = getattr(pto, f"pset_b{bits * stride}")(
                        pattern=token, result=mask_type, role="predicateSetup")
                else:
                    arith = ODSOps(pto.graph, pto.schemas, "arith")
                    live_value = arith.constant(value=AttrLiteral(f"{live} : i32"),
                                                result="i32", role="scalar")
                    mask, _ = getattr(pto, f"plt_b{bits * stride}")(
                        live_value, mask=mask_type, scalar_out="i32", role="predicateSetup")
                results.append(mask)
            return tuple(results)

    for count in sorted(LEGAL_ELEMENT_COUNTS):
        for bits in (8, 16, 32):
            for layout, suffix in layouts_with_compact_groups(count):
                _, _, stride, _ = parse_layout(layout)
                if bits * stride in (8, 16, 32, 64, 128):
                    physical_parts_mask(count, f"b{bits}", layout)
                    register_case(count, bits, layout, suffix)
                    for active in range(count + 1):
                        register_constant(count, bits, layout, suffix, active)
