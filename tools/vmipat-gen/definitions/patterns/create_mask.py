# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Logical prefix masks, with explicit per-part active-lane arithmetic."""
from itertools import product

from vmipat_framework import Mask as mask_spec
from vmipat_framework import Scalar as scalar_type

from framework.model.spec_types import MaskGranularity, NumericAttr, pto as pto_types, builtin
from definitions.representations.type_expansion import PHYSICAL_VREG_BITS

from framework.model.spec_layouts import layouts as layout_types, LayoutKind
from vmipat_framework import NonConstant

from definitions.representations.arity_contract import layout_fields, physical_parts_mask, mask_carrier, mask_windows
from definitions.patterns import residual_mask_graphs
from definitions.patterns.broadcast import layouts_with_compact_groups
from definitions.representations.type_expansion import LEGAL_ELEMENT_COUNTS
from vmipat_framework import ConstantRange, ODSOps

SIGNED = pto_types.attrs.signedness.signed
UNSIGNED = pto_types.attrs.signedness.unsigned


def _prefix_token(live, capacity):
    if live == 0:
        return 'PAT_ALLF'
    if live == capacity:
        return 'PAT_ALL'
    if live in (1, 2, 3, 4, 8, 16, 32, 64, 128):
        return f"PAT_VL{live}"
    return None


def _constant_live_counts(count, active, kind, factor, slots, capacity):
    if kind == LayoutKind.GROUP and slots:
        return [max(0, min(slots, active - begin))
                for begin in range(0, count, slots)]
    factor = factor if kind in (LayoutKind.DEINTERLEAVED, LayoutKind.BLOCK_DEINTERLEAVED) else 1
    block = capacity // 8 if kind == LayoutKind.BLOCK_DEINTERLEAVED else 1
    live_counts = []
    for part in range(factor):
        logical = [lane for lane in range(count) if lane // block % factor == part]
        live_counts.extend(sum(lane < active for lane in logical[begin:begin + capacity])
                           for begin in range(0, len(logical), capacity))
    return live_counts


def register(pattern, pto):
    def constant(value, typ=builtin.i32):
        return pto.constant(value=NumericAttr(value, typ),
                            result=typ, role="scalar")

    def clamp(value, maximum, typ=builtin.i32):
        positive = pto.maxi(value, constant(0, typ), signedness=SIGNED,
                            result=typ, role="scalar")
        return pto.mini(positive, constant(maximum, typ), signedness=UNSIGNED,
                        result=typ, role="scalar")

    def active_i32(value, count):
        # Native clampDynamicActiveLanes casts before clamping in i32.
        arith = ODSOps(pto.graph, pto.schemas, "arith")
        active = arith.index_cast(value, out=builtin.i32, role="scalar")
        zero = arith.constant(value=NumericAttr(0, builtin.i32), result=builtin.i32, role="scalar")
        positive = arith.maxsi(active, zero, result=builtin.i32, role="scalar")
        maximum = arith.constant(value=NumericAttr(count, builtin.i32), result=builtin.i32, role="scalar")
        return arith.minui(positive, maximum, result=builtin.i32, role="scalar")

    def register_case(count, bits, layout, suffix):
        kind, factor, stride, slots = layout_fields(layout)
        physical_bits = min(bits * stride, 32)
        capacity = PHYSICAL_VREG_BITS // (bits * stride)
        mask = mask_spec[count, MaskGranularity(bits), layout]
        scalar = scalar_type[builtin.index]
        mask_type = pto.mask(granularity=MaskGranularity(physical_bits))
        dense_factor = factor if kind in (LayoutKind.DEINTERLEAVED, LayoutKind.BLOCK_DEINTERLEAVED) else 1
        block = capacity // 8 if kind == LayoutKind.BLOCK_DEINTERLEAVED else 1

        def residual_prefix(active):
            granularity = MaskGranularity(bits)
            remaining = active_i32(active[0], count)
            parts = []
            for _ in physical_parts_mask(count, MaskGranularity.B32, layout_types.contiguous()):
                value, remaining = pto.plt_b32(remaining, mask=pto.mask(granularity=MaskGranularity.B32),
                                               scalar_out=builtin.i32, role="predicateSetup")
                parts.append(value)
            # Always transfer, including contiguous output, to prove padding is false.
            target = mask_carrier(granularity, layout)
            return residual_mask_graphs.transfer(parts, 32, mask_windows(count, MaskGranularity.B32,
                layout_types.contiguous()), target.bits,
                            mask_windows(count, granularity, layout), pto)

        def active_in_part(active32, part, cycle):
            if dense_factor == 1:
                remaining = active32
            elif block == 1:
                biased = active32
                bias = dense_factor - 1 - part
                if bias:
                    biased = pto.addi(active32, constant(bias), result=builtin.i32, role="scalar")
                remaining = pto.divi(biased, constant(dense_factor), signedness=UNSIGNED,
                                     result=builtin.i32, role="scalar")
            else:
                full = pto.divi(active32, constant(cycle), signedness=UNSIGNED,
                                 result=builtin.i32, role="scalar")
                full = pto.muli(full, constant(block), result=builtin.i32, role="scalar")
                tail = pto.remi(active32, constant(cycle), signedness=UNSIGNED,
                                 result=builtin.i32, role="scalar")
                tail = pto.subi(tail, constant(part * block), result=builtin.i32, role="scalar")
                tail = clamp(tail, block)
                remaining = pto.addi(full, tail, result=builtin.i32, role="scalar")
            return remaining

        @pattern("pto.vmi.create_mask", N=(count,),
                 name=f"create_mask_b{bits}_{suffix}",
                 where={"active_lanes": NonConstant()})
        def prefix(active: scalar) -> mask:
            if bits * stride > 32:
                return residual_prefix(active)
            active32 = active_i32(active[0], count)
            results = []
            if kind == LayoutKind.GROUP and slots:
                for begin in range(0, count, slots):
                    remaining = pto.subi(active32, constant(begin),
                                          result=builtin.i32, role="scalar")
                    live = clamp(remaining, min(slots, count - begin))
                    result, _ = getattr(pto, f"plt_b{physical_bits}")(
                        live, mask=mask_type, scalar_out=builtin.i32, role="predicateSetup")
                    results.append(result)
                return tuple(results)

            for part in range(dense_factor):
                cycle = dense_factor * block
                logical = (count // cycle * block
                           + max(0, min(block, count % cycle - part * block)))
                if not logical:
                    continue
                remaining = active_in_part(active32, part, cycle)
                for _ in range((logical + capacity - 1) // capacity):
                    result, remaining = getattr(pto, f"plt_b{physical_bits}")(
                        remaining, mask=mask_type, scalar_out=builtin.i32, role="predicateSetup")
                    results.append(result)
            return tuple(results)

    def register_constant(count, bits, layout, suffix, active):
        kind, factor, stride, slots = layout_fields(layout)
        capacity = PHYSICAL_VREG_BITS // (bits * stride)
        result = mask_spec[count, MaskGranularity(bits), layout]
        scalar = scalar_type[builtin.index]
        if active == 0:
            condition = ConstantRange(-(2**63), 0)
        elif active == count:
            condition = ConstantRange(count, 2**63 - 1)
        else:
            condition = active
        live_counts = _constant_live_counts(count, active, kind, factor, slots, capacity)

        @pattern("pto.vmi.create_mask", N=(count,),
                 name=f"create_mask_b{bits}_{suffix}_active{active}",
                 where={"active_lanes": condition})
        def constant_prefix(active_lanes: scalar) -> result:
            if bits * stride > 32:
                values = tuple(int(lane < active) for lane in range(count))
                return residual_mask_graphs.constant_mask(values, count, MaskGranularity(bits), layout, pto)
            mask_type = pto.mask(granularity=MaskGranularity(bits * stride))
            results = []
            for live in live_counts:
                token = _prefix_token(live, capacity)
                if token is not None:
                    mask = getattr(pto, f"pset_b{bits * stride}")(
                        pattern=token, result=mask_type, role="predicateSetup")
                else:
                    arith = ODSOps(pto.graph, pto.schemas, "arith")
                    live_value = arith.constant(value=NumericAttr(live, builtin.i32),
                                                result=builtin.i32, role="scalar")
                    mask, _ = getattr(pto, f"plt_b{bits * stride}")(
                        live_value, mask=mask_type, scalar_out=builtin.i32, role="predicateSetup")
                results.append(mask)
            return tuple(results)

    for count, bits in product(sorted(LEGAL_ELEMENT_COUNTS), (8, 16, 32)):
        for layout, suffix in layouts_with_compact_groups(count):
            _, _, stride, _ = layout_fields(layout)
            if bits * stride not in (8, 16, 32, 64, 128):
                continue
            physical_parts_mask(count, MaskGranularity(bits), layout)
            register_case(count, bits, layout, suffix)
            for active in range(count + 1):
                register_constant(count, bits, layout, suffix, active)
