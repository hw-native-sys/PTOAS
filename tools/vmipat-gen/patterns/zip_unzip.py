# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Physical graphs for the VMI half-width zip and unzip operations.

The operation keeps the logical lane count and changes storage width by two.
The graph makes the carrier bitcast and the interleave/deinterleave explicit;
the finite loop only expands the legal element, count, and layout domains.
"""

from arity_contract import physical_parts_vreg
from type_expansion import LEGAL_ELEMENT_COUNTS, STORAGE_BITS, physical_type


_DENSE_LAYOUTS = ("contiguous", "contiguous, lane_stride = 2",
                  "contiguous, lane_stride = 4")
_SPLIT_LAYOUTS = tuple(
    f"deinterleaved = {factor}{suffix}"
    for factor in (2, 4)
    for suffix in ("", ", lane_stride = 2", ", lane_stride = 4"))
_GROUP_LAYOUTS = tuple(
    f"num_groups = {groups}, slots = {slots}{suffix}"
    for groups in (1, 2, 4, 8)
    for slots in (1, 8)
    for suffix in ("", ", lane_stride = 2", ", lane_stride = 4"))
_LAYOUTS = _DENSE_LAYOUTS + _SPLIT_LAYOUTS + _GROUP_LAYOUTS


def _slug(element):
    return element.removeprefix("!pto.").replace(".", "_")


def _arity(count, element, layout):
    return len(physical_parts_vreg(count, element, layout, STORAGE_BITS))


def _view(value, result, pto):
    """Use a view only when the carrier type actually changes.

    Keeping identity views out of the graph makes the generated lowering match
    the physical contract directly (and avoids presenting a no-op bitcast as
    part of the zip operation).
    """
    return value if value.type == result else pto.vbitcast(value, result=result,
                                                            role="view")


def register(pattern, VReg, N, pto):
    del N
    for wide, wide_bits in STORAGE_BITS.items():
        for half, half_bits in STORAGE_BITS.items():
            if wide_bits != 2 * half_bits:
                continue
            for count in LEGAL_ELEMENT_COUNTS:
                for layout in _LAYOUTS:
                    if layout.startswith("num_groups") and not layout.startswith(
                            f"num_groups = {count},"):
                        continue
                    wide_arity = _arity(count, wide, layout)
                    half_arity = _arity(count, half, layout)
                    if wide_arity not in (half_arity, 2 * half_arity):
                        continue
                    wide_spec = VReg[count, wide, layout]
                    half_spec = VReg[count, half, layout]
                    suffix = f"{_slug(wide)}_to_{_slug(half)}_n{count}"
                    suffix += "_" + layout.replace(" ", "").replace(",", "_").replace("=", "")

                    def register_case(wide_spec=wide_spec, half_spec=half_spec,
                                      wide_arity=wide_arity, half_arity=half_arity,
                                      wide=wide, half=half, count=count,
                                      suffix=suffix):
                        @pattern("pto.vmi.vunzip", N=(count,), name=f"vunzip_{suffix}")
                        def unzip(src: wide_spec) -> (half_spec, half_spec):
                            lows, highs = [], []
                            for index in range(half_arity):
                                first = src[index * (wide_arity // half_arity)]
                                second = (src[index * (wide_arity // half_arity) + 1]
                                          if wide_arity == 2 * half_arity else first)
                                carrier = physical_type(half)
                                lhs = _view(first, carrier, pto)
                                rhs = _view(second, carrier, pto)
                                low, high = pto.vdintlv(lhs, rhs, low=carrier,
                                                        high=carrier, role="deinterleave")
                                lows.append(low)
                                highs.append(high)
                            return tuple(lows + highs)

                        @pattern("pto.vmi.vzip", N=(count,), name=f"vzip_{suffix}")
                        def zip_values(low: half_spec, high: half_spec) -> wide_spec:
                            result = []
                            carrier = physical_type(half)
                            for index in range(half_arity):
                                lhs = _view(low[index], carrier, pto)
                                rhs = _view(high[index], carrier, pto)
                                first, second = pto.vintlv(lhs, rhs, low=carrier,
                                                           high=carrier, role="interleave")
                                result.append(pto.vbitcast(
                                    first, result=physical_type(wide), role="view"))
                                if wide_arity == 2 * half_arity:
                                    result.append(pto.vbitcast(
                                        second, result=physical_type(wide), role="view"))
                            return tuple(result)
                        return unzip

                    register_case()
