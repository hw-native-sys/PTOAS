# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Native exclusive prefix indices for one complete contiguous carrier."""

from vmipat_framework import AttrLiteral, ODSOps
from patterns.reductions import _prefix


def register(pattern, vreg, mask_type, n, pto):
    for bits in (8, 16, 32):
        count = 2048 // bits
        source = mask_type[count, f"b{bits}", "contiguous"]
        result = vreg[count, f"i{bits}", "contiguous"]
        _register_case(pattern, pto, count, bits, source, result)


def _register_case(pattern, pto, count, bits, source, result):
    physical = f"!pto.vreg<{count}xi{bits}>"

    @pattern("pto.vmi.active_prefix_index", N=(count,),
             name=f"active_prefix_index_i{bits}_c")
    def lower(mask: source) -> result:
        full = _prefix(pto, bits, count)
        arith = ODSOps(pto.graph, pto.schemas, "arith")
        zero = arith.constant(value=AttrLiteral(f"0 : i{bits}"),
                            result=f"i{bits}", role="scalar")
        seed = pto.vdup(zero, full, result=physical, role="semantic")
        return (pto.vusqz(seed, mask[0], result=physical, role="semantic"),)
