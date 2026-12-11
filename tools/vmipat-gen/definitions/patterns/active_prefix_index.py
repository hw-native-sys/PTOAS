# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Native exclusive prefix indices for one complete contiguous carrier."""
from vmipat_framework import VReg as vreg
from vmipat_framework import Mask as mask_type

from framework.model.spec_types import MaskGranularity, NumericAttr, builtin
from definitions.representations.type_expansion import PHYSICAL_VREG_BITS

from framework.model.spec_layouts import layouts as layout_types
from vmipat_framework import ODSOps
from definitions.patterns.reductions import _prefix


def register(pattern, pto):
    for bits in (8, 16, 32):
        count = PHYSICAL_VREG_BITS // bits
        source = mask_type[count, MaskGranularity(bits), layout_types.contiguous()]
        result = vreg[count, builtin.signless[bits], layout_types.contiguous()]
        _register_case(pattern, pto, count, bits, source, result)


def _register_case(pattern, pto, count, bits, source, result):
    physical = pto.vreg(elementCount=count, elementType=builtin.signless[bits])

    @pattern("pto.vmi.active_prefix_index", N=(count,),
             name=f"active_prefix_index_i{bits}_c")
    def lower(mask: source) -> result:
        full = _prefix(pto, bits, count)
        arith = ODSOps(pto.graph, pto.schemas, "arith")
        zero = arith.constant(value=NumericAttr(0, builtin.signless[bits]),
                            result=builtin.signless[bits], role="scalar")
        seed = pto.vdup(zero, full, result=physical, role="semantic")
        return (pto.vusqz(seed, mask[0], result=physical, role="semantic"),)
