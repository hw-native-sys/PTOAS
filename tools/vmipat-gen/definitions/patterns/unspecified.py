# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Unspecified carriers: one physical SSA value per type-converted part.

The native contract has no instruction or memory effect. Sparse mask carriers
whose logical granularity times lane stride exceeds 32 are outside its domain;
keep that boundary here without changing shared type conversion for other ops.
"""
from vmipat_framework import VReg as vreg
from vmipat_framework import Mask

from framework.model.spec_types import MaskGranularity

from definitions.representations.arity_contract import physical_parts_mask, physical_parts_vreg, layout_fields
from definitions.patterns.broadcast import layouts_with_compact_groups
from definitions.representations.type_expansion import LEGAL_ELEMENT_COUNTS, STORAGE_BITS


def _register(pattern, result, parts, count, name, pto):
    @pattern("pto.unspecified_value", N=(count,), name=name)
    def unspecified() -> result:
        return tuple(pto.unspecified_value(result=part, role="semantic")
                     for part in parts)


def _register_mask_parts(pattern, mask_type, pto, count, layout, suffix):
    _, _, stride, _ = layout_fields(layout)
    for bits in (8, 16, 32):
        if bits * stride > 32:
            continue
        granularity = MaskGranularity(bits)
        result = mask_type[count, granularity, layout]
        parts = physical_parts_mask(count, granularity, layout)
        _register(pattern, result, parts, count,
                  f"unspecified_mask_{granularity.ods_value}_{suffix}", pto)


def register(pattern, pto):
    for count in LEGAL_ELEMENT_COUNTS:
        for layout, suffix in layouts_with_compact_groups(count):
            for element in STORAGE_BITS:
                result = vreg[count, element, layout]
                parts = physical_parts_vreg(count, element, layout, STORAGE_BITS)
                _register(pattern, result, parts, count,
                          f"unspecified_{str(element).removeprefix('!pto.')}_{suffix}", pto)
            _register_mask_parts(pattern, Mask, pto, count, layout, suffix)
