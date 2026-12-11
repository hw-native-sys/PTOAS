# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Adapt logical pattern ports to the shared physical representation rules."""

from functools import lru_cache
from definitions.representations.arity_contract import physical_parts_vreg, physical_parts_mask
from framework.model.pattern_model import N, ScalarSpec, VRegSpec, MaskSpec
from definitions.representations.type_expansion import STORAGE_BITS


@lru_cache(maxsize=None)
def physical_part_types(spec, count):
    """Expand one logical port into its concrete physical part types."""
    if isinstance(spec, ScalarSpec):
        return (spec.type,)
    lanes = count if spec.count is N else spec.count
    if isinstance(spec, VRegSpec):
        return physical_parts_vreg(lanes, spec.element, spec.layout, STORAGE_BITS)
    if isinstance(spec, MaskSpec):
        return physical_parts_mask(lanes, spec.granularity, spec.layout)
    raise TypeError(f"unsupported pattern port specification: {spec}")


def physical_source_groups(rule):
    return tuple(physical_part_types(spec, rule.count) for spec in rule.sources)

