# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""C++ constructors for physical VMIPAT result types and operation attributes."""

from functools import lru_cache
import json

from framework.model.graph_model import (AttrElement)
from framework.model.spec_types import NumericAttr, UnitAttr, EnumValue, render_cpp_type, render_enum


def render_type(value):
    return render_cpp_type(value)


@lru_cache(maxsize=None)
def render_attribute(value):
    """Build attributes from structured values; names and enum cases come from ODS."""
    if isinstance(value, AttrElement):
        return f'resolveVMIPATElement(root, {json.dumps(value.name)}, {value.index}, {render_type(value.scalar_type)})'
    if isinstance(value, str):
        return f'b.getStringAttr({json.dumps(value)})'
    if isinstance(value, UnitAttr):
        return "b.getUnitAttr()"
    if isinstance(value, EnumValue):
        return render_enum(value, "b.getContext()")
    if isinstance(value, NumericAttr):
        builder = "getFloatAttr" if value.type.kind == "float" else "getIntegerAttr"
        return f'b.{builder}({render_type(value.type)}, {value.value})'
    raise ValueError(f'unsupported VMIPAT physical attribute: {value}')
