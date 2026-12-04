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
import re

from vmipat_framework import AttrElement, AttrLiteral


_PTO_TYPES = {name.lower(): name for name in ('HiF8', 'HiF8x2', 'F4E1M2x2', 'F4E2M1x2', 'F8E8M0', 'BF16x2')}
_SIGN = {'': 'Signless', 's': 'Signed', 'u': 'Unsigned'}


@lru_cache(maxsize=None)
def render_type(text):
    """Return an expression that creates the physical MLIR Type in builder b's context."""
    fixed = {'!pto.align': 'AlignType', 'index': 'IndexType', 'bf16': 'BFloat16Type', 'tf32': 'FloatTF32Type'}
    if text in fixed:
        return f'{fixed[text]}::get(b.getContext())'
    if text.startswith('!pto.') and text[5:].lower() in _PTO_TYPES:
        return f'{_PTO_TYPES[text[5:].lower()]}Type::get(b.getContext())'
    if re.fullmatch(r'f(16|32|64|8E4M3(B11FNUZ|FN|FNUZ)?|8E5M2(FNUZ)?)', text):
        return f'Float{text[1:]}Type::get(b.getContext())'
    match = re.fullmatch(r'([su]?)i([1-9][0-9]*)', text)
    if match:
        return f'IntegerType::get(b.getContext(), {match[2]}, IntegerType::{_SIGN[match[1]]})'
    match = re.fullmatch(r'!pto.vreg<([1-9][0-9]*)x(.+)>', text)
    if match:
        return f'VRegType::get(b.getContext(), {match[1]}, {render_type(match[2])})'
    match = re.fullmatch(r'!pto.mask<(b[0-9]+)>', text)
    if match:
        return f'MaskType::get(b.getContext(), {json.dumps(match[1])})'
    match = re.fullmatch(r'!pto.ptr<([^,]+), ub>', text)
    if match:
        space = 'AddressSpaceAttr::get(b.getContext(), AddressSpace::VEC)'
        return f'PtrType::get(b.getContext(), {render_type(match[1])}, {space})'
    raise ValueError(f'unsupported VMIPAT physical type: {text}')


@lru_cache(maxsize=None)
def render_attribute(value):
    """Return an MLIR Attribute expression. Root bindings can return a null attribute."""
    if isinstance(value, AttrElement):
        return f'resolveVMIPATElement(root, {json.dumps(value.name)}, {value.index}, {render_type(value.scalar_type)})'
    if isinstance(value, str):
        return f'b.getStringAttr({json.dumps(value)})'
    if isinstance(value, AttrLiteral):
        match = re.fullmatch(r'(-?[0-9]+) : (index|[su]?i[0-9]+)', value.text)
        if match:
            return f'b.getIntegerAttr({render_type(match[2])}, {int(match[1])})'
        match = re.fullmatch(r'([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?) : (f16|f32|bf16|f64)', value.text)
        if match:
            return f'b.getFloatAttr({render_type(match[2])}, {match[1]})'
        match = re.fullmatch(r'#pto.signedness<(unsigned|signed)>', value.text)
        if match:
            return f'SignednessAttr::get(b.getContext(), Signedness::{match[1].capitalize()})'
        match = re.fullmatch(r'#pto<div_precision ([A-Za-z_][A-Za-z0-9_]*)>', value.text)
        if match:
            return f'DivPrecisionAttr::get(b.getContext(), *symbolizeDivPrecision({json.dumps(match[1])}))'
    raise ValueError(f'unsupported VMIPAT physical attribute: {value}')
