# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compile each distinct logical port into a native matcher descriptor.

Pattern port declarations remain the authority. This small, deduplicated table
provides matching and construction without storing type spellings. Unsupported scalar kinds fail generation instead
of silently dropping candidates. No MLIR context or runtime parsing is needed.
"""

from typing import NamedTuple, Optional

import json
import re

from arity_contract import parse_layout
from vmipat_framework import ContiguousMemRefSpec, IdentityMemRefSpec, MaskSpec, N, VRegSpec


_ADDRESS_SPACES = {
    'gm': 'gm', 'mat': 'mat', 'l1': 'mat', 'left': 'left', 'l0a': 'left',
    'right': 'right', 'l0b': 'right', 'acc': 'acc', 'l0c': 'acc',
    'vec': 'vec', 'ub': 'vec', 'bias': 'bias', 'bt': 'bias', 'scaling': 'scaling', 'fb': 'scaling',
}

_SIMPLE_TYPES = {
    'index': 'Index', 'bf16': 'BFloat16', 'tf32': 'FloatTF32',
    '!pto.hif8': 'HiF8', '!pto.hif8x2': 'HiF8x2', '!pto.f8E8M0': 'F8E8M0',
    '!pto.f4E1M2x2': 'F4E1M2x2', '!pto.f4E2M1x2': 'F4E2M1x2', '!pto.bf16x2': 'BF16x2',
}


def scalar_test(name):
    integer = re.fullmatch(r'(s|u|)i([0-9]+)', name)
    if integer:
        sign = {'s': 'Signed', 'u': 'Unsigned', '': 'Signless'}[integer[1]]
        return f'type.is{sign}Integer({int(integer[2])})'
    if re.fullmatch(r'f(16|32|8E4M3(B11FNUZ|FN|FNUZ)?|8E5M2(FNUZ)?)', name):
        return f'isa<Float{name[1:]}Type>(type)'
    if name not in _SIMPLE_TYPES:
        raise ValueError(f"unsupported VMIPAT scalar matching type: {name}")
    return f'isa<{_SIMPLE_TYPES[name]}Type>(type)'


class PortFields(NamedTuple):
    kind: str
    count: int
    element: Optional[str]
    granularity: str = ''
    layout: str = ''
    factor: int = 0
    stride: int = 0
    slots: int = 0
    space: str = ''


def query_tokens(keys):
    tokens = set()
    for key in keys:
        for side in key.split('|')[1:]:
            tokens.update(filter(None, side.split(';')))
    return sorted(tokens)


def fields(spec, count):
    if isinstance(spec, (VRegSpec, MaskSpec)):
        kind, factor, stride, slots = parse_layout(spec.layout)
        mask = isinstance(spec, MaskSpec)
        return PortFields('Mask' if mask else 'Vector', spec.count if spec.count is not N else count,
                None if mask else spec.element, spec.granularity if mask else '', kind, factor, stride, slots, '')
    pointer = re.fullmatch(r'!pto.ptr<([^,]+), ([a-z0-9_]+)>', spec.type)
    if pointer:
        kind = ('IdentityMemRef' if isinstance(spec, IdentityMemRefSpec) else
                'ContiguousMemRef' if isinstance(spec, ContiguousMemRefSpec) else 'Pointer')
        return PortFields(kind, 0, pointer[1], space=_ADDRESS_SPACES[pointer[2]])
    return PortFields('Scalar', 0, spec.type)


def port_descriptors(rules):
    ports = {
        (spec, rule.count)
        for rule in rules
        for spec in (*rule.sources, *rule.results)
    }
    return dict(sorted((spec.type_name(count), fields(spec, count)) for spec, count in ports))


def scalar_constructor(name):
    integer = re.fullmatch(r'(s|u|)i([0-9]+)', name)
    if integer:
        sign = {'s': 'Signed', 'u': 'Unsigned', '': 'Signless'}[integer[1]]
        return f'IntegerType::get(context, {int(integer[2])}, IntegerType::{sign})'
    expression = scalar_test(name)
    return expression[len('isa<'):expression.index('>')] + '::get(context)'


def render_ports(rules):
    descriptors = port_descriptors(rules)
    elements = sorted({row[2] for row in descriptors.values() if row[2] is not None})
    tests = {name: f'matchScalar{i}' for i, name in enumerate(elements)}
    lines = []
    for i, name in enumerate(elements):
        lines.append(f'static bool matchScalar{i}(Type type) {{ return {scalar_test(name)}; }}')
        lines.append(f'static Type makeScalar{i}(MLIRContext* context) {{ return {scalar_constructor(name)}; }}')
    lines.append('static unsigned elementID(Type element) {')
    for i in range(len(elements)):
        lines.append(f'    if (matchScalar{i}(element)) {{ return {i + 1}; }}')
    lines.extend(['    return 0;', '}', 'static const PortDescriptor portDescriptors[] = {'])
    for kind, n, elem, gran, layout, factor, stride, slots, space in descriptors.values():
        i = elements.index(elem) if elem is not None else -1
        values = [f'PortKind::{kind}', str(n), tests.get(elem, 'nullptr'),
                  f'makeScalar{i}' if i >= 0 else 'nullptr', str(i + 1),
                  f'llvm::StringLiteral({json.dumps(gran)})',
                  f'llvm::StringLiteral({json.dumps(layout)})', str(factor), str(stride), str(slots),
                  f'llvm::StringLiteral({json.dumps(space)})']
        lines.append('    {' + ', '.join(values) + '},')
    return '\n'.join([*lines, '};', ''])


def render_query_ports(rules):
    keys = {candidate_key(rule) for rule in rules}
    tokens = query_tokens(keys)
    lines = ['static uint32_t logicalQueryPort(Type type) {',
             '    if (auto vector = dyn_cast<VMIVRegType>(type)) {',
             '        Type element = vector.getElementType();']
    for number, token in enumerate(tokens, 1):
        if token.startswith('v'):
            count, element = token[1:].split('x', 1)
            lines.append(f'        if (vector.getElementCount() == {count} && '
                         f'{scalar_test(element).replace("type", "element")}) {{ return {number}; }}')
    lines.extend(['        return 0;', '    }', '    if (auto mask = dyn_cast<VMIMaskType>(type)) {'])
    for number, token in enumerate(tokens, 1):
        if token.startswith('m'):
            count, granularity = token[1:].split('x', 1)
            lines.append(f'        if (mask.getElementCount() == {count} && '
                         f'mask.getGranularity() == {json.dumps(granularity)}) {{ return {number}; }}')
    wildcard = tokens.index('*') + 1 if '*' in tokens else 0
    lines.extend(['        return 0;', '    }', f'    return {wildcard};', '}'])
    return '\n'.join(lines) + '\n'


def candidate_key(rule):
    """Index logical N/T only; layouts and non-VMI port constraints stay in matching."""
    def port_key(spec):
        if isinstance(spec, VRegSpec):
            count = rule.count if spec.count is N else spec.count
            return f"v{count}x{spec.element}"
        if isinstance(spec, MaskSpec):
            count = rule.count if spec.count is N else spec.count
            return f"m{count}x{spec.granularity}"
        return "*"
    sources = ";".join(port_key(spec) for spec in rule.sources)
    results = ";".join(port_key(spec) for spec in rule.results)
    return f"{rule.op}|{sources}|{results}"
