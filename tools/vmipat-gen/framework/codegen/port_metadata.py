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


from definitions.representations.arity_contract import layout_fields
from framework.model.spec_types import (
    MaskGranularity,
    TypeRef,
    ODS_PHYSICAL_TYPES,
    definition_of,
    normalize_type,
    render_cpp_type,
    scalar_cpp_class,
)
from framework.model.pattern_model import (ContiguousMemRefSpec, IdentityMemRefSpec, MaskSpec, N, VRegSpec)


def scalar_test(value):
    normalize_type(value)
    if value.kind == "integer":
        return f"type.is{value.signedness.capitalize()}Integer({value.width})"
    parameterized = value.kind == "ods" and bool(definition_of(value).parameters or value.arguments)
    if value.kind in ODS_PHYSICAL_TYPES or parameterized:
        expected = render_cpp_type(value, "type.getContext()")
        return f"(type == {expected})"
    return f"isa<{scalar_cpp_class(value)}>(type)"


class PortFields(NamedTuple):
    kind: str
    count: int
    element: Optional[TypeRef]
    granularity: str = ''
    layout: str = ''
    factor: int = 0
    stride: int = 0
    slots: int = 0
    space: str = ''


class QueryPort(NamedTuple):
    kind: str
    count: int = 0
    element: Optional[TypeRef] = None
    granularity: str = ''


class QueryKey(NamedTuple):
    root: str
    sources: tuple
    results: tuple


def query_tokens(keys):
    return sorted({port for key in keys for port in (*key.sources, *key.results)})


def fields(spec, count):
    if isinstance(spec, (VRegSpec, MaskSpec)):
        kind, factor, stride, slots = layout_fields(spec.layout)
        mask = isinstance(spec, MaskSpec)
        if mask:
            if not isinstance(spec.granularity, MaskGranularity):
                raise TypeError("VMIPAT mask granularity must be a MaskGranularity")
            granularity = spec.granularity.ods_value
            element = None
        else:
            element = spec.element
            scalar_test(element)
            granularity = ''
        return PortFields('Mask' if mask else 'Vector', spec.count if spec.count is not N else count,
                element, granularity, kind, factor, stride, slots, '')
    scalar = spec.type
    if scalar.kind == "pointer":
        kind = ('IdentityMemRef' if isinstance(spec, IdentityMemRefSpec) else
                'ContiguousMemRef' if isinstance(spec, ContiguousMemRefSpec) else 'Pointer')
        scalar_test(scalar.element)
        return PortFields(kind, 0, scalar.element, space=scalar.parameters[1].value)
    scalar_test(scalar)
    return PortFields('Scalar', 0, scalar)


def port_descriptors(rules):
    ports = {
        (spec, rule.count)
        for rule in rules
        for spec in (*rule.sources, *rule.results)
    }
    # Preserve the established descriptor order, but use structured fields as
    # identities. Printed MLIR is only a sort label, never a lookup protocol.
    ordered = sorted((spec.type_name(count), fields(spec, count)) for spec, count in ports)
    return {descriptor: descriptor for _, descriptor in ordered}


def scalar_constructor(value):
    return render_cpp_type(value, "context")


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
        if token.kind == 'v':
            count, element = token.count, token.element
            lines.append(f'        if (vector.getElementCount() == {count} && '
                         f'{scalar_test(element).replace("type", "element")}) {{ return {number}; }}')
    lines.extend(['        return 0;', '    }', '    if (auto mask = dyn_cast<VMIMaskType>(type)) {'])
    for number, token in enumerate(tokens, 1):
        if token.kind == 'm':
            count, granularity = token.count, token.granularity
            lines.append(f'        if (mask.getElementCount() == {count} && '
                         f'mask.getGranularity() == {json.dumps(granularity.ods_value)}) {{ return {number}; }}')
    wildcard = tokens.index(QueryPort('*')) + 1 if QueryPort('*') in tokens else 0
    lines.extend(['        return 0;', '    }', f'    return {wildcard};', '}'])
    return '\n'.join(lines) + '\n'


def candidate_key(rule):
    """Index logical N/T only; layouts and non-VMI port constraints stay in matching."""
    def port_key(spec):
        if isinstance(spec, VRegSpec):
            count = rule.count if spec.count is N else spec.count
            return QueryPort("v", count, spec.element)
        if isinstance(spec, MaskSpec):
            count = rule.count if spec.count is N else spec.count
            return QueryPort("m", count, granularity=spec.granularity)
        return QueryPort("*")
    return QueryKey(rule.op, tuple(map(port_key, rule.sources)), tuple(map(port_key, rule.results)))
