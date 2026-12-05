# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Generate memory-effect flags and native graphs for dense mask payloads."""

from collections import defaultdict
import json
from pathlib import Path

from native_lowering import intern
from native_lowering_types import render_attribute, render_type
from vmipat_framework import AttrElement


def _template(graph, bodies):
    values = {value: f'inputs[{i}]' for i, value in enumerate(graph.inputs)}
    code = []
    attrs = []
    for i, node in enumerate(graph.nodes):
        state = f'state{i}'
        code.append(f'OperationState {state}(root->getLoc(), {json.dumps(node.op)});')
        for operand in node.operands:
            code.append(f'{state}.addOperands({values[operand]});')
        for result in node.results:
            code.append(f'{state}.addTypes({render_type(result.type)});')
        for name, attr in node.attrs:
            if isinstance(attr, AttrElement):
                raise ValueError('dense templates require literal attributes')
            code.append(f'{state}.addAttribute({json.dumps(name)}, attrs[{len(attrs)}]);')
            attrs.append(render_attribute(attr))
        code.append(f'{state}.addAttribute("pto.vmipat.cost_role", b.getStringAttr({json.dumps(node.role)}));')
        code.append(f'auto* op{i} = b.create({state});')
        for j, result in enumerate(node.results):
            values[result] = f'op{i}->getResult({j})'
    result, = graph.outputs
    code.append(f'return {values[result]};')
    return intern(bodies, tuple(code)), tuple(attrs)


def _template_selector(name):
    if name == 'interval':
        return -1
    if name == 'union':
        return -2
    if name.startswith('prefix') and name[6:].isdigit():
        return int(name[6:])
    raise ValueError(f'unrecognized dense mask template {name}')


class NativeLoweringMetadata:
    def __init__(self, schemas):
        self.schemas = schemas
        self.flags = []
        self.bodies = {}
        self.tables = {}
        self.families = {}
        self.windows = {}
        self.rows = defaultdict(list)

    def add(self, graph):
        row = len(self.flags)
        self.flags.append(self._effect_free(graph))
        if not graph.dense_run_bindings:
            return
        bindings = graph.dense_run_bindings
        if graph.inputs or {output.name for output in graph.outputs} != set(bindings) or any(
            len(node.results) != 1 or node.results[0].name not in bindings for node in graph.nodes
        ):
            raise ValueError('dense mask graph must consist of bound result placeholders')
        windows = []
        for output in graph.outputs:
            source, lanes, templates = bindings[output.name]
            if not lanes or len(lanes) > 32767 or any(lane < -1 or lane > 32767 for lane in lanes):
                raise ValueError('dense mask window exceeds the native lane range')
            table, pure = self._table(templates, len(lanes))
            self.flags[row] &= pure
            windows.append(intern(self.windows, (source, lanes, table)))
        self.rows[tuple(windows)].append(row)

    def write(self, output_dir):
        from vmipat_gen import write_if_changed
        license_text = Path(__file__).read_text().splitlines()[:7]
        lines = [line.replace('# ', '// ', 1) for line in license_text]
        lines.append('namespace {')
        self._emit_templates(lines)
        for (source, lanes, table), index in self.windows.items():
            lines.append(f'static constexpr int16_t denseLanes{index}[] = {{{", ".join(map(str, lanes))}}};')
            lines.append(f'static constexpr DenseWindow denseWindow{index} = '
                         f'{{{json.dumps(source)}, denseLanes{index}, {table}}};')
        lines.append('} // namespace')
        lines.append('bool buildVMIPATDenseFragment(uint32_t row, Operation* root, ValueRange inputs, '
                     'ArrayRef<Value> memrefs, PatternRewriter& b, SmallVectorImpl<Value>& outputs) {')
        lines.append('if (!root || !inputs.empty() || !memrefs.empty()) { return false; } switch (row) {')
        for windows, rows in self.rows.items():
            lines.extend(f'case {row}:' for row in rows)
            lines.append('    return buildDenseWindows(root, b, outputs, {' +
                         ', '.join(f'denseWindow{i}' for i in windows) + '});')
        lines.append('default: return false; } }')
        flags = [sum(int(flag) << bit for bit, flag in enumerate(self.flags[i:i + 8]))
                 for i in range(0, len(self.flags), 8)]
        lines.append('bool isVMIPATMemoryEffectFree(uint32_t row) { static constexpr uint8_t flags[] = {')
        for i in range(0, len(flags), 96):
            lines.append(', '.join(map(str, flags[i:i + 96])) + ',')
        lines.append(f'0}}; return row < {len(self.flags)} && ((flags[row / 8] >> (row % 8)) & 1); }}')
        write_if_changed(output_dir / 'VMIPATBuilderMetadata.gen.inc', '\n'.join(lines) + '\n')

    def _effect_free(self, graph):
        # VSQZ writes the implicit SQZN state only. Rematerialization uses ordinary memory effects.
        return all(self.schemas[node.op].regions == 0 and (self.schemas[node.op].is_pure or node.op == 'pto.vsqz')
                   for node in graph.nodes)

    def _table(self, templates, width):
        key = (templates, width)
        if key not in self.families:
            table = []
            for name, graph in templates:
                selector = _template_selector(name)
                if len(graph.inputs) != (3 if selector < 0 else 0) or len(graph.outputs) != 1:
                    raise ValueError(f'invalid signature for dense template {name}')
                table.append((selector, *_template(graph, self.bodies)))
            if sorted(selector for selector, _, _ in table) != list(range(-2, width + 1)):
                raise ValueError('incomplete dense mask template set')
            self.families[key] = (intern(self.tables, tuple(table)),
                                  all(self._effect_free(graph) for _, graph in templates))
        return self.families[key]

    def _emit_templates(self, lines):
        for body, index in self.bodies.items():
            lines.append(f'static Value denseTemplate{index}(Operation* root, PatternRewriter& b, '
                         '[[maybe_unused]] ValueRange inputs, [[maybe_unused]] ArrayRef<Attribute> attrs) {')
            lines.extend('    ' + line for line in body)
            lines.append('}')
        lines.append('static Value emitDenseTemplate(unsigned table, int selector, Operation* root, '
                     'PatternRewriter& b, ValueRange inputs) { switch (table) {')
        for table, index in self.tables.items():
            lines.append(f'case {index}: switch (selector) {{')
            for selector, body, attrs in table:
                args = ', '.join(attrs)
                lines.append(f'case {selector}: return denseTemplate{body}(root, b, inputs, {{{args}}});')
            lines.append('default: return {}; }')
        lines.append('default: return {}; } }')
