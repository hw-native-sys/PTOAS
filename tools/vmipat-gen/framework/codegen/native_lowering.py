# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Factor concrete physical graphs into shared native builders and operand parameters."""

from functools import lru_cache

from framework.codegen.native_lowering_types import render_attribute, render_type
from framework.model.graph_model import (AttrElement, MASK_COUNT_OP)


BLOCK_WIDTH = 8
SEQUENCE_WIDTH = 6
MEMREF_OPERAND = 0x8000


def intern(table, key):
    return table.setdefault(key, len(table))


@lru_cache(maxsize=None)
def _memref_operands(schema, buffer_result):
    if buffer_result or any(field.optional or field.variadic for field in schema.operands):
        return ()
    return tuple(i for i, field in enumerate(schema.operands) if 'AnyMemRef' in field.allowed_types)


class NativeLowering:
    """Number graphs in candidate registration order, sharing code and parameter blocks."""

    def __init__(self, schemas):
        self.schemas = schemas
        self.rows = []
        self.nodes = {}
        self.returns = {}
        self.sequences = {}
        self.blocks = {}
        self.parameters = {}
        self.types = {}
        self.attributes = {}
        self.checks = {(): 0}
        self.input_types = {}
        self.recipes = {}

    def add(self, graph):
        """Record one graph, or None when the dense graph generator owns this row."""
        if graph is None or graph.dense_run_bindings:
            self.rows.append(None)
            return
        values = {value.name: i for i, value in enumerate(graph.inputs)}
        words = []
        checks = set()
        inputs = len(graph.inputs)
        calls = [self._node(node, values, inputs, words, checks) for node in graph.nodes]
        calls.append(f'builderReturn{intern(self.returns, len(graph.outputs))}')
        words.extend(values[value.name] for value in graph.outputs)
        input_types = tuple(intern(self.types, render_type(value.type)) for value in graph.inputs)
        recipe = (self._sequence(calls), self._parameter_set(words), intern(self.input_types, input_types),
                  intern(self.checks, tuple(sorted(checks))))
        self.rows.append(intern(self.recipes, recipe))

    def write(self, output_dir):
        from framework.codegen.native_lowering_render import write_builders
        write_builders(self, output_dir)

    def _node(self, node, values, inputs, words, checks):
        if node.op == MASK_COUNT_OP:
            # Pseudo node: reads the mask producer's count, no ODS schema.
            words.append(values[node.operands[0].name])
            values[node.results[0].name] = len(values)
            return f'builderNode{intern(self.nodes, (node.op, 1, (), 1))}'
        return self._node_fields(node, values, inputs, words, checks)

    def _node_fields(self, node, values, inputs, words, checks):
        fields = tuple(name for name, _ in node.attrs)
        shape = (node.op, len(node.operands), fields, len(node.results))
        buffers = any(result.type.kind == 'pointer' for result in node.results)
        substitutes = _memref_operands(self.schemas[node.op], buffers)
        for position, operand in enumerate(node.operands):
            index = values[operand.name]
            if index >= MEMREF_OPERAND:
                raise ValueError('VMIPAT lowering exceeds the operand index range')
            words.append(index | MEMREF_OPERAND if position in substitutes and index < inputs else index)
        for _, attribute in node.attrs:
            index = intern(self.attributes, render_attribute(attribute))
            words.append(index)
            if isinstance(attribute, AttrElement):
                checks.add(index)
        for result in node.results:
            words.append(intern(self.types, render_type(result.type)))
            values[result.name] = len(values)
        return f'builderNode{intern(self.nodes, shape)}'

    def _sequence(self, calls):
        while len(calls) > 1:
            groups = (tuple(calls[i:i + SEQUENCE_WIDTH]) for i in range(0, len(calls), SEQUENCE_WIDTH))
            calls = [group[0] if len(group) == 1 else f'builderSeq{intern(self.sequences, group)}' for group in groups]
        return calls[0]

    def _parameter_set(self, words):
        if any(word >= 1 << 16 for word in words):
            raise ValueError('VMIPAT lowering parameter exceeds uint16_t')
        blocks = []
        for i in range(0, len(words), BLOCK_WIDTH):
            block = words[i:i + BLOCK_WIDTH]
            blocks.append(intern(self.blocks, tuple(block + [0] * (BLOCK_WIDTH - len(block)))))
        return intern(self.parameters, tuple(blocks))
