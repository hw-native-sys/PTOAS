# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# RUN: %python %s
"""Cost projection keeps SSA sharing, aliases and multi-result ordering."""

import unittest

from framework.model.spec_types import builtin

from framework.codegen.native_cost import cost_signature
from vmipat_framework import AttrElement, DenseCombine, DensePrefix, Graph, Node, OpSchema, Value
from framework.codegen.native_lowering_metadata import NativeLoweringMetadata
from framework.codegen.native_dense_lowering import _template_selector


class CostGraphTest(unittest.TestCase):
    def test_dense_selectors_do_not_parse_names(self):
        self.assertEqual(_template_selector(DensePrefix(64)), 64)
        self.assertEqual(_template_selector(DenseCombine.INTERVAL), -1)
        self.assertEqual(_template_selector(DenseCombine.UNION), -2)
        for name in ("prefix64", "interval", "union", 64):
            with self.assertRaises(TypeError):
                _template_selector(name)
        for count in (-1, True, "64"):
            with self.assertRaises(ValueError):
                DensePrefix(count)

    def test_memory_effects_follow_schema_not_operation_name(self):
        stateful = OpSchema("example.stateful", (), (), (), 0,
                            has_only_implicit_register_effects=True)
        schemas = {stateful.name: stateful, "pto.vsqz": OpSchema("pto.vsqz", (), (), (), 0)}
        metadata = NativeLoweringMetadata(schemas)
        graph = Graph(schemas, ())
        graph.nodes = [Node(stateful.name, (), (), (), "semantic")]
        self.assertTrue(metadata._effect_free(graph))
        self.assertFalse(stateful.is_pure)
        graph.nodes = [Node("pto.vsqz", (), (), (), "semantic")]
        self.assertFalse(metadata._effect_free(graph))

    def test_exact_read_classification_does_not_depend_on_name(self):
        from framework.validation.read_contract import _read_nodes
        from types import SimpleNamespace
        root = SimpleNamespace(pattern="read_metadata")
        schema = OpSchema("example.read", (), (), (), 0,
                          has_exact_masked_element_reads=True)
        graph = Graph({schema.name: schema}, ())
        graph.nodes = [Node(schema.name, (), (), (), "memoryRead")]
        self.assertEqual(_read_nodes(root, graph), graph.nodes)
        graph.schemas = {"pto.vgather2": OpSchema("pto.vgather2", (), (), (), 0)}
        graph.nodes = [Node("pto.vgather2", (), (), (), "memoryRead")]
        with self.assertRaises(ValueError):
            _read_nodes(root, graph)

    def test_view_cost_uses_ods_semantics_not_names(self):
        view = OpSchema("example.view", (), (), (), 0, is_register_storage_view=True)
        schemas = {view.name: view, "pto.vbitcast": OpSchema("pto.vbitcast", (), (), (), 0)}
        graph = Graph(schemas, ())
        graph.nodes = [Node(view.name, (), (), (), "view")]
        self.assertEqual(graph.cost()["instructionTotal"], 0)
        graph.nodes = [Node(view.name, (), (), (), "compute")]
        with self.assertRaisesRegex(ValueError, "must use view"):
            graph.cost()
        graph.nodes = [Node("pto.vbitcast", (), (), (), "view")]
        with self.assertRaisesRegex(ValueError, "non-view operation"):
            graph.cost()

    def test_projection_preserves_edges(self):
        graph = Graph({}, (builtin.i32, builtin.i32))
        first, second, alias = (Value(name, builtin.i32) for name in ("%v0", "%v1", "%v2"))
        graph.nodes = [
            Node("pair", graph.inputs, (), (first, second), "semantic"),
            Node("pto.vbitcast", (second,), (), (alias,), "view"),
            Node("store", (alias, first, alias), (), (), "memoryWrite"),
        ]
        graph.outputs = (second, graph.inputs[0], alias)
        self.assertEqual(
            cost_signature(graph),
            (2, (("semantic", 2, (0, 1)), ("view", 1, (3,)), ("memoryWrite", 0, (4, 2, 4))), (3, 0, 4), ()),
        )

    def test_identity_and_zero_input_graphs(self):
        graph = Graph({}, (builtin.i32,))
        graph.outputs = graph.inputs
        self.assertEqual(cost_signature(graph), (1, (), (0,), ()))
        graph = Graph({}, ())
        result = Value("%v0", builtin.i32)
        graph.nodes = [Node("constant", (), (), (result,), "scalar")]
        graph.outputs = (result,)
        self.assertEqual(cost_signature(graph), (0, (("scalar", 1, ()),), (0,), ()))

    def test_dense_specializes_but_attribute_bindings_keep_static_edges(self):
        graph = Graph({}, ())
        graph.dense_run_bindings["%v0"] = ("value", (0,), "")
        self.assertIsNone(cost_signature(graph))
        graph.dense_run_bindings.clear()
        graph.nodes = [Node("constant", (), (("value", AttrElement("value", 0, builtin.i32)),), (), "scalar")]
        self.assertEqual(cost_signature(graph), (0, (("scalar", 0, ()),), (), (("value", 0, builtin.i32),)))


if __name__ == "__main__":
    unittest.main()
