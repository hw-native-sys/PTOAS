# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Reused ODS interfaces must resolve the active graph for each invocation."""
import inspect
import unittest
from vmipat_framework import Field, Graph, ODSOps, OpSchema


class ODSReuseTest(unittest.TestCase):
    def test_cached_wrapper_uses_current_graph(self):
        schemas = {"pto.example": OpSchema("pto.example", (), (), (), 0)}
        active = [Graph(schemas, ())]
        ops = ODSOps(lambda: active[0], schemas)
        operation = ops.example
        self.assertIs(operation, ops.example)
        first = active[0]
        operation(role="scalar")
        active[0] = Graph(schemas, ())
        operation(role="scalar")
        self.assertEqual(len(first.nodes), 1)
        self.assertEqual(len(active[0].nodes), 1)

    def test_keyword_operand_has_python_spelling_and_ods_binding(self):
        schema = OpSchema("arith.index_cast", (Field("in", "value", False, False),), (),
                          (Field("out", "value", False, False),), 0)
        graph = Graph({schema.name: schema}, ("i32",))
        op = ODSOps(graph, graph.schemas, "arith").index_cast
        self.assertIn("in_", inspect.signature(op).parameters)
        op(in_=graph.inputs[0], out="index", role="scalar")
        self.assertEqual(graph.nodes[0].operands, (graph.inputs[0],))
        with self.assertRaisesRegex(TypeError, "duplicate"):
            op(graph.inputs[0], in_=graph.inputs[0], out="index", role="scalar")

    def test_memref_binding_metadata_comes_from_ods_constraint(self):
        buffer = Field("destination", "value", False, False,
                       "BufferUnion", ("AnyMemRef", "Pointer"))
        pointer = Field("base", "value", False, False, "Pointer")
        schemas = {
            "pto.direct": OpSchema("pto.direct", (buffer,), (), (), 0),
            "pto.stream": OpSchema("pto.stream", (pointer,), (), (), 0),
        }
        graph = Graph(schemas, ("!pto.ptr<f32, ub>",))
        graph.emit("pto.direct", operands={"destination": graph.inputs[0]},
                   attrs={}, result_types=(), role="memoryWrite")
        graph.emit("pto.stream", operands={"base": graph.inputs[0]},
                   attrs={}, result_types=(), role="memoryWrite")
        text = graph.mlir_function("buffer")
        self.assertEqual(text.count("pto.vmipat.memref_operands"), 1)
        self.assertIn('"pto.direct"(%arg0) {pto.vmipat.memref_operands = array<i64: 0>}', text)
        self.assertIn('"pto.stream"(%arg0) :', text)

    def test_memref_load_binding_excludes_updated_pointer_results(self):
        buffer = Field("source", "value", False, False,
                       allowed_types=("AnyMemRef", "PTO_BufferType"))
        vector = Field("result", "value", False, False)
        updated = Field("updated_base", "value", True, False)
        schema = OpSchema("pto.load", (buffer,), (), (vector, updated), 0)
        graph = Graph({schema.name: schema}, ("!pto.ptr<f32, ub>",))
        for results in (("!pto.vreg<64xf32>",),
                        ("!pto.vreg<64xf32>", "!pto.ptr<f32, ub>")):
            graph.emit(schema.name, operands={"source": graph.inputs[0]},
                       attrs={}, result_types=results, role="memoryRead")
        text = graph.mlir_function("loads")
        self.assertEqual(text.count("pto.vmipat.memref_operands"), 1)
        self.assertIn('pto.vmipat.memref_operands = array<i64: 0>', text)

    def test_binding_checks_remain_active_after_reuse(self):
        schema = OpSchema("pto.example", (), (), (), 0)
        graph = Graph({schema.name: schema}, ())
        graph.emit(schema.name, operands={}, attrs={}, result_types=(), role="scalar")
        with self.assertRaisesRegex(ValueError, "ODS bindings disagree"):
            graph.emit(schema.name, operands={}, attrs={"unknown": "value"},
                       result_types=(), role="scalar")
        self.assertEqual(len(graph.nodes), 1)


if __name__ == "__main__":
    unittest.main()
