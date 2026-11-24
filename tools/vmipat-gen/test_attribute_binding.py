# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Validate root-attribute references without native compiler dependencies."""

import unittest

from vmipat_framework import AttrElement, Field, Graph, OpSchema


class AttributeBindingTest(unittest.TestCase):
    def test_typed_placeholder_and_binding(self):
        field = Field("value", "attr", False, False)
        result = Field("result", "value", False, False)
        schema = OpSchema("pto.constant", (), (field,), (result,), 0)
        graph = Graph({schema.name: schema}, ())
        outputs = graph.emit(schema.name, operands={},
                             attrs={"value": AttrElement("value", 7, "i32")},
                             result_types=("i32",), role="scalar")
        graph.finish(outputs, ("i32",))
        text = graph.mlir("binding")
        self.assertIn("value = 0 : i32", text)
        self.assertIn('source = "value", index = 7 : i64, type = i32', text)
        self.assertEqual(graph.cost()["instructionTotal"], 0)

    def test_dense_array_index_binding(self):
        field = Field("value", "attr", False, False)
        result = Field("result", "value", False, False)
        schema = OpSchema("pto.constant", (), (field,), (result,), 0)
        graph = Graph({schema.name: schema}, ())
        outputs = graph.emit(schema.name, operands={},
                             attrs={"value": AttrElement("indices", 255, "i64")},
                             result_types=("i64",), role="scalar")
        graph.finish(outputs, ("i64",))
        text = graph.mlir("array_binding")
        self.assertIn("value = 0 : i64", text)
        self.assertIn('source = "indices", index = 255 : i64, type = i64', text)

    def test_void_state_setup_is_live_and_costed_separately(self):
        setup = OpSchema("pto.sprclr", (), (), (), 0)
        store = OpSchema("pto.vstar", (), (), (), 0)
        graph = Graph({setup.name: setup, store.name: store}, ())
        graph.emit(setup.name, operands={}, attrs={}, result_types=(), role="memorySetup")
        graph.emit(store.name, operands={}, attrs={}, result_types=(), role="memoryWrite")
        graph.finish((), ())
        self.assertEqual(graph.cost()["memorySetup"], 1)
        self.assertEqual(graph.cost()["memoryWrite"], 1)
        self.assertEqual(graph.cost()["instructionTotal"], 2)

    def test_unused_value_producing_setup_remains_rejected(self):
        result = Field("result", "value", False, False)
        setup = OpSchema("pto.init_align", (), (), (result,), 0)
        store = OpSchema("pto.vstar", (), (), (), 0)
        graph = Graph({setup.name: setup, store.name: store}, ())
        graph.emit(setup.name, operands={}, attrs={}, result_types=("!pto.align",), role="memorySetup")
        graph.emit(store.name, operands={}, attrs={}, result_types=(), role="memoryWrite")
        with self.assertRaisesRegex(ValueError, "dead physical node"):
            graph.finish((), ())

    def test_invalid_reference_rejected(self):
        for args in (("value", -1, "i32"), ("value", 2**63, "i32"),
                     ("value", True, "i32"), ('bad"name', 0, "i32"),
                     ("value", 0, "!pto.vreg<64xf32>")):
            with self.subTest(args=args), self.assertRaises(ValueError):
                AttrElement(*args)

    def test_float_placeholder(self):
        self.assertEqual(AttrElement("value", 0, "bf16").placeholder(), "0.0 : bf16")


if __name__ == "__main__":
    unittest.main()
