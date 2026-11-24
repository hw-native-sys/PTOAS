# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Evaluate resolved constant-mask graphs, including holes and chunk boundaries."""

import os
import unittest
from pathlib import Path

from arity_contract import physical_parts_mask
from patterns.constants import constant_mask_values, _register_mask
from test_r_semantics import _evaluate, _mask_location
from vmipat_framework import Graph, Mask, ODSOps, Registry, load_schemas
from vmipat_gen import active_graph, build_rule_graph


class ConstantMaskRunsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = os.environ.get("VMIPAT_TEST_ODS_JSON")
        if not path:
            raise unittest.SkipTest("VMIPAT_TEST_ODS_JSON is required")
        cls.schemas = load_schemas(Path(path))

    def check_payload(self, values, bits, layout):
        count = len(values)
        graph = Graph(self.schemas, ())
        outputs = constant_mask_values(
            ODSOps(graph, self.schemas), values, count, bits, layout)
        graph.finish(outputs, physical_parts_mask(count, f"b{bits}", layout))
        expected = [set() for _ in outputs]
        for logical, active in enumerate(values):
            part, byte = _mask_location(logical, count, bits, layout)
            if active:
                expected[part].add(byte)
        self.assertEqual(_evaluate(graph, (), ()), expected,
                         (count, bits, layout, values))
        self.assertTrue(all(node.role in ("scalar", "predicateSetup")
                            for node in graph.nodes))

    def test_all_eight_lane_payloads(self):
        for bits in (8, 16, 32):
            for payload in range(256):
                values = tuple(bool(payload & (1 << lane)) for lane in range(8))
                self.check_payload(values, bits, "contiguous")

    def test_sparse_and_multiple_parts(self):
        for count in (64, 128, 256):
            for bits, layout in ((8, "contiguous, lane_stride = 4"),
                                 (16, "deinterleaved = 2"),
                                 (32, "block_deinterleaved = 4")):
                for period in (3, 5, 17):
                    values = tuple(lane % period < 2 for lane in range(count))
                    self.check_payload(values, bits, layout)

    def test_payload_validation(self):
        for values in ((), (True,), (0, 1), (True, None)):
            with self.assertRaises(ValueError):
                constant_mask_values(ODSOps(Graph(self.schemas, ()), self.schemas),
                                     values, 2, 32, "contiguous")

    def test_registered_rule_specializes_without_leaking_payload(self):
        registry = Registry((8,))
        pto = ODSOps(lambda: active_graph.get(), self.schemas)
        _register_mask(registry.pattern, Mask, pto, 8, 32, "contiguous", "c_8")
        rule, = registry.rules
        symbolic, *_ = build_rule_graph(rule, self.schemas)
        self.assertTrue(symbolic.dense_run_bindings)
        text = symbolic.mlir_function(rule.pattern)
        self.assertIn("pto.vmipat.dense_runs", text)
        self.assertNotIn('"pto.vdup"', text)
        self.assertNotIn('"pto.vcmps"', text)
        counts = []
        for values in ((True,) * 4 + (False,) * 4, (True, False) * 4):
            graph, *_ = build_rule_graph(
                rule, self.schemas, root_attributes={"value": values})
            expected = {lane * 4 for lane, value in enumerate(values) if value}
            self.assertEqual(_evaluate(graph, (), ()), [expected])
            self.assertEqual(graph.consumed_root_attributes, {"value"})
            self.assertEqual(graph.cost()["semantic"], 0)
            counts.append(graph.cost()["instructionTotal"])
        self.assertLess(counts[0], counts[1])
        rebuilt, *_ = build_rule_graph(rule, self.schemas)
        self.assertEqual(symbolic.mlir_function(rule.pattern),
                         rebuilt.mlir_function(rule.pattern))
        self.assertEqual(rebuilt.consumed_root_attributes, set())


if __name__ == "__main__":
    unittest.main()
