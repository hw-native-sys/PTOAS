# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check widening predicate/data correspondence and multi-part result order."""
import os
import unittest
from pathlib import Path

import vmipat_gen as gen
from patterns import cast_masked
from test_cost_roles import _build


@unittest.skipUnless(os.environ.get("VMIPAT_TEST_ODS_JSON"), "ODS JSON required")
class MaskedWideningTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schemas = gen.load_schemas(Path(os.environ["VMIPAT_TEST_ODS_JSON"]))
        pto = gen.ODSOps(lambda: gen.active_graph.get(), cls.schemas)
        registry = gen.Registry(gen.LEGAL_ELEMENT_COUNTS)
        cast_masked.register(registry.pattern, gen.VReg, gen.N, pto)
        cls.rules = registry.rules

    def graph(self, element, source, result, count):
        rule = next(r for r in self.rules if r.count == count
                    and r.sources[0].element == element
                    and r.sources[0].layout == source
                    and r.results[0].layout == result)
        return _build(rule, self.schemas)

    def test_direct_widen_keeps_each_sources_predicate(self):
        graph = self.graph("f16", "contiguous", "deinterleaved = 2", 256)
        casts = [node for node in graph.nodes if node.op == "pto.vcvt"]
        self.assertEqual([(node.operands[0].name, node.operands[1].name,
                           dict(node.attrs)["part"]) for node in casts],
                         [("%arg0", "%arg2", "EVEN"),
                          ("%arg1", "%arg3", "EVEN"),
                          ("%arg0", "%arg2", "ODD"),
                          ("%arg1", "%arg3", "ODD")])

    def test_pair_widen_pairs_data_and_predicate_halves(self):
        graph = self.graph("bf16", "contiguous", "contiguous", 256)
        data = [node for node in graph.nodes if node.op == "pto.vintlv"]
        masks = [node for node in graph.nodes if node.op == "pto.pintlv_b16"]
        casts = [node for node in graph.nodes if node.op == "pto.vcvt"]
        self.assertEqual(len(data), 2)
        self.assertEqual(len(masks), 2)
        self.assertEqual([node.operands[1].name for node in data], ["%arg0", "%arg1"])
        self.assertEqual([node.operands[1].name for node in masks], ["%arg2", "%arg3"])
        for index, node in enumerate(casts):
            carrier, half = divmod(index, 2)
            self.assertEqual(node.operands, (data[carrier].results[half],
                                             masks[carrier].results[half]))
            self.assertEqual(dict(node.attrs)["part"], "ODD")

    def test_all_registered_graphs_build_from_real_ods(self):
        self.assertEqual(len(self.rules), 419)
        self.assertEqual(len({r.pattern for r in self.rules}), 419)
        for rule in self.rules:
            with self.subTest(pattern=rule.pattern):
                _build(rule, self.schemas)


if __name__ == "__main__":
    unittest.main()
