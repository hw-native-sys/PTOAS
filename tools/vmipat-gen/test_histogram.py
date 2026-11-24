# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Verify the complete histogram graph domain and native physical shape.

Run from tools/vmipat-gen with ``python3 -m unittest test_histogram``.
``VMIPAT_TEST_ODS_JSON`` selects the real ODS metadata; without it the test
uses a minimal schema mirror.  ``VMIPAT_TEST_OPT`` and ``VMIPAT_TEST_OUTPUT``
optionally emit every fragment and run the physical verifier.
"""

import os
import subprocess
import unittest
from collections import Counter
from contextvars import ContextVar
from pathlib import Path

from arity_contract import physical_parts_mask, physical_parts_vreg
from patterns import histogram
from type_expansion import STORAGE_BITS
from vmipat_framework import Field, Graph, Mask, MaskSpec, N, ODSOps, OpSchema, Registry, VReg, load_schemas


def _schema(name, operands, attrs=(), results=("result",)):
    return OpSchema(name, tuple(Field(x, "value", False, False) for x in operands),
                    tuple(Field(x, "attr", True, False) for x in attrs),
                    tuple(Field(x, "value", False, False) for x in results), 0)


def _schemas():
    path = os.environ.get("VMIPAT_TEST_ODS_JSON")
    if path:
        return load_schemas(Path(path))
    schemas = {}
    for name in ("vdhist", "vchist"):
        schemas[f"pto.vmi.{name}"] = _schema(
            f"pto.vmi.{name}", ("acc", "source", "mask"))
    for name in ("dhistv2", "chistv2"):
        schemas[f"pto.{name}"] = _schema(
            f"pto.{name}", ("acc", "source", "mask", "bin"))
    schemas["pto.pset_b8"] = _schema("pto.pset_b8", (), ("pattern",))
    schemas["pto.pand"] = _schema("pto.pand", ("src0", "src1", "mask"))
    schemas["pto.constant"] = _schema("pto.constant", (), ("value",))
    schemas["pto.vbitcast"] = _schema("pto.vbitcast", ("input",))
    return schemas


class HistogramGraphTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schemas = _schemas()
        cls.active = ContextVar("histogram_graph")
        pto = ODSOps(lambda: cls.active.get(), cls.schemas)
        registry = Registry(histogram.BINS)
        histogram.register(registry.pattern, VReg, Mask, N, pto)
        cls.rules = {rule.pattern: rule for rule in registry.rules}

    def graph_for(self, rule):
        def parts(spec):
            count = spec.count if isinstance(spec.count, int) else rule.count
            if isinstance(spec, MaskSpec):
                return physical_parts_mask(count, spec.granularity, spec.layout)
            return physical_parts_vreg(count, spec.element, spec.layout, STORAGE_BITS)

        sources = tuple(parts(spec) for spec in rule.sources)
        results = tuple(part for spec in rule.results for part in parts(spec))
        graph = Graph(self.schemas, tuple(part for group in sources for part in group))
        token = self.active.set(graph)
        try:
            outputs = rule.emit(graph.inputs, sources)
        finally:
            self.active.reset(token)
        graph.finish(outputs, results)
        graph.cost()
        return graph

    def test_complete_finite_domain(self):
        expected = {
            (root, bins, count, acc, source, result)
            for root in ("pto.vmi.vdhist", "pto.vmi.vchist")
            for bins in histogram.BINS
            for count in histogram.SOURCE_COUNTS
            for acc in histogram.ACC_ELEMENTS
            for source in histogram.SOURCE_ELEMENTS
            for result in histogram.RESULT_ELEMENTS
        }
        actual = {
            (rule.op, rule.count, rule.sources[1].count,
             rule.sources[0].element, rule.sources[1].element,
             rule.results[0].element)
            for rule in self.rules.values()
        }
        self.assertEqual(actual, expected)
        self.assertEqual(len(self.rules), len(expected))
        counts = Counter(rule.op for rule in self.rules.values())
        self.assertEqual(counts, {"pto.vmi.vdhist": 112, "pto.vmi.vchist": 112})

    def test_unique_pattern_ids_and_signatures(self):
        self.assertEqual(len(self.rules), len(set(self.rules)))
        from vmipat_gen import validate_root, validate_unique_signatures
        for rule in self.rules.values():
            validate_root(rule, self.schemas, self.graph_for(rule))
        validate_unique_signatures(tuple(self.rules.values()))

    def test_native_physical_shape_per_rule(self):
        for rule in self.rules.values():
            with self.subTest(pattern=rule.pattern):
                graph = self.graph_for(rule)
                halves = rule.count // 128
                source_count = rule.sources[1].count
                tail = source_count < 256
                root = rule.op.removeprefix("pto.vmi.")
                phys_op = {"vdhist": "pto.dhistv2", "vchist": "pto.chistv2"}[root]
                hist = [node for node in graph.nodes if node.op == phys_op]
                constants = [node for node in graph.nodes if node.op == "pto.constant"]
                psets = [node for node in graph.nodes if node.op == "pto.pset_b8"]
                pands = [node for node in graph.nodes if node.op == "pto.pand"]
                bitcasts = [node for node in graph.nodes if node.op == "pto.vbitcast"]

                self.assertEqual(len(hist), halves)
                self.assertEqual([dict(node.attrs)["value"].text for node in constants],
                                 [f"{half} : i32" for half in range(halves)])
                self.assertEqual([dict(node.attrs)["pattern"] for node in psets],
                                 [f"PAT_VL{source_count}", "PAT_ALL"] if tail else [])
                self.assertEqual(len(pands), int(tail))
                self.assertTrue(all(node.role == "scalar" for node in constants))
                self.assertTrue(all(node.role == "predicateSetup" for node in psets))
                self.assertTrue(all(node.role == "semantic" for node in pands + hist))
                for half, node in enumerate(hist):
                    self.assertEqual(node.operands[0].type, graph.inputs[half].type)
                    self.assertEqual(node.operands[1], graph.inputs[halves])
                    self.assertEqual(node.operands[2],
                                     pands[0].results[0] if tail else graph.inputs[halves + 1])
                    self.assertEqual(node.operands[3], constants[half].results[0])
                    self.assertEqual(node.operands[3].type, "i32")
                    self.assertEqual(node.results[0].type, graph.inputs[half].type)

                result_cross = rule.results[0].element != rule.sources[0].element
                self.assertEqual(len(bitcasts), halves if result_cross else 0)
                self.assertTrue(all(node.role == "view" for node in bitcasts))
                self.assertEqual(tuple(node.type for node in graph.outputs),
                                 tuple(part for spec in rule.results
                                       for part in self._parts(spec, rule.count)))
                cost = graph.cost()
                self.assertEqual(cost["semantic"], halves + int(tail))
                self.assertEqual(cost["predicateSetup"], 2 if tail else 0)
                self.assertEqual(cost["instructionTotal"], halves + int(tail) + 2 * int(tail))

    def _parts(self, spec, count):
        count = spec.count if isinstance(spec.count, int) else count
        if isinstance(spec, MaskSpec):
            return physical_parts_mask(count, spec.granularity, spec.layout)
        return physical_parts_vreg(count, spec.element, spec.layout, STORAGE_BITS)

    @unittest.skipUnless(os.environ.get("VMIPAT_TEST_OPT"), "physical verifier not requested")
    def test_all_fragments_with_physical_verifier(self):
        output = Path(os.environ["VMIPAT_TEST_OUTPUT"])
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("module {\n" + "".join(
            self.graph_for(rule).mlir_function(rule.pattern)
            for rule in self.rules.values()) + "}\n", encoding="utf-8")
        result = subprocess.run([os.environ["VMIPAT_TEST_OPT"], str(output), "-o", os.devnull],
                                capture_output=True, text=True, timeout=180, check=False)
        self.assertEqual(result.returncode, 0, result.stderr[:12000])


if __name__ == "__main__":
    unittest.main()
