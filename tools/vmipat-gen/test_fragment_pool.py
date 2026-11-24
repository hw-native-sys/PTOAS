# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Identical physical graphs share storage without merging logical rules."""

import base64
import unittest
import tempfile
import re
from pathlib import Path
import zlib
from dataclasses import replace
from vmipat_gen import binary_record, build_record, render_entry, write_if_changed
import test_histogram


class FragmentPoolTest(unittest.TestCase):
    def test_only_equal_graphs_share_storage(self):
        test_histogram.HistogramGraphTest.setUpClass()
        fixture = test_histogram.HistogramGraphTest()
        rule = next(iter(fixture.rules.values()))
        graph = fixture.graph_for(rule)
        pool = {}
        first = render_entry(rule, graph, pool)
        second = render_entry(replace(rule, pattern="another_logical_rule"), graph, pool)
        self.assertEqual(len(pool), 1)
        self.assertIn("kVMIPATFragment0", first)
        self.assertIn("kVMIPATFragment0", second)
        self.assertIn("another_logical_rule", second)
        different = next(item for item in fixture.rules.values() if item.count != rule.count)
        render_entry(different, fixture.graph_for(different), pool)
        self.assertEqual(len(pool), 2)


    def test_compressed_text_and_cost_roles_preserve_graph(self):
        test_histogram.HistogramGraphTest.setUpClass()
        fixture = test_histogram.HistogramGraphTest()
        rule = next(iter(fixture.rules.values()))
        graph = fixture.graph_for(rule)
        fragments, roles = {}, {}
        entry = render_entry(rule, graph, fragments, roles)
        render_entry(replace(rule, pattern="same_graph"), graph, fragments, roles)
        self.assertEqual(len(fragments), 1)
        self.assertEqual(len(roles), 1)
        text, storage = next(iter(fragments.items()))
        decoded = zlib.decompress(base64.b64decode(storage.encoded, validate=True))
        self.assertEqual(decoded, graph.mlir("shared").encode("utf-8"))
        self.assertEqual(decoded, text.encode("utf-8"))
        self.assertEqual(storage.size, len(decoded))
        self.assertEqual(next(iter(roles)), ",".join(node.role for node in graph.nodes))
        self.assertIn(next(iter(roles.values())), entry)
        self.assertIn(graph.mlir(rule.pattern), render_entry(rule, graph))

    def test_interned_fields_preserve_every_initializer(self):
        test_histogram.HistogramGraphTest.setUpClass()
        fixture = test_histogram.HistogramGraphTest()
        rule = next(iter(fixture.rules.values()))
        graph = fixture.graph_for(rule)
        pool, roles, strings = {}, {}, {}
        original = render_entry(rule, graph, pool, roles)
        compact = render_entry(rule, graph, pool, roles, strings)
        by_symbol = {symbol: f"llvm::StringLiteral({literal})"
                     for literal, symbol in strings.items()}
        restored = re.sub(r"\bs[0-9]+\b", lambda match: by_symbol[match[0]], compact)
        self.assertEqual("".join(original.split()), "".join(restored.split()))
        self.assertNotIn('"' + rule.pattern + '"', strings)

    def test_binary_and_cpp_records_preserve_same_payload(self):
        test_histogram.HistogramGraphTest.setUpClass()
        fixture = test_histogram.HistogramGraphTest()
        rule = next(iter(fixture.rules.values()))
        graph = fixture.graph_for(rule)
        binary = binary_record(build_record(rule, graph), {})
        cpp_pool = {}
        render_entry(rule, graph, cpp_pool)
        storage = next(iter(cpp_pool.values()))
        self.assertEqual(binary.compressedFragment, base64.b64decode(storage.encoded))
        self.assertEqual(binary.fragmentSize, storage.size)
        self.assertEqual(binary.opName, rule.op)
        self.assertEqual(binary.id, rule.pattern)
        self.assertEqual(zlib.decompress(binary.compressedFragment), graph.mlir("shared").encode())

    def test_output_formats_do_not_mutate_candidate(self):
        test_histogram.HistogramGraphTest.setUpClass()
        fixture = test_histogram.HistogramGraphTest()
        rule = next(iter(fixture.rules.values()))
        graph = fixture.graph_for(rule)
        record = build_record(rule, graph)
        binary = binary_record(record, {})
        self.assertEqual(record.fragment, graph.mlir("shared"))
        self.assertEqual(record.compressedFragment, "")
        self.assertEqual(record.fragmentSize, 0)
        # Storage preparation must preserve every matching and cost field.
        restored = binary._replace(fragment=record.fragment,
                                   compressedFragment="", fragmentSize=0)
        self.assertEqual(restored, record)

    def test_equal_output_preserves_timestamp(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "catalog.inc"
            write_if_changed(path, "first")
            timestamp = path.stat().st_mtime_ns
            write_if_changed(path, "first")
            self.assertEqual(path.stat().st_mtime_ns, timestamp)
            write_if_changed(path, "second")
            self.assertEqual(path.read_text(), "second")
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_address_conjunction_survives_cpp_serialization(self):
        test_histogram.HistogramGraphTest.setUpClass()
        fixture = test_histogram.HistogramGraphTest()
        rule = next(iter(fixture.rules.values()))
        graph = fixture.graph_for(rule)
        conditioned = replace(rule, operand_conditions=(
            ("source,mask", "aligned32"),
            ("source,mask", "read_envelope:256:8:32")))
        entry = render_entry(conditioned, graph, {})
        self.assertIn(
            'llvm::StringLiteral("1,2=aligned32;1,2=read_envelope:256:8:32")',
            entry)

    def test_affine_envelopes_preserve_each_row_multiplier(self):
        test_histogram.HistogramGraphTest.setUpClass()
        fixture = test_histogram.HistogramGraphTest()
        rule = next(iter(fixture.rules.values()))
        graph = fixture.graph_for(rule)
        # This tests ODS-name to operand-index serialization, independently of
        # the memory root that supplies the three operands in production.
        conditioned = replace(rule, operand_conditions=tuple(
            ("acc,source,mask", f"read_envelope:256:256:32:{row}")
            for row in range(4)))
        entry = render_entry(conditioned, graph, {})
        descriptor = ";".join(
            f"0,1,2=read_envelope:256:256:32:{row}" for row in range(4))
        self.assertIn(f'llvm::StringLiteral("{descriptor}")', entry)


if __name__ == "__main__":
    unittest.main()
