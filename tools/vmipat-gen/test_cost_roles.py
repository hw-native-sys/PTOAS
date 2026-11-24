# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Focused tests for explicit layout cost roles.

The expected gather/pack/interleave numbers are the independent fixtures from
``tools/pto-test-opt/pto-vmi-data-cost-test.cpp``.  Replaying them in Python
shows that replacing the root-name classifier with explicit roles preserves the
native classification exactly.
"""

import os
import unittest
from pathlib import Path

ODS_JSON = os.environ.get("VMIPAT_TEST_ODS_JSON")

from vmipat_framework import (  # noqa: E402
    Graph, Mask, N, Node, ODSOps, Registry, Scalar, VReg, load_schemas,
)
from type_expansion import LEGAL_ELEMENT_COUNTS, physical_type  # noqa: E402
from patterns import ensure_layout, ensure_masks, indexed_memory, binary  # noqa: E402
import vmipat_gen  # noqa: E402


def _total(cost):
    """Replay PhysicalGraph::getCost's rearrangement total."""
    return cost["instructionTotal"] - (
        cost["semantic"] + cost["predicateSetup"] + cost["memoryRead"] +
        cost["memoryWrite"] + cost["memorySetup"])


def _build(rule, schemas):
    groups = tuple(vmipat_gen.physical_part_types(spec, rule.count)
                   for spec in rule.sources)
    parts = tuple(part for spec in rule.results
                  for part in vmipat_gen.physical_part_types(spec, rule.count))
    graph = Graph(schemas, tuple(part for group in groups for part in group))
    token = vmipat_gen.active_graph.set(graph)
    try:
        outputs = rule.emit(graph.inputs, groups)
    finally:
        vmipat_gen.active_graph.reset(token)
    graph.finish(outputs, parts)
    return graph


@unittest.skipUnless(ODS_JSON, "VMIPAT_TEST_ODS_JSON is required for ODS-backed graphs")
class CostRoleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schemas = load_schemas(Path(ODS_JSON))
        pto = ODSOps(lambda: vmipat_gen.active_graph.get(), cls.schemas)
        cls.ensure = Registry(LEGAL_ELEMENT_COUNTS)
        ensure_layout.register(cls.ensure.pattern, VReg, N, pto)
        cls.indexed = Registry(LEGAL_ELEMENT_COUNTS)
        indexed_memory.register(cls.indexed.pattern, VReg, Mask, Scalar, N, pto,
                                physical_type)
        cls.ensure_rules = {rule.pattern: rule for rule in cls.ensure.rules}
        cls.indexed_rules = {rule.pattern: rule for rule in cls.indexed.rules}

    def test_integer_dense_unpack_is_not_a_default_candidate(self):
        from patterns import integer_extension

        registry = Registry(LEGAL_ELEMENT_COUNTS)
        pto = ODSOps(lambda: vmipat_gen.active_graph.get(), self.schemas)
        integer_extension.register(registry.pattern, VReg, N, pto, physical_type)
        for rule in registry.rules:
            self.assertNotIn("c_c_unpack", rule.pattern)
            if rule.op not in ("pto.vmi.extsi", "pto.vmi.extui"):
                continue
            self.assertFalse(rule.sources[0].layout == "contiguous" and
                             rule.results[0].layout == "contiguous", rule.pattern)

    def test_block_mask_mainline_compute_count(self):
        for factor in (2, 4):
            for to_block in (False, True):
                graph = Graph(self.schemas, ("!pto.mask<b32>",) * factor)
                pto = ODSOps(lambda: vmipat_gen.active_graph.get(), self.schemas)
                token = vmipat_gen.active_graph.set(graph)
                try:
                    outputs = ensure_masks._block_mask_parts(
                        graph.inputs, ("!pto.mask<b32>",) * factor, factor, to_block, pto)
                finally:
                    vmipat_gen.active_graph.reset(token)
                graph.finish(outputs, ("!pto.mask<b32>",) * factor)
                # Independent count from mainline getBlockMaskPermutationActions.
                expected = 2 + factor + factor * (10 + 3 * factor)
                expected += factor - 1 if to_block else 0
                self.assertEqual(graph.cost()["compute"], expected)
                self.assertEqual(graph.cost()["merge"], 0)

    def test_software_divide_charges_one_action_per_extra_carrier(self):
        registry = Registry(LEGAL_ELEMENT_COUNTS)
        pto = ODSOps(lambda: vmipat_gen.active_graph.get(), self.schemas)
        binary._register_vdiv_compensated_unmasked(
            registry.pattern, VReg, N, pto, "f32", 32,
            "contiguous, lane_stride = 2", (128,), selector="diff_compensation")
        graph = _build(registry.rules[0], self.schemas)
        self.assertEqual(graph.cost()["compute"], 2)

    def test_graph_cost_counts_explicit_layout_role(self):
        graph = Graph(self.schemas, [])
        graph.nodes.append(Node("pto.vadd", (), (), (),
                                "layoutRearrangement"))
        cost = graph.cost()
        self.assertEqual(cost["instructionTotal"], 1)
        self.assertEqual(cost["layoutRearrangement"], 1)
        self.assertEqual(cost["semantic"], 0)

    def test_graph_cost_rejects_unknown_role(self):
        graph = Graph(self.schemas, [])
        graph.nodes.append(Node("pto.vadd", (), (), (), "notACostRole"))
        with self.assertRaises(ValueError):
            graph.cost()

    def test_removed_gather_candidate_stays_absent(self):
        self.assertNotIn(
            "ensure_layout_gather_f32_contiguous_to_block_deinterleaved_2_128",
            self.ensure_rules)

    def test_native_pack_cost_fixture(self):
        # pto-vmi-data-cost-test.cpp: 128xi16 lane_stride=2 -> contiguous.
        rule = self.ensure_rules[
            "ensure_layout_pack_i16_contiguous_lane_stride_2_to_contiguous_128"]
        cost = _build(rule, self.schemas).cost()
        self.assertEqual(cost["instructionTotal"], 4)
        self.assertEqual(cost["pack"], 2)
        self.assertEqual(cost["merge"], 1)
        self.assertEqual(cost["predicateSetup"], 1)
        self.assertEqual(cost["semantic"], 0)
        self.assertEqual(_total(cost), 3)

    def test_native_interleave_cost_fixture(self):
        # pto-vmi-data-cost-test.cpp: 128xf32 contiguous -> deinterleaved=2.
        rule = self.ensure_rules[
            "ensure_layout_interleave_f32_d1_to_d2_128"]
        cost = _build(rule, self.schemas).cost()
        self.assertEqual(cost["instructionTotal"], 1)
        self.assertEqual(cost["deinterleave"], 1)
        self.assertEqual(cost["semantic"], 0)
        self.assertEqual(_total(cost), 1)

    def test_native_identity_cost_fixture(self):
        rule = self.ensure_rules[
            "ensure_layout_alias_f32_contiguous_to_contiguous_128"]
        cost = _build(rule, self.schemas).cost()
        self.assertEqual(cost["instructionTotal"], 0)
        self.assertEqual(_total(cost), 0)

    def test_indexed_memory_uses_only_native_contiguous_layouts(self):
        for rule in self.indexed_rules.values():
            if rule.op not in ("pto.vmi.gather", "pto.vmi.scatter"):
                continue
            for spec in (*rule.sources, *rule.results):
                if hasattr(spec, "layout"):
                    self.assertEqual(spec.layout, "contiguous", rule.pattern)


if __name__ == "__main__":
    unittest.main()
