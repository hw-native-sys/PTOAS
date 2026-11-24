# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License"). Please refer to the License for details.
# You may not use this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON AN "AS IS"
# BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
# NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of the
# software repository for the full text of the License.

"""Cost-role and descriptor checks for retained memory and reduction graphs."""

import os
import unittest
from pathlib import Path

ODS_JSON = os.environ.get("VMIPAT_TEST_ODS_JSON")

import vmipat_gen as generator  # noqa: E402
from patterns import (  # noqa: E402
    group_broadcast, group_broadcast_load, group_broadcast_load_e2b, group_slot_load,
    indexed_memory, group_store, group_store_exact, reductions,
)
from type_expansion import LEGAL_ELEMENT_COUNTS, physical_type  # noqa: E402
from vmipat_framework import (  # noqa: E402
    LAYOUT_REARRANGEMENT_ROLE, MERGE_ROLE, Mask, N, Node, ODSOps, Registry,
    Scalar, VReg, load_schemas,
)


def _build(rule, schemas):
    groups = generator.physical_source_groups(rule)
    flat = tuple(part for group in groups for part in group)
    results = tuple(part for spec in rule.results
                    for part in generator.physical_part_types(spec, rule.count))
    graph = generator.Graph(schemas, flat)
    token = generator.active_graph.set(graph)
    try:
        outputs = rule.emit(graph.inputs, groups)
    finally:
        generator.active_graph.reset(token)
    graph.finish(outputs, results)
    generator.validate_root(rule, schemas, graph, groups)
    return graph


@unittest.skipUnless(ODS_JSON, "VMIPAT_TEST_ODS_JSON is required for ODS-backed graphs")
class MemoryCostRoleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schemas = load_schemas(Path(ODS_JSON))

    def test_single_source_broadcast_uses_lowest_lane(self):
        registry = Registry(LEGAL_ELEMENT_COUNTS)
        pto = ODSOps(lambda: generator.active_graph.get(), self.schemas)
        group_broadcast.register(registry.pattern, VReg, N, pto)
        checked = 0
        for rule in registry.rules:
            if dict(rule.attributes)["num_groups"] != 1:
                continue
            graph = _build(rule, self.schemas)
            with self.subTest(rule=rule.pattern):
                self.assertFalse(any(node.op in ("pto.vselr", "pto.vci")
                                     for node in graph.nodes))
                self.assertTrue(any(node.op == "pto.vdup" for node in graph.nodes))
            checked += 1
        self.assertGreater(checked, 0)

    def test_broadcast_load_packet_merges_match_group_windows(self):
        registry = Registry(LEGAL_ELEMENT_COUNTS)
        pto = ODSOps(lambda: generator.active_graph.get(), self.schemas)
        group_broadcast_load.register(
            registry.pattern, VReg, Scalar, N, pto, physical_type)
        checked = 0
        for rule in registry.rules:
            graph = _build(rule, self.schemas)
            groups = dict(rule.attributes)["num_groups"]
            bits = generator.STORAGE_BITS[rule.results[0].element]
            windows = reductions.source_windows(
                rule.count, bits, rule.results[0].layout)
            expected = sum(len({logical // (rule.count // groups)
                                for logical, _ in window}) - 1
                           for window in windows)
            # Mainline charges Merge only for direct per-group BRC assembly.
            # The group-slot fallback, including vselr, is semantic in mainline.
            fallback = any(node.op in ("pto.vselr", "pto.vdup") for node in graph.nodes)
            self.assertEqual(graph.cost()["merge"], 0 if fallback else expected, rule.pattern)
            for node in graph.nodes:
                if node.op == "pto.vselr":
                    self.assertEqual(node.role, "semantic", rule.pattern)
                if node.op == "pto.vsel":
                    self.assertEqual(node.role, "semantic" if fallback else "merge", rule.pattern)
            checked += 1
        self.assertGreater(checked, 0)

    def test_exact_store_charges_lane_routing_but_not_memory(self):
        registry = Registry(LEGAL_ELEMENT_COUNTS)
        pto = ODSOps(lambda: generator.active_graph.get(), self.schemas)
        signature = group_store_exact.Signature(64, "f16", "contiguous, lane_stride = 2", 4, False)
        group_store_exact._register_case(
            registry.pattern, VReg, Scalar, N, pto, physical_type, signature)
        graph = _build(registry.rules[0], self.schemas)
        cost = graph.cost()
        self.assertEqual(cost["memoryWrite"], 64)
        self.assertEqual(cost["layoutRearrangement"], 126)
        self.assertEqual(cost["semantic"], 0)

    def test_retired_short_row_stream_is_not_registered(self):
        registry = Registry(LEGAL_ELEMENT_COUNTS)
        pto = ODSOps(lambda: generator.active_graph.get(), self.schemas)
        group_store.register(registry.pattern, VReg, Scalar, N, pto, physical_type)
        # Mainline uses the one-block vsstb contract, not an arbitrary-stride
        # short-row stream. Do not keep role tests that require its return.
        self.assertFalse(any("_rows_stream_" in rule.pattern
                             for rule in registry.rules))

    def test_grouped_read_sources_match_native_pointer_contract(self):
        for family in (group_slot_load, group_broadcast_load, group_broadcast_load_e2b):
            registry = Registry(LEGAL_ELEMENT_COUNTS)
            family.register(registry.pattern, VReg, Scalar, N, None, physical_type)
            self.assertTrue(registry.rules)
            for rule in registry.rules:
                source = rule.sources[0]
                self.assertEqual(source, Scalar[source.type], rule.pattern)
                self.assertTrue(source.type.startswith("!pto.ptr<"), rule.pattern)

    def test_runtime_expand_matches_native_domain(self):
        registry = Registry(LEGAL_ELEMENT_COUNTS)
        pto = ODSOps(lambda: generator.active_graph.get(), self.schemas)
        indexed_memory.register(registry.pattern, VReg, Mask, Scalar, N, pto, physical_type)
        rules = [rule for rule in registry.rules if rule.op == "pto.vmi.expand_load"]
        self.assertEqual(len(rules), 30)
        self.assertEqual({(rule.count, rule.results[0].element, rule.sources[1].type)
                          for rule in rules},
                         {(64, element, offset)
                          for element in ("i32", "si32", "ui32", "f32", "tf32")
                          for offset in ("index", "i32", "i64")})
        for rule in rules:
            self.assertEqual(rule.sources[0], Scalar[rule.sources[0].type])
            graph = _build(rule, self.schemas)
            self.assertEqual([node.op for node in graph.nodes].count("pto.vgather2_bc"), 1)

    def test_production_expand_has_no_noncontiguous_rows(self):
        # Check every registration module, not only indexed_memory.
        rules = generator.register_rules(self.schemas)
        expand = [rule for rule in rules if rule.op == "pto.vmi.expand_load"]
        self.assertTrue(expand)
        for rule in expand:
            for spec in (*rule.sources, *rule.results):
                if isinstance(spec, (VReg, Mask)):
                    self.assertEqual(spec.layout, "contiguous", rule.pattern)

    def test_slot_load_charges_assembly(self):
        registry = Registry(LEGAL_ELEMENT_COUNTS)
        pto = ODSOps(lambda: generator.active_graph.get(), self.schemas)
        group_slot_load.register(registry.pattern, VReg, Scalar, N, pto, physical_type)
        rule = next(rule for rule in registry.rules if rule.pattern == "gslot_f16_g8s0l1_8")
        cost = _build(rule, self.schemas).cost()
        self.assertEqual(cost["memoryRead"], 8)
        self.assertEqual(cost["merge"], 7)
        # Range-mask construction is separate from payload assembly.

    def test_slot_block_stride_matches_native_carrier_domain(self):
        # Native baseline accepts all 171 pointer signatures with carrier<=32.
        # Verify the whole family, including signed/custom element views.
        from collections import Counter
        from arity_contract import parse_layout

        registry = Registry(LEGAL_ELEMENT_COUNTS)
        pto = ODSOps(lambda: generator.active_graph.get(), self.schemas)
        group_slot_load.register(registry.pattern, VReg, Scalar, N, pto, physical_type)
        pointer_cases = Counter()
        for rule in registry.rules:
            result = rule.results[0]
            _, _, stride, slots = parse_layout(result.layout)
            bits = generator.STORAGE_BITS[result.element]
            if slots == 8 and rule.count > 1:
                self.assertLessEqual(bits * stride, 32, rule.pattern)
            if "_block" not in rule.pattern:
                continue
            graph = _build(rule, self.schemas)
            ops = Counter(node.op for node in graph.nodes)
            self.assertEqual(ops["pto.vsldb"], 1, rule.pattern)
            self.assertEqual(ops["pto.vzunpack"], {1: 0, 2: 1, 4: 2}[stride],
                             rule.pattern)
            self.assertEqual(graph.cost()["memoryRead"], 1, rule.pattern)
            for node in graph.nodes:
                if node.op == "pto.vzunpack":
                    self.assertEqual(node.role, "unpack", rule.pattern)
            if "_memref" not in rule.pattern:
                pointer_cases[(bits, stride, rule.sources[1].type)] += 1
        self.assertEqual(pointer_cases, {
            (bits, stride, offset): count
            for (bits, stride), count in {
                (8, 1): 39, (8, 2): 39, (8, 4): 39,
                (16, 1): 18, (16, 2): 18, (32, 1): 18,
            }.items()
            for offset in ("index", "i32", "i64")
        })

    def test_reduction_charges_compute_and_packet_assembly(self):
        pto = ODSOps(lambda: generator.active_graph.get(), self.schemas)
        costs = []
        graphs = []
        for slots in (1, 8):
            registry = Registry(LEGAL_ELEMENT_COUNTS)
            reductions._register_group(
                registry.pattern, VReg, Mask, pto, reductions.FAMILIES[2],
                "f32", 32, 64, "contiguous", "c", 8, slots, 1)
            graph = _build(registry.rules[0], self.schemas)
            graphs.append(graph)
            costs.append(graph.cost())
        for graph in graphs:
            rows = [node for node in graph.nodes if node.op == "pto.vcmax"]
            self.assertEqual(len(rows), 8)
            self.assertTrue(all(node.role == "compute" for node in rows))
        self.assertEqual(costs[0]["compute"], 8)
        self.assertEqual(costs[0]["layoutRearrangement"], 0)
        self.assertEqual(costs[0]["merge"], 0)
        self.assertEqual(costs[1]["compute"], 22)
        self.assertEqual(costs[1]["layoutRearrangement"], 0)
        self.assertEqual(costs[1]["merge"], 0)

    def test_explicit_layout_and_merge_roles_are_priced(self):
        graph = generator.Graph(self.schemas, [])
        graph.nodes.append(Node("pto.vselr", (), (), (),
                                LAYOUT_REARRANGEMENT_ROLE))
        graph.nodes.append(Node("pto.vsel", (), (), (), MERGE_ROLE))
        cost = graph.cost()
        self.assertEqual(cost["instructionTotal"], 2)
        self.assertEqual(cost["layoutRearrangement"], 1)
        self.assertEqual(cost["merge"], 1)
        self.assertEqual(cost["semantic"], 0)

    def test_rendered_descriptor_carries_the_explicit_role_sequence(self):
        registry = Registry(LEGAL_ELEMENT_COUNTS)
        pto = ODSOps(lambda: generator.active_graph.get(), self.schemas)
        group_slot_load.register(registry.pattern, VReg, Scalar, N, pto, physical_type)
        rule = next(rule for rule in registry.rules if rule.pattern == "gslot_f16_g8s0l1_8")
        graph = _build(rule, self.schemas)
        roles = ",".join(node.role for node in graph.nodes)
        entry = generator.render_entry(rule, graph)
        self.assertIn(f'"{roles}"', entry)
        self.assertIn("predicateSetup", roles)
        self.assertIn(MERGE_ROLE, roles)


if __name__ == "__main__":
    unittest.main()
