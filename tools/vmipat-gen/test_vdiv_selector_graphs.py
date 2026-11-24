# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Registered lowering, derived-cost, zero-mode, and physical-graph tests.

The graph is emitted by the same generator path used to build the catalog.
Fragments are verified with the selected ``pto-test-opt``; this is physical
graph acceptance, not end-to-end device execution.
"""

import tempfile
import unittest
from unittest import mock

import vmipat_gen as generator
from patterns import binary

from vdiv_test_graphs import LANES, SCHEMAS, resolve_tool
from vdiv_test_model import float_to_bits, interpret

from vdiv_selector_test_support import (
    NAN,
    POSITIVE_MAX,
    SOFTWARE_SELECTORS,
    SOFTWARE_TOTALS,
    ZERO_COST_DIMENSIONS,
    emit_graph,
    load_rules,
    select_rule,
    verify_with_tool,
)


SCHEMA_REASON = "VMIPAT_TEST_ODS_JSON or PTO_TEST_OPT must select a real ODS schema"


@unittest.skipUnless(SCHEMAS is not None, SCHEMA_REASON)
class SelectorGraphTests(unittest.TestCase):
    """Registered lowering bodies, derived costs, and physical verification."""

    @classmethod
    def setUpClass(cls):
        cls.schemas = SCHEMAS
        cls.rules = load_rules(SCHEMAS)

    def emit(self, selector, **options):
        rule = select_rule(self.rules, selector, **options)
        graph, groups = emit_graph(rule, self.schemas)
        return rule, graph, groups

    def test_catalog_descriptor_carries_selector_and_derived_cost(self):
        for selector in SOFTWARE_SELECTORS:
            with self.subTest(selector=selector):
                rule, graph, _ = self.emit(selector)
                entry = generator.render_entry(rule, graph)
                condition = (f"precisionType=enum_equals:div_precision:"
                             f"{selector}:intrinsic")
                self.assertIn(condition, entry)
                cost = graph.cost()
                self.assertIn(f"\n        {cost['instructionTotal']},", entry)
                self.assertIn(f"\n        {cost['semantic']},", entry)

    def test_intrinsic_graph_is_one_native_divide(self):
        rule, graph, _ = self.emit("intrinsic", masked=False)
        self.assertEqual([node.op for node in graph.nodes],
                         ["pto.pset_b32", "pto.vdiv"])
        self.assertEqual(dict(graph.nodes[-1].attrs), {})
        self.assertEqual(graph.cost()["instructionTotal"], 2)
        self.assertNotIn("precisionType", graph.mlir(rule.pattern))

    def test_explicit_native_selector_propagates_in_one_node(self):
        rule = select_rule(self.rules, "precision_1ulp_ftz_true")
        graph, _ = emit_graph(rule, self.schemas)
        self.assertEqual([node.op for node in graph.nodes], ["pto.vdiv"])
        attributes = dict(graph.nodes[0].attrs)
        self.assertEqual(attributes["precisionType"].text,
                         "#pto<div_precision precision_1ulp_ftz_true>")

    def test_f16_diff_compensation_stays_native(self):
        rule = select_rule(self.rules, "diff_compensation", element="f16",
                           masked=False)
        graph, _ = emit_graph(rule, self.schemas)
        self.assertEqual([node.op for node in graph.nodes],
                         ["pto.pset_b16", "pto.vdiv"])
        attributes = dict(graph.nodes[-1].attrs)
        self.assertEqual(attributes["precisionType"].text,
                         "#pto<div_precision diff_compensation>")
        self.assertEqual(graph.cost()["instructionTotal"], 2)

    def test_software_graphs_expand_the_physical_helper(self):
        for selector in SOFTWARE_SELECTORS:
            with self.subTest(selector=selector):
                rule, graph, _ = self.emit(selector)
                text = graph.mlir(rule.pattern)
                self.assertNotIn("precisionType", text)
                self.assertFalse(any(node.op.startswith("pto.vmi.")
                                     for node in graph.nodes))
                divides = [node for node in graph.nodes if node.op == "pto.vdiv"]
                self.assertEqual(len(divides), 1)
                self.assertEqual(dict(divides[0].attrs), {})
                self.assertGreater(len(graph.nodes), 2)

    def test_unmasked_software_uses_all_active_predicate(self):
        for selector in SOFTWARE_SELECTORS:
            with self.subTest(selector=selector):
                rule, graph, groups = self.emit(selector, masked=False)
                self.assertEqual(len(groups), 2)
                predicates = [node for node in graph.nodes
                              if node.op == "pto.pset_b32"]
                self.assertEqual(len(predicates), 1)
                self.assertEqual(predicates[0].role, "predicateSetup")
                self.assertEqual(graph.cost()["instructionTotal"],
                                 SOFTWARE_TOTALS[selector] + 1)
                self.assertNotIn("precisionType", graph.mlir(rule.pattern))

    def test_registration_calls_the_contracted_helper(self):
        cases = (
            ("diff_compensation", "compensated", None),
            ("precision_0ulp_ftz_true", "compensated", None),
            ("precision_0ulp_ftz_false", "ieee754", True),
            ("precision_1ulp_ftz_false", "ieee754", False),
        )
        for selector, helper, ulp0 in cases:
            with self.subTest(selector=selector):
                rule = select_rule(self.rules, selector)
                parts = len(generator.physical_source_groups(rule)[0])
                with mock.patch.object(
                        binary, "compensated_divide",
                        wraps=binary.compensated_divide) as compensated, \
                     mock.patch.object(
                        binary, "ieee754_divide",
                        wraps=binary.ieee754_divide) as ieee:
                    emit_graph(rule, self.schemas)
                if helper == "compensated":
                    self.assertEqual(compensated.call_count, parts)
                    ieee.assert_not_called()
                    continue
                self.assertEqual(ieee.call_count, parts)
                compensated.assert_not_called()
                for call in ieee.call_args_list:
                    self.assertEqual(call.kwargs["ulp0"], ulp0)

    def test_costs_are_derived_from_the_emitted_graph(self):
        for selector, helper_total in SOFTWARE_TOTALS.items():
            expected = helper_total + 3
            with self.subTest(selector=selector):
                _, graph, _ = self.emit(selector)
                cost = graph.cost()
                self.assertEqual(cost["instructionTotal"], expected)
                self.assertEqual(cost["semantic"] + cost["predicateSetup"],
                                 expected)
                self.assertGreater(cost["semantic"], 1)
                for dimension in ZERO_COST_DIMENSIONS:
                    self.assertEqual(cost[dimension], 0, dimension)
                _, doubled, _ = self.emit(selector, count=128)
                self.assertEqual(doubled.cost()["instructionTotal"],
                                 expected * 2)

    def test_masked_wrapper_selects_zero_with_original_mask(self):
        for selector in SOFTWARE_SELECTORS:
            with self.subTest(selector=selector):
                _, graph, _ = self.emit(selector)
                predicate = graph.nodes[0]
                self.assertEqual(predicate.op, "pto.pset_b32")
                self.assertIn("PAT_ALL", str(dict(predicate.attrs)))
                zero, broadcast, select = graph.nodes[-3:]
                self.assertEqual(zero.op, "pto.constant")
                self.assertEqual(dict(zero.attrs)["value"].text, "0.0 : f32")
                self.assertEqual(broadcast.op, "pto.vdup")
                self.assertEqual(broadcast.operands,
                                 (zero.results[0], predicate.results[0]))
                self.assertEqual(select.op, "pto.vsel")
                self.assertEqual(select.operands[1], broadcast.results[0])
                self.assertEqual(select.operands[2], graph.inputs[-1])

    def test_masked_zero_mode_on_registered_graph(self):
        for selector in SOFTWARE_SELECTORS:
            with self.subTest(selector=selector, mode="empty"):
                _, graph, _ = self.emit(selector)
                inputs = ([NAN] * LANES, [POSITIVE_MAX] * LANES, 0)
                self.assertEqual(interpret(graph, inputs)[0], [0] * LANES)
            with self.subTest(selector=selector, mode="holey"):
                mask = 0x00FF00FF00FF00FF
                lhs = [float_to_bits(1.0)] * LANES
                rhs = [float_to_bits(3.0)] * LANES
                for lane in range(LANES):
                    if not (mask >> lane) & 1:
                        lhs[lane] = NAN
                        rhs[lane] = POSITIVE_MAX
                actual = interpret(graph, (lhs, rhs, mask))[0]
                for lane in range(LANES):
                    if not (mask >> lane) & 1:
                        self.assertEqual(actual[lane], 0,
                                         f"inactive lane {lane} is not zero")

    def test_representative_layouts_verify_with_canonical_tool(self):
        tool = resolve_tool()
        if tool is None:
            self.skipTest("PTO_TEST_OPT or pto-test-opt on PATH is required")
        shapes = (
            ("contiguous", 64, True, 1),
            ("deinterleaved = 2, lane_stride = 4", 2, True, 2),
            ("block_deinterleaved = 4", 64, True, 4),
            ("num_groups = 4, slots = 8", 4, True, 1),
            ("num_groups = 4", 4, False, 1),
        )
        with tempfile.TemporaryDirectory(prefix="vdiv-selectors-") as directory:
            for selector in SOFTWARE_SELECTORS:
                for layout, count, masked, parts in shapes:
                    with self.subTest(selector=selector, layout=layout,
                                      count=count, masked=masked):
                        rule = select_rule(self.rules, selector, layout=layout,
                                           count=count, masked=masked)
                        graph, groups = emit_graph(rule, self.schemas)
                        self.assertEqual(len(groups[0]), parts)
                        verify_with_tool(tool, graph, rule.pattern, directory)


if __name__ == "__main__":
    unittest.main()
