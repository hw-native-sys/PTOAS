# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Structural, cost, dataflow, and canonical-tool checks for division helpers.

These tests exercise the product helper modules through the same ``patterns``
import surface used by the generator.  The ODS schema and the physical verifier
are selected by environment or by ``PATH``; no source-tree build path is
embedded in the test.
"""

import unittest

from vmipat_framework import Graph, ODSOps

from patterns.vdiv_compensated import _special_mask

from vdiv_test_graphs import (
    ALGORITHMS,
    DATAFLOW_DIGESTS,
    LANES,
    MASK_TYPE,
    PREDICATE_OPERATIONS,
    REFERENCE_TOTALS,
    SCHEMAS,
    VECTOR_TYPE,
    build,
    dataflow_digest,
    generate_fragments,
    normalize_graph,
    resolve_tool,
    verify_fragments,
)
from vdiv_test_model import float_to_bits, interpret


SCHEMA_REASON = "VMIPAT_TEST_ODS_JSON or PTO_TEST_OPT must select a real ODS schema"
MASK_ALL = (1 << LANES) - 1
PREDICATE_OPS = ("pto.por", "pto.pand", "pto.pnot")
NUMERIC_COMPARES = ("pto.vcmp", "pto.vcmps")
ZERO_COST_ROLES = (
    "layoutRearrangement", "memorySetup", "interleave", "deinterleave",
    "unpack", "pack", "merge", "memoryRead", "memoryWrite",
)


@unittest.skipUnless(SCHEMAS is not None, SCHEMA_REASON)
class GraphStructureTests(unittest.TestCase):
    def test_roles_and_instruction_totals(self):
        for algorithm in ALGORITHMS:
            for parts in (1, 2, 4):
                for masked in (False, True):
                    with self.subTest(algorithm=algorithm, parts=parts,
                                      masked=masked):
                        graph, lhs, rhs, masks = build(algorithm, parts, masked)
                        cost = graph.cost()
                        predicate_ops = parts * PREDICATE_OPERATIONS[algorithm]
                        predicate_setup = predicate_ops + (0 if masked else parts)
                        instruction_total = parts * (
                            REFERENCE_TOTALS[algorithm] + (0 if masked else 1))
                        semantic = instruction_total - predicate_setup

                        self.assertEqual(cost["instructionTotal"], instruction_total)
                        self.assertEqual(cost["predicateSetup"], predicate_setup)
                        self.assertEqual(cost["semantic"], semantic)
                        self.assertEqual(cost["semantic"] + cost["predicateSetup"],
                                         cost["instructionTotal"])
                        for role in ZERO_COST_ROLES:
                            self.assertEqual(cost[role], 0, role)

                        predicate_nodes = [node for node in graph.nodes
                                           if node.op in PREDICATE_OPS]
                        self.assertEqual(len(predicate_nodes), predicate_ops)
                        self.assertTrue(all(node.role == "predicateSetup"
                                            for node in predicate_nodes))
                        comparisons = [node for node in graph.nodes
                                       if node.op in NUMERIC_COMPARES]
                        self.assertTrue(comparisons)
                        self.assertTrue(all(node.role == "semantic"
                                            for node in comparisons))
                        self.assertEqual(
                            sum(node.op == "pto.pset_b32" for node in graph.nodes),
                            0 if masked else parts)
                        for node in graph.nodes:
                            if node.op == "pto.vbitcast":
                                self.assertEqual(node.role, "view")
                            elif node.op == "pto.constant":
                                self.assertEqual(node.role, "scalar")
                            elif node.op == "pto.pset_b32":
                                self.assertEqual(node.role, "predicateSetup")
                            elif node.op in PREDICATE_OPS:
                                self.assertEqual(node.role, "predicateSetup")
                            else:
                                self.assertEqual(node.role, "semantic")
                        self.assertEqual(len(lhs), parts)
                        self.assertEqual(len(masks), parts)

    def test_intrinsic_seed_is_one_node(self):
        graph, _, _, _ = build("intrinsic", 1, False)
        self.assertEqual([node.op for node in graph.nodes],
                         ["pto.pset_b32", "pto.vdiv"])
        self.assertEqual(graph.cost()["instructionTotal"], 2)
        self.assertNotIn("precisionType", dict(graph.nodes[-1].attrs))
        self.assertFalse(any(node.op.startswith("pto.vmi.")
                             for node in graph.nodes))


@unittest.skipUnless(SCHEMAS is not None, SCHEMA_REASON)
class DataflowPinTests(unittest.TestCase):
    def test_masked_dataflow_matches_pinned_reference(self):
        expected_nodes = {
            "compensated": 38,
            "ieee754_0ulp": 169,
            "ieee754_1ulp": 116,
        }
        for algorithm in ALGORITHMS:
            with self.subTest(algorithm=algorithm):
                graph, _, _, _ = build(algorithm, 1, True)
                normalized = normalize_graph(graph)
                self.assertEqual(len(normalized), expected_nodes[algorithm])
                self.assertEqual(dataflow_digest(graph),
                                 DATAFLOW_DIGESTS[algorithm])


@unittest.skipUnless(SCHEMAS is not None, SCHEMA_REASON)
class SpecialClassificationTests(unittest.TestCase):
    def test_special_mask_splits_finite_inf_nan_zero(self):
        graph = Graph(SCHEMAS, (VECTOR_TYPE, MASK_TYPE))
        pto = ODSOps(graph, SCHEMAS)
        special = _special_mask(pto, graph.inputs[0], graph.inputs[1])
        graph.finish((special,), (MASK_TYPE,))

        cases = (
            (0x3F800000, False),   # 1.0 finite
            (0xBF800000, False),   # -1.0 finite
            (0x7F7FFFFF, False),   # maximum finite
            (0xFF7FFFFF, False),   # minimum finite
            (0x00000001, False),   # smallest subnormal
            (0x3F000000, False),   # 0.5 finite
            (0x7F800000, True),    # +inf
            (0xFF800000, True),    # -inf
            (0x7FC00000, True),    # quiet NaN
            (0x7F800001, True),    # signalling NaN
            (0x00000000, True),    # +0
            (0x80000000, True),    # -0
        )
        values = [bits for bits, _ in cases]
        expected = sum(1 << lane for lane, (_, is_special)
                       in enumerate(cases) if is_special)
        while len(values) < LANES:
            values.append(float_to_bits(1.0))
        self.assertEqual(len(values), LANES)
        actual = interpret(graph, (values, MASK_ALL))[0]
        self.assertEqual(actual, expected)


@unittest.skipUnless(SCHEMAS is not None, SCHEMA_REASON)
class PhysicalFragmentTests(unittest.TestCase):
    def test_all_fragments_verify_with_canonical_tool(self):
        tool = resolve_tool()
        if tool is None:
            self.skipTest("PTO_TEST_OPT or pto-test-opt on PATH is required")
        self.assertEqual(len(generate_fragments()), 18)
        self.assertEqual(verify_fragments(tool), 18)


if __name__ == "__main__":
    unittest.main()
