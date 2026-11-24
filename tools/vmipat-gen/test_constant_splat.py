# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Cheap dense-splat constant candidate: matching identity, graph, and cost."""

import unittest

import vmipat_gen as g
from patterns import constants
from type_expansion import LEGAL_ELEMENT_COUNTS
from vmipat_framework import (DenseSplat, Field, Graph, Mask, N, ODSOps,
                              OpSchema, Registry, VReg)


def _schemas():
    value = Field("value", "attr", False, False)
    pattern = Field("pattern", "attr", False, False)
    result = Field("result", "value", False, False)
    input_ = Field("input", "value", False, False)
    mask = Field("mask", "value", False, False)
    scalar = Field("scalar", "value", False, False)
    src0 = Field("src0", "value", False, False)
    src1 = Field("src1", "value", False, False)
    scalar_out = Field("scalar_out", "value", False, False)
    return {
        "pto.vmi.constant": OpSchema("pto.vmi.constant", (), (value,),
                                     (result,), 0, True),
        "arith.constant": OpSchema("arith.constant", (), (value,), (result,), 0, True),
        "pto.pset_b32": OpSchema("pto.pset_b32", (), (pattern,),
                                 (result,), 0, True),
        "pto.vdup": OpSchema("pto.vdup", (input_, mask),
                             (Field("position", "attr", True, False),),
                             (result,), 0, True),
        "pto.vbitcast": OpSchema("pto.vbitcast", (input_,), (), (result,), 0,
                                 True),
        "pto.vsel": OpSchema("pto.vsel", (src0, src1, mask), (), (result,), 0,
                             True),
        "pto.pnot": OpSchema("pto.pnot", (input_, mask), (), (result,), 0, True),
        "pto.pand": OpSchema("pto.pand", (src0, src1, mask), (), (result,), 0,
                             True),
        "pto.plt_b32": OpSchema("pto.plt_b32", (scalar,), (),
                                (mask, scalar_out), 0, True),
    }


def _registered_rules():
    registry = Registry(LEGAL_ELEMENT_COUNTS)
    constants.register(registry.pattern, VReg, Mask, N, None)
    return registry.rules


def _build_case(schemas, register_case):
    holder = {}
    pto = ODSOps(lambda: holder.get("graph"), schemas)
    registry = Registry({1, 8, 128})
    register_case(registry.pattern, VReg, pto)
    rule = registry.rules[0]
    source_groups = g.physical_source_groups(rule)
    source_parts = tuple(part for group in source_groups for part in group)
    result_parts = tuple(part for spec in rule.results
                         for part in g.physical_part_types(spec, rule.count))
    graph = Graph(schemas, source_parts)
    holder["graph"] = graph
    outputs = rule.emit(graph.inputs, source_groups)
    graph.finish(outputs, result_parts)
    return rule, graph


class ConstantSplatFamilyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = _registered_rules()
        cls.splat_rules = [
            rule for rule in cls.rules
            if rule.op == "pto.vmi.constant" and
            rule.attribute_conditions == (("value", "dense_splat"),)]
        cls.generic_rules = [
            rule for rule in cls.rules
            if rule.op == "pto.vmi.constant" and
            rule.attribute_conditions == (("value", "dense_non_splat"),)]

    def test_splat_family_is_complete_and_unique(self):
        self.assertEqual(len(self.splat_rules),
                         1356)
        ids = [rule.pattern for rule in self.splat_rules]
        self.assertEqual(len(ids), len(set(ids)))
        generic_ids = {rule.pattern for rule in self.generic_rules}
        self.assertFalse(generic_ids & set(ids))
        for rule in self.splat_rules:
            self.assertIn(rule.results[0].element,
                          constants.EXECUTABLE_ELEMENTS)
            self.assertNotIn(rule.results[0].element,
                             constants.BLOCKED_ELEMENT_REASONS)

    def test_blocked_element_types_have_no_production_candidate(self):
        blocked_elements = set(constants.BLOCKED_ELEMENT_REASONS)
        self.assertTrue(all(rule.results[0].element not in blocked_elements
                            for rule in self.splat_rules))
        blocked_generic = {
            rule.results[0].element for rule in self.generic_rules
            if rule.results[0].element in blocked_elements}
        self.assertEqual(blocked_generic, set())

    def test_non_splat_vectors_have_no_candidate(self):
        self.assertEqual(self.generic_rules, [])

    def test_splat_uses_the_typed_predicate(self):
        for rule in self.splat_rules[:16]:
            self.assertEqual(rule.attribute_conditions,
                             (("value", DenseSplat().encode()),))

    def test_128_f32_d2_graph_costs_two_vdup(self):
        schemas = _schemas()
        rule, graph = _build_case(
            schemas,
            lambda pattern, VReg, pto: constants._register_splat_vector(
                pattern, VReg, pto, 128, "f32", 32,
                "deinterleaved = 2", "d2"))
        self.assertEqual(len(g.physical_part_types(rule.results[0], 128)), 2)
        cost = graph.cost()
        self.assertEqual(cost["semantic"], 2)
        # One shared all-active predicate plus the two semantic vdups.  Views
        # are layout-only and carry no instruction cost.
        self.assertEqual(cost["predicateSetup"], 1)
        self.assertEqual(cost["instructionTotal"], 3)
        descriptor = g.render_entry(rule, graph)
        self.assertIn('llvm::StringLiteral("value=dense_splat")', descriptor)

    def test_no_slots_layout_gets_the_cheap_splat_candidate(self):
        schemas = _schemas()
        rule, graph = _build_case(
            schemas,
            lambda pattern, VReg, pto: constants._register_splat_vector(
                pattern, VReg, pto, 8, "f32", 32,
                "num_groups = 8, lane_stride = 2", "g8ls2"))
        self.assertEqual(rule.results[0].layout,
                         "num_groups = 8, lane_stride = 2")
        self.assertEqual(len(g.physical_part_types(rule.results[0], 8)), 1)
        cost = graph.cost()
        # One part: one shared all-active predicate and one vdup.
        self.assertEqual(cost["semantic"], 1)
        self.assertEqual(cost["predicateSetup"], 1)
        self.assertEqual(cost["instructionTotal"], 2)
        self.assertEqual([node.op for node in graph.nodes],
                         ["arith.constant", "pto.pset_b32", "pto.vdup"])


if __name__ == "__main__":
    unittest.main()
