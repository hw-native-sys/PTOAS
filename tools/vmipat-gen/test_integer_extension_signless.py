# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check that signless ExtUI lowers as zero extension, not sign extension."""

import unittest
from contextvars import ContextVar

from arity_contract import physical_parts_vreg
from patterns import integer_extension
from type_expansion import LEGAL_ELEMENT_COUNTS, STORAGE_BITS, physical_type
from vmipat_framework import Field, Graph, N, ODSOps, OpSchema, Registry, VReg
from registration_test_support import REGISTERED_IDS, REGISTERED_ROOTS


def schema(name, operands, attrs=()):
    return OpSchema(name, tuple(Field(operand, "value", False, False)
                                for operand in operands),
                    tuple(Field(attr, "attr", True, False) for attr in attrs),
                    (Field("result", "value", False, False),), 0)


SCHEMAS = {
    name: schema(name, (), ("pattern",))
    for name in ("pto.pset_b8", "pto.pset_b16", "pto.pset_b32")
}
SCHEMAS.update({
    "pto.vcvt": schema("pto.vcvt", ("source", "mask"), ("part",)),
    "pto.vbitcast": schema("pto.vbitcast", ("source",)),
})


class SignlessExtUITest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph_var = ContextVar("signless_extui_test_graph")
        pto = ODSOps(lambda: cls.graph_var.get(), SCHEMAS)
        registry = Registry(LEGAL_ELEMENT_COUNTS)
        integer_extension.register_signless_completion(
            registry.pattern, VReg, N, pto, physical_type)
        cls.rules = {rule.pattern: rule for rule in registry.rules}

    def graph_for(self, pattern):
        rule = self.rules[pattern]
        source_parts = tuple(
            physical_parts_vreg(rule.count, spec.element, spec.layout,
                                STORAGE_BITS) for spec in rule.sources)
        result_parts = tuple(
            part for spec in rule.results
            for part in physical_parts_vreg(rule.count, spec.element,
                                            spec.layout, STORAGE_BITS))
        graph = Graph(SCHEMAS, tuple(part for group in source_parts
                                     for part in group))
        token = self.graph_var.set(graph)
        try:
            outputs = rule.emit(graph.inputs, source_parts)
        finally:
            self.graph_var.reset(token)
        graph.finish(outputs, result_parts)
        return graph

    def test_family_is_exactly_the_signless_slice(self):
        self.assertEqual(len(self.rules), 234)
        for pattern, rule in self.rules.items():
            source = rule.sources[0].element
            target = rule.results[0].element
            self.assertEqual(rule.op, "pto.vmi.extui")
            self.assertFalse(source.startswith("si"), source)
            self.assertFalse(target.startswith("si"), target)
            self.assertFalse(source.startswith("ui") and target.startswith("ui"),
                             (source, target))

    def test_signless_source_is_viewed_as_unsigned(self):
        graph = self.graph_for("extui_i8_to_i16_ls2_c_1")
        self.assertEqual([node.op for node in graph.nodes],
                         ["pto.pset_b8", "pto.vbitcast", "pto.vcvt",
                          "pto.vbitcast"])
        self.assertEqual(graph.nodes[1].results[0].type,
                         "!pto.vreg<256xui8>")
        self.assertEqual(graph.nodes[2].results[0].type,
                         "!pto.vreg<128xui16>")
        self.assertEqual(graph.nodes[3].results[0].type,
                         "!pto.vreg<128xi16>")

    def test_unsigned_source_keeps_its_spelling(self):
        graph = self.graph_for("extui_ui8_to_i16_ls2_c_1")
        self.assertEqual([node.op for node in graph.nodes],
                         ["pto.pset_b8", "pto.vcvt", "pto.vbitcast"])

    def test_group_slot_signless_uses_the_same_contract(self):
        graph = self.graph_for("extui_i8_to_ui16_g8s8ls2_1")
        self.assertEqual([node.op for node in graph.nodes],
                         ["pto.pset_b8", "pto.vbitcast", "pto.vcvt"])
        graph = self.graph_for("extui_ui8_to_i32_g1s1_1")
        self.assertEqual([node.op for node in graph.nodes],
                         ["pto.pset_b8", "pto.vcvt", "pto.vbitcast"])

    def test_ls2_d2_requires_two_logical_elements(self):
        for rule in self.rules.values():
            if rule.sources[0].layout == "contiguous, lane_stride = 2" and rule.results[0].layout == "deinterleaved = 2":
                self.assertGreaterEqual(rule.count, 2)

    def test_every_signless_rule_expands(self):
        for pattern in self.rules:
            with self.subTest(pattern=pattern):
                self.graph_for(pattern)

    def test_every_signless_rule_is_default(self):
        self.assertEqual(set(self.rules) - REGISTERED_IDS, set())

    def test_every_extension_rule_is_default(self):
        # Retirement of extsi/extui requires the *whole* registered extension
        # domain, not just the signless slice, to be default-gated.
        pto = ODSOps(lambda: self.graph_var.get(), SCHEMAS)
        registry = Registry(LEGAL_ELEMENT_COUNTS)
        integer_extension.register(registry.pattern, VReg, N, pto, physical_type)
        self.assertEqual({rule.pattern for rule in registry.rules if rule.op not in REGISTERED_ROOTS}
                         - REGISTERED_IDS, set())


if __name__ == "__main__":
    unittest.main()
