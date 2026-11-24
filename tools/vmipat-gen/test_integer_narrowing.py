# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check integer narrowing graphs before selecting them for default lowering."""

import unittest
from contextvars import ContextVar

from arity_contract import physical_parts_vreg
from patterns import integer_narrowing
from type_expansion import LEGAL_ELEMENT_COUNTS, STORAGE_BITS, physical_type
from vmipat_framework import Field, Graph, N, ODSOps, OpSchema, Registry, VReg
from registration_test_support import REGISTERED_IDS


def schema(name, operands, attrs=()):
    return OpSchema(name, tuple(Field(operand, "value", False, False) for operand in operands),
                    tuple(Field(attr, "attr", True, False) for attr in attrs),
                    (Field("result", "value", False, False),), 0)


SCHEMAS = {
    name: schema(name, (), ("pattern",)) for name in ("pto.pset_b8", "pto.pset_b16", "pto.pset_b32")
}
SCHEMAS.update({
    "pto.vcvt": schema("pto.vcvt", ("source", "mask"), ("part", "sat", "rnd")),
    "pto.vor": schema("pto.vor", ("lhs", "rhs", "mask")),
    "pto.vbitcast": schema("pto.vbitcast", ("source",)),
    "pto.vmins": schema("pto.vmins", ("input", "scalar", "mask")),
    "pto.vmaxs": schema("pto.vmaxs", ("input", "scalar", "mask")),
    "pto.constant": OpSchema("pto.constant", (),
                             (Field("value", "attr", False, False),),
                             (Field("result", "value", False, False),), 0),
})


class IntegerNarrowingGraphTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph_var = ContextVar("integer_narrowing_test_graph")
        pto = ODSOps(lambda: cls.graph_var.get(), SCHEMAS)
        registry = Registry(LEGAL_ELEMENT_COUNTS)
        integer_narrowing.register(registry.pattern, VReg, N, pto, physical_type)
        cls.rules = {rule.pattern: rule for rule in registry.rules}

    def graph_for(self, pattern):
        rule = self.rules[pattern]
        source_parts = tuple(physical_parts_vreg(rule.count, spec.element, spec.layout, STORAGE_BITS)
                             for spec in rule.sources)
        result_parts = tuple(part for spec in rule.results for part in
                             physical_parts_vreg(rule.count, spec.element, spec.layout, STORAGE_BITS))
        graph = Graph(SCHEMAS, tuple(part for group in source_parts for part in group))
        token = self.graph_var.set(graph)
        try:
            outputs = rule.emit(graph.inputs, source_parts)
        finally:
            self.graph_var.reset(token)
        graph.finish(outputs, result_parts)
        return graph

    def test_dense_sat_and_nosat(self):
        sat = self.graph_for("trunci_ui32_to_ui16_c_ls2_sat_256")
        self.assertEqual([node.op for node in sat.nodes],
                         ["pto.pset_b32"] + ["pto.vcvt"] * 4)
        self.assertEqual(dict(sat.nodes[1].attrs), {"part": "EVEN", "sat": "SAT"})
        nosat = self.graph_for("trunci_ui32_to_ui16_c_ls2_nosat_256")
        self.assertEqual([node.op for node in nosat.nodes], ["pto.vbitcast"] * 4)

    def test_split_merges_and_order(self):
        graph = self.graph_for("trunci_ui32_to_ui16_d2_c_sat_256")
        self.assertEqual([node.op for node in graph.nodes],
                         ["pto.pset_b32", "pto.pset_b16"] +
                         ["pto.vcvt", "pto.vcvt", "pto.vor"] * 2)
        self.assertEqual([dict(node.attrs)["part"] for node in graph.nodes if node.op == "pto.vcvt"],
                         ["EVEN", "ODD", "EVEN", "ODD"])
        self.assertEqual([node.operands[0].name for node in graph.nodes if node.op == "pto.vcvt"],
                         ["%arg0", "%arg2", "%arg1", "%arg3"])

    def test_other_factor_layouts(self):
        d4_d2 = self.graph_for("trunci_ui32_to_ui16_d4_d2_sat_256")
        self.assertEqual([node.operands[0].name for node in d4_d2.nodes if node.op == "pto.vcvt"],
                         ["%arg0", "%arg2", "%arg1", "%arg3"])
        d2_ls2 = self.graph_for("trunci_ui32_to_ui8_d2_ls2_sat_128")
        self.assertEqual([dict(node.attrs)["part"] for node in d2_ls2.nodes if node.op == "pto.vcvt"],
                         ["P0", "P2"])
        self.assertEqual(d2_ls2.cost()["merge"], 1)

    def test_signed_alias_and_boundaries(self):
        graph = self.graph_for("trunci_si32_to_si8_d4_c_nosat_256")
        self.assertEqual([node.op for node in graph.nodes],
                         ["pto.vbitcast"] * 4 + ["pto.pset_b32", "pto.pset_b8"] +
                         ["pto.vcvt"] * 4 + ["pto.vor"] * 3 + ["pto.vbitcast"])
        # SAT no longer aliases through the unsigned byte clamp: it clamps the
        # signed source width first, then moves the exact two's-complement byte.
        self.assertNotIn("trunci_si32_to_si8_d4_c_sat_256", self.rules)
        self.assertNotIn("trunci_ui32_to_ui16_d2_c_sat_1", self.rules)
        self.assertIn("trunci_ui16_to_ui8_c_ls2_nosat_1", self.rules)

    def test_signed_saturation_routes(self):
        wide = self.graph_for("trunci_si32_to_si16_g8s8_ls1_ls2_sat_8")
        self.assertEqual([node.op for node in wide.nodes], ["pto.pset_b32", "pto.vcvt"])
        self.assertEqual(dict(wide.nodes[1].attrs), {"part": "EVEN", "sat": "SAT"})

    def test_signed_byte_sat_is_outside_mainline_domain(self):
        for rule in self.rules.values():
            with self.subTest(pattern=rule.pattern):
                if rule.results[0].element in ("si8", "i8"):
                    self.assertEqual(dict(rule.attributes)["saturate"], "NOSAT")
        self.assertIn("trunci_si32_to_si8_c_ls4_nosat_256", self.rules)
        self.assertIn("trunci_si16_to_si8_d2_c_nosat_64", self.rules)

    def test_group_nosat_low_byte_carrier(self):
        slots8 = self.graph_for("trunci_si32_to_si8_g8s8_ls1_ls4_nosat_8")
        self.assertEqual([node.op for node in slots8.nodes], ["pto.vbitcast"])
        slots1 = self.graph_for("trunci_si32_to_si8_g8s1_nosat_8")
        self.assertEqual([node.op for node in slots1.nodes], ["pto.vbitcast"] * 8)
        signless = self.graph_for("trunci_ui32_to_i8_g2s8_ls1_ls4_nosat_2")
        self.assertEqual([node.op for node in signless.nodes], ["pto.vbitcast"])
        packed = self.graph_for("trunci_si16_to_si8_g8s8_ls2_ls4_nosat_8")
        self.assertEqual([node.op for node in packed.nodes], ["pto.vbitcast"])
        packed_one = self.graph_for("trunci_i16_to_i8_g4s1_nosat_4")
        self.assertEqual([node.op for node in packed_one.nodes], ["pto.vbitcast"] * 4)

    def test_single_slot_group_routes(self):
        sat = self.graph_for("trunci_ui16_to_ui8_g8s1_sat_8")
        self.assertEqual([node.op for node in sat.nodes],
                         ["pto.pset_b16"] + ["pto.vcvt"] * 8)
        self.assertEqual(dict(sat.nodes[0].attrs), {"pattern": "PAT_VL1"})
        nosat = self.graph_for("trunci_ui16_to_ui8_g8s1_nosat_8")
        self.assertEqual([node.op for node in nosat.nodes], ["pto.vbitcast"] * 8)
        self.assertIn("trunci_ui16_to_ui8_g8s8_ls1_ls2_sat_8", self.rules)

    def test_eight_slot_group_routes(self):
        wide = self.graph_for("trunci_i32_to_ui8_g8s8_ls1_ls4_sat_8")
        self.assertEqual([node.op for node in wide.nodes], ["pto.pset_b32", "pto.vcvt"])
        self.assertEqual(dict(wide.nodes[0].attrs), {"pattern": "PAT_VL8"})
        self.assertEqual(dict(wide.nodes[1].attrs), {"part": "P0", "sat": "SAT"})
        packed = self.graph_for("trunci_ui16_to_ui8_g8s8_ls2_ls4_sat_8")
        self.assertEqual(dict(packed.nodes[0].attrs), {"pattern": "PAT_VL16"})
        self.assertEqual(dict(packed.nodes[1].attrs), {"part": "EVEN", "sat": "SAT"})
        carrier = self.graph_for("trunci_ui16_to_ui8_g8s8_ls2_ls4_nosat_8")
        self.assertEqual([node.op for node in carrier.nodes], ["pto.vbitcast"])

    def test_every_registered_signature_expands(self):
        for pattern in self.rules:
            with self.subTest(pattern=pattern):
                self.graph_for(pattern)

    def test_every_registered_signature_is_default(self):
        self.assertEqual(set(self.rules) - REGISTERED_IDS, set())


if __name__ == "__main__":
    unittest.main()
