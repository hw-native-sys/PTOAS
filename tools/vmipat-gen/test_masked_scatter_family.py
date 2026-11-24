# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. See LICENSE in the root of the software repository.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Registration and address-domain tests for non-group masked-store scatter.

The new family is the element-aligned, not-32B-aligned sibling of every
non-group ``pto.vmi.masked_store`` signature.  The tests derive the expected
counts from the same registration the catalog uses, require the aligned
sibling to survive, and (when ``VMIPAT_TEST_ODS_JSON`` is set) build every new
graph and check that the only memory write is an exact ``vscatter``.
"""

import os
import unittest
from pathlib import Path

import vmipat_gen as generator
from patterns import (memory_basic,
                      memory_deinterleaved)
from type_expansion import (LEGAL_ELEMENT_COUNTS,
                            MEMREF_INCOMPATIBLE_ELEMENTS, STORAGE_BITS,
                            physical_type)
from vmipat_framework import (IdentityMemRefSpec, Mask, N, Registry,
                              Scalar, VReg)
from registration_test_support import REGISTERED_IDS


SCATTER_LOWERINGS = {
    "masked_scatter_store": 336,
    "lane_stride_masked_scatter_store": 441,
    "deinterleaved_masked_scatter_store": 672,
}
ALLOWED_WRITES = frozenset(("pto.vscatter",))
ALIGNED_STORES = frozenset(("pto.vsts", "pto.vstus", "pto.vsstb"))


def _rules():
    schema_table = None
    pto = None
    ods_json = os.environ.get("VMIPAT_TEST_ODS_JSON")
    if ods_json:
        schema_table = generator.load_schemas(Path(ods_json))
        pto = generator.ODSOps(lambda: generator.active_graph.get(),
                               schema_table)
    result = []
    for register in (
            lambda pattern: memory_basic.register(
                pattern, VReg, Mask, Scalar, N, pto, physical_type),
            lambda pattern: memory_deinterleaved.register(
                pattern, VReg, Scalar, N, pto, physical_type)):
        registry = Registry(LEGAL_ELEMENT_COUNTS)
        register(registry.pattern)
        result.extend(registry.rules)
    return tuple(result), schema_table


def _bits(rule):
    return STORAGE_BITS[rule.sources[0].element]


def _address(rule):
    return frozenset(str(value) for key, value in rule.operand_conditions
                     if key == "destination,offset")


def _build(rule, schemas):
    groups = generator.physical_source_groups(rule)
    inputs = tuple(part for group in groups for part in group)
    graph = generator.Graph(schemas, inputs)
    token = generator.active_graph.set(graph)
    try:
        outputs = rule.emit(graph.inputs, groups)
    finally:
        generator.active_graph.reset(token)
    graph.finish(outputs, ())
    generator.validate_root(rule, schemas, graph)
    return graph


class MaskedScatterFamilyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules, cls.schemas = _rules()
        cls.scatter = tuple(rule for rule in cls.rules
                            if rule.lowering.__name__ in SCATTER_LOWERINGS)
        cls.by_id = {rule.pattern: rule for rule in cls.rules}

    def test_counts_match_the_audit_baseline(self):
        actual = {}
        for rule in self.scatter:
            actual[rule.lowering.__name__] = actual.get(
                rule.lowering.__name__, 0) + 1
        self.assertEqual(actual, SCATTER_LOWERINGS)
        self.assertEqual(len(self.scatter), sum(SCATTER_LOWERINGS.values()))
        self.assertEqual(len(self.by_id), len(self.rules))

    def test_every_group_free_aligned_signature_has_a_scatter_sibling(self):
        for rule in self.scatter:
            self.assertNotIn("num_groups", rule.sources[0].layout)
            self.assertNotIn("slots", rule.sources[0].layout)
            aligned = self.by_id.get(rule.pattern.replace("_scatter", "", 1))
            self.assertIsNotNone(aligned, rule.pattern)
            self.assertEqual(aligned.count, rule.count)
            self.assertEqual(aligned.sources[0].layout,
                             rule.sources[0].layout)
            self.assertEqual(tuple(aligned.operand_conditions),
                             (("destination,offset", "aligned32"),))

    def test_address_contract_is_element_aligned_and_not_32(self):
        for rule in self.scatter:
            bits = _bits(rule)
            if bits == 8:
                self.assertEqual(_address(rule), frozenset(("not_aligned32",)))
            else:
                self.assertEqual(
                    _address(rule),
                    frozenset((f"aligned{bits // 8}", "not_aligned32")))

    def test_new_family_is_in_both_generated_gates(self):
        ids = frozenset(rule.pattern for rule in self.scatter)
        self.assertLessEqual(ids, REGISTERED_IDS)

    def test_packed_storage_keeps_its_registration_domain(self):
        for rule in self.scatter:
            element = rule.sources[0].element
            if element in MEMREF_INCOMPATIBLE_ELEMENTS:
                self.assertNotIsInstance(rule.sources[1],
                                         IdentityMemRefSpec)

    @unittest.skipUnless(os.environ.get("VMIPAT_TEST_ODS_JSON"),
                         "VMIPAT_TEST_ODS_JSON is required")
    def test_every_graph_has_only_exact_scatter_writes(self):
        self.assertIsNotNone(self.schemas)
        for rule in self.scatter:
            graph = _build(rule, self.schemas)
            writes = [node for node in graph.nodes
                      if node.role == "memoryWrite"]
            self.assertTrue(writes, rule.pattern)
            self.assertEqual({node.op for node in writes}, ALLOWED_WRITES,
                             rule.pattern)
            self.assertFalse({node.op for node in graph.nodes} & ALIGNED_STORES,
                             rule.pattern)
            cost = graph.cost()
            self.assertEqual(cost["memoryWrite"], len(writes), rule.pattern)
            self.assertEqual(cost["memoryRead"], 0, rule.pattern)
            bits = _bits(rule)
            if bits == 8:
                self.assertIn("pto.vzunpack",
                              {node.op for node in graph.nodes}, rule.pattern)


if __name__ == "__main__":
    unittest.main()
