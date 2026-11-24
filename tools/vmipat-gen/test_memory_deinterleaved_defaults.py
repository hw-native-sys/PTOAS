# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""D2/D4 memory defaults and grouped-load completeness are registration-derived."""

import unittest

import memory_deinterleaved_defaults
import memory_defaults
import memory_residual_defaults
import vmipat_gen as generator
from arity_contract import data_windows
from patterns import group_load, memory_deinterleaved
from type_expansion import (LEGAL_ELEMENT_COUNTS, MEMREF_INCOMPATIBLE_ELEMENTS,
                            STORAGE_BITS, physical_type)
from vmipat_framework import (IdentityMemRefSpec, N, Registry, Scalar,
                              ScalarSpec, VReg, VRegSpec)
from registration_test_support import GROUP_LOAD_IDS, REGISTERED_IDS, REGISTERED_ROOTS


EXPECTED_FAMILIES = {
    "partial-load-d2-x2": 255,
    "partial-load-d4-quad": 18,
    "stream-load-d2-x2": 277,
    "stream-load-d2-quad": 11,
    "stream-load-d4-quad": 29,
    "partial-store-d2-x2": 510,
    "partial-store-d4-quad": 44,
    "full-d4-aligned-store": 11,
    "full-stream-store-d2-x2": 22,
    "full-stream-store-d2-quad": 11,
    "full-stream-store-d4": 11,
}
# The shape inventory is instantiated once for each legal offset type.
EXPECTED_FAMILIES = {name: 3 * count for name, count in EXPECTED_FAMILIES.items()}
LEGAL_COUNTS = (1, 2, 4, 8, 64, 128, 256)
LEGAL_BITS = (8, 16, 32)



def registered_deinterleaved_rules():
    registry = Registry(LEGAL_ELEMENT_COUNTS)
    memory_deinterleaved.register(registry.pattern, VReg, Scalar, N, None,
                                  physical_type)
    return tuple(registry.rules)


def registered_group_load_rules():
    registry = Registry(LEGAL_ELEMENT_COUNTS)
    group_load.register(registry.pattern, VReg, Scalar, N, None, physical_type)
    return tuple(registry.rules)


class DeinterleavedDefaultGateTest(unittest.TestCase):
    def setUp(self):
        self.gate = memory_deinterleaved_defaults.derive_deinterleaved_default_gate()
        self.rules = registered_deinterleaved_rules()
        self.by_id = {rule.pattern: rule for rule in self.rules}

    def test_family_counts_are_the_audited_domain(self):
        actual = {name: len(ids) for name, ids in self.gate.families}
        self.assertEqual(actual, EXPECTED_FAMILIES)
        self.assertEqual(len(self.gate.default_ids),
                         sum(EXPECTED_FAMILIES.values()))
        self.assertEqual(len(self.gate.default_ids), 3597)
        self.assertEqual(self.gate.default_ids, self.gate.relation_ids)

    def test_every_registered_rule_belongs_to_exactly_one_family(self):
        self.assertEqual(len(self.by_id), len(self.rules))
        for rule in self.rules:
            self.assertIsNotNone(memory_deinterleaved_defaults._family_for(rule),
                                 rule.pattern)
        self.assertEqual(self.gate.default_ids - self.by_id.keys(), frozenset())

    def test_default_and_relation_gates_include_every_family(self):
        self.assertLessEqual(self.gate.default_ids,
                             REGISTERED_IDS)
        self.assertLessEqual(self.gate.relation_ids,
                             REGISTERED_IDS)

    def test_gate_is_disjoint_from_other_memory_gates(self):
        self.native120 = memory_defaults.derive_memory_default_gate()
        self.native126 = memory_residual_defaults.derive_memory_residual_default_gate()
        self.assertEqual(self.gate.default_ids & self.native120.default_ids,
                         frozenset())
        self.assertEqual(self.gate.default_ids & self.native126.default_ids,
                         frozenset())
        self.assertEqual(self.gate.default_ids & GROUP_LOAD_IDS,
                         frozenset())

    def test_memory_roots_are_owned_by_generated_patterns(self):
        for root in ("pto.vmi.load", "pto.vmi.store",
                     "pto.vmi.masked_load", "pto.vmi.masked_store"):
            self.assertIn(root, REGISTERED_ROOTS)

    def test_packed_storage_has_no_new_identity_memref_registration(self):
        for rule in self.rules:
            if any(isinstance(spec, IdentityMemRefSpec)
                   for spec in rule.sources):
                self.assertNotIn(
                    memory_deinterleaved_defaults._element(rule),
                    MEMREF_INCOMPATIBLE_ELEMENTS, rule.pattern)

    def test_dense_d2_d4_legal_counts_are_all_registered(self):
        loads = set()
        stores = set()
        for rule in self.rules:
            if memory_deinterleaved_defaults._kind(rule) != "deinterleaved":
                continue
            key = (memory_deinterleaved_defaults._factor(rule),
                   STORAGE_BITS[memory_deinterleaved_defaults._element(rule)],
                   rule.count)
            if rule.op == "pto.vmi.load":
                loads.add(key)
            else:
                stores.add(key)
        expected = {(factor, bits, count)
                    for factor in (2, 4)
                    for bits in LEGAL_BITS
                    for count in LEGAL_COUNTS
                    if (factor == 2 and count >= 2) or
                       (factor == 4 and count > 2048 // bits)}
        expected_loads = {(2, bits, count)
                          for bits in LEGAL_BITS for count in LEGAL_COUNTS
                          if count >= 2}
        expected_loads.update({(4, 16, 256), (4, 32, 128), (4, 32, 256)})
        self.assertEqual(loads, expected_loads)
        self.assertEqual(stores, expected)


class BlockDeinterleavedCompletenessTest(unittest.TestCase):
    def setUp(self):
        self.rules = registered_group_load_rules()
        self.by_id = {rule.pattern: rule for rule in self.rules}
        self.block_ids = frozenset(
            rule.pattern for rule in self.rules
            if "block_deinterleaved" in rule.results[0].layout)

    def test_native_block_shapes_and_offset_types_are_complete(self):
        actual = {(rule.count, rule.results[0].element,
                   rule.results[0].layout, dict(rule.attributes)["num_groups"],
                   rule.sources[1].type,
                   dict(rule.operand_conditions)["source,offset"])
                  for rule in self.rules if rule.pattern in self.block_ids}
        expected = {(count, "f32", f"block_deinterleaved = {factor}",
                     groups, offset, alignment)
                    for count, groups, factor in ((128, 8, 2), (256, 16, 2), (256, 8, 4))
                    for offset in ("index", "i32", "i64")
                    for alignment in ("aligned32", "not_aligned32")}
        self.assertEqual(actual, expected)
        self.assertEqual(len(self.block_ids), len(expected))
        for rule in self.rules:
            if rule.pattern in self.block_ids:
                self.assertNotIsInstance(rule.sources[0], IdentityMemRefSpec)

    def test_each_block_rule_has_full_group_envelopes(self):
        for name in self.block_ids:
            rule = self.by_id[name]
            groups = dict(rule.attributes)["num_groups"]
            envelopes = [value for key, value in rule.operand_conditions
                         if key == "source,offset,row_stride"]
            self.assertEqual(len(envelopes), groups, name)

    def test_block_family_is_default_and_relation_gated(self):
        self.assertLessEqual(self.block_ids, REGISTERED_IDS)


if __name__ == "__main__":
    unittest.main()
