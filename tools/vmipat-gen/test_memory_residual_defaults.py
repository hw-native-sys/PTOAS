# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Residual memory defaults are derived from registration, not a second matrix."""

import unittest

import memory_defaults
import memory_residual_defaults
import vmipat_gen as generator
from patterns import memory_basic
from type_expansion import (LEGAL_ELEMENT_COUNTS, MEMREF_INCOMPATIBLE_ELEMENTS,
                            physical_type)
from vmipat_framework import (IdentityMemRefSpec, Mask, N, Registry, Scalar,
                              VReg)
from registration_test_support import REGISTERED_IDS, REGISTERED_ROOTS


EXPECTED_FAMILIES = {
    "scalar-load": 25,
    "lane-stride-stream-load": 441,
    "lane-stride-stream-store": 441,
    "bounded-load": 107,
    "aligned-block-load": 210,
    "stream-load": 311,
    "masked-load": 182,
    "masked-unaligned-load": 182,
    "lane-stride-load": 518,
    "x2-deinterleave-load": 81,
    "x2-deinterleave-stream-load": 81,
    "d2-load": 33,
    "d4-load": 11,
    "stride-block-load": 175,
    "dense-masked-store": 336,
    "lane-stride-masked-store": 441,
    "d-masked-store": 528,
    "lane-stride-store": 518,
    "aligned-block-store": 336,
    "stream-store": 336,
    "d2-store": 33,
    "x2-interleave-store": 81,
    "x2-interleave-stream": 81,
}
# The shape inventory is instantiated once for each legal offset type.
EXPECTED_FAMILIES = {name: 3 * count for name, count in EXPECTED_FAMILIES.items()}
MEMORY_ROOTS = frozenset((
    "pto.vmi.load", "pto.vmi.store", "pto.vmi.masked_load",
    "pto.vmi.masked_store", "pto.vmi.stride_load", "pto.vmi.stride_store",
    "pto.vmi.deinterleave_load", "pto.vmi.interleave_store",
))


def registered_memory_rules():
    registry = Registry(LEGAL_ELEMENT_COUNTS)
    memory_basic.register(registry.pattern, VReg, Mask, Scalar, N, None,
                          physical_type)
    return tuple(registry.rules)


class MemoryResidualDefaultGateTest(unittest.TestCase):
    def setUp(self):
        self.gate = memory_residual_defaults.derive_memory_residual_default_gate()
        self.rules = registered_memory_rules()
        self.by_id = {rule.pattern: rule for rule in self.rules}
        self.native120 = memory_defaults.derive_memory_default_gate()

    def test_family_counts_are_the_audited_domain(self):
        actual = {name: len(ids) for name, ids in self.gate.families}
        self.assertEqual(actual, EXPECTED_FAMILIES)
        self.assertEqual(len(self.gate.default_ids),
                         sum(EXPECTED_FAMILIES.values()))
        self.assertEqual(self.gate.default_ids, self.gate.relation_ids)

    def test_every_selected_id_is_a_registered_rule(self):
        self.assertEqual(len(self.by_id), len(self.rules))
        self.assertEqual(self.gate.default_ids - self.by_id.keys(), frozenset())

    def test_short_dense_read_domain_and_exact_alternative(self):
        short = [rule for rule in self.rules
                 if ("source,offset", "load_policy:non_error")
                 in rule.operand_conditions]
        expected = {(element, memref) for element in
                    ("f16", "bf16", "i16", "si16", "ui16", "!pto.hif8x2")
                    for memref in (False,)
                    if not (memref and element == "!pto.hif8x2")}
        actual = {(rule.results[0].element,
                   isinstance(rule.sources[0], IdentityMemRefSpec)) for rule in short}
        self.assertEqual(actual, expected)
        self.assertEqual(len(short), 3 * len(expected))
        for rule in short:
            self.assertEqual(rule.count, 64)
            self.assertIn(("source,offset", "read_envelope:256:128:0"),
                          rule.operand_conditions)
            bounded = [candidate for candidate in self.rules
                       if candidate.lowering.__name__ == "bounded_load"
                       and candidate.count == rule.count
                       and candidate.sources == rule.sources
                       and candidate.results == rule.results]
            self.assertEqual(len(bounded), 1)
            self.assertIn(("source,offset", "read_envelope:128:128:0"),
                          bounded[0].operand_conditions)

    def test_default_and_relation_gates_include_the_families(self):
        self.assertLessEqual(self.gate.default_ids,
                             REGISTERED_IDS)
        self.assertLessEqual(self.gate.relation_ids,
                             REGISTERED_IDS)

    def test_gate_is_disjoint_from_native120(self):
        self.assertEqual(self.gate.default_ids & self.native120.default_ids,
                         frozenset())

    def test_memory_roots_are_owned_by_generated_patterns(self):
        for root in MEMORY_ROOTS:
            self.assertIn(root, REGISTERED_ROOTS)

    def test_packed_storage_has_no_identity_memref_registration(self):
        for rule in self.rules:
            if any(isinstance(spec, IdentityMemRefSpec)
                   for spec in rule.sources):
                self.assertNotIn(
                    memory_residual_defaults._element(rule),
                    MEMREF_INCOMPATIBLE_ELEMENTS, rule.pattern)

    def test_storage_rules_are_covered_by_default_gates(self):
        remaining = ({rule.pattern for rule in self.rules} -
                     self.native120.default_ids - self.gate.default_ids)
        self.assertEqual(remaining, set())
    def test_each_rule_matches_at_most_one_family(self):
        for rule in self.rules:
            memory_residual_defaults._family_for(rule)

    def test_selected_rule_is_not_a_native120_family_shape(self):
        for pattern in self.gate.default_ids:
            rule = self.by_id[pattern]
            self.assertIsNone(memory_defaults._family_for(rule), pattern)


if __name__ == "__main__":
    unittest.main()
