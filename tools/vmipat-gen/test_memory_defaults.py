# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Memory defaults are derived from registration, not a duplicated ID matrix."""

import unittest
from collections import defaultdict
from dataclasses import replace
import os
from pathlib import Path

import memory_defaults
import vmipat_gen as generator
from patterns import group_load, memory_basic
from type_expansion import (LEGAL_ELEMENT_COUNTS, MEMREF_INCOMPATIBLE_ELEMENTS,
                            STORAGE_BITS, physical_type)
from vmipat_framework import Mask, N, Registry, Scalar, VReg
from registration_test_support import (GROUP_LOAD_IDS, REGISTERED_IDS,
                                       REGISTERED_ROOTS, production_rules)


EXPECTED_FAMILIES = {
    "stride-block-store": 525,
}
AUDITED_STORAGE = frozenset(("tf32", "!pto.f8E8M0"))
MEMORY_ROOTS = frozenset((
    "pto.vmi.load", "pto.vmi.store", "pto.vmi.masked_load",
    "pto.vmi.masked_store", "pto.vmi.stride_load", "pto.vmi.stride_store",
    "pto.vmi.deinterleave_load", "pto.vmi.interleave_store",
))


def divisors(count):
    """Every positive operation-group count accepted by the verifier."""
    return tuple(groups for groups in range(1, count + 1)
                 if count % groups == 0)


def expected_audited_group_load_count():
    """Mainline low-precision loads: supported partial units or full chunks.

    Partial unit rows and full chunks each have one vlds graph. Neither audited element has the f32 block plans.
    """
    total = 0
    for element in AUDITED_STORAGE:
        bits = STORAGE_BITS[element]
        lanes = 2048 // bits
        block = lanes // 8
        supported = (block // 4, block // 2, block, 2 * block, 4 * block)
        ports = 1 if element in MEMREF_INCOMPATIBLE_ELEMENTS else 2
        for count in LEGAL_ELEMENT_COUNTS:
            for groups in divisors(count):
                group_size = count // groups
                for _ in range(ports):
                    if group_size >= lanes:
                        if group_size % lanes == 0:
                            total += 1
                    elif group_size in supported:
                        total += 1
    return 3 * total


def registered_memory_rules():
    registry = Registry(LEGAL_ELEMENT_COUNTS)
    memory_basic.register(registry.pattern, VReg, Mask, Scalar, N, None,
                          physical_type)
    return tuple(registry.rules)


class MemoryDefaultGateTest(unittest.TestCase):
    def setUp(self):
        self.gate = memory_defaults.derive_memory_default_gate()
        self.rules = registered_memory_rules()
        self.by_id = {rule.pattern: rule for rule in self.rules}
        registry = Registry(LEGAL_ELEMENT_COUNTS)
        group_load.register(registry.pattern, VReg, Scalar, N, None,
                            physical_type)
        self.group_load_rules = tuple(registry.rules)

    def test_each_memory_shape_has_exactly_three_offset_types(self):
        schemas = generator.load_schemas(Path(os.environ["VMIPAT_TEST_ODS_JSON"]))
        variants = defaultdict(list)
        for rule in production_rules():
            fields = [field.name for field in schemas[rule.op].operands]
            if "offset" not in fields:
                continue
            offset = fields.index("offset")
            sources = list(rule.sources)
            offset_type = sources[offset].type
            sources[offset] = Scalar["index"]
            shape = replace(rule, pattern="", sources=tuple(sources))
            variants[shape].append(offset_type)
        self.assertTrue(variants)
        for shape, types in variants.items():
            self.assertEqual(sorted(types), ["i32", "i64", "index"],
                             (shape.op, shape.count, shape.lowering.__name__))

    def test_family_counts_are_the_audited_domain(self):
        actual = {name: len(ids) for name, ids in self.gate.families}
        self.assertEqual(actual, EXPECTED_FAMILIES)
        self.assertEqual(len(self.gate.default_ids), sum(EXPECTED_FAMILIES.values()))
        self.assertEqual(self.gate.default_ids, self.gate.relation_ids)

    def test_plain_load_has_no_group_layout_candidates(self):
        # Mainline dense load candidates are C, lane-stride and D2/D4.
        # Group-slot loads have their own logical root.
        for rule in self.rules:
            if rule.op == "pto.vmi.load":
                self.assertFalse(rule.results[0].layout.startswith("num_groups"),
                                 rule.pattern)

    def test_every_selected_id_is_a_registered_rule(self):
        self.assertEqual(len(self.by_id), len(self.rules))
        self.assertEqual(self.gate.default_ids - self.by_id.keys(), frozenset())

    def test_default_and_relation_gates_include_the_families(self):
        self.assertLessEqual(self.gate.default_ids,
                             REGISTERED_IDS)
        self.assertLessEqual(self.gate.relation_ids,
                             REGISTERED_IDS)

    def test_memory_roots_are_owned_by_generated_patterns(self):
        for root in MEMORY_ROOTS:
            self.assertIn(root, REGISTERED_ROOTS)

    def test_ordinary_store_does_not_accept_group_layouts(self):
        for rule in self.rules:
            if rule.op == "pto.vmi.store":
                self.assertNotIn("num_groups", rule.sources[0].layout)

    def test_group_masked_stores_are_not_registered(self):
        for rule in self.rules:
            if rule.op == "pto.vmi.masked_store":
                self.assertNotIn("num_groups", rule.sources[0].layout)

    def test_vds_storage_includes_the_transported_low_precision_types(self):
        self.assertLessEqual(AUDITED_STORAGE, memory_defaults.VDS_STORAGE)

    def test_masked_load_has_only_native_dense_domain(self):
        rules = [rule for rule in production_rules()
                 if rule.op == "pto.vmi.masked_load"]
        self.assertTrue(rules)
        legal_elements = {
            "i8", "si8", "ui8", "i16", "si16", "ui16",
            "i32", "si32", "ui32", "f16", "bf16", "f32", "tf32",
        }
        for rule in rules:
            self.assertIn(rule.results[0].element, legal_elements, rule.pattern)
            for port in rule.sources + rule.results:
                layout = getattr(port, "layout", None)
                if layout is not None:
                    self.assertEqual(layout, "contiguous", rule.pattern)

    def test_channel_masked_store_requires_complete_phases(self):
        actual = set()
        for rule in self.rules:
            if rule.op != "pto.vmi.masked_store":
                continue
            value = rule.sources[0]
            if not value.layout.startswith("deinterleaved"):
                continue
            factor = int(value.layout.split("=")[1])
            self.assertGreaterEqual(rule.count, factor, rule.pattern)
            actual.add((factor, rule.count))
        self.assertEqual(actual, {
            (factor, count) for factor in (2, 4)
            for count in LEGAL_ELEMENT_COUNTS if count >= factor
        })

    def test_stride_memory_has_only_contiguous_candidates(self):
        counts = {}
        for rule in production_rules():
            if rule.op not in ("pto.vmi.stride_load", "pto.vmi.stride_store"):
                continue
            counts[rule.op] = counts.get(rule.op, 0) + 1
            for port in rule.sources + rule.results:
                layout = getattr(port, "layout", None)
                if layout is not None:
                    self.assertEqual(layout, "contiguous", rule.pattern)
        self.assertEqual(counts, {
            "pto.vmi.stride_load": 525,
            "pto.vmi.stride_store": 525,
        })

    def test_block_stride_load_accepts_runtime_mask(self):
        """Mainline passes runtime predicates directly to each vsldb part."""
        fast = [rule for rule in self.rules
                if rule.lowering.__name__ == "stride_load"]
        exact = [rule for rule in self.rules
                 if rule.lowering.__name__ in
                 ("stride_load_exact", "stride_load_exact_memref")]
        self.assertEqual(len(fast), 525)
        self.assertEqual(len(exact), 0)
        for rule in fast:
            self.assertNotIn(("mask", "all_active_mask"),
                          rule.operand_conditions, rule.pattern)

    def test_retired_short_x2_and_memref_stride_loads_are_absent(self):
        for rule in self.rules:
            self.assertNotIn(rule.lowering.__name__,
                             ("deinterleave_short", "interleave_short"))
            if rule.op == "pto.vmi.stride_load":
                self.assertEqual(memory_defaults._port_form(rule), "pointer")

    def test_group_load_has_only_mainline_result_layouts(self):
        for rule in self.group_load_rules:
            layout = rule.results[0].layout
            allowed = {"contiguous"}
            if rule.results[0].element == "f32":
                allowed.update(("block_deinterleaved=2", "block_deinterleaved=4"))
            self.assertIn(layout.replace(" ", ""), allowed, rule.pattern)

    def test_group_load_layouts_are_all_default(self):
        registry = Registry(LEGAL_ELEMENT_COUNTS)
        group_load.register(registry.pattern, VReg, Scalar, N, None,
                            physical_type)
        registered = frozenset(rule.pattern for rule in registry.rules)
        self.assertEqual(registered, GROUP_LOAD_IDS)
        self.assertLessEqual(registered, REGISTERED_IDS)
        audited = frozenset(
            rule.pattern for rule in registry.rules
            if rule.results[0].element in AUDITED_STORAGE)
        self.assertTrue(audited)
        self.assertLessEqual(audited, REGISTERED_IDS)

    def test_group_load_gate_includes_every_registered_low_precision_id(self):
        count = 0
        for pattern in GROUP_LOAD_IDS:
            rule = next(rule for rule in self.group_load_rules
                        if rule.pattern == pattern)
            if rule.results[0].element in AUDITED_STORAGE:
                count += 1
        self.assertEqual(count, expected_audited_group_load_count())

    def test_family_level_pending_lowerings_stay_out_of_scope(self):
        # These lowerings are not registered in MEMORY_FAMILIES at all.  Their
        # absence is a family-level migration status, not a storage-type
        # exclusion, so this correction must not turn them on by accident.
        pending = frozenset((
            "aligned_load", "aligned_store", "bounded_load", "masked_load",
            "masked_store", "deinterleave_load", "interleave_store",
            "deinterleaved_load", "deinterleaved_store", "stride_load_exact",
        ))
        for rule in self.rules:
            if (rule.lowering.__name__ in pending and
                    memory_defaults._element(rule) in AUDITED_STORAGE):
                self.assertNotIn(rule.pattern, self.gate.default_ids)

    def test_each_rule_matches_at_most_one_family(self):
        for rule in self.rules:
            memory_defaults._family_for(rule)


if __name__ == "__main__":
    unittest.main()
