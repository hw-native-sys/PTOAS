# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# RUN: %python %s

"""Logical group counts cover every lane-count divisor independently of layout groups."""

import os
import unittest
from itertools import product
from pathlib import Path

from definitions.patterns import create_group_mask
from definitions.patterns.broadcast import layouts_with_compact_groups
from definitions.representations.arity_contract import layout_fields
from definitions.representations.type_expansion import LEGAL_ELEMENT_COUNTS
from framework.model.pattern_model import Registry
from framework.model.spec_layouts import LayoutKind
from framework.model.spec_types import MaskGranularity
from framework.ods.ods_api import ODSOps
from framework.validation.graph_building import active_graph, build_rule_graph
from vmipat_framework import load_schemas


# The operation group count is independent of the layout group axis.  Keep the
# expected logical domain explicit so a generator change has to be deliberate.
LOGICAL_GROUPS = {
    1: frozenset((1,)),
    2: frozenset((1, 2)),
    4: frozenset((1, 2, 4)),
    8: frozenset((1, 2, 4, 8)),
    64: frozenset((1, 2, 4, 8, 16, 32, 64)),
    128: frozenset((1, 2, 4, 8, 16, 32, 64, 128)),
    256: frozenset((1, 2, 4, 8, 16, 32, 64, 128, 256)),
}
MASK_LAYOUT_KINDS = frozenset((
    LayoutKind.CONTIGUOUS,
    LayoutKind.DEINTERLEAVED,
    LayoutKind.BLOCK_DEINTERLEAVED,
))


class GroupMaskDomainTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ods = os.environ.get("VMIPAT_TEST_ODS_JSON")
        if not ods:
            raise unittest.SkipTest("requires the build ODS export")
        cls.schemas = load_schemas(Path(ods))
        registry = Registry(LEGAL_ELEMENT_COUNTS)
        pto = ODSOps(lambda: active_graph.get(), cls.schemas)
        create_group_mask.register(registry.pattern, pto)
        cls.rules = [rule for rule in registry.rules if rule.op == "pto.vmi.create_group_mask"]
        cls.by_name = {rule.pattern: rule for rule in cls.rules}

    def test_every_lane_count_divisor_is_registered(self):
        actual = {}
        for rule in self.rules:
            attrs = dict(rule.attributes)
            groups = attrs["num_groups"]
            self.assertEqual(attrs["group_size"].value, rule.count // groups)
            result = rule.results[0]
            key = (rule.count, result.granularity, result.layout)
            actual.setdefault(key, set()).add(groups)

        expected = {}
        for count, bits in product(LOGICAL_GROUPS, (8, 16, 32)):
            for layout, _ in layouts_with_compact_groups(count):
                if bits * layout_fields(layout)[2] > 32:
                    continue
                expected[(count, MaskGranularity(bits), layout)] = LOGICAL_GROUPS[count]

        self.assertEqual(set(actual), set(expected))
        for key, groups in expected.items():
            self.assertEqual(actual[key], groups, key)

    def test_masks_above_eight_groups_keep_all_supported_layout_kinds(self):
        above_eight = [
            rule
            for rule in self.rules
            if dict(rule.attributes)["num_groups"] > 8
        ]
        self.assertTrue(above_eight)
        self.assertEqual({rule.count for rule in above_eight}, {64, 128, 256})
        self.assertEqual(
            {rule.results[0].layout.kind for rule in above_eight},
            MASK_LAYOUT_KINDS,
        )
        for rule in above_eight:
            self.assertIn(rule.results[0].layout.kind, MASK_LAYOUT_KINDS)

    def test_new_group_dynamic_rules_follow_the_legacy_layout_domain(self):
        # Deinterleaved unit-stride masks use the runtime compare path for the
        # new groups, so they are exempt from the data-op contiguous gate.
        self.assertIn("create_group_mask_b32_d2_g16_64", self.by_name)
        # Lane strides above one stay constant-only, as for the legacy groups.
        self.assertNotIn("create_group_mask_b16_ls2_g16_64", self.by_name)
        self.assertIn("create_group_mask_b16_ls2_g16_active3_64", self.by_name)

    def test_dynamic_and_partial_constant_share_the_compare_algorithm(self):
        name = "create_group_mask_b8_c_g16"
        partial = f"{name}_active_partial_256"
        self.assertTrue(partial in self.by_name, partial)
        self.assertTrue(f"{name}_active0_256" in self.by_name)
        self.assertTrue(f"{name}_active16_256" in self.by_name)
        self.assertFalse(f"{name}_active7_256" in self.by_name)
        partial_graph, _, _, _ = build_rule_graph(self.by_name[partial], self.schemas)
        dynamic_graph, _, _, _ = build_rule_graph(self.by_name[f"{name}_256"], self.schemas)
        self.assertEqual([(node.op, node.role) for node in partial_graph.nodes],
                         [(node.op, node.role) for node in dynamic_graph.nodes])
        self.assertFalse(any(node.op == "pto.por" for node in partial_graph.nodes))

    def test_dynamic_count_clamps_before_narrowing(self):
        graph, _, _, _ = build_rule_graph(
            self.by_name["create_group_mask_b8_c_g16_256"], self.schemas)
        ops = [node.op for node in graph.nodes]
        narrowed = ops.index("arith.index_cast")
        self.assertLess(ops.index("arith.maxsi"), narrowed)
        self.assertLess(ops.index("arith.minui"), narrowed)

    def test_existing_groups_keep_their_per_value_constant_rules(self):
        name = "create_group_mask_b16_c_g8"
        self.assertTrue(f"{name}_active7_256" in self.by_name)
        self.assertFalse(f"{name}_active_partial_256" in self.by_name)


if __name__ == "__main__":
    unittest.main()
