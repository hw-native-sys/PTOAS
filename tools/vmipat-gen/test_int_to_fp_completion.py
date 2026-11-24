# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""The complete sitofp contract set and its default/ownership gates."""

import unittest
from pathlib import Path

from patterns import int_to_fp
from type_expansion import LEGAL_ELEMENT_COUNTS, STORAGE_BITS, physical_type
from vmipat_framework import N, Registry, VReg
from registration_test_support import REGISTERED_IDS, REGISTERED_ROOTS


COUNTS = (1, 2, 4, 8, 64, 128, 256)
GROUPS = (1, 2, 4, 8)


def dense_layouts():
    layouts = ["contiguous", "contiguous, lane_stride = 2",
               "contiguous, lane_stride = 4"]
    for factor in (2, 4):
        layouts.append(f"deinterleaved = {factor}")
        for stride in (2, 4):
            layouts.append(f"deinterleaved = {factor}, lane_stride = {stride}")
    layouts.extend(("block_deinterleaved = 2", "block_deinterleaved = 4"))
    return tuple(layouts)


def group_layouts(groups):
    layouts = []
    for slots in (None, 1, 8):
        for stride in (1, 2, 4):
            fields = [f"num_groups = {groups}"]
            if slots is not None:
                fields.append(f"slots = {slots}")
            if stride != 1:
                fields.append(f"lane_stride = {stride}")
            layouts.append(", ".join(fields))
    return tuple(layouts)


def expected_contracts():
    """Derived from the VMI verifier and the surviving cast legality rows."""
    contracts = set()
    for count in COUNTS:
        for layout in dense_layouts():
            contracts.add((count, "si32", layout, "f32", layout))
    for groups in GROUPS:
        for layout in group_layouts(groups):
            contracts.add((groups, "si32", layout, "f32", layout))
    for count in COUNTS:
        if count >= 2:
            contracts.add((count, "si8", "contiguous", "f16",
                           "deinterleaved = 2"))
        contracts.add((count, "si8", "contiguous, lane_stride = 2", "f16",
                       "contiguous"))
        if count >= 4:
            contracts.add((count, "si8", "deinterleaved = 2", "f16",
                           "deinterleaved = 4"))
    for groups in GROUPS:
        contracts.add((groups, "si8",
                       f"num_groups = {groups}, slots = 8, lane_stride = 2",
                       "f16", f"num_groups = {groups}, slots = 8"))
    return contracts


def registered_contracts(register=int_to_fp.register):
    registry = Registry(LEGAL_ELEMENT_COUNTS)
    register(registry.pattern, VReg, N, None, physical_type)
    contract = {(rule.count, rule.sources[0].element, rule.sources[0].layout,
                 rule.results[0].element, rule.results[0].layout)
                for rule in registry.rules}
    return registry.rules, contract


class IntToFpCompletionTest(unittest.TestCase):
    def test_family_counts_are_derived_from_registration(self):
        rules, _ = registered_contracts()
        self.assertEqual(len(rules), 135)
        completion, _ = registered_contracts(int_to_fp.register_completion)
        self.assertEqual(len(completion), 28)

    def test_expected_contract_coverage_is_exact(self):
        _, actual = registered_contracts()
        expected = expected_contracts()
        self.assertEqual(sorted(expected - actual), [])
        self.assertEqual(sorted(actual - expected), [])

    def test_group_slots_absent_rows_are_registered(self):
        _, actual = registered_contracts()
        for groups in GROUPS:
            for stride in (1, 2, 4):
                layout = f"num_groups = {groups}"
                if stride != 1:
                    layout += f", lane_stride = {stride}"
                self.assertIn((groups, "si32", layout, "f32", layout),
                              actual)

    def test_equal_arity_widening_requires_unpacked_source(self):
        from arity_contract import physical_parts_vreg

        rules, _ = registered_contracts()
        for rule in rules:
            if rule.sources[0].element != "si8":
                continue
            source = rule.sources[0]
            result = rule.results[0]
            source_parts = physical_parts_vreg(rule.count, source.element, source.layout, STORAGE_BITS)
            result_parts = physical_parts_vreg(rule.count, result.element, result.layout, STORAGE_BITS)
            if len(source_parts) == len(result_parts):
                self.assertIn("lane_stride = 2", source.layout)

    def test_every_completion_row_is_default_gated(self):
        registry = Registry(LEGAL_ELEMENT_COUNTS)
        int_to_fp.register_completion(registry.pattern, VReg, N, None, physical_type)
        completion = {rule.pattern for rule in registry.rules}
        self.assertEqual(completion - REGISTERED_IDS, set())

    def test_sitofp_is_generated_owned(self):
        self.assertIn("pto.vmi.sitofp", REGISTERED_ROOTS)

    def test_semantic_graphs_do_not_own_layout_conversion(self):
        source = Path(int_to_fp.__file__).read_text(encoding="utf-8")
        for forbidden in ("vdintlv", "vpack", "vsunpack", "vzunpack"):
            self.assertNotIn(forbidden, source)


if __name__ == "__main__":
    unittest.main()
