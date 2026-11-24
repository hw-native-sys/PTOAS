# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Fast checks for the complete vintlv/vdintlv generated domain.

Run from ``tools/vmipat-gen`` with ``python3 -m unittest test_interleave_default``.
The old C++ relation table had five rows per root; the 64-bit rows are
unreachable because the VMI verifier only accepts 8/16/32-bit predicate-maskable
elements.  The registered matrix below is the executable remainder of those
rows: dense C, lane-stride 2/4 within one physical carrier, and the
C<->D2/D4 forwarding relations.
"""

import unittest
from collections import Counter

from patterns import interleave
from type_expansion import LEGAL_ELEMENT_COUNTS, STORAGE_BITS
from vmipat_framework import Mask, N, Registry, VReg
from registration_test_support import REGISTERED_ROOTS


class InterleaveDomainTest(unittest.TestCase):
    def setUp(self):
        registry = Registry(LEGAL_ELEMENT_COUNTS)
        interleave.register(registry.pattern, VReg, Mask, N, None)
        self.rules = registry.rules

    def test_default_roots_enter_the_generated_catalog(self):
        self.assertIn("pto.vmi.vintlv", REGISTERED_ROOTS)
        self.assertIn("pto.vmi.vdintlv", REGISTERED_ROOTS)

    def test_registered_matrix_is_the_audited_finite_domain(self):
        self.assertEqual(len(self.rules), 1416)
        self.assertEqual(len({rule.pattern for rule in self.rules}), 1416)
        self.assertEqual({rule.op for rule in self.rules},
                         {"pto.vmi.vintlv", "pto.vmi.vdintlv"})
        widths = Counter(STORAGE_BITS[rule.sources[0].element]
                         for rule in self.rules)
        self.assertEqual(dict(widths), {8: 936, 16: 288, 32: 192})
        # pmode is verified as absent-or-"zero" and generated graphs carry no
        # pmode attribute, so one graph covers both spellings.
        self.assertFalse(any(rule.attributes for rule in self.rules))

    def test_every_layout_has_complementary_mask_branches(self):
        rules = {rule.pattern: rule for rule in self.rules}
        for rule in self.rules:
            if "_all_active_" in rule.pattern:
                fallback = rules[rule.pattern.replace("_all_active_", "_")]
                self.assertEqual(rule.operand_conditions,
                                 (("mask", "all_active_mask"),))
                self.assertEqual(fallback.operand_conditions,
                                 (("mask", "not_proven_all_active_mask"),))
                self.assertEqual(rule.sources, fallback.sources)
                self.assertEqual(rule.results, fallback.results)

    def test_layout_families_match_the_old_rows(self):
        layouts = {(rule.sources[0].layout, rule.results[0].layout)
                   for rule in self.rules}
        self.assertIn(("contiguous", "contiguous"), layouts)
        self.assertIn(("contiguous, lane_stride = 2",
                       "contiguous, lane_stride = 2"), layouts)
        self.assertIn(("contiguous, lane_stride = 4",
                       "contiguous, lane_stride = 4"), layouts)
        self.assertIn(("contiguous", "deinterleaved = 2"), layouts)
        self.assertIn(("deinterleaved = 2", "contiguous"), layouts)
        self.assertIn(("deinterleaved = 2", "deinterleaved = 4"), layouts)
        self.assertIn(("deinterleaved = 4", "deinterleaved = 2"), layouts)
        for rule in self.rules:
            self.assertIn(rule.count, LEGAL_ELEMENT_COUNTS)
            self.assertNotEqual(STORAGE_BITS[rule.sources[0].element], 64)

    def test_named_witnesses_cover_both_roots_and_custom_carriers(self):
        ids = {rule.pattern for rule in self.rules}
        for pattern in (
                "vintlv_f8E4M3_ls1_1", "vdintlv_f8E4M3_ls1_1",
                "vintlv_f32_ls1_64", "vdintlv_f32_ls1_64",
                "vintlv_i8_ls4_64", "vdintlv_i8_ls4_64",
                "vintlv_f16_ls2_64", "vdintlv_f16_ls2_64",
                "vintlv_f32_d1_d2_128", "vdintlv_f32_d1_d2_128",
                "vintlv_f32_d2_d4_256", "vdintlv_f32_d2_d4_256",
                "vintlv_bf16x2_ls1_64", "vdintlv_bf16x2_ls1_64"):
            self.assertIn(pattern, ids)


if __name__ == "__main__":
    unittest.main()
