# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Registration invariants for the completed float cast domain."""

import unittest

from patterns import cast
from type_expansion import LEGAL_ELEMENT_COUNTS, physical_type
from vmipat_framework import N, Registry, VReg
from registration_test_support import REGISTERED_IDS, REGISTERED_ROOTS, production_rules


class FloatCastCompletionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        registry = Registry(LEGAL_ELEMENT_COUNTS)
        cast.register(registry.pattern, VReg, N, None, physical_type)
        cls.rules = registry.rules
        cls.ids = {rule.pattern for rule in registry.rules}

    def test_family_counts(self):
        completion = Registry(LEGAL_ELEMENT_COUNTS)
        cast.register_completion(completion.pattern, VReg, N, None, physical_type)
        self.assertEqual(len(completion.rules), 3032)
        self.assertEqual(len({rule.pattern for rule in completion.rules}),
                         len(completion.rules))
        self.assertEqual(len(self.rules), 4480)

    def test_packed_narrowing_changes_dense_lane_placement(self):
        expected = {
            "contiguous": "contiguous, lane_stride = 4",
            "deinterleaved = 2": "contiguous, lane_stride = 2",
            "deinterleaved = 4": "contiguous",
        }
        rows = [rule for rule in self.rules
                if rule.op == "pto.vmi.truncf"
                and rule.sources[0].element == "!pto.bf16x2"
                and rule.sources[0].layout in expected]
        self.assertTrue(rows)
        for rule in rows:
            self.assertEqual(rule.results[0].layout,
                             expected[rule.sources[0].layout])

    def test_new_extf_rows_are_registered(self):
        for pattern in (
            "extf_f8E4M3_to_f32_c_d4_256",
            "extf_hif8_to_f32_ls2_d2_2",
            "extf_hif8_to_f32_ls4_c_256",
            "extf_f4E2M1x2_to_bf16x2_c_d4_4",
            "extf_f4E2M1x2_to_bf16x2_ls2_d2_2",
            "extf_bf16_to_f32_d2_d4_256",
            "extf_bf16_to_f32_c_c_64",
            "extf_f8E4M3_to_f32_g8s8ls4_g8s8ls1_8",
        ):
            self.assertIn(pattern, self.ids)

    def test_new_truncf_rows_are_registered(self):
        for pattern in (
            "truncf_f32_to_hif8_c_ls4_default_saturate_sat_256",
            "truncf_f32_to_hif8_c_ls4_rounding_a_saturate_sat_256",
            "truncf_f32_to_hif8_g8s8ls4_default_saturate_sat_8",
            "truncf_f16_to_hif8_d2_c_default_saturate_sat_2",
            "truncf_bf16x2_to_f4E2M1x2_c_ls4_rounding_a_256",
            "truncf_bf16x2_to_f4E2M1x2_d2_ls2_default_256",
            "truncf_bf16x2_to_f4E2M1x2_d4_c_default_256",
            "truncf_f32_to_f16_c_ls2_default_saturate_sat_128",
            "truncf_f32_to_f16_d2_c_default_saturate_sat_2",
            "truncf_f32_to_bf16_g8s8_default_saturate_sat_8",
        ):
            self.assertIn(pattern, self.ids)

    def test_extf_factor_expansion_keeps_all_selectors(self):
        from arity_contract import physical_parts_vreg
        from type_expansion import STORAGE_BITS

        for row in self.rules:
            if row.op != "pto.vmi.extf":
                continue
            source, result = row.sources[0], row.results[0]
            if (source.layout, result.layout) not in (
                    ("contiguous", "deinterleaved = 2"),
                    ("contiguous", "deinterleaved = 4"),
                    ("deinterleaved = 2", "deinterleaved = 4"),
                    ("contiguous, lane_stride = 2", "deinterleaved = 2")):
                continue
            factor = 4 if result.layout == "deinterleaved = 4" and source.layout == "contiguous" else 2
            source_parts = physical_parts_vreg(row.count, source.element, source.layout, STORAGE_BITS)
            result_parts = physical_parts_vreg(row.count, result.element, result.layout, STORAGE_BITS)
            self.assertEqual(len(result_parts), factor * len(source_parts), row.pattern)

    def test_composite_widening_covers_short_vectors_and_hif8(self):
        sources = {"f16", "bf16", "!pto.hif8", "f8E4M3", "f8E4M3FN",
                   "f8E4M3FNUZ", "f8E4M3B11FNUZ", "f8E5M2", "f8E5M2FNUZ"}
        actual = {(row.count, row.sources[0].element, row.results[0].layout)
                  for row in self.rules if row.op == "pto.vmi.extf"
                  and "_composite_" in row.pattern}
        expected = {(count, source, f"deinterleaved = {factor}")
                    for count in LEGAL_ELEMENT_COUNTS
                    for source in sources for factor in (2, 4)}
        self.assertEqual(actual, expected)

    def test_bf16_hif8_is_outside_mainline_lowering_domain(self):
        # Native lowering rejects this pair for every former composite row.
        # Do not extend the executable domain through an intermediate f32.
        rows = [rule for rule in self.rules
                if rule.op == "pto.vmi.truncf"
                and rule.sources[0].element == "bf16"
                and rule.results[0].element == "!pto.hif8"]
        self.assertEqual(rows, [])

    def test_contiguous_bf16_narrowing_has_only_supported_recipes(self):
        rules = [rule for rule in self.rules if rule.op == "pto.vmi.truncf"
                 and rule.sources[0].element == "f32"
                 and rule.results[0].element == "bf16"
                 and rule.sources[0].layout == rule.results[0].layout == "contiguous"]
        raw = [rule for rule in rules if rule.state_conditions]
        paired = [rule for rule in rules if not rule.state_conditions and rule.count in (128, 256)]
        scalar = [rule for rule in rules if not rule.state_conditions and rule.count == 1]
        self.assertEqual({rule.count for rule in raw}, set(LEGAL_ELEMENT_COUNTS))
        self.assertEqual(len(raw), 7)
        self.assertEqual(len(paired), 16)
        self.assertEqual(len(scalar), 8)
        self.assertEqual(len(rules), len(raw) + len(paired) + len(scalar))
        self.assertFalse(any(rule.op == "pto.vmi.truncf"
                             and rule.sources[0].element == "f32"
                             and rule.results[0].element == "f16"
                             and rule.sources[0].layout == rule.results[0].layout == "contiguous"
                             for rule in self.rules))

    def test_no_direct_fp16_or_bf16_to_fp8(self):
        # Unified vcvt expands to extf -> f32 -> truncf before assignment.
        # Registering a direct truncf produces an unsupported physical vcvt.
        invalid = [rule for rule in production_rules() if rule.op == "pto.vmi.truncf"
                   and rule.sources[0].element in ("f16", "bf16")
                   and rule.results[0].element in cast.FP8_TARGETS]
        self.assertEqual(invalid, [])

    def test_f32_to_half_rounding_domain(self):
        rules = [rule for rule in self.rules if rule.op == "pto.vmi.truncf"
                 and rule.sources[0].element == "f32"
                 and rule.results[0].element in ("f16", "bf16")]
        self.assertTrue(rules)
        for rule in rules:
            self.assertIn(dict(rule.attributes).get("rounding"), (None, "R", "A", "Z"))

    def test_nan_relaxed_candidates_are_state_qualified(self):
        for count in LEGAL_ELEMENT_COUNTS:
            name = f"truncf_f32_to_bf16_c_c_nan_relaxed_{count}"
            rule = next(rule for rule in self.rules
                        if rule.pattern == name)
            self.assertEqual(rule.state_conditions, ("vmi_fastmath=true",))
            self.assertEqual(dict(rule.attributes),
                             {"rounding": "Z", "saturate": "NOSAT"})
            self.assertEqual(rule.count, count)
            self.assertEqual(rule.sources[0].element, "f32")
            self.assertEqual(rule.sources[0].layout, "contiguous")
            self.assertEqual(rule.results[0].element, "bf16")
            self.assertEqual(rule.results[0].layout, "contiguous")

    def test_group_nan_relaxed_domain_and_state(self):
        rows = [rule for rule in self.rules
                if "nan_relaxed" in rule.pattern
                and rule.sources[0].layout.startswith("num_groups")]
        expected = set()
        for groups in (2, 4, 8):
            for slots in (1, 8):
                for stride in (1, 2, 4):
                    layout = f"num_groups = {groups}, slots = {slots}"
                    if stride != 1:
                        layout += f", lane_stride = {stride}"
                    expected.add((groups, layout))
        self.assertEqual({(row.count, row.sources[0].layout)
                          for row in rows}, expected)
        self.assertEqual(len(rows), len(expected))
        for row in rows:
            self.assertEqual(row.sources[0].layout, row.results[0].layout)
            self.assertEqual(row.state_conditions, ("vmi_fastmath=true",))
            self.assertEqual(dict(row.attributes),
                             {"rounding": "Z", "saturate": "NOSAT"})

    def test_vcvt_paired_candidates_are_unconditional(self):
        # The two-source vcvt pair is honest in strict mode and in every
        # rounding/saturation state, so it must not carry a fastmath gate.
        # The NaN-relaxed bit construction above stays state-qualified.
        paired = [rule for rule in self.rules
                  if rule.pattern.startswith(
                      "truncf_f32_to_bf16_c_c_paired_")]
        self.assertEqual(len(paired), 16)
        for rule in paired:
            self.assertEqual(rule.state_conditions, ())
            self.assertEqual(rule.sources[0].element, "f32")
            self.assertEqual(rule.sources[0].layout, "contiguous")
            self.assertEqual(rule.results[0].element, "bf16")
            self.assertEqual(rule.results[0].layout, "contiguous")
            self.assertIn(rule.count, (128, 256))
            self.assertIn(rule.attributes, (
                (("saturate", "SAT"),),
                (("saturate", "NOSAT"),),
                (("rounding", "R"), ("saturate", "SAT")),
                (("rounding", "R"), ("saturate", "NOSAT")),
                (("rounding", "A"), ("saturate", "SAT")),
                (("rounding", "A"), ("saturate", "NOSAT")),
                (("rounding", "Z"), ("saturate", "SAT")),
                (("rounding", "Z"), ("saturate", "NOSAT")),
            ))

    def test_group_slot_phase_zero_matches_mainline_domain(self):
        rules = [rule for rule in self.rules if rule.op == "pto.vmi.truncf"
                 and rule.sources[0].element == "f32"
                 and rule.results[0].element in ("f16", "bf16")]
        pairs = {(rule.results[0].element, rule.sources[0].layout,
                  rule.results[0].layout) for rule in rules}
        for target in ("f16", "bf16"):
            for groups in (1, 2, 4, 8):
                compact = f"num_groups = {groups}, slots = 1"
                packet = f"num_groups = {groups}, slots = 8"
                stride2 = packet + ", lane_stride = 2"
                stride4 = packet + ", lane_stride = 4"
                self.assertIn((target, compact, compact), pairs)
                self.assertIn((target, packet, stride2), pairs)
                self.assertNotIn((target, stride2, stride4), pairs)

    def test_every_completion_row_is_default_gated(self):
        completion = Registry(LEGAL_ELEMENT_COUNTS)
        cast.register_completion(completion.pattern, VReg, N, None, physical_type)
        missing = {rule.pattern for rule in completion.rules} - REGISTERED_IDS
        self.assertEqual(missing, set())

    def test_float_cast_roots_are_generated_owned(self):
        # The completed float catalog replaces the legacy cast relation
        # provider, so a legacy-only (sourceLayout, resultLayout) pair cannot
        # silently lower to a vdintlv.  The integer extension roots were
        # subsequently routed through the generated catalog (d55b32bcb added
        # the relation roots; the current migration also owns them in
        # REGISTERED_ROOTS): an owned root has no native contract or emitter left,
        # and verifySupportedVMIToVPTOOp fails closed when no generated graph
        # matches.  The earlier not-owned assertion was stale.
        for root in ("pto.vmi.extf", "pto.vmi.truncf", "pto.vmi.extsi",
                     "pto.vmi.extui"):
            self.assertIn(root, REGISTERED_ROOTS)


if __name__ == "__main__":
    unittest.main()
