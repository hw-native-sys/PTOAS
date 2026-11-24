# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Root-predicate and signature-parity tests for the f32 vdiv selectors.

Every assertion reads the real ``patterns.binary`` registration.  The suite
does not need a generated ODS schema, so it also guards the selector family
before any product build is available.
"""

import hashlib
import unittest

from patterns import binary

from vdiv_selector_test_support import (
    NATIVE_F32_SIGNATURES,
    NATIVE_F32_SIGNATURE_DIGEST,
    SOFTWARE_SELECTORS,
    load_rules,
    precision_condition,
    primary_selector,
    rules_for,
    signature,
)


class SelectorDescriptorTests(unittest.TestCase):
    """Root predicates and the preserved native signature families."""

    @classmethod
    def setUpClass(cls):
        cls.rules = load_rules()

    def test_every_vdiv_rule_is_selector_constrained(self):
        self.assertEqual(len(self.rules), len({rule.pattern for rule in self.rules}))
        for rule in self.rules:
            accepted, default = precision_condition(rule)
            self.assertTrue(accepted, rule.pattern)
            self.assertEqual(default, binary.VDIV_INTRINSIC, rule.pattern)
            self.assertNotIn("high_precision", accepted, rule.pattern)

    def test_intrinsic_is_the_only_absent_default(self):
        intrinsic = rules_for(self.rules, "intrinsic")
        self.assertTrue(intrinsic)
        for rule in intrinsic:
            accepted, default = precision_condition(rule)
            self.assertEqual(accepted, ("intrinsic",))
            self.assertEqual(default, binary.VDIV_INTRINSIC)
        for rule in self.rules:
            if primary_selector(rule) == "intrinsic":
                continue
            accepted, default = precision_condition(rule)
            self.assertEqual(accepted, (primary_selector(rule),), rule.pattern)
            self.assertNotIn(default, accepted, rule.pattern)

    def test_software_conditions_are_exact_spellings(self):
        for selector in SOFTWARE_SELECTORS:
            with self.subTest(selector=selector):
                rules = rules_for(self.rules, selector)
                self.assertTrue(rules, selector)
                expected = f"enum_equals:div_precision:{selector}:intrinsic"
                encoded = {dict(rule.attribute_conditions)["precisionType"]
                           for rule in rules}
                self.assertEqual(encoded, {expected}, selector)

    def test_f32_native_families_keep_226_signatures(self):
        native = {signature(rule)
                  for rule in rules_for(self.rules, "intrinsic")}
        self.assertEqual(len(native), NATIVE_F32_SIGNATURES)
        digest = hashlib.sha256(repr(sorted(native)).encode("utf-8")).hexdigest()
        self.assertEqual(digest, NATIVE_F32_SIGNATURE_DIGEST)
        one_ulp = {signature(rule)
                   for rule in rules_for(self.rules, "precision_1ulp_ftz_true")}
        self.assertEqual(one_ulp, native)

    def test_f32_software_families_match_native_signatures(self):
        native = {signature(rule)
                  for rule in rules_for(self.rules, "intrinsic")}
        for selector in SOFTWARE_SELECTORS:
            with self.subTest(selector=selector):
                actual = {signature(rule)
                          for rule in rules_for(self.rules, selector)}
                self.assertEqual(len(actual), NATIVE_F32_SIGNATURES)
                self.assertEqual(actual, native)

    def test_software_families_register_unmasked_signatures(self):
        native = {signature(rule) for rule in rules_for(self.rules, "intrinsic")}
        unmasked = {item for item in native if not item[3]}
        masked = {item for item in native if item[3]}
        self.assertTrue(unmasked)
        self.assertTrue(masked)
        for selector in SOFTWARE_SELECTORS:
            with self.subTest(selector=selector):
                actual = {signature(rule)
                          for rule in rules_for(self.rules, selector)}
                self.assertEqual({item for item in actual if not item[3]},
                                 unmasked)
                self.assertEqual({item for item in actual if item[3]}, masked)

    def test_f16_keeps_the_three_native_families(self):
        expected = {"intrinsic", "precision_1ulp_ftz_true", "diff_compensation"}
        actual = {primary_selector(rule) for rule in self.rules
                  if rule.sources[0].element == "f16"}
        self.assertEqual(actual, expected)
        for selector in expected:
            self.assertEqual(len(rules_for(self.rules, selector, "f16")),
                             NATIVE_F32_SIGNATURES)

    def test_selector_condition_sets_are_pairwise_disjoint(self):
        accepted_sets = {}
        for rule in self.rules:
            accepted, _ = precision_condition(rule)
            accepted_sets.setdefault(frozenset(accepted), set()).add(
                primary_selector(rule))
        seen = []
        for accepted, selectors in accepted_sets.items():
            self.assertEqual(len(selectors), 1, accepted)
            for other in seen:
                self.assertFalse(accepted & other, (accepted, other))
            seen.append(accepted)
        self.assertIn(frozenset(("intrinsic",)), accepted_sets)


if __name__ == "__main__":
    unittest.main()
