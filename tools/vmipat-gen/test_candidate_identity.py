# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Catalog identity checks; signature overlap is a solver choice, not an error."""

import unittest
from types import SimpleNamespace

from vmipat_gen import validate_pattern_candidates, validate_unique_signatures


def candidate(name):
    # Descriptor-only test: the matcher fields intentionally coincide.
    return SimpleNamespace(pattern=name, op="pto.vmi.group_store", count=1,
                           sources=(), results=(), attributes=(),
                           operand_conditions=(), attribute_conditions=())


class CandidateIdentityTest(unittest.TestCase):
    def test_competing_signatures_keep_both_ids(self):
        rules = [candidate("direct"), candidate("exact")]
        validate_pattern_candidates(rules)
        self.assertEqual([rule.pattern for rule in rules], ["direct", "exact"])
        # A family may still opt into the stricter one-graph-per-cell audit.
        with self.assertRaisesRegex(ValueError, "duplicate concrete VMI signature"):
            validate_unique_signatures(rules)

    def test_duplicate_id_fails_even_for_same_descriptor(self):
        rule = candidate("same")
        with self.assertRaisesRegex(ValueError, "duplicate VMI pattern identifier: same"):
            validate_pattern_candidates([rule, rule])

    def test_registration_order_does_not_choose_an_implementation(self):
        rules = [candidate("exact"), candidate("direct")]
        validate_pattern_candidates(rules)
        self.assertEqual([rule.pattern for rule in rules], ["exact", "direct"])

    def test_attribute_conditions_are_part_of_the_strict_signature(self):
        splat = candidate("splat")
        splat.attribute_conditions = (("value", "dense_splat"),)
        generic = candidate("generic")
        validate_unique_signatures([generic, splat])
        duplicate = candidate("generic_twin")
        duplicate.attribute_conditions = (("value", "dense_splat"),)
        with self.assertRaisesRegex(ValueError, "duplicate concrete VMI signature"):
            validate_unique_signatures([splat, duplicate])


if __name__ == "__main__":
    unittest.main()
