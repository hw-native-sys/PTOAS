#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Unit tests for the generic enum root-attribute predicate."""

import unittest

import vmipat_gen as generator
from vmipat_framework import (
    EnumAttributeEquals, encode_attribute_conditions,
    parse_enum_attribute_predicate,
)


class EnumAttributeEqualsTest(unittest.TestCase):
    def test_default_value_and_aliases_are_encoded(self):
        predicate = EnumAttributeEquals(
            "div_precision", "intrinsic", "intrinsic", ("default",))
        self.assertEqual(
            predicate.encode(),
            "enum_equals:div_precision:intrinsic|default:intrinsic")

    def test_non_default_selector_does_not_accept_absent(self):
        predicate = EnumAttributeEquals(
            "div_precision", "precision_1ulp_ftz_true", "intrinsic")
        self.assertEqual(
            predicate.encode(),
            "enum_equals:div_precision:precision_1ulp_ftz_true:intrinsic")

    def test_malformed_tokens_are_rejected(self):
        for args in (
            ("div_precision", "Intrinsic", "intrinsic"),
            ("div_precision", "intrinsic", ""),
            ("div_precision", "intrinsic", "intrinsic", ["default"]),
            ("div_precision", "intrinsic", "intrinsic", ("intrinsic",)),
            ("div_precision", "intrinsic", "", ("default",)),
        ):
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    EnumAttributeEquals(*args)

    def test_strict_parser_preserves_and_rejects_empty_fields(self):
        parsed = parse_enum_attribute_predicate(
            "enum_equals:div_precision:intrinsic|default:intrinsic")
        self.assertEqual(parsed.mnemonic, "div_precision")
        self.assertEqual(parsed.cases, ("intrinsic", "default"))
        self.assertEqual(parsed.default_case, "intrinsic")

        malformed = (
            "",
            "dense_splat",
            "enum_equals:",
            "enum_equals::div_precision:intrinsic:intrinsic",
            "enum_equals:div_precision::intrinsic",
            "enum_equals:div_precision:intrinsic|:intrinsic",
            "enum_equals:div_precision:intrinsic||default:intrinsic",
            "enum_equals:div_precision:intrinsic:",
            "enum_equals:div_precision:Intrinsic:intrinsic",
            "enum_equals:div_precision:intrinsic:intrinsic|default",
            "enum_equals:div_precision:intrinsic:intrinsic:extra",
        )
        for encoded in malformed:
            with self.subTest(encoded=encoded):
                with self.assertRaises(ValueError):
                    parse_enum_attribute_predicate(encoded)

    def test_condition_serializer_rejects_malformed_items(self):
        self.assertEqual(encode_attribute_conditions(()), "")
        self.assertEqual(
            encode_attribute_conditions(((
                "precisionType",
                "enum_equals:div_precision:intrinsic|default:intrinsic",
            ),)),
            "precisionType=enum_equals:div_precision:intrinsic|default:intrinsic")
        self.assertEqual(
            encode_attribute_conditions((("pmode", "dense_splat"),)),
            "pmode=dense_splat")
        for conditions in (
            (("", "dense_splat"),),
            (("Bad-Name", "dense_splat"),),
            (("pmode", ""),),
            (("pmode", "enum_equals:div_precision:intrinsic|:intrinsic"),),
            (("pmode", "dense_splat;"),),
        ):
            with self.subTest(conditions=conditions):
                with self.assertRaises(ValueError):
                    encode_attribute_conditions(conditions)

    def test_generator_rejects_unknown_enum_case(self):
        rule = type("Rule", (), {
            "pattern": "vdiv_bad",
            "attribute_conditions": ((
                "precisionType",
                "enum_equals:div_precision:not_a_selector:intrinsic",
            ),),
        })()
        with self.assertRaises(ValueError):
            generator.validate_enum_attribute_conditions(
                [rule], {"div_precision": frozenset({"intrinsic"})})

    def test_generator_rejects_unknown_enum_mnemonic(self):
        rule = type("Rule", (), {
            "pattern": "vdiv_bad",
            "attribute_conditions": ((
                "precisionType",
                "enum_equals:not_a_mnemonic:intrinsic:intrinsic",
            ),),
        })()
        with self.assertRaises(ValueError):
            generator.validate_enum_attribute_conditions(
                [rule], {"div_precision": frozenset({"intrinsic"})})

    def test_generator_rejects_malformed_delimiters(self):
        for condition in (
            "enum_equals::div_precision:intrinsic:intrinsic",
            "enum_equals:div_precision::intrinsic",
            "enum_equals:div_precision:intrinsic|:intrinsic",
            "enum_equals:div_precision:intrinsic||default:intrinsic",
            "enum_equals:div_precision:intrinsic:",
            "enum_equals:div_precision:intrinsic:intrinsic:extra",
        ):
            rule = type("Rule", (), {
                "pattern": "vdiv_bad",
                "attribute_conditions": (("precisionType", condition),),
            })()
            with self.subTest(condition=condition):
                with self.assertRaises(ValueError):
                    generator.validate_enum_attribute_conditions(
                        [rule], {"div_precision": frozenset({"intrinsic"})})

    def test_empty_condition_list_is_valid(self):
        rule = type("Rule", (), {
            "pattern": "vdiv_ok",
            "attribute_conditions": (),
        })()
        generator.validate_enum_attribute_conditions(
            [rule], {"div_precision": frozenset({"intrinsic"})})


if __name__ == "__main__":
    unittest.main()
