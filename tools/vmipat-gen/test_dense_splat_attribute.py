# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Generic typed attribute conditions and their descriptor serialization."""

import unittest
from dataclasses import replace
from types import SimpleNamespace

import vmipat_gen as g
from vmipat_framework import (AttributePredicate, DenseBoolSplat, DenseNonSplat, DenseSplat, Field, Graph,
                              OpSchema, Registry, Rule, Scalar)
from vmipat_gen import render_entry, validate_unique_signatures


def constant_schema(optional_value=False):
    value = Field("value", "attr", optional_value, False)
    result = Field("result", "value", False, False)
    return OpSchema("pto.vmi.constant", (), (value,), (result,), 0)


class DenseSplatPredicateTest(unittest.TestCase):
    def test_encoding_is_a_semantic_predicate(self):
        self.assertIsInstance(DenseSplat(), AttributePredicate)
        self.assertEqual(DenseSplat().encode(), "dense_splat")
        with self.assertRaises(NotImplementedError):
            AttributePredicate().encode()

    def test_boolean_and_non_splat_predicates(self):
        for predicate, encoding in (
                (DenseNonSplat(), "dense_non_splat"),
                (DenseBoolSplat(True), "dense_bool_splat:true"),
                (DenseBoolSplat(False), "dense_bool_splat:false")):
            self.assertIsInstance(predicate, AttributePredicate)
            self.assertEqual(predicate.encode(), encoding)
            self.assertTrue(g._is_supported_attribute_condition(encoding))
        for value in (0, 1, "true", None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                DenseBoolSplat(value)

    def test_only_fixed_payload_conditions_cover_unbound_required_attribute(self):
        schema = constant_schema()
        for predicate in (DenseBoolSplat(True), DenseBoolSplat(False),
                          DenseSplat(), DenseNonSplat()):
            registry = Registry({1})

            @registry.pattern("pto.vmi.constant", N=(1,),
                              attribute_conditions={"value": predicate})
            def lower() -> g.VReg[1, "f32", "contiguous"]:
                return ()

            if isinstance(predicate, DenseBoolSplat):
                g.validate_root(registry.rules[0], {schema.name: schema})
            else:
                with self.assertRaisesRegex(ValueError, "unsupported root attributes"):
                    g.validate_root(registry.rules[0], {schema.name: schema})

    def test_registration_keeps_condition_out_of_exact_attributes(self):
        registry = Registry({1})

        @registry.pattern("pto.vmi.constant", N=(1,),
                          attribute_conditions={"value": DenseSplat()})
        def lower() -> g.VReg[1, "f32", "contiguous"]:  # noqa: F821
            return ()

        rule = registry.rules[0]
        self.assertEqual(rule.attributes, ())
        self.assertEqual(rule.operand_conditions, ())
        self.assertEqual(rule.attribute_conditions, (("value", "dense_splat"),))

    def test_non_predicate_condition_is_rejected(self):
        registry = Registry({1})
        with self.assertRaisesRegex(ValueError, "unsupported root attribute predicate"):
            registry._pattern("pto.vmi.constant", N=(1,),
                              attribute_conditions={"value": "dense_splat"})

    def test_condition_name_must_be_a_root_attribute(self):
        registry = Registry({1})

        @registry.pattern("pto.vmi.constant", N=(1,),
                          attribute_conditions={"value": DenseSplat()})
        def lower() -> g.VReg[1, "f32", "contiguous"]:  # noqa: F821
            return ()

        schema = constant_schema(optional_value=True)
        g.validate_root(registry.rules[0], {schema.name: schema})
        for name, condition in (("missing", "dense_splat"),
                                ("value", "not_a_predicate")):
            bad = replace(registry.rules[0],
                          attribute_conditions=((name, condition),))
            with self.subTest(name=name, condition=condition), \
                    self.assertRaisesRegex(ValueError,
                                           "unknown root attribute condition"):
                g.validate_root(bad, {schema.name: schema})

    def test_descriptor_carries_a_separate_condition_field(self):
        schema = OpSchema("test.attr", (), (),
                          (Field("result", "value", False, False),), 0)
        rule = Rule("test_attr", "test.attr", 1, (), (Scalar["i32"],),
                    lambda: (), attribute_conditions=(("value", "dense_splat"),))
        graph = Graph({schema.name: schema}, ())
        entry = render_entry(rule, graph)
        self.assertIn('llvm::StringLiteral("value=dense_splat")', entry)

    def test_strict_signature_distinguishes_conditions(self):
        def rule(name, conditions):
            return SimpleNamespace(
                pattern=name, op="pto.vmi.constant", count=1, sources=(),
                results=(), attributes=(), operand_conditions=(),
                attribute_conditions=conditions)

        generic = rule("generic", ())
        splat = rule("splat", (("value", "dense_splat"),))
        validate_unique_signatures([generic, splat])
        with self.assertRaisesRegex(ValueError, "duplicate concrete VMI signature"):
            validate_unique_signatures([splat, rule("twin", splat.attribute_conditions)])


if __name__ == "__main__":
    unittest.main()
