# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# RUN: %python %s
"""Validate exact root attributes with real ODS predicates and native matching."""

import os
from pathlib import Path
from types import SimpleNamespace
import unittest

from framework.codegen.native_conditions import exact_attribute_expr
from framework.model.spec_types import AbsentAttr, NumericAttr, UnitAttr, builtin, pto
from framework.validation.ods_type_constraints import validate_rules
from framework.validation.pattern_validation import exact_root_attributes
from vmipat_framework import load_schemas


class ExactAttributesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schemas = load_schemas(Path(os.environ["VMIPAT_TEST_ODS_JSON"]))
        cls.checker = Path(os.environ["VMIPAT_TEST_TYPE_CHECKER"])

    def validate(self, op, name, value):
        rule = SimpleNamespace(op=op, pattern="attribute_contract", count=1,
                               sources=(), results=(), attributes=((name, value),), attribute_conditions=())
        validate_rules([rule], self.schemas, self.checker)
        normalized = dict(exact_root_attributes(rule, self.schemas[op]))[name]
        return normalized, exact_attribute_expr("actual", normalized)

    def test_integer_width_comes_from_ods(self):
        for op, field, typ in (("pto.get_buf", "buf_id", builtin.i32),
                               ("pto.vmi.create_group_mask", "group_size", builtin.i64)):
            with self.subTest(op=op):
                value, code = self.validate(op, field, 8)
                self.assertEqual(value, NumericAttr(8, typ))
                self.assertIn(f", {typ.width}, IntegerType::Signless)", code)
        with self.assertRaisesRegex(ValueError, "does not satisfy ODS"):
            self.validate("pto.get_buf", "buf_id", NumericAttr(8, builtin.i64))

    def test_boolean_matches_i1(self):
        for flag in (True, False):
            with self.subTest(flag=flag):
                value, code = self.validate("pto.reserve_buffer", "autoAlloc", flag)
                self.assertEqual(value, NumericAttr(int(flag), builtin.i1))
                self.assertIn(", 1, IntegerType::Signless)", code)
        with self.assertRaisesRegex(ValueError, "does not satisfy ODS"):
            self.validate("pto.get_buf", "buf_id", True)

    def test_enum_identity_is_checked(self):
        value = pto.attrs.div_precision.intrinsic
        _, code = self.validate("pto.vmi.vdiv", "precisionType", value)
        self.assertIn(value.definition.cpp_class, code)
        with self.assertRaisesRegex(ValueError, "does not satisfy ODS"):
            self.validate("pto.vmi.vdiv", "precisionType", pto.attrs.address_space.vec)
        with self.assertRaisesRegex(ValueError, "unknown ODS enum case"):
            self.validate("pto.vmi.vdiv", "precisionType", pto.attrs.div_precision.invalid)

    def test_absence_is_not_an_attribute_value(self):
        for absent in (AbsentAttr(), AbsentAttr(pto.attrs.div_precision.intrinsic)):
            with self.subTest(absent=absent):
                _, code = self.validate("pto.vmi.vdiv", "precisionType", absent)
                self.assertIn("!actual", code)
        with self.assertRaisesRegex(ValueError, "cannot be absent"):
            self.validate("pto.get_buf", "buf_id", AbsentAttr())
        with self.assertRaisesRegex(ValueError, "does not satisfy ODS"):
            self.validate("pto.vmi.vdiv", "precisionType", AbsentAttr("wrong"))

    def test_unit_and_string_remain_supported(self):
        _, code = self.validate("pto.mad_acc", "disable_gemv", UnitAttr())
        self.assertIn("isa_and_nonnull<UnitAttr>", code)
        _, code = self.validate("pto.vmi.fptosi", "rounding", "RINT")
        self.assertIn("StringAttr::get", code)


if __name__ == "__main__":
    unittest.main()
