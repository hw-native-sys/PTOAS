# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# RUN: %python %s
"""Exercise native binding without adding a core dispatch case for the callee."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


from framework.model.native_calls import BOOL, I64, VALUE, CppPredicate, NativeFunction, Operand, Parameter
from definitions.constraints.native_api import ALL_ACTIVE, KNOWN_ALL_ACTIVE, READ_ENVELOPE, ZERO_SPLAT
from framework.codegen.native_conditions import operand_expr, _read_envelope, operand_functions
from vmipat_framework import ReadEnvelope
from test_all_active_mask import rule_and_schema, setUpModule
from framework.validation.pattern_validation import validate_root


class NativeCallsTest(unittest.TestCase):
    def test_operand_diagnostics_hide_python_representation(self):
        from vmipat_framework import AlignedAddress, AllActiveMask, ConstantRange, StaticReadExtent
        entries = (((1, 2), AlignedAddress("source", "offset", 32)),
                   ((3,), AllActiveMask()), ((4,), ConstantRange(8, 64, 8)),
                   ((1, 2), StaticReadExtent(64)))
        code = "\n".join(operand_functions({entries: 1}))
        for text in ("operands 1,2: 32-byte address alignment required",
                     "operands 3: all active mask",
                     "operands 4: constant in [8, 64], multiple of 8",
                     "operands 1,2: static read extent of 64 elements required"):
            self.assertIn(text, code)
        self.assertNotIn("source=", code)
        self.assertNotIn("AllActiveMask()", code)
        self.assertEqual(AlignedAddress("source", "offset", 32, negate=True).diagnostic(),
                         "32-byte address alignment not proven")

    def test_new_function_uses_generic_registration_and_emission(self):
        function = NativeFunction("newPredicate", BOOL, (Parameter("value", VALUE), Parameter("limit", I64)))
        call = function(Operand(0), 7)
        rule, schema = rule_and_schema({"offset": call})
        validate_root(rule, {schema.name: schema})
        self.assertEqual(operand_expr((1,), call), "newPredicate(op->getOperand(1), 7LL)")
        self.assertEqual(operand_expr((1,), ~call), "!newPredicate(op->getOperand(1), 7LL)")
        for names in (("unknown",), ("offset", "mask")):
            with self.subTest(names=names), self.assertRaises(ValueError):
                call.validate_operands(names, schema, rule.sources)

    def test_arguments_are_typed_and_bounded(self):
        function = NativeFunction("bounded", BOOL, (Parameter("limit", I64),))
        for value in (True, "12", 2**63, -(2**63) - 1, Operand(0)):
            with self.subTest(value=value), self.assertRaises((ValueError, TypeError)):
                function(value)
        with self.assertRaises(ValueError):
            function()
        with self.assertRaises(ValueError):
            Operand(-1)
        with self.assertRaises(ValueError):
            NativeFunction("f(); injected", BOOL, ())
        with self.assertRaises(TypeError):
            ~READ_ENVELOPE(*ReadEnvelope(32, 8).native_call().arguments)

    def test_context_is_explicit(self):
        call = ALL_ACTIVE(Operand(0), KNOWN_ALL_ACTIVE)
        with self.assertRaisesRegex(ValueError, "context unavailable"):
            call.render((2,), {})
        self.assertEqual(call.render((2,), {KNOWN_ALL_ACTIVE: "knownAllActive"}),
                         "nativeAllActive(op->getOperand(2), knownAllActive)")
        with self.assertRaises(TypeError):
            ZERO_SPLAT(KNOWN_ALL_ACTIVE)

    def test_proof_has_its_own_consumer(self):
        condition = ReadEnvelope(32, 8)
        direct = condition.native_call()
        self.assertEqual(operand_expr((0, 1), direct), "true")
        self.assertEqual(_read_envelope((0, 1), condition), _read_envelope((0, 1), direct))
        generated = "\n".join(operand_functions({(): 0, (((0, 1), direct),): 1}))
        self.assertIn("Status::Disproven", generated)
        self.assertIn("Status::Unknown", generated)
        self.assertIn("proveReadEnvelope(op->getOperand(0)", generated)

    def test_signature_is_checked_by_cpp_compiler(self):
        compiler = shutil.which("c++")
        self.assertIsNotNone(compiler, "C++ compiler is required for native signature test")
        function = NativeFunction("predicate", BOOL, (Parameter("value", I64),))
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "signature.cpp"
            for result, accepted in (("bool", True), ("int", False)):
                source.write_text("#include <cstdint>\n#include <type_traits>\n" +
                                  f"{result} predicate(int64_t);\n" + function.signature_check())
                process = subprocess.run([compiler, "-std=c++17", "-fsyntax-only", str(source)],
                                         capture_output=True, text=True, timeout=30, check=False)
                self.assertEqual(process.returncode == 0, accepted, process.stderr)
                if not accepted:
                    self.assertIn("native signature mismatch", process.stderr)


if __name__ == "__main__":
    unittest.main()
