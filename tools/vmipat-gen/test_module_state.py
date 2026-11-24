# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Generic module-state Rule predicates and their generated serialization."""

import unittest
from types import SimpleNamespace

from type_expansion import LEGAL_ELEMENT_COUNTS
from vmipat_framework import (Field, Graph, ModuleState, ODSOps, OpSchema,
                               Registry, Scalar)
from vmipat_gen import render_entry, validate_unique_signatures


def _rule(state_conditions):
    return SimpleNamespace(
        pattern="state_rule" if state_conditions else "plain_rule",
        op="pto.vmi.truncf", count=1, sources=(Scalar["i32"],),
        results=(Scalar["i32"],), attributes=(), operand_conditions=(),
        attribute_conditions=(), state_conditions=state_conditions)


class ModuleStateTest(unittest.TestCase):
    def test_encode_and_validation(self):
        self.assertEqual(ModuleState("vmi_fastmath", True).encode(),
                         "vmi_fastmath=true")
        self.assertEqual(ModuleState("vmi_fastmath", False).encode(),
                         "vmi_fastmath=false")
        for name, value in (("VMI_FASTMATH", True), ("vmi-fastmath", True),
                            ("unknown_state", True), ("vmi_fastmath", 1),
                            ("vmi_fastmath", "true")):
            with self.subTest(name=name, value=value), \
                    self.assertRaises(ValueError):
                ModuleState(name, value)

    def test_registry_rejects_unknown_state_object(self):
        registry = Registry(LEGAL_ELEMENT_COUNTS)

        def lowering(source: Scalar["i32"]) -> Scalar["i32"]:
            return source

        with self.assertRaisesRegex(ValueError,
                                    "unsupported module state predicate"):
            registry.pattern("test.op", N=(1,), state=(object(),))(lowering)

    def test_rule_serializes_state_condition(self):
        schema = OpSchema(
            "pto.test.op", (Field("input", "value", False, False),), (),
            (Field("result", "value", False, False),), 0)
        schemas = {schema.name: schema}
        holder = {}
        pto = ODSOps(lambda: holder.get("graph"), schemas)
        registry = Registry({1})

        @registry.pattern("pto.test.op", N=(1,),
                          state=(ModuleState("vmi_fastmath", True),))
        def lowering(source: Scalar["i32"]) -> Scalar["i32"]:
            return (pto.test.op(source[0], result="i32", role="semantic"),)

        rule = registry.rules[0]
        self.assertEqual(rule.state_conditions, ("vmi_fastmath=true",))
        graph = Graph(schemas, ("i32",))
        holder["graph"] = graph
        outputs = rule.emit(graph.inputs, ((graph.inputs[0],),))
        graph.finish(outputs, ("i32",))
        entry = render_entry(rule, graph)
        self.assertIn('llvm::StringLiteral("vmi_fastmath=true")', entry)

    def test_signature_distinguishes_state(self):
        validate_unique_signatures([_rule(()), _rule(("vmi_fastmath=true",))])
        with self.assertRaisesRegex(ValueError, "duplicate concrete VMI"):
            validate_unique_signatures([
                _rule(("vmi_fastmath=true",)),
                SimpleNamespace(**{
                    **_rule(("vmi_fastmath=true",)).__dict__,
                    "pattern": "other_rule",
                }),
            ])


if __name__ == "__main__":
    unittest.main()
