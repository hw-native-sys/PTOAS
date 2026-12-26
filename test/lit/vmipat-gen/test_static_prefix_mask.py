# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# RUN: %python %s
"""Validate the compile-time prefix-mask condition and its peek node."""

import unittest

from framework.model.graph_model import Graph, MASK_COUNT_OP
from framework.model.spec_layouts import layouts as layout_types
from framework.model.spec_types import MaskGranularity, TypeRef, builtin, pto
from framework.validation.pattern_validation import validate_root
from vmipat_framework import (
    Field,
    Mask,
    OpSchema,
    ODSOps,
    Registry,
    Scalar,
    StaticPrefixMask,
)


def rule_and_schema(where):
    registry = Registry({8})

    @registry.pattern("test.prefix_store", N=(8,), where=where)
    def store(
        source: Scalar[pto.ptr(elementType=builtin.i8, memorySpace=pto.attrs.address_space.vec)],
        offset: Scalar[builtin.index],
        mask: Mask[8, MaskGranularity.B8, layout_types.contiguous()],
    ) -> Mask[8, MaskGranularity.B8, layout_types.contiguous()]:
        return mask

    fields = tuple(Field(name, "value", False, False) for name in ("source", "offset", "mask"))
    schema = OpSchema("test.prefix_store", fields, (), (Field("result", "value", False, False),), 0)
    return registry.rules[0], schema


def setup_module():
    import os
    from pathlib import Path
    from vmipat_framework import load_schemas
    load_schemas(Path(os.environ["VMIPAT_TEST_ODS_JSON"]))


setUpModule = setup_module


class StaticPrefixMaskTest(unittest.TestCase):
    def test_native_call_is_the_prefix_query(self):
        call = StaticPrefixMask().native_call()
        self.assertEqual(call.function.symbol, "isVMIPATStaticPrefixMask")
        self.assertEqual(call.render((2,), {}), "isVMIPATStaticPrefixMask(op->getOperand(2))")

    def test_condition_binds_to_the_mask_operand(self):
        rule, schema = rule_and_schema({"mask": StaticPrefixMask()})
        self.assertEqual(tuple(name for name, _ in rule.operand_conditions), ("mask",))
        self.assertIsInstance(rule.operand_conditions[0][1], StaticPrefixMask)
        validate_root(rule, {schema.name: schema})

    def test_condition_requires_a_single_mask_operand(self):
        for operand in ("mask,mask", "mask,offset", "unknown"):
            with self.subTest(operand=operand), self.assertRaises(ValueError):
                rule, schema = rule_and_schema({operand: StaticPrefixMask()})
                validate_root(rule, {schema.name: schema})

    def test_peek_binds_the_mask_producer_count(self):
        rule, schema = rule_and_schema({"mask": StaticPrefixMask()})
        graph = Graph({schema.name: schema}, tuple(spec for spec in rule.sources))
        pto_ops = ODSOps(graph, {schema.name: schema})
        mask = graph.inputs[2]
        count = pto_ops.mask_count(mask)
        self.assertEqual(count.type, builtin.i32)
        node = graph.nodes[-1]
        self.assertEqual(node.op, MASK_COUNT_OP)
        self.assertEqual(tuple(node.operands), (mask,))


if __name__ == "__main__":
    unittest.main()
