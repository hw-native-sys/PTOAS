# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# RUN: %python %s
"""Validate the explicit logical all-active condition and generated descriptor."""
import unittest
from dataclasses import replace
from itertools import product

from framework.model.spec_types import MaskGranularity

from framework.model.spec_layouts import layouts as layout_types, LayoutKind
from framework.model.spec_types import builtin, pto

from framework.validation.pattern_validation import validate_root
from framework.model.representation import physical_source_groups
from framework.model.graph_model import Graph
from framework.model.pattern_model import VReg
from framework.codegen.catalog_projection import build_record
from vmipat_framework import (
    AllActiveMask,
    Field,
    Mask,
    NotProvenAllActiveMask,
    NotProvenZeroSplat,
    OpSchema,
    ReadEnvelope,
    Registry,
    Scalar,
    ZeroSplat,
)


def rule_and_schema(where):
    registry = Registry({8})

    @registry.pattern("test.mask_consumer", N=(8,), where=where)
    def consume(
        source: Scalar[pto.ptr(elementType=builtin.i8, memorySpace=pto.attrs.address_space.vec)],
        offset: Scalar[builtin.index],
        mask: Mask[8, MaskGranularity.B8, layout_types.contiguous()],
    ) -> Mask[8, MaskGranularity.B8, layout_types.contiguous()]:
        return mask

    fields = tuple(Field(name, "value", False, False) for name in ("source", "offset", "mask"))
    schema = OpSchema("test.mask_consumer", fields, (), (Field("result", "value", False, False),), 0)
    return registry.rules[0], schema


def setup_module():
    import os
    from pathlib import Path
    from vmipat_framework import load_schemas
    load_schemas(Path(os.environ["VMIPAT_TEST_ODS_JSON"]))


setUpModule = setup_module


class AllActiveMaskTest(unittest.TestCase):
    def test_explicit_encoding_and_envelope_conjunction(self):
        rule, schema = rule_and_schema({"mask": AllActiveMask(), ('source', 'offset'): ReadEnvelope(32, 8)})
        self.assertEqual(
            rule.operand_conditions, (("mask", AllActiveMask()), (('source', 'offset'), ReadEnvelope(32, 8, 0)))
        )
        validate_root(rule, {schema.name: schema})
        groups = physical_source_groups(rule)
        graph = Graph({schema.name: schema}, tuple(t for group in groups for t in group))
        graph.finish((graph.inputs[2],), (graph.inputs[2].type,))
        conditions = build_record(rule, graph).operandConditions
        self.assertEqual(conditions, (((2,), AllActiveMask()), ((0, 1), ReadEnvelope(32, 8))))

    def test_complement_matches_the_same_single_mask_contract(self):
        rule, schema = rule_and_schema({"mask": NotProvenAllActiveMask()})
        self.assertEqual(rule.operand_conditions, (("mask", NotProvenAllActiveMask()),))
        validate_root(rule, {schema.name: schema})
        for operand in ("source", "offset", "mask,mask"):
            with self.subTest(operand=operand), self.assertRaises(ValueError):
                rule, schema = rule_and_schema({operand: NotProvenAllActiveMask()})
                validate_root(rule, {schema.name: schema})

    def test_zero_splat_requires_one_vector_operand(self):
        conditions = (ZeroSplat(), NotProvenZeroSplat())
        for condition, operand in product(conditions, ("source", "offset", "mask", "mask,offset", "unknown")):
            with self.subTest(condition=condition, operand=operand), self.assertRaises(ValueError):
                rule, schema = rule_and_schema({operand: condition})
                validate_root(rule, {schema.name: schema})
        for condition in conditions:
            rule, schema = rule_and_schema({"mask": condition})
            rule = replace(rule, sources=(*rule.sources[:2], VReg[8, builtin.f32, layout_types.contiguous()]))
            validate_root(rule, {schema.name: schema})
            fields = (*schema.operands[:2], replace(schema.operands[2], variadic=True))
            with self.assertRaises(ValueError):
                validate_root(rule, {schema.name: replace(schema, operands=fields)})

    def test_condition_requires_single_mask_operand(self):
        for operand in ("source", "offset", "mask,mask", "mask,offset", "unknown"):
            with self.subTest(operand=operand), self.assertRaises(ValueError):
                rule, schema = rule_and_schema({operand: AllActiveMask()})
                validate_root(rule, {schema.name: schema})

    def test_variadic_mask_operand_rejected(self):
        rule, schema = rule_and_schema({"mask": AllActiveMask()})
        fields = (*schema.operands[:2], replace(schema.operands[2], variadic=True))
        schema = replace(schema, operands=fields)
        with self.assertRaisesRegex(ValueError, "one logical mask operand"):
            validate_root(rule, {schema.name: schema})

    def test_trailing_optional_operand_can_be_omitted(self):
        rule, schema = rule_and_schema({})
        fields = (*schema.operands, Field("optional_mask", "value", True, False))
        validate_root(rule, {schema.name: replace(schema, operands=fields)})
        required = (*schema.operands, Field("required_mask", "value", False, False))
        with self.assertRaisesRegex(ValueError, "operand groups disagree"):
            validate_root(rule, {schema.name: replace(schema, operands=required)})

    def test_declaration_is_explicit_and_parameterless(self):
        self.assertFalse(hasattr(AllActiveMask(), "encode"))
        with self.assertRaises(TypeError):
            AllActiveMask(8)
        for condition in ("all_active_mask", "all_active_mask:1"):
            with self.subTest(condition=condition), self.assertRaises(ValueError):
                rule_and_schema({"mask": condition})


if __name__ == "__main__":
    unittest.main()
