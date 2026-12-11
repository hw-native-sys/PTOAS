# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# RUN: %python %s
"""Verify generated port metadata and candidate keys."""
import os
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from framework.model.spec_types import MaskGranularity
from framework.model.spec_layouts import layouts as layout_types, LayoutKind
from framework.model.spec_types import builtin, pto, renamed, unknown

from framework.validation.ods_type_constraints import validate_rules
from framework.codegen.native_lowering_types import render_type
from framework.codegen.port_metadata import QueryKey, QueryPort, candidate_key, fields, render_ports, scalar_test
from vmipat_framework import (ContiguousMemRef, ContiguousMemRefSpec, Field, IdentityMemRef,
                              IdentityMemRefSpec, MaskSpec, N, OpSchema, Scalar, ScalarSpec, VRegSpec, load_schemas)


def setup_module():
    load_schemas(Path(os.environ["VMIPAT_TEST_ODS_JSON"]))


setUpModule = setup_module


class PortMetadataTest(unittest.TestCase):
    def test_exact_attributes_follow_ods_fields(self):
        from framework.codegen.native_conditions import attribute_expr
        from framework.model.spec_types import AbsentAttr, NumericAttr
        from framework.validation.pattern_validation import exact_root_attributes
        schema = OpSchema("test.op", (), (
            Field("mode", "attr", True, False, absent_string_value="zero"),
            Field("other", "attr", True, False),
            Field("count", "attr", False, False, integer_value_type=builtin.i64),
        ), (), 0)
        rule = SimpleNamespace(attributes=(("count", 8),), attribute_conditions=())
        attrs = dict(exact_root_attributes(rule, schema))
        self.assertEqual(attrs["count"], NumericAttr(8, builtin.i64))
        self.assertEqual(attrs["mode"], AbsentAttr("zero"))
        self.assertEqual(attrs["other"], AbsentAttr())
        code = attribute_expr("mode", attrs["mode"], exact=True)
        self.assertIn('!op->getAttr("mode")', code)
        self.assertIn('StringAttr::get(op->getContext(), "zero")', code)
        rule.attribute_conditions = (("other", object()),)
        self.assertNotIn("other", dict(exact_root_attributes(rule, schema)))

    def test_builtin_names_are_explicit(self):
        self.assertEqual(builtin.i32.width, 32)
        self.assertEqual(builtin.si16.signedness, "signed")
        self.assertEqual(builtin.ui8.signedness, "unsigned")
        self.assertIs(builtin.signless[32], builtin.i32)
        self.assertIs(builtin.signed[16], builtin.si16)
        self.assertIs(builtin.unsigned[8], builtin.ui8)
        for name in ("i", "si", "ui", "float", "i7", "f17"):
            with self.subTest(name=name), self.assertRaises(AttributeError):
                getattr(builtin, name)
        with self.assertRaises(KeyError):
            builtin.signless[7]
        with self.assertRaises(TypeError):
            builtin.signless[7] = builtin.i8

    def test_integer_signedness_and_unsupported_type(self):
        self.assertEqual(scalar_test(builtin.i8), "type.isSignlessInteger(8)")
        self.assertEqual(scalar_test(builtin.si8), "type.isSignedInteger(8)")
        self.assertEqual(scalar_test(builtin.ui8), "type.isUnsignedInteger(8)")
        with self.assertRaises(TypeError):
            scalar_test("tensor<4xf32>")

    def test_layout_and_mask_fields(self):
        self.assertEqual(fields(VRegSpec(N, builtin.f16, layout_types.group(4, slots=8, lane_stride=2)), 4),
                         ("Vector", 4, builtin.f16, "", "num_groups", 4, 2, 8, ""))
        self.assertEqual(fields(MaskSpec(64, MaskGranularity.B16, layout_types.deinterleaved(2)), 128),
                         ("Mask", 64, None, "b16", "deinterleaved", 2, 1, 0, ""))

    def test_structured_scalar_and_pointer_type_specs(self):
        from framework.model.spec_types import type_spelling
        from vmipat_framework import VReg
        f16 = builtin.f16
        i32 = builtin.i32
        ub_pointer = pto.ptr(elementType=f16, memorySpace=pto.attrs.address_space.vec)
        self.assertEqual(type_spelling(f16), "f16")
        self.assertEqual(type_spelling(i32), "i32")
        self.assertEqual(type_spelling(ub_pointer), "!pto.ptr<f16, vec>")
        self.assertEqual(Scalar[f16].type_name(128), "f16")
        self.assertIn("128xf16", VReg[N, f16, layout_types.contiguous()].type_name(128))
        self.assertEqual(fields(IdentityMemRef[ub_pointer], 128)[-1], "vec")

    def test_memory_contracts_remain_distinct(self):
        pointer = pto.ptr(elementType=builtin.bf16, memorySpace=pto.attrs.address_space.vec)
        for cls, kind in ((ScalarSpec, "Pointer"), (IdentityMemRefSpec, "IdentityMemRef"),
                          (ContiguousMemRefSpec, "ContiguousMemRef")):
            self.assertEqual(fields(cls(pointer), 128), (kind, 0, builtin.bf16, "", "", 0, 0, 0, "vec"))

    def test_type_string_inputs_are_rejected(self):
        from vmipat_framework import VReg
        for text in ("f32", "!pto.ptr<f32,ub>", " !pto.ptr < f32 , ub > "):
            with self.subTest(text=text), self.assertRaisesRegex(TypeError, "structured"):
                Scalar[text]
            with self.subTest(text=text), self.assertRaisesRegex(TypeError, "structured"):
                VReg[N, text, layout_types.contiguous()]
        for cls in (IdentityMemRef, ContiguousMemRef):
            with self.assertRaises(ValueError):
                cls["!pto.ptr<f32, ub>"]
        self.assertEqual(pto.attrs.address_space.vec, pto.attrs.address_space.vec)

    def test_candidate_key_preserves_ports_without_layout_constraints(self):
        def rule(layout):
            return SimpleNamespace(
                op="pto.vmi.cast", count=128,
                sources=(VRegSpec(N, builtin.f16, layout),
                         MaskSpec(64, MaskGranularity.B16, layout),
                         ScalarSpec(builtin.index)),
                results=(VRegSpec(N, builtin.f32, layout),))
        contiguous = candidate_key(rule(layout_types.contiguous()))
        self.assertEqual(contiguous, QueryKey("pto.vmi.cast",
                         (QueryPort("v", 128, builtin.f16), QueryPort("m", 64, granularity=MaskGranularity.B16),
                          QueryPort("*")), (QueryPort("v", 128, builtin.f32),)))
        self.assertEqual(contiguous, candidate_key(rule(layout_types.deinterleaved(2))))
        changed = rule(layout_types.contiguous())
        changed.count = 256
        self.assertNotEqual(contiguous, candidate_key(changed))

    def test_catalog_signatures_use_structured_port_keys(self):
        from framework.codegen.port_metadata import port_descriptors, PortFields
        from framework.codegen.native_catalog import _emit_signatures
        port = VRegSpec(N, builtin.f32, layout_types.contiguous())
        rule = SimpleNamespace(count=128, sources=(port, port), results=(port,))
        descriptors = port_descriptors([rule])
        self.assertTrue(all(isinstance(key, PortFields) for key in descriptors))
        descriptor = fields(port, 128)
        ids = {key: index for index, key in enumerate(descriptors)}
        lines = []
        _emit_signatures([(None, None, (descriptor, descriptor), (descriptor,))], ids, lines)
        self.assertIn("static const uint32_t signaturePorts[] = {0,0,0};", lines)
        self.assertIn("static const uint32_t signatureStarts[] = {0,2,3};", lines)

    def test_query_uses_exported_cpp_identity(self):
        from framework.codegen.native_query import render_query
        row = SimpleNamespace(candidateKey=QueryKey("example.root", (), ()))
        code = render_query([row], {"example.root": "::example::Root_With_Underscores"})
        self.assertIn("TypeID::get<::example::Root_With_Underscores>()", code)
        with self.assertRaisesRegex(ValueError, "unknown ODS root"):
            render_query([row], {})

    def test_operand_binding_rejects_comma_protocol(self):
        from framework.model.pattern_registration import _operand_conditions
        from vmipat_framework import ReadEnvelope
        condition = ReadEnvelope(32, 8)
        self.assertEqual(
            _operand_conditions({("source", "offset"): condition}),
            ((("source", "offset"), condition),))
        with self.assertRaisesRegex(ValueError, "tuple of identifiers"):
            _operand_conditions({"source,offset": condition})

    def test_exact_attributes_do_not_parse_strings(self):
        from framework.codegen.native_conditions import attribute_expr
        from framework.model.spec_types import NumericAttr, UnitAttr
        actual = 'op->getAttr("value")'
        self.assertEqual(attribute_expr("value", UnitAttr(), exact=True),
                         f"isa_and_nonnull<UnitAttr>({actual})")
        self.assertEqual(attribute_expr("value", NumericAttr(7, builtin.i32), exact=True),
                         f"({actual} == IntegerAttr::get(IntegerType::get(op->getContext(), 32, "
                         "IntegerType::Signless), 7LL))")
        for text in ("unit", "7 : i32"):
            with self.subTest(text=text):
                result = attribute_expr("value", text, exact=True)
                self.assertIn("StringAttr::get", result)
                self.assertNotIn("IntegerAttr::get", result)

    def test_native_predicates_keep_structured_values(self):
        from framework.codegen.native_conditions import attribute_expr, _condition_function
        from framework.model.pattern_registration import _attribute_predicates, _module_predicates
        from vmipat_framework import DenseBoolSplat, EnumAttributeEquals, FastMath
        predicate = DenseBoolSplat(False)
        self.assertEqual(_attribute_predicates({"value": predicate}), (("value", predicate),))
        self.assertEqual(attribute_expr("value", predicate),
                         'nativeDenseBoolSplat(op->getAttr("value"), false)')
        state = FastMath(True)
        self.assertEqual(_module_predicates(state), (state,))
        code = " ".join(_condition_function("stateConditions", {(): 0, (state,): 1}))
        self.assertIn(f"{state.native_call().function.symbol}(op, true)", code)
        with self.assertRaises(ValueError):
            _attribute_predicates({"value": "dense_bool_splat:false"})

    def test_stable_deduplicated_output(self):
        port = VRegSpec(N, builtin.f32, layout_types.contiguous())
        rule = SimpleNamespace(count=128, sources=(port, port), results=(port,))
        single = render_ports([rule])
        self.assertEqual(single, render_ports([rule, rule]))
        self.assertEqual(single.count("PortKind::Vector"), 1)


@unittest.skipUnless(os.environ.get("VMIPAT_TEST_ODS_JSON"), "requires the build's ODS export")
class ActualODSContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schemas = load_schemas(Path(os.environ["VMIPAT_TEST_ODS_JSON"]))
        cls.checker = Path(os.environ["VMIPAT_TEST_TYPE_CHECKER"])

    def test_parameterized_dialect_types(self):
        from framework.model.spec_types import mask_type, vector_type, render_cpp_type
        pointer = pto.ptr(elementType=builtin.f32, memorySpace=pto.attrs.address_space.vec)
        self.assertEqual(pointer.kind, "pointer")
        self.assertEqual(pointer.parameters, (builtin.f32, pto.attrs.address_space.vec))
        with self.assertRaisesRegex(TypeError, "pointer element"):
            pto.ptr(elementType="f32", memorySpace=pto.attrs.address_space.vec)
        with self.assertRaisesRegex(TypeError, "pointer address space"):
            pto.ptr(elementType=builtin.f32, memorySpace="vec")
        self.assertEqual(pto.vreg(elementCount=64, elementType=builtin.f32), vector_type(64, builtin.f32))
        self.assertEqual(pto.mask(granularity=MaskGranularity.B16), mask_type(16))
        self.assertIn("PtrType::get", render_cpp_type(pointer))
        with self.assertRaises(ValueError):
            pto.ptr(element=builtin.f32, memorySpace=pto.attrs.address_space.vec)
        with self.assertRaises(TypeError):
            pto.mask(granularity="b16")
        with self.assertRaises(ValueError):
            mask_type(7)

    def validate(self, rule, schema):
        rule.op = schema.name
        validate_rules([rule], {schema.name: schema}, self.checker)

    def test_enum_predicate_uses_dialect_identity(self):
        from framework.codegen.native_conditions import attribute_expr
        from framework.model.spec_types import EnumValue
        from vmipat_framework import EnumAttributeEquals
        value = pto.attrs.div_precision.intrinsic
        predicate = EnumAttributeEquals(value, value)
        code = attribute_expr("div_precision", predicate) + predicate.native_call().function.definition()
        self.assertIn(value.definition.cpp_class, code)
        self.assertIn(value.definition.enum_class, code)
        self.assertIn("if (!actual) { return true; }", code)
        with self.assertRaisesRegex(ValueError, "same ODS attribute"):
            EnumAttributeEquals(value, EnumValue("other", "div_precision", "intrinsic"))
        with self.assertRaises(TypeError):
            EnumAttributeEquals("intrinsic", "intrinsic")

    def test_root_integer_attribute_is_checked_by_ods(self):
        from framework.model.spec_types import NumericAttr
        schema = self.schemas["pto.vmi.create_group_mask"]
        rule = SimpleNamespace(pattern="group_attribute_contract", count=64,
                               sources=(), results=(), attributes=(("group_size", NumericAttr(8, builtin.i64)),))
        self.validate(rule, schema)
        for value in ("8 : i64", NumericAttr(8, builtin.i32)):
            rule.attributes = (("group_size", value),)
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "does not satisfy ODS"):
                self.validate(rule, schema)

    def test_ods_type_interfaces(self):
        from framework.model.spec_types import definition_of, ods_type
        definition = definition_of(pto.hif8)
        self.assertEqual(definition.cpp_class, "::mlir::pto::HiF8Type")
        self.assertEqual(definition.parameters, ())
        self.assertEqual(ods_type("!pto.ptr").parameters, ("elementType", "memorySpace"))
        self.assertIn(definition.cpp_class, scalar_test(pto.hif8))
        self.assertIn(definition.cpp_class, render_type(pto.hif8))
        self.assertEqual(Scalar[pto.hif8], ScalarSpec(pto.hif8))
        from vmipat_framework import ODSOps
        facade = ODSOps(None, self.schemas)
        self.assertEqual(facade.hif8, pto.hif8)
        self.assertEqual(facade.align, pto.align)

    def test_unknown_native_type_is_rejected(self):
        for value in (pto.missing_type, unknown.hif8, pto.ptr):
            with self.subTest(value=value.parameters), self.assertRaisesRegex(ValueError,
                "unknown ODS type|expects parameters"):
                render_type(value)

    def test_dialect_namespace_is_derived_from_ods(self):
        import json
        from framework.model.spec_types import load_type_definitions, type_spelling
        records = json.loads(Path(os.environ["VMIPAT_TEST_ODS_JSON"]).read_text())
        modified = dict(records)
        # Reuse real TypeDef records under a different dialect, including a
        # repeated mnemonic. No Python type-name or dialect inventory changes.
        for name, record in records.items():
            if isinstance(record, dict) and record.get("name") == "pto":
                modified["TestDialect"] = dict(record, name="renamed", cppNamespace="::renamed")
            if isinstance(record, dict) and "TypeDef" in record.get("!superclasses", ()):
                modified["Test_" + name] = dict(record, dialect={"def": "TestDialect"})
        try:
            load_type_definitions(modified)
            self.assertEqual(type_spelling(renamed.hif8), "!renamed.hif8")
            self.assertEqual(render_type(renamed.hif8), "::renamed::HiF8Type::get(b.getContext())")
            self.assertEqual(type_spelling(pto.hif8), "!pto.hif8")
            self.assertNotEqual(pto.hif8, renamed.hif8)
            pointer = renamed.ptr(elementType=builtin.f32, memorySpace=pto.attrs.address_space.vec)
            self.assertIn("::renamed::PtrType::get", render_type(pointer))

        finally:
            load_type_definitions(records)

    def test_parameterized_type_uses_ods_parameter_order(self):
        from framework.model.spec_types import render_cpp_type
        space = pto.attrs.address_space.vec
        first = pto.ptr(memorySpace=space, elementType=builtin.f16)
        second = pto.ptr(elementType=builtin.f16, memorySpace=space)
        self.assertEqual(first, second)
        self.assertEqual(render_cpp_type(first),
                         render_cpp_type(second))
        for arguments in ({"elementType": builtin.f16},
                          {"elementType": builtin.f16, "memorySpace": space, "extra": 1}):
            with self.subTest(arguments=arguments), self.assertRaisesRegex(ValueError, "expects parameters"):
                pto.ptr(**arguments)

    def test_parameterized_matcher_preserves_arguments(self):
        from framework.model.spec_types import render_cpp_type, type_spelling
        space = pto.attrs.address_space.vec
        first = pto.ptr(elementType=builtin.f16, memorySpace=space)
        second = pto.ptr(elementType=builtin.f32, memorySpace=space)
        expected = render_cpp_type(first, "type.getContext()")
        self.assertEqual(scalar_test(first), f"(type == {expected})")
        self.assertNotEqual(scalar_test(first), scalar_test(second))
        with self.assertRaisesRegex(ValueError, "expects parameters"):
            scalar_test(pto.ptr)
        with self.assertRaisesRegex(ValueError, "expects parameters"):
            pto.hif8(unexpected=1)
        with self.assertRaisesRegex(ValueError, "assembly printer"):
            type_spelling(pto.ptr)
        self.assertEqual(type_spelling(first), "!pto.ptr<f16, vec>")
        self.assertEqual(type_spelling(second), "!pto.ptr<f32, vec>")

    def test_storage_metadata_does_not_require_pattern_membership(self):
        from definitions.representations.type_expansion import STORAGE_BITS, storage_bits, physical_type
        self.assertNotIn(builtin.i64, STORAGE_BITS)
        self.assertEqual(storage_bits(builtin.i64), 64)
        self.assertEqual(physical_type(builtin.i64).count, 32)

    def test_string_attributes_use_plain_ods_contract(self):
        from framework.model.spec_types import mask_type
        from vmipat_framework import Graph, load_schemas
        schemas = load_schemas(Path(os.environ["VMIPAT_TEST_ODS_JSON"]))
        self.assertEqual(schemas["pto.pset_b8"].attrs[0].constraint, "StrAttr")
        graph = Graph(schemas, ())
        graph.emit("pto.pset_b8", operands={}, attrs={"pattern": "PAT_ALL"},
                   result_types=(mask_type(8),), role="predicateSetup")
        self.assertEqual(dict(graph.nodes[0].attrs)["pattern"], "PAT_ALL")

    def test_enum_symbols_come_from_ods(self):
        from framework.model.spec_types import render_enum
        space = pto.attrs.address_space.vec
        definition = space.definition
        symbol = dict(definition.cases)[space.case]
        self.assertEqual(render_enum(space, "ctx"),
                         f"{definition.cpp_class}::get(ctx, {definition.enum_class}::{symbol})")
        with self.assertRaisesRegex(ValueError, "unknown ODS enum case"):
            render_enum(pto.attrs.address_space.missing_case, "ctx")

    def test_storage_metadata_requires_an_ods_definition(self):
        import json
        from framework.model.spec_types import load_type_definitions
        from definitions.representations.type_expansion import STORAGE_BITS, MEMREF_INCOMPATIBLE_ELEMENTS
        records = json.loads(Path(os.environ["VMIPAT_TEST_ODS_JSON"]).read_text())
        self.assertEqual(STORAGE_BITS[pto.hif8], 8)
        self.assertEqual(STORAGE_BITS[pto.hif8x2], 16)
        self.assertEqual(STORAGE_BITS[pto.bf16x2], 32)
        self.assertNotIn(pto.hif8, MEMREF_INCOMPATIBLE_ELEMENTS)
        modified = dict(records)
        name = next(name for name, record in records.items()
                    if isinstance(record, dict) and "TypeDef" in record.get("!superclasses", ())
                    and record.get("mnemonic") == "hif8")
        modified[name] = dict(records[name], storageBits=0)
        try:
            load_type_definitions(modified)
            with self.assertRaisesRegex(ValueError, "ODS storage width missing"):
                STORAGE_BITS[pto.hif8]
        finally:
            load_type_definitions(records)

    def test_packing_relations_come_from_ods(self):
        from framework.model.spec_types import definition_of
        self.assertEqual(definition_of(pto.hif8).packed_elements, 1)
        for element in (pto.hif8x2, pto.bf16x2, pto.f4E1M2x2, pto.f4E2M1x2):
            self.assertEqual(definition_of(element).packed_elements, 2)
        self.assertIn("HiF8Type", definition_of(pto.hif8x2).packed_element_builder)
        self.assertIn("BF16", definition_of(pto.bf16x2).packed_element_builder)
        self.assertIsNone(definition_of(pto.f4E1M2x2).packed_element_builder)
        self.assertIsNone(definition_of(pto.f4E2M1x2).packed_element_builder)

    def test_generic_conversion_uses_real_cpp_predicate(self):
        # This predicate calls isPTOLowPrecisionType; Python does not interpret it.
        schemas = [
            schema
            for schema in self.schemas.values()
            if any(field.constraint == "PTO_GenericConversionFloatType" for field in schema.operands)
        ]
        self.assertTrue(schemas)
        schema = schemas[0]
        field = next(field for field in schema.operands
                     if field.constraint == "PTO_GenericConversionFloatType")
        schema = replace(schema, operands=(field,), results=())
        rule = SimpleNamespace(pattern="generic_float", count=64,
                               sources=(ScalarSpec(pto.hif8),), results=())
        self.validate(rule, schema)
        rule.sources = (ScalarSpec(builtin.i32),)
        with self.assertRaisesRegex(ValueError, "does not satisfy ODS"):
            self.validate(rule, schema)

    def test_actual_iota_operand_and_result_constraints(self):
        schema = self.schemas["pto.vmi.iota"]
        rule = SimpleNamespace(pattern="iota_contract", count=64,
                               sources=(ScalarSpec(builtin.i32),),
                               results=(VRegSpec(N, builtin.f32, layout_types.contiguous()),))
        self.validate(rule, schema)
        rule.sources = (MaskSpec(N, MaskGranularity.B32, layout_types.contiguous()),)
        with self.assertRaisesRegex(ValueError, r"operand\[0\].*does not satisfy ODS"):
            self.validate(rule, schema)
        rule.sources = (ScalarSpec(builtin.f32),)
        rule.results = (MaskSpec(N, MaskGranularity.B32, layout_types.contiguous()),)
        with self.assertRaisesRegex(ValueError, r"result\[0\].*does not satisfy ODS"):
            self.validate(rule, schema)

    def test_actual_offset_width_and_signedness(self):
        schema = self.schemas["pto.vmi.group_load"]
        offset = next(field for field in schema.operands if field.name == "offset")
        schema = replace(schema, operands=(offset,), results=())
        rule = SimpleNamespace(pattern="offset_contract", count=64, sources=(), results=())
        for scalar in (builtin.index, builtin.i32, builtin.i64):
            rule.sources = (ScalarSpec(scalar),)
            self.validate(rule, schema)
        for scalar in (builtin.i16, builtin.ui32, builtin.si64, builtin.f32):
            rule.sources = (ScalarSpec(scalar),)
            with self.subTest(scalar=scalar), self.assertRaisesRegex(ValueError, "does not satisfy ODS"):
                self.validate(rule, schema)

    def test_actual_variadic_port_checks_every_element(self):
        schema = self.schemas["pto.vmi.channel_merge"]
        vector = VRegSpec(64, builtin.f32, layout_types.contiguous())
        rule = SimpleNamespace(pattern="merge_contract", count=128,
                               sources=(vector, vector), results=(VRegSpec(N, builtin.f32,
                                   layout_types.deinterleaved(2)),))
        self.validate(rule, schema)
        rule.sources = (vector, ScalarSpec(builtin.i32))
        with self.assertRaisesRegex(ValueError, r"operand\[1\].*does not satisfy ODS"):
            self.validate(rule, schema)


if __name__ == "__main__":
    unittest.main()
