# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# RUN: %python %s

"""Check generic address conditions at the ODS validation boundary."""

import unittest
import os
from pathlib import Path
from itertools import product
from dataclasses import replace

from framework.model.spec_layouts import layouts as layout_types, LayoutKind
from vmipat_framework import StrideInterpretation
from framework.model.spec_types import builtin, pto

from framework.validation.pattern_validation import validate_root
from framework.model.pattern_model import VReg
from vmipat_framework import (
    AlignedAddress,
    Field,
    IdentityMemRef,
    LoadPolicy,
    OpSchema,
    ReadEnvelope,
    Registry,
    Scalar,
    StaticReadExtent,
    load_schemas,
)


def setup_module():
    load_schemas(Path(os.environ["VMIPAT_TEST_ODS_JSON"]))


setUpModule = setup_module


class AddressConditionsTest(unittest.TestCase):
    def test_supported_alignments_have_two_operands(self):
        for alignment, prefix in product((2, 4, 16, 32, 64, 128), ("aligned", "not_aligned")):
            registry = Registry({1})

            def load(
                source: Scalar[pto.ptr(elementType=builtin.f32, memorySpace=pto.attrs.address_space.vec)],
                    offset: Scalar[builtin.index]
            ) -> VReg[1, builtin.f32, layout_types.contiguous()]:
                return ()

            registry.pattern("pto.vmi.load", N=(1,), where=AlignedAddress("source", "offset", bytes=alignment,
                negate=prefix.startswith("not_")))(load)

            rule = registry.rules[0]
            self.assertEqual(rule.operand_conditions, ((('source',
                'offset'), AlignedAddress("source", "offset", alignment, negate=prefix.startswith("not_"))),))
            schema = OpSchema(
                "pto.vmi.load",
                (Field("source", "value", False, False), Field("offset", "value", False, False)),
                (),
                (Field("result", "value", False, False),),
                0,
            )
            validate_root(rule, {schema.name: schema})

    def test_structured_address_validation(self):
        for value in (0, 3, 256, True, 2.0):
            with self.subTest(value=value), self.assertRaises(ValueError):
                AlignedAddress("source", "offset", bytes=value)
        with self.assertRaises(ValueError):
            AlignedAddress("source,offset", "offset", bytes=32)
        with self.assertRaises(ValueError):
            Registry({1}).pattern(
                "pto.vmi.load", N=(1,),
                where={"offset,source": AlignedAddress("source", "offset", bytes=32)},
            )

    def test_natural_alignment_and_block_exclusion(self):
        registry = Registry({1})

        @registry.pattern("pto.vmi.load", N=(1,), where={('source',
            'offset'): (AlignedAddress("source", "offset", 4), AlignedAddress("source", "offset", 32, negate=True))})
        def load(
            source: Scalar[pto.ptr(elementType=builtin.f32, memorySpace=pto.attrs.address_space.vec)],
                offset: Scalar[builtin.index]
        ) -> VReg[1, builtin.f32, layout_types.contiguous()]:
            return ()

        self.assertEqual(
            registry.rules[0].operand_conditions, ((('source', 'offset'),
                AlignedAddress("source", "offset", 4)), (('source',
                    'offset'), AlignedAddress("source", "offset", 32, negate=True)))
        )

    def test_read_envelope_conjunction(self):
        registry = Registry({1})

        @registry.pattern(
            "pto.vmi.load", N=(1,), where={('source', 'offset'): (AlignedAddress("source",
                "offset", 32), ReadEnvelope(128, 8))}
        )
        def load(
            source: Scalar[pto.ptr(elementType=builtin.f32, memorySpace=pto.attrs.address_space.vec)],
                offset: Scalar[builtin.index]
        ) -> VReg[1, builtin.f32, layout_types.contiguous()]:
            return ()

        self.assertEqual(
            registry.rules[0].operand_conditions,
            ((('source', 'offset'), AlignedAddress("source", "offset",
                32)), (('source', 'offset'), ReadEnvelope(128, 8, 0))),
        )

    def test_read_envelope_bounds(self):
        for values in ((0, 1), (8, 16), (2**63, 8), (-1, 8), (32, 8, 64)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                ReadEnvelope(*values)

    def test_load_policy_conjunction(self):
        registry = Registry({64})

        @registry.pattern(
            "pto.vmi.load", N=(64,), where={('source', 'offset'): (LoadPolicy("non_error"), ReadEnvelope(256, 128))}
        )
        def load(
            source: Scalar[pto.ptr(elementType=builtin.f16, memorySpace=pto.attrs.address_space.vec)],
                offset: Scalar[builtin.index]
        ) -> VReg[64, builtin.f16, layout_types.contiguous()]:
            return ()

        self.assertEqual(
            registry.rules[0].operand_conditions,
            ((('source', 'offset'), LoadPolicy("non_error")), (('source', 'offset'), ReadEnvelope(256, 128, 0))),
        )
        for invalid in ("warn", "policy", "", None):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                LoadPolicy(invalid)

    def test_affine_read_envelope(self):
        self.assertEqual(ReadEnvelope(256, 256, 32, stride_multiplier=3), ReadEnvelope(256, 256, 32, 3))
        self.assertEqual(ReadEnvelope(256, 256, 32, stride_multiplier=0), ReadEnvelope(256, 256, 32, 0))
        for multiplier in (-1, 2**63, True, 1.5):
            with self.subTest(multiplier=multiplier), self.assertRaises(ValueError):
                ReadEnvelope(256, 256, 32, stride_multiplier=multiplier)

    def test_unsigned_stride_read_envelope(self):
        self.assertEqual(
            ReadEnvelope(256, 256, 32, stride_multiplier=3, stride_interpretation=StrideInterpretation.UNSIGNED),
            ReadEnvelope(256, 256, 32, 3, StrideInterpretation.UNSIGNED),
        )
        # Explicit signed and default signed carry the same native contract.
        self.assertEqual(
            ReadEnvelope(256, 256, 32, stride_multiplier=3, stride_interpretation=StrideInterpretation.SIGNED),
            ReadEnvelope(256, 256, 32, 3),
        )

    def test_mixed_stride_read_envelope(self):
        self.assertEqual(
            ReadEnvelope(32, 32, stride_multiplier=64, unsigned_stride_multiplier=56),
            ReadEnvelope(32, 32, 0, 64, StrideInterpretation.SIGNED, 56),
        )
        for multiplier in (-1, 2**63, True, 1.5):
            with self.subTest(multiplier=multiplier), self.assertRaises(ValueError):
                ReadEnvelope(32, 32, stride_multiplier=64, unsigned_stride_multiplier=multiplier)
        with self.assertRaises(ValueError):
            ReadEnvelope(32, 32, unsigned_stride_multiplier=1)

    def test_stride_interpretation_validation(self):
        for interpretation in ("U", "", "signed", "unsigned", "signed ", None, 1):
            with self.subTest(interpretation=interpretation), self.assertRaises(ValueError):
                ReadEnvelope(256, 256, 32, stride_multiplier=3, stride_interpretation=interpretation)
        # The declaration is meaningless without an affine stride and must not
        # be accepted on a non-affine descriptor.
        for values in ((256, 256, 32), (256, 256, 32, None)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                ReadEnvelope(*values, stride_interpretation=StrideInterpretation.UNSIGNED)

    def test_unsigned_stride_registry_pattern(self):
        registry = Registry({1})

        @registry.pattern(
            "pto.vmi.load",
            N=(1,),
            where={
                ('source', 'offset', 'stride'): ReadEnvelope(
                    32, 32, 32, stride_multiplier=120, stride_interpretation=StrideInterpretation.UNSIGNED
                )
            },
        )
        def load(
            source: Scalar[pto.ptr(elementType=builtin.f32, memorySpace=pto.attrs.address_space.vec)],
            offset: Scalar[builtin.index],
            stride: Scalar[builtin.index],
        ) -> VReg[1, builtin.f32, layout_types.contiguous()]:
            return ()

        self.assertEqual(
            registry.rules[0].operand_conditions, ((('source', 'offset',
                'stride'), ReadEnvelope(32, 32, 32, 120, StrideInterpretation.UNSIGNED)),)
        )
        schema = OpSchema(
            "pto.vmi.load",
            tuple(Field(name, "value", False, False) for name in ("source", "offset", "stride")),
            (),
            (Field("result", "value", False, False),),
            0,
        )
        validate_root(registry.rules[0], {schema.name: schema})

    def test_affine_operand_arity(self):
        registry = Registry({1})

        @registry.pattern("pto.vmi.load", N=(1,), where={('source', 'offset', 'stride'): ReadEnvelope(256, 256, 32, 1)})
        def load(
            source: Scalar[pto.ptr(elementType=builtin.f32, memorySpace=pto.attrs.address_space.vec)],
            offset: Scalar[builtin.index],
            stride: Scalar[builtin.index],
        ) -> VReg[1, builtin.f32, layout_types.contiguous()]:
            return ()

        schema = OpSchema(
            "pto.vmi.load",
            tuple(Field(name, "value", False, False) for name in ("source", "offset", "stride")),
            (),
            (Field("result", "value", False, False),),
            0,
        )
        rule = registry.rules[0]
        validate_root(rule, {schema.name: schema})
        for value in (ReadEnvelope(256, 256, 32, 1, StrideInterpretation.UNSIGNED),
            ReadEnvelope(256, 256, 32, 1, StrideInterpretation.SIGNED)):
            with self.subTest(value=value):
                validate_root(
                    replace(rule, operand_conditions=((('source', 'offset', 'stride'), value),)), {schema.name: schema}
                )
        bad = (
            (('source', 'offset'), ReadEnvelope(256, 256, 32, 1)),
            (('source', 'offset', 'stride'), ReadEnvelope(256, 256, 32)),
            (('source', 'offset', 'stride'), "read_envelope:256:256:32:1:2"),
            (('source', 'offset', 'stride'), "read_envelope:256:256:32:1:unsigned:extra"),
            (('source', 'offset', 'stride'), "read_envelope:256:256:32:1:maybe"),
            (('source', 'offset', 'stride'), "read_envelope:256:256:32:-1"),
            (('source', 'offset', 'stride'), "read_envelope:256:256:32:9223372036854775808"),
            (('source', 'offset', 'stride'), "read_envelope:0:0:0:1"),
            (('source', 'offset', 'stride'), "read_envelope:8:16:0:1"),
            (('source', 'offset', 'stride'), "read_envelope:256:256:64:1"),
            (('source', 'offset', 'unknown'), ReadEnvelope(256, 256, 32, 1)),
        )
        for condition in bad:
            with self.subTest(condition=condition), self.assertRaises(ValueError):
                validate_root(replace(rule, operand_conditions=(condition,)), {schema.name: schema})

    def test_static_extent_validation(self):
        registry = Registry({1})

        @registry.pattern("pto.vmi.load", N=(1,), where={('source', 'offset'): StaticReadExtent(64)})
        def load(
            source: IdentityMemRef[pto.ptr(elementType=builtin.f32, memorySpace=pto.attrs.address_space.vec)],
            offset: Scalar[builtin.index]
        ) -> VReg[1, builtin.f32, layout_types.contiguous()]:
            return ()

        rule = registry.rules[0]
        schema = OpSchema(
            "pto.vmi.load",
            (Field("source", "value", False, False), Field("offset", "value", False, False)),
            (),
            (Field("result", "value", False, False),),
            0,
        )
        validate_root(rule, {schema.name: schema})
        for extent in (0, -1, 2**63, True):
            with self.subTest(extent=extent), self.assertRaises(ValueError):
                StaticReadExtent(extent)
        for operands in ("source", ('source', 'unknown'), ('source', 'offset', 'offset')):
            with self.subTest(operands=operands), self.assertRaises(ValueError):
                validate_root(
                    replace(rule, operand_conditions=((operands, StaticReadExtent(64)),)), {schema.name: schema}
                )

    def test_native_conditions_consume_objects(self):
        from framework.codegen.native_conditions import operand_expr, _read_envelope
        from vmipat_framework import ConstantRange, NonConstant, Positive
        self.assertEqual(operand_expr((0, 1), AlignedAddress("source", "offset", 32)),
                         "nativeAddressAlignment(op, 0, 1, 32, false)")
        from definitions.constraints.native_api import CONSTANT_RANGE, NON_CONSTANT, POSITIVE
        self.assertEqual(operand_expr((2,), ConstantRange(1, 8, 2, True)),
                         f"{CONSTANT_RANGE.symbol}(op->getOperand(2), 1LL, 8LL, 2LL, true)")
        self.assertEqual(operand_expr((3,), NonConstant()), f"{NON_CONSTANT.symbol}(op->getOperand(3))")
        self.assertEqual(operand_expr((3,), Positive(allow_dynamic=True)),
                         f"{POSITIVE.symbol}(op->getOperand(3), true)")
        code = " ".join(_read_envelope((0, 1, 2), ReadEnvelope(32, 32, 32, 3, StrideInterpretation.UNSIGNED, 5)))
        self.assertIn("32LL, 32LL, 32LL, op->getOperand(2), 3LL", code)
        self.assertIn("PTOReadEnvelopeStrideInterpretation::Unsigned, 5LL", code)
        for value in ("aligned32", "range:1:8:2", "read_envelope:32:32:0"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                Registry({1}).pattern("pto.vmi.load", N=(1,), where={('source', 'offset'): value})

    def test_bad_alignment_is_rejected(self):
        for condition in ("aligned0", "aligned3", "aligned256", "not_aligned"):
            with self.subTest(condition=condition), self.assertRaises(ValueError):
                Registry({1}).pattern("pto.vmi.load", N=(1,), where={('source', 'offset'): condition})


if __name__ == "__main__":
    unittest.main()
