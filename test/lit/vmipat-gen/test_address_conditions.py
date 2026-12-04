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
from itertools import product
from dataclasses import replace

import vmipat_gen as g
from vmipat_framework import AlignedAddress, Field, LoadPolicy, OpSchema, ReadEnvelope, Registry, Scalar, \
    StaticReadExtent


class AddressConditionsTest(unittest.TestCase):
    def test_supported_alignments_have_two_operands(self):
        for alignment, prefix in product((2, 4, 16, 32, 64, 128), ("aligned", "not_aligned")):
            registry = Registry({1})

            def load(source: Scalar["!pto.ptr<f32, ub>"], offset: Scalar["index"]) -> g.VReg[1, "f32", "contiguous"]:
                return ()

            registry.pattern("pto.vmi.load", N=(1,), where=AlignedAddress("source", "offset", bytes=alignment,
                negate=prefix.startswith("not_")))(load)

            rule = registry.rules[0]
            self.assertEqual(rule.operand_conditions, (("source,offset", f"{prefix}{alignment}"),))
            schema = OpSchema(
                "pto.vmi.load",
                (Field("source", "value", False, False), Field("offset", "value", False, False)),
                (),
                (Field("result", "value", False, False),),
                0,
            )
            g.validate_root(rule, {schema.name: schema})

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

        @registry.pattern("pto.vmi.load", N=(1,), where={"source,offset": ("aligned4", "not_aligned32")})
        def load(source: Scalar["!pto.ptr<f32, ub>"], offset: Scalar["index"]) -> g.VReg[1, "f32", "contiguous"]:
            return ()

        self.assertEqual(
            registry.rules[0].operand_conditions, (("source,offset", "aligned4"), ("source,offset", "not_aligned32"))
        )

    def test_read_envelope_conjunction(self):
        registry = Registry({1})

        @registry.pattern("pto.vmi.load", N=(1,), where={"source,offset": ("aligned32", ReadEnvelope(128, 8))})
        def load(source: Scalar["!pto.ptr<f32, ub>"], offset: Scalar["index"]) -> g.VReg[1, "f32", "contiguous"]:
            return ()

        self.assertEqual(
            registry.rules[0].operand_conditions,
            (("source,offset", "aligned32"), ("source,offset", "read_envelope:128:8:0")),
        )

    def test_read_envelope_bounds(self):
        for values in ((0, 1), (8, 16), (2**63, 8), (-1, 8), (32, 8, 64)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                ReadEnvelope(*values)
        self.assertEqual(ReadEnvelope(256, 8, 32).encode(), "read_envelope:256:8:32")

    def test_load_policy_conjunction(self):
        registry = Registry({64})

        @registry.pattern(
            "pto.vmi.load", N=(64,), where={"source,offset": (LoadPolicy("non_error"), ReadEnvelope(256, 128))}
        )
        def load(source: Scalar["!pto.ptr<f16, ub>"], offset: Scalar["index"]) -> g.VReg[64, "f16", "contiguous"]:
            return ()

        self.assertEqual(
            registry.rules[0].operand_conditions,
            (("source,offset", "load_policy:non_error"), ("source,offset", "read_envelope:256:128:0")),
        )
        for invalid in ("warn", "policy", "", None):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                LoadPolicy(invalid)

    def test_affine_read_envelope(self):
        self.assertEqual(ReadEnvelope(256, 256, 32, stride_multiplier=3).encode(), "read_envelope:256:256:32:3")
        self.assertEqual(ReadEnvelope(256, 256, 32, stride_multiplier=0).encode(), "read_envelope:256:256:32:0")
        for multiplier in (-1, 2**63, True, 1.5):
            with self.subTest(multiplier=multiplier), self.assertRaises(ValueError):
                ReadEnvelope(256, 256, 32, stride_multiplier=multiplier)

    def test_unsigned_stride_read_envelope(self):
        self.assertEqual(
            ReadEnvelope(256, 256, 32, stride_multiplier=3, stride_interpretation="unsigned").encode(),
            "read_envelope:256:256:32:3:unsigned",
        )
        # Explicit signed is canonicalized to the legacy five-field form so an
        # old consumer keeps parsing it.
        self.assertEqual(
            ReadEnvelope(256, 256, 32, stride_multiplier=3, stride_interpretation="signed").encode(),
            "read_envelope:256:256:32:3",
        )

    def test_mixed_stride_read_envelope(self):
        self.assertEqual(
            ReadEnvelope(32, 32, stride_multiplier=64, unsigned_stride_multiplier=56).encode(),
            "read_envelope:32:32:0:64:signed:56",
        )
        for multiplier in (-1, 2**63, True, 1.5):
            with self.subTest(multiplier=multiplier), self.assertRaises(ValueError):
                ReadEnvelope(32, 32, stride_multiplier=64, unsigned_stride_multiplier=multiplier)
        with self.assertRaises(ValueError):
            ReadEnvelope(32, 32, unsigned_stride_multiplier=1)

    def test_stride_interpretation_validation(self):
        for interpretation in ("U", "", "signed ", None, 1):
            with self.subTest(interpretation=interpretation), self.assertRaises(ValueError):
                ReadEnvelope(256, 256, 32, stride_multiplier=3, stride_interpretation=interpretation)
        # The declaration is meaningless without an affine stride and must not
        # be accepted on a non-affine descriptor.
        for values in ((256, 256, 32), (256, 256, 32, None)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                ReadEnvelope(*values, stride_interpretation="unsigned")

    def test_unsigned_stride_registry_pattern(self):
        registry = Registry({1})

        @registry.pattern(
            "pto.vmi.load",
            N=(1,),
            where={
                "source,offset,stride": ReadEnvelope(
                    32, 32, 32, stride_multiplier=120, stride_interpretation="unsigned"
                )
            },
        )
        def load(
            source: Scalar["!pto.ptr<f32, ub>"], offset: Scalar["index"], stride: Scalar["index"]
        ) -> g.VReg[1, "f32", "contiguous"]:
            return ()

        self.assertEqual(
            registry.rules[0].operand_conditions, (("source,offset,stride", "read_envelope:32:32:32:120:unsigned"),)
        )
        schema = OpSchema(
            "pto.vmi.load",
            tuple(Field(name, "value", False, False) for name in ("source", "offset", "stride")),
            (),
            (Field("result", "value", False, False),),
            0,
        )
        g.validate_root(registry.rules[0], {schema.name: schema})

    def test_affine_operand_arity(self):
        registry = Registry({1})

        @registry.pattern("pto.vmi.load", N=(1,), where={"source,offset,stride": ReadEnvelope(256, 256, 32, 1)})
        def load(
            source: Scalar["!pto.ptr<f32, ub>"], offset: Scalar["index"], stride: Scalar["index"]
        ) -> g.VReg[1, "f32", "contiguous"]:
            return ()

        schema = OpSchema(
            "pto.vmi.load",
            tuple(Field(name, "value", False, False) for name in ("source", "offset", "stride")),
            (),
            (Field("result", "value", False, False),),
            0,
        )
        rule = registry.rules[0]
        g.validate_root(rule, {schema.name: schema})
        for value in ("read_envelope:256:256:32:1:unsigned", "read_envelope:256:256:32:1:signed"):
            with self.subTest(value=value):
                g.validate_root(
                    replace(rule, operand_conditions=(("source,offset,stride", value),)), {schema.name: schema}
                )
        bad = (
            ("source,offset", "read_envelope:256:256:32:1"),
            ("source,offset,stride", "read_envelope:256:256:32"),
            ("source,offset,stride", "read_envelope:256:256:32:1:2"),
            ("source,offset,stride", "read_envelope:256:256:32:1:unsigned:extra"),
            ("source,offset,stride", "read_envelope:256:256:32:1:maybe"),
            ("source,offset,stride", "read_envelope:256:256:32:-1"),
            ("source,offset,stride", "read_envelope:256:256:32:9223372036854775808"),
            ("source,offset,stride", "read_envelope:0:0:0:1"),
            ("source,offset,stride", "read_envelope:8:16:0:1"),
            ("source,offset,stride", "read_envelope:256:256:64:1"),
            ("source,offset,unknown", "read_envelope:256:256:32:1"),
        )
        for condition in bad:
            with self.subTest(condition=condition), self.assertRaises(ValueError):
                g.validate_root(replace(rule, operand_conditions=(condition,)), {schema.name: schema})

    def test_static_extent_validation(self):
        registry = Registry({1})

        @registry.pattern("pto.vmi.load", N=(1,), where={"source,offset": StaticReadExtent(64)})
        def load(source: Scalar["memref<128xf32>"], offset: Scalar["index"]) -> g.VReg[1, "f32", "contiguous"]:
            return ()

        rule = registry.rules[0]
        schema = OpSchema(
            "pto.vmi.load",
            (Field("source", "value", False, False), Field("offset", "value", False, False)),
            (),
            (Field("result", "value", False, False),),
            0,
        )
        g.validate_root(rule, {schema.name: schema})
        for extent in (0, -1, 2**63, True):
            with self.subTest(extent=extent), self.assertRaises(ValueError):
                StaticReadExtent(extent)
        for operands in ("source", "source,unknown", "source,offset,offset"):
            with self.subTest(operands=operands), self.assertRaises(ValueError):
                g.validate_root(
                    replace(rule, operand_conditions=((operands, "static_read_extent:64"),)), {schema.name: schema}
                )

    def test_bad_alignment_is_rejected(self):
        for condition in ("aligned0", "aligned3", "aligned256", "not_aligned"):
            with self.subTest(condition=condition), self.assertRaises(ValueError):
                Registry({1}).pattern("pto.vmi.load", N=(1,), where={"source,offset": condition})


if __name__ == "__main__":
    unittest.main()
