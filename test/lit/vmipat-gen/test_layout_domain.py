# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# RUN: %python %s

"""The logical count domain must not accidentally widen group layout axes."""
import unittest
from itertools import product

from framework.model.spec_types import MaskGranularity

from framework.model.spec_layouts import layouts as layout_types, LayoutKind

from definitions.representations.arity_contract import physical_arity, validate_layout_domain


class LayoutDomainTest(unittest.TestCase):
    def test_layout_text_is_not_an_authoring_input(self):
        from definitions.representations.arity_contract import layout_fields
        from framework.model.spec_types import builtin
        from vmipat_framework import MaskSpec, VRegSpec
        text = str(layout_types.contiguous())
        with self.assertRaisesRegex(TypeError, "structured"):
            layout_fields(text)
        with self.assertRaisesRegex(TypeError, "structured"):
            VRegSpec(64, builtin.f32, text)
        with self.assertRaisesRegex(TypeError, "structured"):
            MaskSpec(64, MaskGranularity.B32, text)
        with self.assertRaisesRegex(TypeError, "MaskGranularity"):
            MaskSpec(64, "b32", layout_types.contiguous())

    def test_omitted_fields_are_distinct_from_explicit_defaults(self):
        omitted = layout_types.group(8)
        explicit_zero = layout_types.group(8, slots=0)
        self.assertNotEqual(omitted, explicit_zero)
        validate_layout_domain(8, omitted)
        with self.assertRaises(ValueError):
            validate_layout_domain(8, explicit_zero)
        implicit_stride = layout_types.contiguous()
        explicit_stride = layout_types.contiguous(lane_stride=1)
        self.assertNotEqual(implicit_stride, explicit_stride)
        self.assertEqual(implicit_stride.fields, explicit_stride.fields)
        self.assertEqual(str(explicit_stride), "contiguous, lane_stride = 1")

    def test_large_counts_are_valid_dense_counts(self):
        for count, layout in product(
            (64, 128, 256), (layout_types.contiguous(), layout_types.contiguous(lane_stride=4),
                layout_types.deinterleaved(4))
        ):
            with self.subTest(count=count, layout=layout):
                validate_layout_domain(count, layout)

    def test_large_counts_are_not_group_counts(self):
        for count in (64, 128, 256):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "num_groups"):
                validate_layout_domain(count, layout_types.group(count, slots=8))

    def test_legal_groups_include_absent_slots_alias(self):
        for count, (slots, stride) in product((1, 2, 4, 8), ((None, None), (1, None), (8, 4))):
            with self.subTest(count=count, slots=slots, stride=stride):
                validate_layout_domain(count, layout_types.group(count, slots=slots, lane_stride=stride))

    def test_physical_arity_rejects_invalid_domain_before_arithmetic(self):
        cases = (
            (130, layout_types.contiguous()),
            (4, layout_types.contiguous(lane_stride=4611686018427387904)),
            (8, layout_types.group(8, slots=2)),
            (8, layout_types.group(4, slots=1)),
            (64, layout_types.group(64, slots=8)),
            (8, layout_types.deinterleaved(3)),
        )
        for (count, layout), mask in product(cases, (False, True)):
            with self.subTest(count=count, layout=layout, mask=mask):
                with self.assertRaises(ValueError):
                    physical_arity(count, 64, layout, mask=mask)

    def test_invalid_axes_and_group_count_mismatch(self):
        cases = (
            (130, layout_types.contiguous()),
            (8, layout_types.contiguous(lane_stride=3)),
            (8, layout_types.group(4)),
            (8, layout_types.group(8, slots=2)),
            (8, layout_types.group(8, slots=0)),
            (8, layout_types.deinterleaved(3)),
        )
        for count, layout in cases:
            with self.subTest(count=count, layout=layout), self.assertRaises(ValueError):
                validate_layout_domain(count, layout)


if __name__ == "__main__":
    unittest.main()
