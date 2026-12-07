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

from arity_contract import physical_arity, validate_layout_domain


class LayoutDomainTest(unittest.TestCase):
    def test_large_counts_are_valid_dense_counts(self):
        for count, layout in product(
            (64, 128, 256), ("contiguous", "contiguous, lane_stride = 4", "deinterleaved = 4")
        ):
            with self.subTest(count=count, layout=layout):
                validate_layout_domain(count, layout)

    def test_large_counts_are_not_group_counts(self):
        for count in (64, 128, 256):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "num_groups"):
                validate_layout_domain(count, f"num_groups = {count}, slots = 8")

    def test_legal_groups_include_absent_slots_alias(self):
        for count, suffix in product((1, 2, 4, 8), ("", ", slots = 1", ", slots = 8, lane_stride = 4")):
            with self.subTest(count=count, suffix=suffix):
                validate_layout_domain(count, f"num_groups = {count}{suffix}")

    def test_physical_arity_rejects_invalid_domain_before_arithmetic(self):
        cases = (
            (130, "contiguous"),
            (4, "contiguous, lane_stride = 4611686018427387904"),
            (8, "num_groups = 8, slots = 2"),
            (8, "num_groups = 4, slots = 1"),
            (64, "num_groups = 64, slots = 8"),
            (8, "deinterleaved = 3"),
        )
        for (count, layout), mask in product(cases, (False, True)):
            with self.subTest(count=count, layout=layout, mask=mask):
                with self.assertRaises(ValueError):
                    physical_arity(count, 64, layout, mask=mask)

    def test_invalid_axes_and_group_count_mismatch(self):
        cases = (
            (130, "contiguous"),
            (8, "contiguous, lane_stride = 3"),
            (8, "num_groups = 4"),
            (8, "num_groups = 8, slots = 2"),
            (8, "num_groups = 8, slots = 0"),
            (8, "deinterleaved = 3"),
        )
        for count, layout in cases:
            with self.subTest(count=count, layout=layout), self.assertRaises(ValueError):
                validate_layout_domain(count, layout)


if __name__ == "__main__":
    unittest.main()
