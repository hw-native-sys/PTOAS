# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# RUN: %python %s

"""Regression coordinates at carrier-width and physical-part boundaries."""

import unittest

from arity_contract import mask_carrier, mask_windows, physical_parts_mask


class MaskCarrierTest(unittest.TestCase):
    def test_stride_exceeds_supported_carrier_width(self):
        carrier = mask_carrier("b32", "contiguous, lane_stride = 4")
        self.assertEqual((carrier.bits, carrier.residual_stride, carrier.logical_capacity),
                         (32, 4, 16))
        windows = mask_windows(64, "b32", "contiguous, lane_stride = 4")
        self.assertEqual(len(windows), 4)
        self.assertEqual(windows[0][-1], (15, 60))
        self.assertEqual(windows[1][0], (16, 0))
        self.assertEqual(windows[-1][-1], (63, 60))

    def test_width_absorbs_stride_without_changing_old_positions(self):
        carrier = mask_carrier("b8", "contiguous, lane_stride = 4")
        self.assertEqual((carrier.bits, carrier.residual_stride, carrier.logical_capacity),
                         (32, 1, 64))
        self.assertEqual(mask_windows(64, "b8", "contiguous, lane_stride = 4"),
                         (tuple((i, i) for i in range(64)),))

    def test_deinterleave_preserves_logical_order_across_chunks(self):
        windows = mask_windows(64, "b32", "deinterleaved = 2, lane_stride = 4")
        self.assertEqual(windows[0], tuple((2 * i, 4 * i) for i in range(16)))
        self.assertEqual(windows[1], tuple((32 + 2 * i, 4 * i) for i in range(16)))
        self.assertEqual(windows[2], tuple((1 + 2 * i, 4 * i) for i in range(16)))
        self.assertEqual(windows[3], tuple((33 + 2 * i, 4 * i) for i in range(16)))

    def test_group_slots_and_absent_slots_alias(self):
        layout = "num_groups = 8, slots = 8, lane_stride = 4"
        self.assertEqual(physical_parts_mask(8, "b32", layout), ("!pto.mask<b32>",))
        self.assertEqual(mask_windows(8, "b32", layout),
                         (tuple((i, i * 4) for i in range(8)),))
        self.assertEqual(mask_windows(8, "b32", "num_groups = 8"),
                         mask_windows(8, "b32", "contiguous"))


    def test_absent_slots_data_alias_keeps_predicate_stride(self):
        # A compact data alias still has a b32 predicate carrier with holes.
        layout = "num_groups = 2, lane_stride = 4"
        carrier = mask_carrier("b16", layout)
        self.assertEqual((carrier.bits, carrier.residual_stride), (32, 2))
        self.assertEqual(mask_windows(2, "b16", layout), (((0, 0), (1, 2)),))
        self.assertEqual(physical_parts_mask(2, "b16", layout), ("!pto.mask<b32>",))


if __name__ == "__main__":
    unittest.main()
