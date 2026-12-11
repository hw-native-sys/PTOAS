# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# RUN: %python %s

"""Regression coordinates at carrier-width and physical-part boundaries."""
from dataclasses import FrozenInstanceError
import unittest

from framework.model.spec_types import MaskGranularity

from framework.model.spec_layouts import layouts as layout_types, LayoutKind
from framework.model.spec_types import mask_type as physical_mask_type

from definitions.representations.arity_contract import mask_carrier, mask_windows, physical_parts_mask


def setup_module():
    import os
    from pathlib import Path
    from vmipat_framework import load_schemas
    load_schemas(Path(os.environ["VMIPAT_TEST_ODS_JSON"]))


setUpModule = setup_module


class MaskCarrierTest(unittest.TestCase):
    def test_granularity_is_validated_and_immutable(self):
        for value in ("invalid", "B64", "b16", 64):
            with self.subTest(value=value), self.assertRaises(ValueError):
                MaskGranularity(value)
        with self.assertRaises(AttributeError):
            _ = MaskGranularity.B64
        for value in (True, None, 16.0):
            with self.subTest(value=value), self.assertRaises(TypeError):
                MaskGranularity(value)
        granularity = MaskGranularity(16)
        table = {granularity: "present"}
        with self.assertRaises(FrozenInstanceError):
            granularity.value = "B32"
        self.assertEqual(table[MaskGranularity.B16], "present")
        self.assertEqual((granularity.bits, granularity.ods_value), (16, "b16"))

    def test_stride_exceeds_supported_carrier_width(self):
        carrier = mask_carrier(MaskGranularity.B32, layout_types.contiguous(lane_stride=4))
        self.assertEqual((carrier.bits, carrier.residual_stride, carrier.logical_capacity),
                         (32, 4, 16))
        windows = mask_windows(64, MaskGranularity.B32, layout_types.contiguous(lane_stride=4))
        self.assertEqual(len(windows), 4)
        self.assertEqual(windows[0][-1], (15, 60))
        self.assertEqual(windows[1][0], (16, 0))
        self.assertEqual(windows[-1][-1], (63, 60))

    def test_width_absorbs_stride_without_changing_old_positions(self):
        carrier = mask_carrier(MaskGranularity.B8, layout_types.contiguous(lane_stride=4))
        self.assertEqual((carrier.bits, carrier.residual_stride, carrier.logical_capacity),
                         (32, 1, 64))
        self.assertEqual(mask_windows(64, MaskGranularity.B8, layout_types.contiguous(lane_stride=4)),
                         (tuple((i, i) for i in range(64)),))

    def test_deinterleave_preserves_logical_order_across_chunks(self):
        windows = mask_windows(64, MaskGranularity.B32, layout_types.deinterleaved(2, lane_stride=4))
        self.assertEqual(windows[0], tuple((2 * i, 4 * i) for i in range(16)))
        self.assertEqual(windows[1], tuple((32 + 2 * i, 4 * i) for i in range(16)))
        self.assertEqual(windows[2], tuple((1 + 2 * i, 4 * i) for i in range(16)))
        self.assertEqual(windows[3], tuple((33 + 2 * i, 4 * i) for i in range(16)))

    def test_group_slots_and_absent_slots_alias(self):
        layout = layout_types.group(8, slots=8, lane_stride=4)
        self.assertEqual(physical_parts_mask(8, MaskGranularity.B32, layout), (physical_mask_type(32),))
        self.assertEqual(mask_windows(8, MaskGranularity.B32, layout),
                         (tuple((i, i * 4) for i in range(8)),))
        self.assertEqual(mask_windows(8, MaskGranularity.B32, layout_types.group(8)),
                         mask_windows(8, MaskGranularity.B32, layout_types.contiguous()))


    def test_absent_slots_data_alias_keeps_predicate_stride(self):
        # A compact data alias still has a b32 predicate carrier with holes.
        layout = layout_types.group(2, lane_stride=4)
        carrier = mask_carrier(MaskGranularity.B16, layout)
        self.assertEqual((carrier.bits, carrier.residual_stride), (32, 2))
        self.assertEqual(mask_windows(2, MaskGranularity.B16, layout), (((0, 0), (1, 2)),))
        self.assertEqual(physical_parts_mask(2, MaskGranularity.B16, layout), (physical_mask_type(32),))


if __name__ == "__main__":
    unittest.main()
