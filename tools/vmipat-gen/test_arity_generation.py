# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Generated physical block axis stays aligned with the Python contract."""

import unittest

from arity_contract import block_elems, render_cpp


class BlockElemsTest(unittest.TestCase):
    def test_block_layout_splits_carrier_into_eight_blocks(self):
        for lanes in (8, 16, 64, 128, 256):
            self.assertEqual(block_elems(lanes, "block_deinterleaved"), lanes // 8)

    def test_other_layouts_have_one_block(self):
        self.assertEqual(block_elems(64, "contiguous"), 1)
        self.assertEqual(block_elems(64, "num_groups"), 1)

    def test_block_capacity_must_fill_whole_blocks(self):
        with self.assertRaises(ValueError):
            block_elems(12, "block_deinterleaved")
        with self.assertRaises(ValueError):
            block_elems(0, "block_deinterleaved")

    def test_generated_cpp_owns_the_block_axis(self):
        generated = render_cpp()
        self.assertIn("mlir::pto::getVMILayoutBlockElems", generated)
        self.assertIn("isBlockDeinterleaved()", generated)
        self.assertNotIn("kVCGBlocksPerPart", generated)


if __name__ == "__main__":
    unittest.main()
