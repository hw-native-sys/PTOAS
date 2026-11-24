# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Reject unrelated selected IDs when checking reduction solver output."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools/vmipat-gen"))
from check_vmipat_reductions import selected_pattern


class ReductionSelectionTest(unittest.TestCase):
    root = "pto.vmi.group_reduce_addf"

    def test_custom_and_generic_root(self):
        for op in (self.root, f'"{self.root}"'):
            with self.subTest(op=op):
                line = f'%0 = {op} %arg0 {{pto.vmipat.selected = "candidate"}}'
                self.assertEqual(selected_pattern(line, self.root, "f"), "candidate")

    def test_unrelated_or_missing_selection_is_rejected(self):
        for block in (
            '%0 = pto.vmi.ensure_layout %a {pto.vmipat.selected = "bridge"}',
            f'%0 = {self.root}_other %a {{pto.vmipat.selected = "wrong"}}',
            f'%0 = {self.root} %a\n%1 = pto.vmi.ensure_layout %0 '
            '{pto.vmipat.selected = "bridge"}',
            f'// {self.root} {{pto.vmipat.selected = "comment"}}',
            f'func.func @{self.root}() attributes {{pto.vmipat.selected = "function"}}',
        ):
            with self.subTest(block=block), self.assertRaises(ValueError):
                selected_pattern(block, self.root, "f")

    def test_ambiguous_roots_are_rejected(self):
        line = f'%0 = {self.root} %a {{pto.vmipat.selected = "candidate"}}'
        with self.assertRaises(ValueError):
            selected_pattern(line + "\n" + line, self.root, "f")


if __name__ == "__main__":
    unittest.main()
