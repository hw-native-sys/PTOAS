# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Declarations and definitions derive from the same catalog data."""

import unittest
from catalog_text import render_catalog_storage, merge_batch, FragmentStorage
from vmipat_gen import BatchResult


class CatalogSplitTest(unittest.TestCase):
    def test_storage_is_owned_once_and_preserves_rows(self):
        rows = ['{example},\n']
        storage = "".join(render_catalog_storage(rows, {'"a"': 's0'}, {}, {}))
        self.assertIn('constexpr llvm::StringLiteral s0("a");', storage)
        self.assertIn('{example},\n', storage)
        self.assertEqual(storage.count('kVMIPATPatternStorage[]'), 1)
        self.assertIn('kVMIPATPatterns(kVMIPATPatternStorage);', storage)

    def test_batch_merge_remaps_symbols_without_rewriting_literals(self):
        fragments, roles, strings = {}, {}, {}
        first = BatchResult([["s0", "kVMIPATCostRoles0", "kVMIPATFragment0"]],
                 {"graph-a": FragmentStorage("kVMIPATFragment0", "encoded-a", 7)},
                 {"semantic": "kVMIPATCostRoles0"}, {'"a"': "s0"}, [], 0.0)
        second = BatchResult([["s0", 'llvm::StringLiteral("s0")',
                    "kVMIPATCostRoles0", "kVMIPATFragment0"]],
                  {"graph-a": FragmentStorage("kVMIPATFragment0", "encoded-a", 7)},
                  {"layout": "kVMIPATCostRoles0"}, {'"b"': "s0"}, [{"id": "b"}], 0.0)
        merge_batch(first, fragments, roles, strings)
        rows, summaries = merge_batch(second, fragments, roles, strings)
        self.assertEqual(rows, ['{s1,llvm::StringLiteral("s0"),'
                                'kVMIPATCostRoles1,kVMIPATFragment0},\n'])
        self.assertEqual(len(fragments), 1)
        self.assertEqual(len(roles), 2)
        self.assertEqual(summaries, [{"id": "b"}])


if __name__ == "__main__":
    unittest.main()
