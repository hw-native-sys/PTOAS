# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Independent logical type/count coverage of natural widening candidates."""
import unittest
from patterns import integer_extension
from type_expansion import physical_type
from vmipat_framework import Registry, VReg, N
from registration_test_support import REGISTERED_ROOTS

class IntegerExtensionCompletionTest(unittest.TestCase):
    def test_all_logical_pairs_have_contiguous_route(self):
        counts = (1, 2, 4, 8, 64, 128, 256)
        registry = Registry(counts)
        integer_extension.register(registry.pattern, VReg, N, None, physical_type)
        actual = {(r.op, r.sources[0].element, r.results[0].element, r.count)
                  for r in registry.rules
                  if r.sources[0].layout == r.results[0].layout == "contiguous"}
        expected = set()
        for source_bits, result_bits in ((8, 16), (8, 32), (16, 32)):
            pairs = [("pto.vmi.extsi", f"si{source_bits}", f"si{result_bits}")]
            pairs += [("pto.vmi.extui", f"{s}{source_bits}", f"{d}{result_bits}")
                      for s in ("i", "ui") for d in ("i", "ui")]
            expected.update((*pair, n) for pair in pairs for n in counts)
        self.assertEqual(actual, expected)
        self.assertEqual(len(registry.rules), len({r.pattern for r in registry.rules}))
        for root in ("pto.vmi.extui", "pto.vmi.extsi"):
            self.assertIn(root, REGISTERED_ROOTS)

if __name__ == "__main__":
    unittest.main()
