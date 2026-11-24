# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Group-load candidates stay within the mainline result-layout domain."""

import unittest

from patterns import group_load
from type_expansion import LEGAL_ELEMENT_COUNTS, physical_type
from vmipat_framework import IdentityMemRefSpec, Registry, Scalar, VReg, N


class GroupLoadDomainTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        registry = Registry(LEGAL_ELEMENT_COUNTS)
        group_load.register(registry.pattern, VReg, Scalar, N, None, physical_type)
        cls.rules = tuple(registry.rules)

    def test_result_layout_domain(self):
        self.assertEqual({rule.results[0].layout for rule in self.rules}, {
            "contiguous", "block_deinterleaved = 2", "block_deinterleaved = 4",
        })

    def test_no_arbitrary_scalar_short_row_fallback(self):
        self.assertFalse(any("short_rows" in rule.pattern for rule in self.rules))
        self.assertFalse(any(rule.pattern.startswith("gload_dense_")
                             for rule in self.rules))

    def test_block_candidates_require_pointer_sources(self):
        for rule in self.rules:
            if "scalar_block" in rule.pattern or "block_deinterleaved" in rule.results[0].layout:
                self.assertNotIsInstance(rule.sources[0], IdentityMemRefSpec,
                                         rule.pattern)

    def test_native_block_candidates_remain(self):
        ids = {rule.pattern for rule in self.rules}
        self.assertIn("gload_f32_c128_g16_block_128", ids)
        self.assertIn("gload_f32_c128_g8_bd2_128", ids)


if __name__ == "__main__":
    unittest.main()
