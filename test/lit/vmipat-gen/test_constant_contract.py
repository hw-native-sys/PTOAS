#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# RUN: %python %s

"""Unsupported constant storage contracts never enter production registration."""

import os
import unittest
from pathlib import Path


from framework.model.spec_types import pto
from definitions.patterns import constants
from definitions.representations.type_expansion import LEGAL_ELEMENT_COUNTS, STORAGE_BITS
from vmipat_framework import Mask, N, Registry, VReg, load_schemas


class ConstantContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ods_path = os.environ.get("VMIPAT_TEST_ODS_JSON")
        if not ods_path:
            raise unittest.SkipTest("requires the build ODS export")
        load_schemas(Path(ods_path))
        registry = Registry(LEGAL_ELEMENT_COUNTS)
        constants.register(registry.pattern, pto)
        cls.rules = [rule for rule in registry.rules if rule.op == "pto.vmi.constant"]

    def test_element_partition(self):
        self.assertEqual(set(constants.BLOCKED_ELEMENT_REASONS) |
                         constants.EXECUTABLE_ELEMENTS, set(STORAGE_BITS))
        self.assertFalse(set(constants.BLOCKED_ELEMENT_REASONS) & constants.EXECUTABLE_ELEMENTS)

    def test_only_supported_elements_are_registered(self):
        self.assertEqual({rule.results[0].element for rule in self.rules},
                         constants.EXECUTABLE_ELEMENTS)
        self.assertEqual(len(self.rules), 1356)

    def test_only_splat_candidates_remain(self):
        ids = {rule.pattern for rule in self.rules}
        for suffix, count in (("g1", 1), ("g2", 2), ("g8ls4", 8)):
            self.assertNotIn(f"constant_f32_{suffix}_{count}", ids)
            self.assertIn(f"constant_f32_{suffix}_splat_{count}", ids)


if __name__ == "__main__":
    unittest.main()
