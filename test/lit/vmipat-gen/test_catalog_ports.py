# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# RUN: %python %s
"""Verify generated port metadata and candidate keys."""
import unittest
from types import SimpleNamespace

from port_metadata import candidate_key, fields, render_ports, scalar_test
from vmipat_framework import ContiguousMemRefSpec, IdentityMemRefSpec, MaskSpec, N, ScalarSpec, VRegSpec


class PortMetadataTest(unittest.TestCase):
    def test_integer_signedness_and_unsupported_type(self):
        self.assertEqual(scalar_test("i8"), "type.isSignlessInteger(8)")
        self.assertEqual(scalar_test("si8"), "type.isSignedInteger(8)")
        self.assertEqual(scalar_test("ui8"), "type.isUnsignedInteger(8)")
        with self.assertRaises(ValueError):
            scalar_test("tensor<4xf32>")

    def test_layout_and_mask_fields(self):
        self.assertEqual(fields(VRegSpec(N, "f16", "num_groups=4, slots=8, lane_stride=2"), 4),
                         ("Vector", 4, "f16", "", "num_groups", 4, 2, 8, ""))
        self.assertEqual(fields(MaskSpec(64, "b16", "deinterleaved=2"), 128),
                         ("Mask", 64, None, "b16", "deinterleaved", 2, 1, 0, ""))

    def test_memory_contracts_remain_distinct(self):
        pointer = "!pto.ptr<bf16, ub>"
        for cls, kind in ((ScalarSpec, "Pointer"), (IdentityMemRefSpec, "IdentityMemRef"),
                          (ContiguousMemRefSpec, "ContiguousMemRef")):
            self.assertEqual(fields(cls(pointer), 128), (kind, 0, "bf16", "", "", 0, 0, 0, "vec"))

    def test_candidate_key_preserves_ports_without_layout_constraints(self):
        def rule(layout):
            return SimpleNamespace(
                op="pto.vmi.cast", count=128,
                sources=(VRegSpec(N, "f16", layout), MaskSpec(64, "b16", layout), ScalarSpec("index")),
                results=(VRegSpec(N, "f32", layout),))
        contiguous = candidate_key(rule("contiguous"))
        self.assertEqual(contiguous, "pto.vmi.cast|v128xf16;m64xb16;*|v128xf32")
        self.assertEqual(contiguous, candidate_key(rule("deinterleaved=2")))
        changed = rule("contiguous")
        changed.count = 256
        self.assertNotEqual(contiguous, candidate_key(changed))

    def test_stable_deduplicated_output(self):
        port = VRegSpec(N, "f32", "contiguous")
        rule = SimpleNamespace(count=128, sources=(port, port), results=(port,))
        single = render_ports([rule])
        self.assertEqual(single, render_ports([rule, rule]))
        self.assertEqual(single.count("PortKind::Vector"), 1)


if __name__ == "__main__":
    unittest.main()
