# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. See LICENSE in the root of the software repository.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Contract checks for the slots=8 unit-stride extension family."""

import unittest

import vmipat_gen as gen
from patterns import integer_extension
from vmipat_framework import Registry, VReg, N
from type_expansion import physical_type
from registration_test_support import REGISTERED_IDS


def _registered():
    registry = Registry(gen.LEGAL_ELEMENT_COUNTS)
    integer_extension.register_dense_completion(registry.pattern, VReg, N, None,
                                                physical_type)
    return registry.rules


class DenseGroupSlotTest(unittest.TestCase):
    def test_family_size_and_roots(self):
        rules = _registered()
        identifiers = {rule.pattern for rule in rules}
        self.assertEqual(len(rules), 60)
        self.assertEqual(len(identifiers), 60)
        self.assertEqual(sum(rule.op == "pto.vmi.extsi" for rule in rules), 12)
        self.assertEqual(sum(rule.op == "pto.vmi.extui" for rule in rules), 48)

    def test_group_and_slot_axes(self):
        for rule in _registered():
            with self.subTest(pattern=rule.pattern):
                self.assertIn(rule.count, (1, 2, 4, 8))
                for spec in rule.sources + rule.results:
                    self.assertEqual(spec.count, N)
                    self.assertIn(f"num_groups = {rule.count}", spec.layout)
                    self.assertIn("slots = 8", spec.layout)
                    self.assertNotIn("lane_stride", spec.layout)

    def test_signedness_domain(self):
        rules = _registered()
        for rule in rules:
            source = rule.sources[0].element
            target = rule.results[0].element
            if rule.op == "pto.vmi.extsi":
                self.assertTrue(source.startswith("si"))
                self.assertTrue(target.startswith("si"))
                continue
            self.assertTrue(source.startswith(("i", "ui")))
            self.assertTrue(target.startswith(("i", "ui")))
            sign = target[:-2]
            self.assertTrue(all(step.startswith(sign) for step in
                                integer_extension._dense_unpack_steps(source, target)))

    def test_unpack_steps_follow_the_result_signedness(self):
        for source, target in (("si8", "si16"), ("si8", "si32"),
                               ("si16", "si32"), ("i8", "ui32"),
                               ("ui8", "i32"), ("i16", "ui32")):
            with self.subTest(source=source, target=target):
                steps = integer_extension._dense_unpack_steps(source, target)
                self.assertEqual(steps[-1], target)
                source_bits = int(source.lstrip("sui"))
                target_bits = int(target.lstrip("sui"))
                self.assertEqual(len(steps), 1 if target_bits == 2 * source_bits else 2)

    def test_ids_are_default_and_disjoint_from_the_vcvt_family(self):
        dense = {rule.pattern for rule in _registered()}
        self.assertLessEqual(dense, REGISTERED_IDS)
        vcvt = Registry(gen.LEGAL_ELEMENT_COUNTS)
        integer_extension.register_completion(vcvt.pattern, VReg, N, None,
                                             physical_type)
        self.assertFalse(dense & {rule.pattern for rule in vcvt.rules})

    def test_register_wires_the_dense_family_into_the_catalog(self):
        registry = Registry(gen.LEGAL_ELEMENT_COUNTS)
        integer_extension.register(registry.pattern, VReg, N, None,
                                   physical_type)
        identifiers = {rule.pattern for rule in registry.rules}
        self.assertEqual(len(identifiers), 560)
        self.assertEqual(len(identifiers), len(registry.rules))
        self.assertLessEqual({rule.pattern for rule in _registered()}, identifiers)


if __name__ == "__main__":
    unittest.main()
