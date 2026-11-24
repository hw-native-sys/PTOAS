# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Candidate registration enforces layout axes on every logical port."""

import unittest
from types import SimpleNamespace

from vmipat_framework import MaskSpec, N, ScalarSpec, VRegSpec
from vmipat_gen import validate_pattern_candidates


def candidate(count, sources, results, attributes=()):
    return SimpleNamespace(pattern="layout_probe", op="pto.vmi.group_iota", count=count,
                           sources=tuple(sources), results=tuple(results), attributes=attributes)


def port(kind, count, layout):
    return VRegSpec(count, "i32", layout) if kind == "vreg" else MaskSpec(count, "b32", layout)


class CandidateLayoutDomainTest(unittest.TestCase):
    def test_invalid_axes_in_every_port_kind_direction_and_position(self):
        cases = ((8, "num_groups = 8, slots = 0"),
                 (8, "contiguous, lane_stride = 3"),
                 (130, "contiguous"),
                 (64, "num_groups = 64, slots = 8"))
        for count, layout in cases:
            for kind in ("vreg", "mask"):
                for direction in ("source", "result"):
                    for position in (0, 2):
                        for symbolic in (False, True):
                            with self.subTest(count=count, layout=layout, kind=kind,
                                              direction=direction, position=position, symbolic=symbolic):
                                ports = [ScalarSpec("index"), port("vreg", 64, "contiguous")]
                                ports.insert(position, port(kind, N if symbolic else count, layout))
                                rule = candidate(count if symbolic else 64,
                                                 ports if direction == "source" else (),
                                                 ports if direction == "result" else ())
                                with self.assertRaisesRegex(
                                        ValueError, rf"layout_probe: invalid {direction}\[{position}\] layout"):
                                    validate_pattern_candidates([rule])

    def test_concrete_port_count_is_not_replaced_by_rule_count(self):
        rule = candidate(130, (port("vreg", 8, "num_groups = 8, slots = 8"),),
                         (port("mask", 64, "contiguous"),))
        validate_pattern_candidates([rule])

    def test_legal_symbolic_and_fixed_ports(self):
        for count in (1, 2, 4, 8, 64, 128, 256):
            for stride in (1, 2, 4):
                layout = f"contiguous, lane_stride = {stride}"
                rule = candidate(count, (port("vreg", N, layout), port("mask", count, layout)),
                                 (port("mask", N, layout), port("vreg", count, layout)))
                validate_pattern_candidates([rule])
        for count in (1, 2, 4, 8):
            for suffix in ("", ", slots = 1", ", slots = 8, lane_stride = 4"):
                layout = f"num_groups = {count}{suffix}"
                validate_pattern_candidates(candidate_rules(count, layout))

    def test_group_operation_attribute_is_not_a_layout_axis(self):
        for group in (64, 128, 256):
            rule = candidate(256, (ScalarSpec("index"),),
                             (port("vreg", N, "contiguous"),), (("group", group),))
            validate_pattern_candidates([rule])


def candidate_rules(count, layout):
    return [candidate(count, (port("vreg", N, layout), port("mask", N, layout)),
                      (port("mask", N, layout), port("vreg", N, layout)))]


if __name__ == "__main__":
    unittest.main()
