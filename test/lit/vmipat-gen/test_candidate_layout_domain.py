# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# RUN: %python %s

"""Candidate registration enforces layout axes on every logical port."""
import unittest
from itertools import product
from types import SimpleNamespace

from framework.model.spec_types import MaskGranularity

from framework.model.spec_layouts import layouts as layout_types, LayoutKind
from framework.model.spec_types import builtin

from vmipat_framework import MaskSpec, N, ScalarSpec, VRegSpec
from framework.validation.pattern_validation import validate_pattern_candidates


def candidate(count, sources, results, attributes=()):
    return SimpleNamespace(
        pattern="layout_probe",
        op="pto.vmi.group_iota",
        count=count,
        sources=tuple(sources),
        results=tuple(results),
        attributes=attributes,
    )


def port(kind, count, layout):
    return VRegSpec(count, builtin.i32, layout) if kind == "vreg" else MaskSpec(count, MaskGranularity.B32, layout)


class CandidateLayoutDomainTest(unittest.TestCase):
    def test_invalid_axes_in_every_port_kind_direction_and_position(self):
        cases = (
            (8, layout_types.group(8, slots=0)),
            (8, layout_types.contiguous(lane_stride=3)),
            (130, layout_types.contiguous()),
            (64, layout_types.group(64, slots=8)),
        )
        for (count, layout), kind, direction, position, symbolic in product(
            cases, ("vreg", "mask"), ("source", "result"), (0, 2), (False, True)
        ):
            with self.subTest(
                count=count,
                layout=layout,
                kind=kind,
                direction=direction,
                position=position,
                symbolic=symbolic,
            ):
                ports = [ScalarSpec(builtin.index), port("vreg", 64, layout_types.contiguous())]
                ports.insert(position, port(kind, N if symbolic else count, layout))
                rule = candidate(
                    count if symbolic else 64,
                    ports if direction == "source" else (),
                    ports if direction == "result" else (),
                )
                with self.assertRaisesRegex(ValueError, rf"layout_probe: invalid {direction}\[{position}\] layout"):
                    validate_pattern_candidates([rule])

    def test_concrete_port_count_is_not_replaced_by_rule_count(self):
        rule = candidate(130, (port("vreg", 8, layout_types.group(8, slots=8)),), (port("mask", 64,
            layout_types.contiguous()),))
        validate_pattern_candidates([rule])

    def test_legal_symbolic_and_fixed_ports(self):
        for count, stride in product((1, 2, 4, 8, 64, 128, 256), (1, 2, 4)):
            layout = layout_types.contiguous(lane_stride=stride)
            rule = candidate(
                count,
                (port("vreg", N, layout), port("mask", count, layout)),
                (port("mask", N, layout), port("vreg", count, layout)),
            )
            validate_pattern_candidates([rule])
        for count, (slots, stride) in product((1, 2, 4, 8), ((None, None), (1, None), (8, 4))):
            layout = layout_types.group(count, slots=slots, lane_stride=stride)
            validate_pattern_candidates(candidate_rules(count, layout))

    def test_group_operation_attribute_is_not_a_layout_axis(self):
        for group in (64, 128, 256):
            rule = candidate(256, (ScalarSpec(builtin.index),), (port("vreg", N, layout_types.contiguous()),
                ), (("group", group),))
            validate_pattern_candidates([rule])


def candidate_rules(count, layout):
    return [
        candidate(
            count,
            (port("vreg", N, layout), port("mask", N, layout)),
            (port("mask", N, layout), port("vreg", N, layout)),
        )
    ]


if __name__ == "__main__":
    unittest.main()
