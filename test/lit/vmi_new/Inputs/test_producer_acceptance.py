# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Focused negative tests for the producer assignment acceptance parser.

The real checker runs against the native tool.  These tests use the minimal
``active_prefix_index_i8_c_4`` assignment from native736, where the solver
legitimately changes the candidate from the contiguous fixture to ``ls4`` and
inserts both bridges.  Every mutation below must be rejected; the unmutated
assignment and its actual generic lowering must pass.
"""

from types import SimpleNamespace as NS
import unittest
from pathlib import Path
import sys

INPUTS = Path(__file__).resolve().parent
sys.path.insert(0, str(INPUTS))
sys.path.insert(0, str(INPUTS.parents[3] / "tools/vmipat-gen"))

import producer_assignment as assignment  # noqa: E402
from vmipat_framework import MaskSpec, VRegSpec  # noqa: E402


ASSIGNED = '''"builtin.module"() ({
  "func.func"() <{function_type = (!pto.vmi.mask<4xb8, #pto.vmi.layout<contiguous>>) -> !pto.vmi.vreg<4xi8, #pto.vmi.layout<contiguous>>, sym_name = "fragment_active_prefix_index_i8_c_4"}> ({
  ^bb0(%arg0: !pto.vmi.mask<4xb8, #pto.vmi.layout<contiguous>>):
    %0 = "pto.vmi.ensure_mask_layout"(%arg0) : (!pto.vmi.mask<4xb8, #pto.vmi.layout<contiguous>>) -> !pto.vmi.mask<4xb8, #pto.vmi.layout<contiguous, lane_stride = 4>>
    %1 = "pto.vmi.active_prefix_index"(%0) {pto.vmipat.selected = "active_prefix_index_i8_ls4_4"} : (!pto.vmi.mask<4xb8, #pto.vmi.layout<contiguous, lane_stride = 4>>) -> !pto.vmi.vreg<4xi8, #pto.vmi.layout<contiguous, lane_stride = 4>>
    %2 = "pto.vmi.ensure_layout"(%1) : (!pto.vmi.vreg<4xi8, #pto.vmi.layout<contiguous, lane_stride = 4>>) -> !pto.vmi.vreg<4xi8, #pto.vmi.layout<contiguous>>
    "func.return"(%2) : (!pto.vmi.vreg<4xi8, #pto.vmi.layout<contiguous>>) -> ()
  }) : () -> ()
}) : () -> ()
'''

LOWERED = '''"builtin.module"() ({
  "func.func"() <{function_type = (!pto.mask<b8>) -> !pto.vreg<256xi8>, sym_name = "fragment_active_prefix_index_i8_c_4"}> ({
  ^bb0(%arg0: !pto.mask<b8>):
    %0 = "pto.punpack"(%arg0) <{part = "LOWER"}> : (!pto.mask<b8>) -> !pto.mask<b16>
    %1 = "pto.punpack"(%0) <{part = "LOWER"}> : (!pto.mask<b16>) -> !pto.mask<b32>
    %2 = "pto.pset_b32"() <{pattern = "PAT_ALL"}> : () -> !pto.mask<b32>
    %3 = "pto.constant"() <{value = 0 : i32}> : () -> i32
    %4 = "pto.vdup"(%3, %2) : (i32, !pto.mask<b32>) -> !pto.vreg<64xui32>
    %5 = "pto.pset_b8"() <{pattern = "PAT_VL1"}> : () -> !pto.mask<b8>
    %6 = "pto.vbitcast"(%4) : (!pto.vreg<64xui32>) -> !pto.vreg<256xi8>
    %7 = "pto.vdup"(%6, %5) <{position = "LOWEST"}> : (!pto.vreg<256xi8>, !pto.mask<b8>) -> !pto.vreg<256xi8>
    %8 = "pto.constant"() <{value = 1 : i32}> : () -> i32
    %9 = "pto.vdup"(%8, %1) : (i32, !pto.mask<b32>) -> !pto.vreg<64xui32>
    %10 = "pto.constant"() <{value = 0 : i32}> : () -> i32
    %11 = "pto.pset_b32"() <{pattern = "PAT_ALL"}> : () -> !pto.mask<b32>
    %12 = "pto.vdup"(%10, %11) : (i32, !pto.mask<b32>) -> !pto.vreg<64xui32>
    %13 = "pto.vselr"(%9, %12) : (!pto.vreg<64xui32>, !pto.vreg<64xui32>) -> !pto.vreg<64xui32>
    %14 = "pto.vadd"(%4, %13, %2) : (!pto.vreg<64xui32>, !pto.vreg<64xui32>, !pto.mask<b32>) -> !pto.vreg<64xui32>
    %15 = "pto.constant"() <{value = 5 : i32}> : () -> i32
    %16:2 = "pto.plt_b8"(%15) : (i32) -> (!pto.mask<b8>, i32)
    %17 = "pto.pset_b8"() <{pattern = "PAT_VL4"}> : () -> !pto.mask<b8>
    %18 = "pto.pset_b8"() <{pattern = "PAT_ALL"}> : () -> !pto.mask<b8>
    %19 = "pto.pnot"(%17, %18) : (!pto.mask<b8>, !pto.mask<b8>) -> !pto.mask<b8>
    %20 = "pto.pand"(%16#0, %19, %18) : (!pto.mask<b8>, !pto.mask<b8>, !pto.mask<b8>) -> !pto.mask<b8>
    %21 = "pto.vbitcast"(%14) : (!pto.vreg<64xui32>) -> !pto.vreg<256xi8>
    %22 = "pto.vdup"(%21, %20) <{position = "LOWEST"}> : (!pto.vreg<256xi8>, !pto.mask<b8>) -> !pto.vreg<256xi8>
    %23 = "pto.vsel"(%22, %7, %20) : (!pto.vreg<256xi8>, !pto.vreg<256xi8>, !pto.mask<b8>) -> !pto.vreg<256xi8>
    %24 = "pto.constant"() <{value = 1 : i32}> : () -> i32
    %25 = "pto.pset_b32"() <{pattern = "PAT_ALL"}> : () -> !pto.mask<b32>
    %26 = "pto.vdup"(%24, %25) : (i32, !pto.mask<b32>) -> !pto.vreg<64xui32>
    %27 = "pto.vselr"(%9, %26) : (!pto.vreg<64xui32>, !pto.vreg<64xui32>) -> !pto.vreg<64xui32>
    %28 = "pto.vadd"(%14, %27, %2) : (!pto.vreg<64xui32>, !pto.vreg<64xui32>, !pto.mask<b32>) -> !pto.vreg<64xui32>
    %29 = "pto.constant"() <{value = 9 : i32}> : () -> i32
    %30:2 = "pto.plt_b8"(%29) : (i32) -> (!pto.mask<b8>, i32)
    %31 = "pto.pset_b8"() <{pattern = "PAT_VL8"}> : () -> !pto.mask<b8>
    %32 = "pto.pset_b8"() <{pattern = "PAT_ALL"}> : () -> !pto.mask<b8>
    %33 = "pto.pnot"(%31, %32) : (!pto.mask<b8>, !pto.mask<b8>) -> !pto.mask<b8>
    %34 = "pto.pand"(%30#0, %33, %32) : (!pto.mask<b8>, !pto.mask<b8>, !pto.mask<b8>) -> !pto.mask<b8>
    %35 = "pto.vbitcast"(%28) : (!pto.vreg<64xui32>) -> !pto.vreg<256xi8>
    %36 = "pto.vdup"(%35, %34) <{position = "LOWEST"}> : (!pto.vreg<256xi8>, !pto.mask<b8>) -> !pto.vreg<256xi8>
    %37 = "pto.vsel"(%36, %23, %34) : (!pto.vreg<256xi8>, !pto.vreg<256xi8>, !pto.mask<b8>) -> !pto.vreg<256xi8>
    %38 = "pto.constant"() <{value = 2 : i32}> : () -> i32
    %39 = "pto.pset_b32"() <{pattern = "PAT_ALL"}> : () -> !pto.mask<b32>
    %40 = "pto.vdup"(%38, %39) : (i32, !pto.mask<b32>) -> !pto.vreg<64xui32>
    %41 = "pto.vselr"(%9, %40) : (!pto.vreg<64xui32>, !pto.vreg<64xui32>) -> !pto.vreg<64xui32>
    %42 = "pto.vadd"(%28, %41, %2) : (!pto.vreg<64xui32>, !pto.vreg<64xui32>, !pto.mask<b32>) -> !pto.vreg<64xui32>
    %43 = "pto.constant"() <{value = 13 : i32}> : () -> i32
    %44:2 = "pto.plt_b8"(%43) : (i32) -> (!pto.mask<b8>, i32)
    %45 = "pto.constant"() <{value = 12 : i32}> : () -> i32
    %46:2 = "pto.plt_b8"(%45) : (i32) -> (!pto.mask<b8>, i32)
    %47 = "pto.pset_b8"() <{pattern = "PAT_ALL"}> : () -> !pto.mask<b8>
    %48 = "pto.pnot"(%46#0, %47) : (!pto.mask<b8>, !pto.mask<b8>) -> !pto.mask<b8>
    %49 = "pto.pand"(%44#0, %48, %47) : (!pto.mask<b8>, !pto.mask<b8>, !pto.mask<b8>) -> !pto.mask<b8>
    %50 = "pto.vbitcast"(%42) : (!pto.vreg<64xui32>) -> !pto.vreg<256xi8>
    %51 = "pto.vdup"(%50, %49) <{position = "LOWEST"}> : (!pto.vreg<256xi8>, !pto.mask<b8>) -> !pto.vreg<256xi8>
    %52 = "pto.vsel"(%51, %37, %49) : (!pto.vreg<256xi8>, !pto.vreg<256xi8>, !pto.mask<b8>) -> !pto.vreg<256xi8>
    %53 = "pto.vbitcast"(%52) : (!pto.vreg<256xi8>) -> !pto.vreg<64xui32>
    %54 = "pto.vpack"(%53) <{part = "LOWER"}> : (!pto.vreg<64xui32>) -> !pto.vreg<128xui16>
    %55 = "pto.vpack"(%54) <{part = "LOWER"}> : (!pto.vreg<128xui16>) -> !pto.vreg<256xui8>
    %56 = "pto.vbitcast"(%55) : (!pto.vreg<256xui8>) -> !pto.vreg<256xi8>
    "func.return"(%56) : (!pto.vreg<256xi8>) -> ()
  }) : () -> ()
}) : () -> ()
'''


def _rule(pattern, op, count, sources, results, attributes=()):
    return NS(pattern=pattern, op=op, count=count, sources=sources,
              results=results, attributes=attributes, attribute_conditions=())


class ProducerAcceptanceTest(unittest.TestCase):
    def test_cast_string_attributes_match_exactly(self):
        source = VRegSpec(128, "f32", "contiguous")
        result = VRegSpec(128, "bf16", "contiguous")
        rule = _rule("cast_test", "pto.vmi.truncf", 128,
                     (source,), (result,),
                     (("rounding", "R"), ("saturate", "SAT")))
        src, dst = source.type_name(128), result.type_name(128)
        attrs = 'pto.vmipat.selected = "cast_test", rounding = "R", saturate = "SAT"'
        text = f'''"builtin.module"() ({{
  "func.func"() <{{function_type = ({src}) -> {dst}, sym_name = "cast_test"}}> ({{
  ^bb0(%arg0: {src}):
    %0 = "pto.vmi.truncf"(%arg0) {{{attrs}}} : ({src}) -> {dst}
    "func.return"(%0) : ({dst}) -> ()
  }}) : () -> ()
}}) : () -> ()
'''
        function = assignment.parse_module(text)[0]
        self.assertIs(assignment.validate_assignment(
            function, rule, {rule.pattern: rule}), rule)
        for original, wrong in (('rounding = "R"', 'rounding = "Z"'),
                                ('saturate = "SAT"', 'saturate = "NONE"')):
            with self.subTest(attribute=original):
                mutated = assignment.parse_module(text.replace(original, wrong))[0]
                with self.assertRaisesRegex(ValueError, "does not match selected"):
                    assignment.validate_assignment(mutated, rule, {rule.pattern: rule})

    def setUp(self):
        self.original = _rule(
            "active_prefix_index_i8_c_4", "pto.vmi.active_prefix_index", 4,
            (MaskSpec(4, "b8", "contiguous"),),
            (VRegSpec(4, "i8", "contiguous"),))
        self.selected = _rule(
            "active_prefix_index_i8_ls4_4", "pto.vmi.active_prefix_index", 4,
            (MaskSpec(4, "b8", "contiguous, lane_stride = 4"),),
            (VRegSpec(4, "i8", "contiguous, lane_stride = 4"),))
        self.by_pattern = {
            self.original.pattern: self.original,
            self.selected.pattern: self.selected,
        }
        self.assigned = assignment.parse_module(ASSIGNED)[0]
        self.lowered = assignment.parse_module(LOWERED)[0]
        self.known = {node.op for node in self.lowered.nodes}

    def _assigned(self, text):
        return assignment.parse_module(text)[0]

    def test_valid_assignment_uses_the_selected_ls4_candidate(self):
        selected = assignment.validate_assignment(
            self.assigned, self.original, self.by_pattern)
        self.assertEqual(selected.pattern, "active_prefix_index_i8_ls4_4")

    def test_unknown_selected_id_is_rejected(self):
        text = ASSIGNED.replace("active_prefix_index_i8_ls4_4", "missing_candidate")
        with self.assertRaisesRegex(ValueError, "unknown selected producer"):
            assignment.validate_assignment(
                self._assigned(text), self.original, self.by_pattern)

    def test_selected_candidate_of_the_wrong_root_is_rejected(self):
        wrong = _rule("create_group_mask_b8_c_g1_4",
                      "pto.vmi.create_group_mask", 4,
                      (assignment.ScalarSpec("index"),),
                      (MaskSpec(4, "b8", "contiguous"),))
        text = ASSIGNED.replace("active_prefix_index_i8_ls4_4", wrong.pattern)
        with self.assertRaisesRegex(ValueError, "belongs to"):
            assignment.validate_assignment(
                self._assigned(text), self.original,
                {**self.by_pattern, wrong.pattern: wrong})

    def test_selected_candidate_with_a_different_signature_is_rejected(self):
        wrong = _rule("active_prefix_index_i8_c_8",
                      "pto.vmi.active_prefix_index", 8,
                      (MaskSpec(8, "b8", "contiguous"),),
                      (VRegSpec(8, "i8", "contiguous"),))
        text = ASSIGNED.replace("active_prefix_index_i8_ls4_4", wrong.pattern)
        with self.assertRaisesRegex(ValueError, "different logical"):
            assignment.validate_assignment(
                self._assigned(text), self.original,
                {**self.by_pattern, wrong.pattern: wrong})

    def test_selected_candidate_with_different_attributes_is_rejected(self):
        wrong = _rule("active_prefix_index_i8_c_4_attrs",
                      "pto.vmi.active_prefix_index", 4,
                      (MaskSpec(4, "b8", "contiguous"),),
                      (VRegSpec(4, "i8", "contiguous"),),
                      attributes=(("num_groups", 2),))
        text = ASSIGNED.replace("active_prefix_index_i8_ls4_4", wrong.pattern)
        with self.assertRaisesRegex(ValueError, "different logical"):
            assignment.validate_assignment(
                self._assigned(text), self.original,
                {**self.by_pattern, wrong.pattern: wrong})

    def test_root_operand_type_must_match_the_selected_candidate(self):
        old = ("!pto.vmi.mask<4xb8, #pto.vmi.layout<contiguous, "
               "lane_stride = 4>>")
        new = "!pto.vmi.mask<4xb8, #pto.vmi.layout<deinterleaved = 2>>"
        text = ASSIGNED.replace(old, new)
        with self.assertRaisesRegex(ValueError, "root operand types differ"):
            assignment.validate_assignment(
                self._assigned(text), self.original, self.by_pattern)

    def test_missing_selected_attribute_is_rejected(self):
        text = ASSIGNED.replace(
            ' {pto.vmipat.selected = "active_prefix_index_i8_ls4_4"}', "")
        with self.assertRaisesRegex(ValueError, "no pto.vmipat.selected"):
            assignment.validate_assignment(
                self._assigned(text), self.original, self.by_pattern)

    def test_wrong_bridge_kind_is_rejected(self):
        text = ASSIGNED.replace('"pto.vmi.ensure_mask_layout"',
                                '"pto.vmi.ensure_layout"', 1)
        with self.assertRaisesRegex(ValueError, "ensure_layout used for a mask"):
            assignment.validate_assignment(
                self._assigned(text), self.original, self.by_pattern)

    def test_identity_bridge_is_rejected(self):
        old = ("-> !pto.vmi.mask<4xb8, #pto.vmi.layout<contiguous, "
               "lane_stride = 4>>")
        new = "-> !pto.vmi.mask<4xb8, #pto.vmi.layout<contiguous>>"
        text = ASSIGNED.replace(old, new, 1)
        with self.assertRaises(ValueError):
            assignment.validate_assignment(
                self._assigned(text), self.original, self.by_pattern)

    def test_dead_bridge_is_rejected(self):
        dead = ('    %3 = "pto.vmi.ensure_mask_layout"(%arg0) : '
                '(!pto.vmi.mask<4xb8, #pto.vmi.layout<contiguous>>) -> '
                '(!pto.vmi.mask<4xb8, #pto.vmi.layout<deinterleaved = 2>>)\n')
        text = ASSIGNED.replace('    "func.return"', dead + '    "func.return"', 1)
        with self.assertRaisesRegex(ValueError, "dead assigned node"):
            assignment.validate_assignment(
                self._assigned(text), self.original, self.by_pattern)

    def test_unknown_assigned_node_is_rejected(self):
        unknown = ('    %3 = "pto.vmi.mystery"(%arg0) : '
                   '(!pto.vmi.mask<4xb8, #pto.vmi.layout<contiguous>>) -> '
                   '(!pto.vmi.mask<4xb8, #pto.vmi.layout<contiguous>>)\n')
        text = ASSIGNED.replace('    "func.return"', unknown + '    "func.return"', 1)
        with self.assertRaisesRegex(ValueError, "unexpected assigned node"):
            assignment.validate_assignment(
                self._assigned(text), self.original, self.by_pattern)

    def test_malformed_ir_is_rejected(self):
        with self.assertRaises(ValueError):
            assignment.parse_module(ASSIGNED.replace(
                '    "func.return"(%2)', '    garbage', 1))

    def test_actual_lowered_function_passes_with_poisoned_padding(self):
        assignment.validate_lowered(self.lowered, self.original, self.known)
        self.assertEqual(
            assignment.check_lowered_semantics(self.original, self.lowered, None),
            32)

    def test_semantic_dataflow_mutation_is_rejected(self):
        text = LOWERED.replace('"pto.vadd"(%4, %13, %2)',
                               '"pto.vadd"(%9, %13, %2)', 1)
        mutated = assignment.parse_module(text)[0]
        with self.assertRaisesRegex(ValueError, "semantics failed"):
            assignment.check_lowered_semantics(self.original, mutated, None)

    def test_unknown_lowered_node_is_rejected(self):
        unknown = ('    %57 = "pto.mystery"() : () -> i32\n')
        text = LOWERED.replace('    "func.return"', unknown + '    "func.return"', 1)
        function = assignment.parse_module(text)[0]
        with self.assertRaisesRegex(ValueError, "unknown lowered node"):
            assignment.validate_lowered_ops(function, self.known)


class TypedConstantOracleTest(unittest.TestCase):
    def test_float_bits_preserve_negative_zero_and_nan_payload(self):
        cases = (("f32", "-0.000000e+00", 0x80000000),
                 ("f16", "-0.000000e+00", 0x8000),
                 ("bf16", "-0.000000e+00", 0x8000),
                 ("f32", "0x7FC01234", 0x7FC01234),
                 ("f16", "1.500000e+00", 0x3E00),
                 ("bf16", "1.500000e+00", 0x3FC0))
        for typ, literal, expected in cases:
            with self.subTest(typ=typ, literal=literal):
                node = NS(op="arith.constant", results=(NS(type=typ),),
                          attrs_dict=lambda: {"value": f"{literal} : {typ}"})
                self.assertEqual(assignment._evaluate_node(node, []), [expected])


if __name__ == "__main__":
    unittest.main()
