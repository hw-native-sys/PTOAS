# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Verify complete reduction graph typing and group lane placement.

Run from tools/vmipat-gen with python3 -m unittest test_reductions. Optional
VMIPAT_TEST_ODS_JSON and VMIPAT_TEST_OPT select real ODS metadata and the
physical fragment verifier; VMIPAT_TEST_OUTPUT keeps the generated fragment
below a caller-selected project-local scratch directory.
"""

import os
import re
import subprocess
import unittest
from collections import Counter
from contextvars import ContextVar
from pathlib import Path

from arity_contract import parse_layout, physical_parts_mask, physical_parts_vreg
from patterns import reductions
from type_expansion import STORAGE_BITS
from vmipat_framework import Field, Graph, Mask, MaskSpec, N, ODSOps, OpSchema, Registry, VReg, load_schemas


def _schema(name, operands, attrs=(), results=("result",)):
    return OpSchema(name, tuple(Field(x, "value", False, False) for x in operands),
                    tuple(Field(x, "attr", True, False) for x in attrs),
                    tuple(Field(x, "value", False, False) for x in results), 0)


def _schemas():
    path = os.environ.get("VMIPAT_TEST_ODS_JSON")
    if path:
        return load_schemas(Path(path))
    schemas = {}
    for name in ("vcadd", "vcgadd", "vcmax", "vcmin", "vcgmax", "vcgmin"):
        schemas[f"pto.{name}"] = _schema(f"pto.{name}", ("input", "mask"))
    for name in ("vadd", "vmax", "vmin", "pand", "por", "vsel"):
        schemas[f"pto.{name}"] = _schema(f"pto.{name}", ("lhs", "rhs", "mask"))
    for bits in (16, 32):
        name = f"pto.pset_b{bits}"
        schemas[name] = _schema(name, (), ("pattern",))
        name = f"pto.plt_b{bits}"
        schemas[name] = _schema(name, ("scalar",), results=("mask", "scalar_out"))
    schemas["pto.pnot"] = _schema("pto.pnot", ("input", "mask"))
    schemas["pto.vdup"] = _schema("pto.vdup", ("input", "mask"), ("position",))
    for name in ("pto.vbitcast", "pto.pbitcast"):
        schemas[name] = _schema(name, ("input",))
    for bits in (8, 16, 32):
        for op in ("pdintlv", "pintlv"):
            name = f"pto.{op}_b{bits}"
            schemas[name] = _schema(name, ("lhs", "rhs"),
                                    results=("low", "high"))
    schemas["pto.ppack"] = _schema("pto.ppack", ("input",), ("part",))
    schemas["pto.punpack"] = _schema("pto.punpack", ("input",), ("part",))
    schemas["pto.constant"] = _schema("pto.constant", (), ("value",))
    return schemas


class ReductionGraphTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schemas = _schemas()
        cls.active = ContextVar("reduction_graph")
        pto = ODSOps(lambda: cls.active.get(), cls.schemas)
        registry = Registry(reductions.COUNTS)
        reductions.register(registry.pattern, VReg, Mask, N, pto)
        cls.rules = {rule.pattern: rule for rule in registry.rules}

    def graph_for(self, rule):
        def parts(spec):
            count = spec.count if isinstance(spec.count, int) else rule.count
            if isinstance(spec, MaskSpec):
                return physical_parts_mask(count, spec.granularity, spec.layout)
            return physical_parts_vreg(count, spec.element, spec.layout, STORAGE_BITS)
        sources = tuple(parts(spec) for spec in rule.sources)
        results = tuple(part for spec in rule.results for part in parts(spec))
        graph = Graph(self.schemas, tuple(part for group in sources for part in group))
        token = self.active.set(graph)
        try:
            outputs = rule.emit(graph.inputs, sources)
        finally:
            self.active.reset(token)
        graph.finish(outputs, results)
        graph.cost()
        return graph

    def test_complete_finite_domain(self):
        counts = Counter(rule.op for rule in self.rules.values())
        self.assertEqual(len(counts), 12)
        # +25 native vcgadd peers: 10 f32, 6 f16 and 9 16-bit-integer
        # candidates.
        # +128 native vcgmax/vcgmin peers: 16 maxf, 16 minf, 48 each integer.
        self.assertEqual(len(self.rules), 930)
        self.assertEqual(counts["pto.vmi.reduce_addi"], 27)
        self.assertEqual(counts["pto.vmi.group_reduce_maxf"], 64)
        self.assertEqual(counts["pto.vmi.group_reduce_maxi"], 192)
        self.assertEqual(counts["pto.vmi.group_reduce_minf"], 64)
        self.assertEqual(counts["pto.vmi.group_reduce_mini"], 192)
        for rule in self.rules.values():
            with self.subTest(pattern=rule.pattern):
                self.graph_for(rule)

    def test_native_signatures_have_one_implementation_and_keep_dense_fallback(self):
        signatures = Counter((rule.op, rule.count, rule.sources, rule.results,
                              rule.attributes)
                             for rule in self.rules.values())
        native = [rule for rule in self.rules.values()
                  if "_native_vcg" in rule.pattern]
        self.assertTrue(native)
        for rule in native:
            self.assertTrue(rule.assignment, rule.pattern)
            key = (rule.op, rule.count, rule.sources, rule.results,
                   rule.attributes)
            self.assertEqual(signatures[key], 1, rule.pattern)
        for kind, operation in (("addf", "vcadd"), ("maxf", "vcmax"), ("minf", "vcmin")):
            rule = self.rules[f"group_reduce_{kind}_f32_c_g1s1ls1_8"]
            self.assertFalse(rule.assignment)
            self.assertTrue(self.rules[f"group_reduce_{kind}_f32_c_g1s1ls1_64"].assignment)
            graph = self.graph_for(rule)
            self.assertTrue(any(node.op == f"pto.{operation}" for node in graph.nodes))

    def test_layout_mapping_visits_every_logical_lane_once(self):
        for count in reductions.COUNTS:
            for bits in (16, 32):
                for layout, _ in reductions._paired_layouts(count, bits):
                    windows = reductions.source_windows(count, bits, layout)
                    self.assertEqual(sorted(i for part in windows for i, _ in part), list(range(count)))
                    self.assertTrue(all(0 <= lane < 2048 // bits for part in windows for _, lane in part))

    def test_integer_sum_widens_before_combining(self):
        rule = self.rules["group_reduce_addi_si16_c_g1s1ls1_256"]
        graph = self.graph_for(rule)
        sums = [node for node in graph.nodes if node.op == "pto.vcadd"]
        self.assertEqual(len(sums), 2)
        self.assertTrue(all(node.results[0].type == "!pto.vreg<64xsi32>" for node in sums))
        self.assertEqual(graph.nodes[-1].op, "pto.vbitcast")
        self.assertEqual(graph.outputs[0].type, "!pto.vreg<128xsi16>")

    def test_ordinary_domain_matches_native_full_carriers(self):
        for rule in self.rules.values():
            if not rule.op.startswith("pto.vmi.reduce_"):
                continue
            bits = STORAGE_BITS[rule.sources[0].element]
            self.assertEqual(rule.count % (2048 // bits), 0)
            self.assertEqual(rule.sources[0].layout, "contiguous")
            self.assertEqual(rule.sources[1].layout, "contiguous")
            self.assertIn(rule.results[0].layout, (
                "contiguous", "contiguous, lane_stride = 2",
                "contiguous, lane_stride = 4"))
            self.assertEqual(rule.assignment, rule.results[0].layout == "contiguous")
            if rule.op == "pto.vmi.reduce_addi":
                self.assertEqual(bits, 32)

    def test_native_extrema_strided_blocks_preserve_group_membership(self):
        # The LS2 peer must reduce the active lanes of each hardware block;
        # callers explicitly opt in to the shared strided geometry.
        windows = reductions._native_group_windows(
            64, 16, "contiguous, lane_stride = 2", 8,
            strided_lanes=True)
        self.assertIsNotNone(windows)
        self.assertIsNone(reductions._native_group_windows(
            64, 16, "contiguous, lane_stride = 2", 8))
        for group in range(8):
            self.assertEqual(
                [lane for logical, lane in windows[0]
                 if group * 8 <= logical < (group + 1) * 8],
                list(range(group * 16, (group + 1) * 16, 2)))
        for kind in ("maxi", "mini"):
            for element in ("i16", "si16", "ui16"):
                name = (f"group_reduce_{kind}_{element}_ls2_g8s8ls1"
                        f"_native_vcg{kind[:3]}_64")
                rule = self.rules[name]
                graph = self.graph_for(rule)
                self.assertEqual(sum(node.op == f"pto.vcg{kind[:3]}"
                                     for node in graph.nodes), 1)

    def test_native_add_half_block_matches_mainline_pairs(self):
        sparse = [rule for rule in self.rules.values()
                  if "_native_vcgadd" in rule.pattern
                  and "lane_stride = 2" in rule.sources[0].layout]
        self.assertEqual({rule.sources[0].element for rule in sparse},
                         {"f16", "i16", "si16", "ui16"})
        self.assertEqual({(rule.sources[0].element, rule.count) for rule in sparse},
                         {(element, count) for element in ("f16", "i16", "si16", "ui16")
                          for count in (8, 64)})
        for rule in sparse:
            self.assertIn("slots = 8", rule.results[0].layout)
            graph = self.graph_for(rule)
            self.assertEqual(sum(node.op == "pto.vcgadd"
                                 for node in graph.nodes), 1)
            self.assertFalse(any(node.op == "pto.vcadd" for node in graph.nodes))

    def test_native_extrema_geometry_and_result_layouts(self):
        """Native extrema keep VLane group boundaries and consecutive results."""
        native = [rule for rule in self.rules.values()
                  if "_native_vcgmax" in rule.pattern or
                  "_native_vcgmin" in rule.pattern]
        self.assertEqual(len(native), 120)
        for rule in native:
            bits = int(re.search(r"[0-9]+", rule.sources[0].element).group())
            lanes = 2048 // bits
            groups = dict(rule.attributes)["num_groups"]
            group_size = rule.count // groups
            lane_group = lanes // 8
            windows = reductions.source_windows(rule.count, bits,
                                                rule.sources[0].layout)
            for window in windows:
                _, _, source_stride, _ = parse_layout(rule.sources[0].layout)
                self.assertEqual(len(window), lanes * groups // (8 * source_stride), rule.pattern)
                for group in range(groups):
                    selected = [lane for logical, lane in window
                                if group * group_size <= logical <
                                (group + 1) * group_size]
                    self.assertEqual(
                        selected,
                        list(range(group * lane_group, (group + 1) * lane_group,
                                   source_stride)),
                        rule.pattern)
            kind, factor, stride, slots = parse_layout(rule.results[0].layout)
            self.assertEqual((kind, factor, stride), ("num_groups", groups, 1),
                             rule.pattern)
            self.assertIn(slots, (0, 8), rule.pattern)
            self.assertEqual(dict(rule.attributes), {"num_groups": groups},
                             rule.pattern)

    def test_native_extrema_absent_domains(self):
        """Slots=1, strided packets, and partial-VLane groups stay generic."""
        for absent in (
                "group_reduce_maxf_f32_c_g8s1ls1_native_vcgmax_64",
                "group_reduce_maxf_f32_c_g8s8ls2_native_vcgmax_64",
                "group_reduce_maxf_f32_c_g8s8ls4_native_vcgmax_64",
                "group_reduce_maxf_f32_c_g8s0ls1_native_vcgmax_128",
                "group_reduce_maxf_f16_c_g8s0ls1_native_vcgmax_64",
                "group_reduce_maxi_i16_c_g8s0ls1_native_vcgmax_64",
                "group_reduce_maxi_i32_c_g8s0ls1_native_vcgmax_128",
        ):
            self.assertNotIn(absent, self.rules)
        self.assertFalse(any(
            "_native_vcgmax" in rule.pattern or "_native_vcgmin" in rule.pattern
            for rule in self.rules.values()
            if rule.sources[0].element == "bf16"))

    def test_native_extrema_multi_part_combine(self):
        """Each part contributes one native packet; combines keep the width."""
        cases = (
            ("group_reduce_maxf_f32_d2_g8s8ls1_native_vcgmax_128",
             "vcgmax", "vmax", 2),
            ("group_reduce_minf_f32_d4_g8s8ls1_native_vcgmin_256",
             "vcgmin", "vmin", 4),
            ("group_reduce_maxi_i16_c_g8s8ls1_native_vcgmax_128",
             "vcgmax", "vmax", 1),
            ("group_reduce_maxi_si16_d2_g8s8ls1_native_vcgmax_256",
             "vcgmax", "vmax", 2),
        )
        for name, native_op, combine_op, parts in cases:
            graph = self.graph_for(self.rules[name])
            ops = Counter(node.op for node in graph.nodes)
            self.assertEqual(ops[f"pto.{native_op}"], parts, name)
            self.assertEqual(ops[f"pto.{combine_op}"], parts - 1, name)
            self.assertEqual(ops["pto.vbitcast"], 0, name)
            native = [node for node in graph.nodes if node.op == f"pto.{native_op}"]
            self.assertTrue(all(node.results[0].type == graph.outputs[0].type
                                for node in native), name)
            # Mainline native reductions combine adjacent source packets:
            # two parts: (0, 1); four parts: ((0, 1), (2, 3)).
            combines = [node for node in graph.nodes
                        if node.op == f"pto.{combine_op}"]
            expected_pairs = {1: (), 2: ((0, 1),),
                              4: ((0, 1), (2, 3), (4, 5))}[parts]
            values = [node.results[0] for node in native + combines]
            for node, (left, right) in zip(combines, expected_pairs):
                self.assertEqual(node.operands[0].name, values[left].name, name)
                self.assertEqual(node.operands[1].name, values[right].name, name)

    def test_integer_singleton_identity_select_is_retained(self):
        """The legacy one-lane masked identity select remains a candidate."""
        for name in ("group_reduce_addi_si16_c_g8s8ls1_8",
                     "group_reduce_maxi_si16_c_g8s8ls1_8",
                     "group_reduce_mini_si16_c_g8s8ls1_8"):
            graph = self.graph_for(self.rules[name])
            ops = Counter(node.op for node in graph.nodes)
            self.assertEqual(ops["pto.vdup"], 1, name)
            self.assertEqual(ops["pto.vsel"], 1, name)
            self.assertEqual(ops["pto.vcadd"] + ops["pto.vcmax"] +
                             ops["pto.vcmin"], 0, name)

    def test_type_and_attribute_boundaries(self):
        for rule in self.rules.values():
            self.assertNotIn(rule.sources[0].element, ("bf16", "i8", "si8", "ui8"))
            if rule.op == "pto.vmi.reduce_addi":
                self.assertIn(rule.sources[0].element,
                              ("i16", "si16", "ui16", "i32", "si32", "ui32"))
            if rule.op.endswith("addf"):
                self.assertEqual(dict(rule.attributes)["reassoc"], "unit")

    @unittest.skipUnless(os.environ.get("VMIPAT_TEST_OPT"), "physical verifier not requested")
    def test_all_fragments_with_physical_verifier(self):
        output = Path(os.environ["VMIPAT_TEST_OUTPUT"])
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8") as stream:
            stream.write("module {\n")
            for rule in self.rules.values():
                stream.write(self.graph_for(rule).mlir_function(rule.pattern))
            stream.write("}\n")
        result = subprocess.run([os.environ["VMIPAT_TEST_OPT"], str(output), "-o", os.devnull],
                                capture_output=True, text=True, timeout=180, check=False)
        self.assertEqual(result.returncode, 0, result.stderr[:12000])


if __name__ == "__main__":
    unittest.main()
