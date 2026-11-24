# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compact no-slots coverage for the remaining pointwise families.

The finite layout domain is 47 spellings for N in 1/2/4/8: the 35 explicit
layouts plus the twelve ``num_groups`` compact aliases (four groups times three
''lane_stride`` values).  These tests build the real generated SSA for a
representative row of every changed family, map logical lanes through the
shared ``data_windows``/``mask_windows`` contract, and evaluate the graph with
poisoned predicate carriers.  They also assert that no lane transfer is hidden
behind a free view cost role.
"""

import os
import unittest
from pathlib import Path

import test_reductions_semantics as sem
import vmipat_gen as g
from arity_contract import data_windows, mask_carrier, mask_windows, parse_layout
from patterns import (binary, bitcast, compare_select, constants, masks,
                      vector_scalar_ops)
from patterns.broadcast import compact_group_layouts, layouts
from type_expansion import LEGAL_ELEMENT_COUNTS, STORAGE_BITS, physical_type
from vmipat_framework import (AttrElement, Graph, Mask, MaskSpec, N,
                              ODSOps, Registry, Scalar, ScalarSpec, VReg,
                              load_schemas)


def _compact(spec):
    return (getattr(spec, "layout", "").startswith("num_groups") and
            ", slots" not in spec.layout)


def _source_count(spec, rule):
    return spec.count if spec.count is not N else rule.count


def _mask_bits(spec):
    return int(spec.granularity[1:])


def _evaluate_node(node, inputs, attribute):
    name = node.op.removeprefix("pto.")
    typ = node.results[0].type
    if name == "constant":
        value = dict(node.attrs)["value"]
        if isinstance(value, AttrElement):
            return [attribute[value.index]]
        return [int(value.text.split()[0])]
    bits = sem._bits(typ)
    lanes = 2048 // bits
    if name in ("vadds", "vsubs", "vmuls", "vmaxs", "vmins", "vshls", "vshrs"):
        element = sem._element(typ)
        active = sem._mask_lanes(inputs[-1], bits)
        scalar = inputs[1][0] if isinstance(inputs[1], list) else inputs[1]
        operations = {
            "vadds": lambda left, right: left + right,
            "vsubs": lambda left, right: left - right,
            "vmuls": lambda left, right: left * right,
            "vmaxs": max,
            "vmins": min,
            "vshls": lambda left, right: left << right,
            "vshrs": lambda left, right: left >> right,
        }
        wrap = (lambda value: value) if element.startswith(("f", "bf")) else (
            lambda value: sem._integer(value, element, bits))
        return [[wrap(operations[name](inputs[0][lane], scalar))
                 if lane in active else 0 for lane in range(lanes)]]
    if name == "vcmp":
        mode = dict(node.attrs)["cmp_mode"]
        active = sem._mask_lanes(inputs[2], bits)
        comparisons = {
            "eq": lambda left, right: left == right,
            "ne": lambda left, right: left != right,
            "lt": lambda left, right: left < right,
            "le": lambda left, right: left <= right,
            "gt": lambda left, right: left > right,
            "ge": lambda left, right: left >= right,
        }
        return [{lane * (bits // 8) for lane in range(lanes)
                 if lane in active and
                 comparisons[mode](inputs[0][lane], inputs[1][lane])}]
    if name == "vcmps":
        mode = dict(node.attrs)["cmp_mode"]
        active = sem._mask_lanes(inputs[2], bits)
        right = inputs[1][0] if isinstance(inputs[1], list) else inputs[1]
        comparisons = {
            "eq": lambda left, value: left == value,
            "ne": lambda left, value: left != value,
            "lt": lambda left, value: left < value,
            "le": lambda left, value: left <= value,
            "gt": lambda left, value: left > value,
            "ge": lambda left, value: left >= value,
        }
        return [{lane * (bits // 8) for lane in range(lanes)
                 if lane in active and
                 comparisons[mode](inputs[0][lane], right)}]
    return sem._evaluate_node(node, inputs)


def evaluate(graph, inputs, attribute=()):
    values = {value.name: data for value, data in zip(graph.inputs, inputs)}
    for node in graph.nodes:
        outputs = _evaluate_node(
            node, [values[value.name] for value in node.operands], attribute)
        values.update((value.name, output)
                      for value, output in zip(node.results, outputs))
    return [values[value.name] for value in graph.outputs]


def _data_parts(spec, rule, values, poison=0x5A5A):
    count = _source_count(spec, rule)
    bits = STORAGE_BITS[spec.element]
    parts = []
    for window in data_windows(count, bits, spec.layout):
        payload = [poison] * (2048 // bits)
        for logical, lane in window:
            payload[lane] = values[logical]
        parts.append(payload)
    return parts


def _mask_parts(spec, rule, truth, poison=False):
    count = _source_count(spec, rule)
    bits = _mask_bits(spec)
    carrier = mask_carrier(f"b{bits}", spec.layout)
    parts = []
    for window in mask_windows(count, f"b{bits}", spec.layout):
        lanes = {lane for logical, lane in window if truth.get(logical, False)}
        if poison:
            lanes |= set(range(2048 // carrier.bits)) - {
                lane for _, lane in window}
        parts.append({lane * (carrier.bits // 8) for lane in lanes})
    return parts


def _mask_truth(spec, rule):
    count = _source_count(spec, rule)
    carrier = mask_carrier(f"b{_mask_bits(spec)}", spec.layout)
    return {logical: (logical % 2 == 0)
            for logical in range(count)}, carrier


@unittest.skipUnless(os.environ.get("VMIPAT_TEST_ODS_JSON"),
                     "real ODS metadata required")
class CompactLayoutDomainTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schemas = load_schemas(Path(os.environ["VMIPAT_TEST_ODS_JSON"]))
        cls.pto = ODSOps(g.active_graph.get, cls.schemas)
        registry = Registry(LEGAL_ELEMENT_COUNTS)
        binary.register(registry.pattern, VReg, Mask, N, cls.pto)
        vector_scalar_ops.register(registry.pattern, VReg, Mask, Scalar, N,
                                   cls.pto)
        compare_select.register(registry.pattern, VReg, Mask, N, cls.pto)
        masks.register(registry.pattern, Mask, N, cls.pto)
        constants.register(registry.pattern, VReg, Mask, N, cls.pto)
        bitcast.register(registry.pattern, VReg, N, cls.pto, physical_type)
        cls.rules = {rule.pattern: rule for rule in registry.rules}

    def compact_rules(self, root):
        return [rule for rule in self.rules.values() if rule.op == root and
                any(_compact(spec) for spec in (*rule.sources, *rule.results))]

    def test_layout_union_is_47_distinct_spellings(self):
        explicit = {layout for count in (1, 2, 4, 8)
                    for layout, _ in layouts(count)}
        compact = {layout for count in (1, 2, 4, 8)
                   for layout, _ in compact_group_layouts(count)}
        self.assertEqual(len(explicit), 35)
        self.assertEqual(len(compact), 12)
        self.assertEqual(len(explicit | compact), 47)

    def test_compact_rule_counts_are_complete(self):
        expected = {
            "pto.vmi.vadd": 288,
            "pto.vmi.vsub": 288,
            "pto.vmi.vmul": 216,
            "pto.vmi.vmin": 288,
            "pto.vmi.vmax": 288,
            # Two native f16/f32 selectors, the native f16
            # diff_compensation selector, and the four f32 software families.
            "pto.vmi.vdiv": 216,
            "pto.vmi.vadds": 92,
            "pto.vmi.vmuls": 48,
            "pto.vmi.vmaxs": 92,
            "pto.vmi.vmins": 92,
            "pto.vmi.vshls": 72,
            "pto.vmi.vshrs": 72,
            "pto.vmi.cmpf": 432,
            "pto.vmi.cmpi": 1080,
            "pto.vmi.select": 144,
            "pto.vmi.mask_and": 36,
            "pto.vmi.mask_or": 36,
            "pto.vmi.mask_xor": 36,
            "pto.vmi.mask_not": 36,
            # Two splats across 4 counts; nonsplat across 3 counts.
            "pto.vmi.constant_mask": (2 * 4 + 3) * (3 + 2 + 1),
        }
        for root, count in expected.items():
            self.assertEqual(len(self.compact_rules(root)), count, root)
        bitcast_compact = [rule for rule in self.rules.values()
                           if rule.op == "pto.vmi.bitcast" and
                           any(_compact(spec)
                               for spec in (*rule.sources, *rule.results))]
        # The bitcast ownership migration is a separate patch; assert its
        # exact delta only when that patch is present.
        if bitcast_compact:
            self.assertEqual(len(bitcast_compact), 2892)

    def test_compact_mask_generic_and_splat_cover_the_same_domain(self):
        rules = self.compact_rules("pto.vmi.constant_mask")
        expected = {(count, granularity, layout)
                    for count in (1, 2, 4, 8)
                    for granularity in ("b8", "b16", "b32")
                    for layout, _ in compact_group_layouts(count)
                    if int(granularity[1:]) * parse_layout(layout)[2] <= 32}
        for conditions in ((("value", "dense_non_splat"),),
                           (("value", "dense_bool_splat:true"),),
                           (("value", "dense_bool_splat:false"),)):
            selected = [rule for rule in rules
                        if tuple(rule.attribute_conditions) == conditions]
            actual = {(rule.count, rule.results[0].granularity,
                       rule.results[0].layout) for rule in selected}
            domain = ({key for key in expected if key[0] > 1}
                      if conditions == (("value", "dense_non_splat"),) else expected)
            self.assertEqual(actual, domain)
            self.assertEqual(len(selected), len(domain))

    def test_every_group_count_and_stride_is_present(self):
        roots = ("pto.vmi.vadd", "pto.vmi.vadds", "pto.vmi.cmpf",
                 "pto.vmi.cmpi", "pto.vmi.select", "pto.vmi.mask_and",
                 "pto.vmi.constant_mask")
        for root in roots:
            seen = set()
            for rule in self.compact_rules(root):
                for spec in (*rule.sources, *rule.results):
                    if not _compact(spec):
                        continue
                    count = _source_count(spec, rule)
                    stride = int(spec.layout.rsplit("= ", 1)[1]) \
                        if "lane_stride" in spec.layout else 1
                    seen.add((count, stride))
            self.assertEqual(seen, {(count, stride) for count in (1, 2, 4, 8)
                                    for stride in (1, 2, 4)}, root)


class CompactGraphTest(CompactLayoutDomainTest):
    def graph_of(self, name):
        rule = self.rules[name]
        groups = g.physical_source_groups(rule)
        sources = tuple(part for group in groups for part in group)
        results = tuple(part for spec in rule.results
                        for part in g.physical_part_types(spec, rule.count))
        graph = Graph(self.schemas, sources)
        token = g.active_graph.set(graph)
        try:
            outputs = rule.emit(graph.inputs, groups)
        finally:
            g.active_graph.reset(token)
        graph.finish(outputs, results)
        return rule, graph

    def check_data_rule(self, name, values, operation, inactive=0):
        rule, graph = self.graph_of(name)
        truth = {logical: logical % 2 == 0 for logical in range(rule.count)}
        inputs = []
        for index, spec in enumerate(rule.sources):
            if isinstance(spec, MaskSpec):
                inputs.extend(_mask_parts(spec, rule, truth, poison=True))
            elif isinstance(spec, ScalarSpec):
                inputs.append(values[index])
            else:
                inputs.extend(_data_parts(spec, rule, values[index]))
        output = evaluate(graph, inputs)
        bits = STORAGE_BITS[rule.results[0].element]
        for logical in range(rule.count):
            part, lane = sem._location(logical, rule.count, bits,
                                       rule.results[0].layout)
            arguments = [value[logical] if isinstance(value, list) else value
                         for value in values]
            expected = (operation(*arguments) if truth[logical] else inactive)
            self.assertEqual(output[part][lane], expected,
                             f"{name} logical lane {logical}")
        return rule, graph, truth

    def test_binary_masked_lane_mapping(self):
        values = {
            "vadd_i16_masked_num_groups_4_lane_stride_4_4": (
                [11, 22, 33, 44], [1, 2, 3, 4], lambda a, b: a + b),
            "vsub_i8_masked_num_groups_2_lane_stride_2_2": (
                [210, 4], [10, 6], lambda a, b: (a - b) % 256),
            "vmax_i32_masked_num_groups_8_lane_stride_4_8": (
                list(range(8)), [7, 6, 5, 4, 3, 2, 1, 0],
                lambda a, b: max(a, b)),
        }
        for name, (left, right, operation) in values.items():
            self.check_data_rule(name, (left, right), operation)

    def test_vector_scalar_matches_native_part_forwarding(self):
        roots = {"pto.vmi." + name for name in
                 ("vadds", "vmuls", "vmaxs", "vmins", "vshls", "vshrs")}
        checked = 0
        for rule in self.rules.values():
            if rule.op not in roots:
                continue
            _, _, stride, _ = parse_layout(rule.sources[0].layout)
            self.assertLessEqual(_mask_bits(rule.sources[2]) * stride, 32)
            _, graph = self.graph_of(rule.pattern)
            groups = g.physical_source_groups(rule)
            part_count = len(groups[0])
            self.assertEqual(len(graph.nodes), part_count)
            for index, node in enumerate(graph.nodes):
                self.assertEqual(node.op, rule.op.replace("pto.vmi.", "pto.", 1))
                self.assertEqual(node.operands,
                                 (graph.inputs[index], graph.inputs[part_count],
                                  graph.inputs[part_count + 1 + index]))
            checked += 1
        self.assertEqual(checked, 4729)

    def test_compare_bridge_places_bits_on_declared_carrier(self):
        rule, graph = self.graph_of("cmpf_f16_olt_g4ls4_4")
        left = [1.0, 5.0, -1.0, 0.0]
        right = [2.0, 3.0, 2.0, 0.0]
        inputs = (_data_parts(rule.sources[0], rule, left) +
                  _data_parts(rule.sources[1], rule, right))
        output = evaluate(graph, inputs)
        carrier = mask_carrier("b16", rule.results[0].layout)
        expected = []
        for window in mask_windows(rule.count, "b16", rule.results[0].layout):
            expected.append({lane * (carrier.bits // 8)
                             for logical, lane in window
                             if left[logical] < right[logical]})
        self.assertEqual(output, expected)
        self.assertNotIn("pto.pbitcast", [node.op for node in graph.nodes])

    def test_compare_integer_bridge_uses_unsigned_predicate(self):
        rule, graph = self.graph_of("cmpi_i8_ult_g4ls4_4")
        left = [1, 5, 250, 0]
        right = [2, 3, 100, 0]
        inputs = (_data_parts(rule.sources[0], rule, left) +
                  _data_parts(rule.sources[1], rule, right))
        output = evaluate(graph, inputs)
        carrier = mask_carrier("b8", rule.results[0].layout)
        expected = []
        for window in mask_windows(rule.count, "b8", rule.results[0].layout):
            expected.append({lane * (carrier.bits // 8)
                             for logical, lane in window
                             if left[logical] < right[logical]})
        self.assertEqual(output, expected)

    def test_select_uses_false_value_on_inactive_lanes(self):
        rule, graph = self.graph_of("select_i16_b16_g4ls4_4")
        truth = {0: True, 1: False, 2: True, 3: False}
        yes = [10, 20, 30, 40]
        no = [1, 2, 3, 4]
        inputs = (_mask_parts(rule.sources[0], rule, truth, poison=True) +
                  _data_parts(rule.sources[1], rule, yes) +
                  _data_parts(rule.sources[2], rule, no))
        output = evaluate(graph, inputs)
        for logical in range(rule.count):
            part, lane = sem._location(logical, rule.count, 16,
                                       rule.results[0].layout)
            self.assertEqual(output[part][lane],
                             yes[logical] if truth[logical] else no[logical])

    def test_mask_and_preserves_carrier_lanes(self):
        rule, graph = self.graph_of("mask_and_b16_num_groups_4_lane_stride_4_4")
        left = {0: True, 1: True, 2: False, 3: True}
        right = {0: True, 1: False, 2: False, 3: True}
        inputs = (_mask_parts(rule.sources[0], rule, left) +
                  _mask_parts(rule.sources[1], rule, right))
        output = evaluate(graph, inputs)
        expected = _mask_parts(rule.results[0], rule,
                               {lane: left[lane] and right[lane]
                                for lane in range(4)})
        self.assertEqual(output, expected)

    def test_constant_mask_places_every_logical_bit(self):
        rule, graph = self.graph_of("constant_mask_b8_g4ls4_4")
        for values in ([1, 0, 1, 1], [0, 0, 0, 0], [1, 1, 1, 1]):
            output = evaluate(graph, [], values)
            expected = _mask_parts(rule.results[0], rule,
                                   {lane: bool(values[lane])
                                    for lane in range(4)})
            self.assertEqual(output, expected, values)

    def test_bitcast_carries_compact_layout_without_lane_move(self):
        if "bitcast_i16_to_i16_g4ls4_4" not in self.rules:
            self.skipTest("bitcast no-slots patch is not applied")
        rule, graph = self.graph_of("bitcast_i16_to_i16_g4ls4_4")
        self.assertEqual(rule.sources[0].layout, rule.results[0].layout)
        self.assertFalse(graph.nodes)
        rule, graph = self.graph_of("bitcast_f16_to_i16_g4ls4_4")
        self.assertEqual(rule.sources[0].layout, rule.results[0].layout)
        self.assertEqual([node.op for node in graph.nodes],
                         ["pto.vbitcast"] * len(graph.inputs))
        self.assertTrue(all(node.role == "view" for node in graph.nodes))

    def test_transfer_cost_is_not_a_free_view(self):
        name = "vadd_i16_masked_num_groups_4_lane_stride_4_4"
        _, graph, _ = self.check_data_rule(
            name, ([11, 22, 33, 44], [1, 2, 3, 4]), lambda a, b: a + b)
        cost = graph.cost()
        self.assertEqual(cost["semantic"], 1)
        self.assertGreater(cost["interleave"] + cost["deinterleave"] +
                           cost["pack"] + cost["unpack"] + cost["merge"], 0)
        self.assertNotIn("pto.pbitcast", [node.op for node in graph.nodes])

        name = "vadd_i16_masked_num_groups_4_4"
        _, graph, _ = self.check_data_rule(
            name, ([11, 22, 33, 44], [1, 2, 3, 4]), lambda a, b: a + b)
        self.assertEqual(graph.cost()["semantic"], 1)
        self.assertEqual(graph.cost()["interleave"], 0)
        self.assertEqual(graph.cost()["deinterleave"], 0)
        self.assertEqual(graph.cost()["pack"], 0)

    def test_inactive_data_poison_does_not_change_masked_result(self):
        rule, graph = self.graph_of("vadd_i16_masked_num_groups_4_lane_stride_4_4")
        values = [11, 22, 33, 44]
        right = [1, 2, 3, 4]
        truth = {0: True, 1: False, 2: True, 3: False}
        base = (_data_parts(rule.sources[0], rule, values) +
                _data_parts(rule.sources[1], rule, right) +
                _mask_parts(rule.sources[2], rule, truth, poison=True))
        reference = evaluate(graph, base)
        poisoned = [list(part) for part in base[:2]]
        poisoned[0][1] = 0x1111
        poisoned[0][3] = 0x2222
        actual = evaluate(graph, poisoned + [base[-1]])
        self.assertEqual(actual, reference)


if __name__ == "__main__":
    unittest.main()
