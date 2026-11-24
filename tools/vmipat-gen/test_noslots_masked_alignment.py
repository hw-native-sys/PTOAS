# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Poison-value oracle for compact-group predicate realignment.

The predicate test builds the real generated SSA for ``predicate_alignment``
and checks every logical bit under all-true, all-false, interleaved, one-hot
and poisoned-padding inputs.  The data test runs full masked family graphs on
physical inputs whose nonlogical lanes and predicate carriers are poisoned;
only logically active lanes may influence the result.

Inactive-lane contract (reviewed against the real ODS metadata and the
CANN900 emitter): every selected VMI root carries an optional ``pmode`` and
``verifyVMIPMode`` accepts only ``"zero"``.  The physical instruction form is
an implementation detail: unary/binary/vector-scalar/reduction forms use
``.x`` and zero inactive result lanes, while ``vmula``/``vaxpy`` use the
merge form ``.m`` and retain the accumulator.  To keep the VMI ``pmode=zero``
contract, the generated ``vmula``/``vaxpy`` graphs therefore materialize an
explicit zero vector and a ``vsel`` against the aligned predicate, so every
defined inactive *logical* lane is zero at the VMI boundary.  The finite
evaluator still models the physical ``.m`` merge; the test compares that
physical result with the VMI-semantic reference (zero) and a mutation that
drops the zeroing is required to fail.  Masked loads, which do carry an
explicit ``passthru`` operand, are outside this suite.  Nonlogical padding
lanes remain outside the checked domain.
"""

import os
import subprocess
import unittest
from contextvars import ContextVar
from pathlib import Path

import vmipat_gen as g
from arity_contract import data_windows, mask_carrier, mask_windows
from patterns import bitwise, fused_elementwise, reductions, shift, unary
from patterns.predicate_alignment import align, needs_transfer, unalign
from test_reductions_semantics import _evaluate, _integer, _location
from vmipat_framework import (Graph, Mask, MaskSpec, N, ODSOps, Registry,
                              Scalar, ScalarSpec, VReg, load_schemas)


COUNTS = (1, 2, 4, 8)
BITS = (8, 16, 32)


def _bytes(lanes, bits):
    stride = bits // 8
    return {lane * stride for lane in lanes}


def _lanes(payload, bits):
    stride = bits // 8
    return {position // stride for position in payload}


def _bits(spec):
    return int(spec.granularity[1:]) if isinstance(spec, MaskSpec) else g.STORAGE_BITS[spec.element]


class PredicateTransferTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = os.environ.get("VMIPAT_TEST_ODS_JSON")
        if not path:
            raise unittest.SkipTest("real ODS metadata required")
        cls.schemas = load_schemas(Path(path))
        cls.active = ContextVar("alignment_graph")
        cls.pto = ODSOps(cls.active.get, cls.schemas)

    def _graph(self, count, bits, layout):
        parts = g.physical_parts_mask(count, f"b{bits}", layout)
        graph = Graph(self.schemas, parts)
        token = g.active_graph.set(graph)
        other = self.active.set(graph)
        try:
            aligned = align(graph.inputs, count, bits, layout, self.pto)
        finally:
            g.active_graph.reset(token)
            self.active.reset(other)
        graph.finish(aligned, tuple(part.type for part in aligned))
        return graph, tuple(part.type for part in aligned)

    def _source(self, count, bits, layout, truth, poisoned):
        carrier = mask_carrier(f"b{bits}", layout)
        lanes_per_part = 2048 // carrier.bits
        windows = mask_windows(count, f"b{bits}", layout)
        payloads = []
        for window in windows:
            active = {lane for logical, lane in window if truth.get(logical, False)}
            if poisoned:
                active |= set(range(lanes_per_part)) - {lane for _, lane in window}
            payloads.append(_bytes(active, carrier.bits))
        return payloads

    def _target(self, count, bits, layout, truth):
        return [_bytes({lane for logical, lane in window if truth.get(logical, False)}, bits)
                for window in data_windows(count, bits, layout)]

    def _scenarios(self, count):
        yield "all", {lane: True for lane in range(count)}, True
        yield "none", {}, False
        yield "even", {lane: lane % 2 == 0 for lane in range(count)}, False
        yield "interleaved", {lane: lane % 3 != 1 for lane in range(count)}, False
        yield "all-but-first", {lane: lane != 0 for lane in range(count)}, True
        for lane in range(count):
            yield f"one-{lane}", {lane: True}, True

    def test_compact_group_stride_two_and_four(self):
        for count in COUNTS:
            for bits in BITS:
                for stride in (2, 4):
                    layout = f"num_groups = {count}, lane_stride = {stride}"
                    graph, result_types = self._graph(count, bits, layout)
                    self.assertTrue(all(t == f"!pto.mask<b{bits}>" for t in result_types))
                    self.assertNotIn("pto.pbitcast", [node.op for node in graph.nodes])
                    for name, truth, poisoned in self._scenarios(count):
                        inputs = self._source(count, bits, layout, truth, poisoned)
                        actual = _evaluate(graph, inputs)
                        expected = self._target(count, bits, layout, truth)
                        self.assertEqual(actual, expected, f"{layout} {name}")


    def test_carry_result_unaligns_to_declared_carrier(self):
        for count in COUNTS:
            for stride in (2, 4):
                layout = f"num_groups = {count}, lane_stride = {stride}"
                parts = g.physical_parts_mask(count, "b32", layout)
                graph = Graph(self.schemas, parts)
                token = g.active_graph.set(graph)
                other = self.active.set(graph)
                try:
                    result = unalign(graph.inputs, count, 32, layout, self.pto)
                finally:
                    g.active_graph.reset(token)
                    self.active.reset(other)
                graph.finish(result, tuple(part.type for part in result))
                for name, truth, _ in self._scenarios(count):
                    aligned = [_bytes({lane for logical, lane in window
                                       if truth.get(logical, False)}, 32)
                               for window in data_windows(count, 32, layout)]
                    expected = [_bytes({lane for logical, lane in window
                                        if truth.get(logical, False)}, 32)
                                for window in mask_windows(count, "b32", layout)]
                    self.assertEqual(_evaluate(graph, aligned), expected,
                                     f"{layout} {name}")

    def test_interleaved_mask_mutation_is_observable(self):
        layout = "num_groups = 4, lane_stride = 4"
        graph, _ = self._graph(4, 8, layout)
        base = {lane: lane % 2 == 0 for lane in range(4)}
        reference = _evaluate(graph, self._source(4, 8, layout, base, False))
        for lane in range(4):
            mutated = dict(base)
            mutated[lane] = not mutated[lane]
            actual = _evaluate(graph, self._source(4, 8, layout, mutated, False))
            self.assertNotEqual(actual, reference, f"lane {lane} mutation ignored")
            expected = self._target(4, 8, layout, mutated)
            self.assertEqual(actual, expected, f"lane {lane} mutation")


class MaskedDataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = os.environ.get("VMIPAT_TEST_ODS_JSON")
        if not path:
            raise unittest.SkipTest("real ODS metadata required")
        cls.schemas = load_schemas(Path(path))
        cls.active = ContextVar("data_graph")
        cls.pto = ODSOps(cls.active.get, cls.schemas)
        registry = Registry((1, 2, 4, 8, 64, 128, 256))
        unary.register(registry.pattern, VReg, Mask, N, cls.pto)
        bitwise.register(registry.pattern, VReg, Mask, N, cls.pto)
        shift.register(registry.pattern, VReg, Mask, N, cls.pto)
        fused_elementwise.register(registry.pattern, VReg, Mask, Scalar, N, cls.pto)
        reductions.register(registry.pattern, VReg, Mask, N, cls.pto)
        cls.rules = {rule.pattern: rule for rule in registry.rules}

    def _graph(self, rule):
        groups = g.physical_source_groups(rule)
        sources = tuple(part for group in groups for part in group)
        results = tuple(part for spec in rule.results
                        for part in g.physical_part_types(spec, rule.count))
        graph = Graph(self.schemas, sources)
        token = g.active_graph.set(graph)
        other = self.active.set(graph)
        try:
            outputs = rule.emit(graph.inputs, groups)
        finally:
            g.active_graph.reset(token)
            self.active.reset(other)
        graph.finish(outputs, results)
        return graph, groups

    def _logical(self, rule, index, bits):
        width = 1 << bits
        op = rule.op.rsplit(".", 1)[-1]
        element = rule.sources[index].element
        if op in ("vshl", "vshr"):
            # Keep both the shifted value and the shift amount non-zero and in
            # range.  The generic arithmetic formula shifts every i8 value out
            # of the word, which would make the old sensitivity check vacuous.
            limit = max(1, bits // 2)
            shift = [1 + (logical % limit) for logical in range(rule.count)]
            if index == 1:
                return shift
            return [1] * rule.count if op == "vshl" else [width - 1] * rule.count
        values = [((index + 1) * 37 + logical * 19 + 11) % width
                  for logical in range(rule.count)]
        return [_integer(value, element, bits) for value in values]

    def _fill(self, rule, groups, truth, poisoned):
        spec = rule.sources[0]
        bits = _bits(spec)
        count = rule.count
        windows = data_windows(count, bits, spec.layout)
        payloads = []
        logicals = []
        for index, source in enumerate(rule.sources):
            if isinstance(source, ScalarSpec):
                # Scalar ports are one graph input.  Repeating the value in the
                # logical reference list lets ``_reference`` consume the same
                # argument order as the generated SSA (for vaxpy: x, acc,
                # alpha).
                scalar = 3
                payloads.append(scalar)
                logicals.append([scalar] * count)
                continue
            if isinstance(source, MaskSpec):
                carrier = mask_carrier(f"b{bits}", source.layout)
                lanes_per_part = 2048 // carrier.bits
                windows = mask_windows(count, f"b{bits}", source.layout)
                group = []
                for window in windows:
                    active = {lane for logical, lane in window if truth.get(logical, False)}
                    if poisoned:
                        active |= set(range(lanes_per_part)) - {lane for _, lane in window}
                    group.append(_bytes(active, carrier.bits))
                payloads.extend(group)
                logicals.append(None)
                continue
            values = self._logical(rule, index, bits)
            group = []
            for window in data_windows(count, bits, source.layout):
                payload = [0x5A5A & ((1 << bits) - 1)] * (2048 // bits)
                for logical, lane in window:
                    payload[lane] = values[logical]
                group.append(payload)
            payloads.extend(group)
            logicals.append(values)
        return payloads, logicals

    def _result_meta(self, rule):
        spec = rule.results[0]
        count = rule.count if spec.count is N else spec.count
        return spec, count, _bits(spec)

    def _inactive_reference(self, rule, logicals, logical):
        """Return the VMI-semantic inactive value for one logical lane.

        ``verifyVMIPMode`` accepts only ``pmode="zero"`` (absent is the same
        mode), so every defined inactive logical lane of every selected root
        is zero.  The fused patterns currently lower to the physical merge form
        (``.m``); their explicit ``vsel`` against a zero vector is what makes
        the generated graph satisfy this reference.  The physical evaluator
        still models the merge, so removing that data flow must fail.
        """
        del rule, logicals, logical
        return 0

    def _reduction_expected(self, rule, values, result_bits):
        """Semantic reduction result, preserving the source element signedness."""
        total = sum(values)
        element = rule.sources[0].element
        if element.startswith(("f", "bf")):
            return total
        return _integer(total, element, result_bits)

    def _assert_lanes(self, rule, output, logicals, truth):
        spec, result_count, result_bits = self._result_meta(rule)
        if rule.op.startswith("pto.vmi.group_reduce_"):
            groups = dict(rule.attributes).get("num_groups", 1)
            size = rule.count // groups
            self.assertEqual(result_count, groups)
            for group in range(groups):
                values = [logicals[0][lane]
                          for lane in range(group * size, (group + 1) * size)
                          if truth.get(lane, False)]
                expected = self._reduction_expected(rule, values, result_bits)
                part, lane = _location(group, result_count, result_bits, spec.layout)
                self.assertEqual(output[part][lane], expected,
                                 f"{rule.pattern} group {group}")
            return
        if rule.op.startswith("pto.vmi.reduce_"):
            values = [logicals[0][lane] for lane in range(rule.count)
                      if truth.get(lane, False)]
            expected = self._reduction_expected(rule, values, result_bits)
            part, lane = _location(0, result_count, result_bits, spec.layout)
            self.assertEqual(output[part][lane], expected, rule.pattern)
            return
        for logical in range(rule.count):
            part, lane = _location(logical, result_count, result_bits, spec.layout)
            if truth.get(logical, False):
                inputs = [values[logical] for values in logicals if values is not None]
                expected = self._reference(rule, inputs)
                state = "active"
            else:
                expected = self._inactive_reference(rule, logicals, logical)
                state = "inactive"
            self.assertEqual(output[part][lane], expected,
                             f"{rule.pattern} lane {logical} ({state})")

    def _reference(self, rule, values):
        element = rule.sources[0].element
        bits = _bits(rule.sources[0])
        op = rule.op.rsplit(".", 1)[-1]
        if op in ("vneg", "vabs", "vnot", "vrelu"):
            value = values[0]
            result = {"vneg": -value, "vabs": abs(value),
                      "vnot": ~value, "vrelu": max(value, 0)}[op]
        elif op in ("andi", "ori", "xori"):
            left, right = values[0], values[1]
            result = {"andi": left & right, "ori": left | right,
                      "xori": left ^ right}[op]
        elif op in ("vshl", "vshr"):
            left, right = values[0], values[1]
            result = left << right if op == "vshl" else left >> right
        elif op == "vmula":
            result = values[0] + values[1] * values[2]
        elif op == "vaxpy":
            # Generated operand order: x, acc, alpha.
            result = values[0] * values[2] + values[1]
        else:
            raise ValueError(f"no reference for {rule.pattern}")
        if element.startswith(("f", "bf")):
            return result
        return _integer(result, element, bits)

    def _raw_mask_graph(self, rule):
        """Rebuild a selected graph with the physical carrier instead of ``align``.

        A compact no-slots layout keeps data at lane ``i`` while the mask
        carrier stores that logical bit at carrier lane ``i * residual_stride``.
        Feeding the carrier directly therefore activates the wrong data lanes;
        the oracle must reject that graph.
        """
        groups = g.physical_source_groups(rule)
        sources = tuple(part for group in groups for part in group)
        results = tuple(part for spec in rule.results
                        for part in g.physical_part_types(spec, rule.count))
        data_count = len(groups[0])
        if len(groups) != 2 or rule.op != "pto.vmi.vneg":
            raise unittest.SkipTest(
                "raw-carrier mutation is only implemented for vneg")
        graph = Graph(self.schemas, sources)
        token = g.active_graph.set(graph)
        other = self.active.set(graph)
        try:
            data = graph.inputs[:data_count]
            masks = graph.inputs[data_count:]
            outputs = tuple(self.pto.vneg(source, mask, result=source.type,
                                          role="semantic")
                            for source, mask in zip(data, masks))
        finally:
            g.active_graph.reset(token)
            self.active.reset(other)
        graph.finish(outputs, results)
        return graph

    def _raw_fused_graph(self, rule):
        """Rebuild ``vmula``/``vaxpy`` without the VMI zeroing select.

        The physical instruction is the merge form, so this graph retains the
        accumulator on inactive lanes.  It is exactly the emitted behavior an
        oracle that only models the instruction would accept; the VMI-semantic
        oracle must reject it.
        """
        op = rule.op.rsplit(".", 1)[-1]
        if op not in ("vmula", "vaxpy"):
            raise unittest.SkipTest("raw fused mutation needs vmula/vaxpy")
        groups = g.physical_source_groups(rule)
        sources = tuple(part for group in groups for part in group)
        results = tuple(part for spec in rule.results
                        for part in g.physical_part_types(spec, rule.count))
        graph = Graph(self.schemas, sources)
        token = g.active_graph.set(graph)
        other = self.active.set(graph)
        try:
            parts = []
            offset = 0
            for group in groups:
                parts.append(graph.inputs[offset:offset + len(group)])
                offset += len(group)
            bits = _bits(rule.sources[0])
            layout = rule.sources[0].layout
            if op == "vmula":
                acc, lhs, rhs, mask = parts
                aligned = align(mask, rule.count, bits, layout, self.pto)
                outputs = tuple(
                    self.pto.vmula(acc_part, lhs_part, rhs_part, part_mask,
                                   result=acc_part.type, role="semantic")
                    for acc_part, lhs_part, rhs_part, part_mask
                    in zip(acc, lhs, rhs, aligned))
            else:
                x, acc, alpha, mask = parts
                aligned = align(mask, rule.count, bits, layout, self.pto)
                alpha_part = alpha[0]
                outputs = tuple(
                    self.pto.vaxpy(x_part, acc_part, alpha_part, part_mask,
                                   result=x_part.type, role="semantic")
                    for x_part, acc_part, part_mask
                    in zip(x, acc, aligned))
        finally:
            g.active_graph.reset(token)
            self.active.reset(other)
        graph.finish(outputs, results)
        return graph

    def test_raw_mask_carrier_mutation_is_rejected(self):
        rule = self.rules["vneg_i8_g4ls4_masked_4"]
        self.assertTrue(needs_transfer(rule.sources[0].layout))
        truth = {lane: True for lane in range(rule.count)}
        graph, groups = self._graph(rule)
        inputs, logicals = self._fill(rule, groups, truth, True)
        correct = _evaluate(graph, inputs)
        self._assert_lanes(rule, correct, logicals, truth)

        raw = self._raw_mask_graph(rule)
        mutated = _evaluate(raw, inputs)
        with self.assertRaises(AssertionError):
            self._assert_lanes(rule, mutated, logicals, truth)

        spec, result_count, result_bits = self._result_meta(rule)
        differing = []
        for logical in range(rule.count):
            part, lane = _location(logical, result_count, result_bits, spec.layout)
            if mutated[part][lane] != correct[part][lane]:
                differing.append(logical)
        self.assertEqual(differing, list(range(1, rule.count)))

    def test_fused_pmode_zero_mutation_is_rejected(self):
        """The VMI ``pmode=zero`` contract needs explicit generated data flow.

        The physical ``vmula``/``vaxpy`` merge form retains the accumulator on
        inactive lanes, so an oracle that only models the instruction would
        accept that behavior.  The generated pattern must instead carry an
        explicit zero vector and select; removing those nodes is a mutation the
        semantic oracle has to reject on every inactive logical lane.
        """
        for name in ("vmula_i32_masked_g4ls4_4",
                     "vaxpy_f16_masked_g4ls4_4"):
            self.assertIn(name, self.rules)
            rule = self.rules[name]
            truth = {lane: lane % 2 == 0 for lane in range(rule.count)}
            graph, groups = self._graph(rule)
            inputs, logicals = self._fill(rule, groups, truth, True)
            correct = _evaluate(graph, inputs)
            self._assert_lanes(rule, correct, logicals, truth)

            ops = [node.op for node in graph.nodes]
            self.assertIn(f"pto.{rule.op.rsplit('.', 1)[-1]}", ops)
            self.assertIn("pto.vdup", ops)
            self.assertIn("pto.vsel", ops)

            raw = self._raw_fused_graph(rule)
            # One shared zero ``vdup`` and one ``vsel`` per physical part are
            # real semantic nodes; the graph cost must carry them rather than
            # hiding the zeroing behind the merge form.
            self.assertEqual(graph.cost()["semantic"],
                             raw.cost()["semantic"] + 2,
                             f"{rule.pattern}: explicit zeroing cost")
            mutated = _evaluate(raw, inputs)
            with self.assertRaises(AssertionError):
                self._assert_lanes(rule, mutated, logicals, truth)

            spec, result_count, result_bits = self._result_meta(rule)
            op = rule.op.rsplit(".", 1)[-1]
            acc_index = 0 if op == "vmula" else 1
            inactive = [lane for lane in range(rule.count) if not truth[lane]]
            self.assertTrue(inactive)
            for lane in inactive:
                part, physical = _location(lane, result_count, result_bits,
                                           spec.layout)
                self.assertEqual(mutated[part][physical],
                                 logicals[acc_index][lane],
                                 f"{rule.pattern} lane {lane} raw merge")
                self.assertNotEqual(correct[part][physical],
                                    mutated[part][physical],
                                    f"{rule.pattern} lane {lane} was not zeroed")

    def test_masked_elementwise_and_reduction_lanes(self):
        selected = (
            "vneg_i8_g4ls4_masked_4",
            "vneg_i16_g2ls4_masked_2",
            "andi_i8_g4ls4_masked_4",
            "vshl_i8_g8ls2_masked_8",
            "vmula_i32_masked_g4ls4_4",
            "vaxpy_f16_masked_g4ls4_4",
            "reduce_addi_i16_g8ls2_to_c_8",
            "group_reduce_addi_i16_ls4_g2s0ls1_8",
        )
        for name in selected:
            self.assertIn(name, self.rules)
            rule = self.rules[name]
            graph, groups = self._graph(rule)
            scenarios = (
                ("all", {lane: True for lane in range(rule.count)}),
                ("none", {}),
                ("even", {lane: lane % 2 == 0 for lane in range(rule.count)}),
                ("interleaved", {lane: lane % 3 != 1 for lane in range(rule.count)}),
            )
            for scenario, truth in scenarios:
                inputs, logicals = self._fill(rule, groups, truth, True)
                output = _evaluate(graph, inputs)
                self._assert_lanes(rule, output, logicals, truth)
                if scenario == "all":
                    self._assert_mask_sensitivity(rule, graph, groups, truth)
            if rule.op.startswith("pto.vmi.reduce_"):
                inputs, logicals = self._fill(rule, groups, {}, False)
                output = _evaluate(graph, inputs)
                self._assert_lanes(rule, output, logicals, {})

    def _assert_mask_sensitivity(self, rule, graph, groups, truth):
        spec, result_count, result_bits = self._result_meta(rule)
        if rule.op.startswith(("pto.vmi.reduce_", "pto.vmi.group_reduce_")):
            baseline, _ = self._fill(rule, groups, truth, False)
            reference = _evaluate(graph, baseline)
            groups_count = (dict(rule.attributes).get("num_groups", 1)
                            if rule.op.startswith("pto.vmi.group_reduce_") else 1)
            size = rule.count // groups_count
            self.assertEqual(result_count, groups_count)
            for lane in range(rule.count):
                mutated = dict(truth)
                mutated[lane] = False
                inputs, logicals = self._fill(rule, groups, mutated, False)
                output = _evaluate(graph, inputs)
                group = lane // size
                part, physical = _location(group, result_count, result_bits,
                                           spec.layout)
                values = [logicals[0][item]
                          for item in range(group * size, (group + 1) * size)
                          if mutated.get(item, False)]
                expected = self._reduction_expected(rule, values, result_bits)
                self.assertEqual(output[part][physical], expected,
                                 f"{rule.pattern}: lane {lane} in group {group}")
                self.assertNotEqual(output[part][physical],
                                    reference[part][physical],
                                    f"{rule.pattern}: clearing lane {lane} was "
                                    f"not observed in group {group}")
            return
        baseline, _ = self._fill(rule, groups, truth, False)
        reference = _evaluate(graph, baseline)
        observed = []
        for lane in range(rule.count):
            mutated = dict(truth)
            mutated[lane] = False
            inputs, logicals = self._fill(rule, groups, mutated, False)
            output = _evaluate(graph, inputs)
            self._assert_lanes(rule, output, logicals, mutated)
            part, physical = _location(lane, result_count, result_bits, spec.layout)
            active = self._reference(rule, [values[lane] for values in logicals
                                            if values is not None])
            inactive = self._inactive_reference(rule, logicals, lane)
            self.assertEqual(output[part][physical], inactive,
                             f"{rule.pattern}: lane {lane} inactive value")
            if active != inactive:
                self.assertNotEqual(output[part][physical],
                                    reference[part][physical],
                                    f"{rule.pattern}: clearing lane {lane} was "
                                    "not observable at its own result lane")
                observed.append(lane)
        self.assertEqual(observed, list(range(rule.count)),
                         f"{rule.pattern}: mask sensitivity was not observable "
                         "for every logical lane")

    @unittest.skipUnless(os.environ.get("VMIPAT_TEST_OPT"),
                         "physical verifier not requested")
    def test_fused_graphs_with_physical_verifier(self):
        """Feed the real generated fused SSA to the physical ODS verifier."""
        names = ("vmula_i16_masked_g4ls4_4", "vmula_si16_masked_g4ls4_4",
                 "vmula_i32_masked_g4ls4_4", "vmula_ui32_masked_g4ls4_4",
                 "vmula_f16_masked_g4ls4_4", "vmula_bf16_masked_g4ls4_4",
                 "vaxpy_f16_masked_g4ls4_4", "vaxpy_f32_masked_g4ls4_4")
        output = Path(os.environ["VMIPAT_TEST_OUTPUT"])
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8") as stream:
            stream.write("module {\n")
            for name in names:
                rule = self.rules[name]
                graph, _ = self._graph(rule)
                stream.write(graph.mlir_function(name))
            stream.write("}\n")
        result = subprocess.run(
            [os.environ["VMIPAT_TEST_OPT"], str(output), "-o", os.devnull],
            capture_output=True, text=True, timeout=180, check=False)
        self.assertEqual(result.returncode, 0, result.stderr[:12000])


if __name__ == "__main__":
    unittest.main()
