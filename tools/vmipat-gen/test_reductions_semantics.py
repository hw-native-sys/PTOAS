# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Interpret reduction graphs with active poisoned padding and empty masks.

This finite value model checks logical indexing, signedness, accumulator
width, slot placement, and predicate-bit views. It deliberately does not
model device floating-point rounding, NaN payloads, or signed-zero ties.
Those remain physical instruction contracts and require target validation.
"""

import math
import re
import unittest

from arity_contract import (mask_carrier, mask_windows, parse_layout,
                           physical_arity, physical_parts_mask)
from test_reductions import ReductionGraphTest


def _element(typ):
    return re.search(r'x([^>]+)>', typ).group(1)


def _bits(typ):
    return int(re.search(r'(?:x(?:si|ui|i|f)|<b)([0-9]+)', typ).group(1))


def _integer(value, element, bits):
    if element.startswith("f"):
        return value
    value = int(value) % (1 << bits)
    if element.startswith("si") and value >= 1 << (bits - 1):
        value -= 1 << bits
    return value


def _identity(operation, element, bits):
    if operation.endswith("add"):
        return 0
    if element.startswith("f"):
        return -math.inf if operation.endswith("max") else math.inf
    if operation.endswith("max"):
        return -(1 << (bits - 1)) if element.startswith("si") else 0
    return (1 << (bits - (1 if element.startswith("si") else 0))) - 1


def _combine(operation, left, right):
    if operation.endswith("add"):
        return left + right
    return max(left, right) if operation.endswith("max") else min(left, right)


def _view_vector(values, source_bits, target_bits, target_element):
    words = 0
    for index, value in enumerate(values):
        words |= (int(value) % (1 << source_bits)) << (index * source_bits)
    mask = (1 << target_bits) - 1
    return [_integer((words >> (index * target_bits)) & mask, target_element, target_bits)
            for index in range(2048 // target_bits)]


def _mask_lanes(payload, bits):
    """Physical predicate lanes named by a byte-position set.

    ``payload`` contains the byte offset of the first byte of each carrier
    lane in the 256-byte physical predicate image.  A position that is not a
    carrier boundary is malformed input, not a lane: silently truncating it
    (``position // stride``) aliases unrelated lanes, which is exactly how an
    all-false logical mask used to become active.
    """
    stride = bits // 8
    if stride <= 0:
        raise ValueError("predicate lane width must be at least one byte")
    limit = 2048 // 8
    lanes = set()
    for position in payload:
        if position < 0 or position >= limit or position % stride:
            raise ValueError(
                "predicate payload contains non-carrier byte position "
                f"{position}")
        lanes.add(position // stride)
    return lanes


def _mask_bytes(lanes, bits):
    stride = bits // 8
    limit = 2048 // bits
    positions = set()
    for lane in lanes:
        if lane < 0 or lane >= limit:
            raise ValueError(f"predicate lane {lane} outside mask<b{bits}>")
        positions.add(lane * stride)
    return positions


def _pack_lanes(source, source_bits, result_bits, part):
    """Apply the A5 ``ppack``/``punpack`` contiguous-half placement.

    The A5 CA model and the canonical PTO-ISA ``ppack``/``punpack`` pages both
    define these ops as a half move over the 256-bit predicate image, not as
    the even/odd bit compaction once documented in the VPTO micro-ISA page:

    * ``ppack`` copies the N source lanes into the selected half of the 2N
      destination lanes (LOWER -> lanes 0..N-1, HIGHER -> lanes N..2N-1).
    * ``punpack`` copies the selected half of the 2N source lanes into the N
      destination lanes (LOWER -> source 0..N-1, HIGHER -> source N..2N-1).
    """
    if part not in ("LOWER", "HIGHER"):
        raise ValueError(f"unsupported predicate part: {part!r}")
    source_lanes = 2048 // source_bits
    result_lanes = 2048 // result_bits
    if source_bits == result_bits:
        if source_lanes != result_lanes:
            raise ValueError("same-granularity predicate width mismatch")
        return set(source)
    if source_lanes == 2 * result_lanes:
        # punpack: 2N -> N lanes, selecting the low or high source half.
        base = 0 if part == "LOWER" else result_lanes
        return {lane - base for lane in source
                if base <= lane < base + result_lanes}
    if result_lanes == 2 * source_lanes:
        # ppack: N -> 2N lanes, placing the source in the low or high half.
        base = 0 if part == "LOWER" else source_lanes
        if any(lane < 0 or lane >= source_lanes for lane in source):
            raise ValueError("ppack source lane outside its carrier")
        return {lane + base for lane in source}
    raise ValueError(
        f"predicate granularity step must be 2x: b{source_bits} -> "
        f"b{result_bits}")


def _active_data_lanes(payload, mask_bits, data_bits):
    """Decode a mask carrier and map its lanes onto data physical lanes.

    ``_mask_lanes`` validates against the *mask carrier* width.  A wider
    carrier stores one logical bit per ``mask_bits // data_bits`` data lanes
    (the layout lane stride), so the data-lane index is the carrier lane
    scaled by that factor.
    """
    lanes = _mask_lanes(payload, mask_bits)
    if mask_bits == data_bits:
        return lanes
    if mask_bits < data_bits:
        raise ValueError("mask carrier is narrower than the data element")
    factor, remainder = divmod(mask_bits, data_bits)
    if remainder:
        raise ValueError("mask carrier is not a data-element multiple")
    return {lane * factor for lane in lanes}


def _interleave_lanes(lhs, rhs, lanes):
    """Predicate interleave: low/high halves of the interleaved stream."""
    half = lanes // 2
    low, high = set(), set()
    for lane in lhs:
        target = low if lane < half else high
        target.add(2 * (lane if lane < half else lane - half))
    for lane in rhs:
        target = low if lane < half else high
        target.add(2 * (lane if lane < half else lane - half) + 1)
    return low, high


def _deinterleave_lanes(lhs, rhs, lanes):
    """Predicate de-interleave at single-bit lane granularity.

    The A5 contract (also stated by ``SimplifyStaticPredicateDeinterleave``)
    is ``low = [even(lhs); even(rhs)]`` and
    ``high = [odd(lhs); odd(rhs)]``: each compacted image occupies one half of
    its result, so ``rhs`` contributes to the upper half of both outputs.
    """
    half = lanes // 2
    low, high = set(), set()
    for source, base in ((lhs, 0), (rhs, half)):
        for lane in source:
            if lane < 0 or lane >= lanes:
                raise ValueError("predicate de-interleave lane out of range")
            target = low if lane % 2 == 0 else high
            target.add(base + lane // 2)
    return low, high


def _elementwise(name, inputs, bits, lanes, element, mask_bits):
    """Interpret the masked elementwise VPTO forms emitted by this generator."""
    if name not in ("vneg", "vabs", "vnot", "vrelu",
                    "vadd", "vsub", "vmul", "vand", "vor", "vxor",
                    "vshl", "vshr", "vmula", "vaxpy", "vlrelu", "vprelu"):
        return None
    active = _active_data_lanes(inputs[-1], mask_bits, bits)

    # ``_integer`` already applies the element's width and signedness.  Do not
    # additionally mask with ``(1 << bits) - 1``: that would turn every signed
    # ``siN`` result into its unsigned bit pattern, corrupting signed partial
    # combines even when the generated physical graph is correct.
    def wrap(value):
        if element.startswith("f"):
            return value
        return _integer(value, element, bits)

    # Inactive-lane model.  The CANN900 emitter selects ``.x`` (zeroing) for
    # unary, binary, vector-scalar, and fused activation forms, and ``.m``
    # (merge with the accumulator) for vmula/vaxpy.  Model those forms rather
    # than assuming that every masked op preserves its first source.
    def unary(operation):
        values = [wrap(v) for v in inputs[0]]
        return [[wrap(operation(value)) if lane in active else 0
                 for lane, value in enumerate(values)]]

    if name in ("vneg", "vabs", "vnot", "vrelu"):
        operations = {
            "vneg": lambda value: -value,
            "vabs": abs,
            "vnot": lambda value: ~value,
            "vrelu": lambda value: max(value, 0),
        }
        return unary(operations[name])
    if name in ("vadd", "vsub", "vmul", "vand", "vor", "vxor", "vshl", "vshr"):
        left, right = ([wrap(v) for v in values] for values in inputs[:2])
        operations = {
            "vadd": lambda a, b: a + b,
            "vsub": lambda a, b: a - b,
            "vmul": lambda a, b: a * b,
            "vand": lambda a, b: a & b,
            "vor": lambda a, b: a | b,
            "vxor": lambda a, b: a ^ b,
            "vshl": lambda a, b: a << b,
            "vshr": lambda a, b: a >> b,
        }
        operation = operations[name]
        return [[wrap(operation(left[lane], right[lane])) if lane in active else 0
                 for lane in range(lanes)]]
    if name == "vmula":
        acc, lhs, rhs = ([wrap(v) for v in values] for values in inputs[:3])
        return [[wrap(acc[lane] + lhs[lane] * rhs[lane]) if lane in active else acc[lane]
                 for lane in range(lanes)]]
    if name == "vaxpy":
        x, acc = ([wrap(v) for v in values] for values in inputs[:2])
        # The generator declares alpha as a scalar port; a reduced graph may
        # still bind it to a one-element carrier.  Accept both spellings.
        alpha_value = inputs[2][0] if isinstance(inputs[2], list) else inputs[2]
        scalar = wrap(alpha_value)
        return [[wrap(x[lane] * scalar + acc[lane]) if lane in active else acc[lane]
                 for lane in range(lanes)]]
    if name == "vlrelu":
        values = [wrap(v) for v in inputs[0]]
        slope = wrap(inputs[1][0] if isinstance(inputs[1], list) else inputs[1])
        return [[wrap(value * slope if value < 0 else value) if lane in active else 0
                 for lane, value in enumerate(values)]]
    if name == "vprelu":
        values, alpha = ([[wrap(v) for v in item] for item in inputs[:2]])
        return [[wrap(value * alpha[lane] if value < 0 else value) if lane in active else 0
                 for lane, value in enumerate(values)]]
    return None


def _evaluate_node(node, inputs):
    name = node.op.removeprefix("pto.")
    attrs = dict(node.attrs)
    typ = node.results[0].type
    if name == "constant":
        literal = attrs["value"].text.split()[0]
        value = (float(literal) if any(ch in literal for ch in ".eE")
                 else int(literal))
        return [value]
    bits = _bits(typ)
    if name.startswith("pset_"):
        pattern = attrs["pattern"]
        active = 2048 // bits if pattern == "PAT_ALL" else (
            0 if pattern == "PAT_ALLF" else int(pattern.removeprefix("PAT_VL")))
        return [set(range(0, active * (bits // 8), bits // 8))]
    if name.startswith("plt_"):
        return [set(range(0, inputs[0] * (bits // 8), bits // 8)), 0]
    if name == "pbitcast":
        return inputs
    if name == "pand":
        return [inputs[0] & inputs[1] & inputs[2]]
    if name == "por":
        value = inputs[0] | inputs[1]
        return [value & inputs[2] if len(inputs) > 2 else value]
    if name == "pnot":
        return [inputs[1] - inputs[0]]
    if name in ("ppack", "punpack"):
        source_bits = _bits(node.operands[0].type)
        part = attrs.get("part", "LOWER")
        source = _mask_lanes(inputs[0], source_bits)
        target = _pack_lanes(source, source_bits, bits, part)
        return [_mask_bytes(target, bits)]
    if name.startswith(("pdintlv", "pintlv")):
        source_bits = _bits(node.operands[0].type)
        left = _mask_lanes(inputs[0], source_bits)
        right = _mask_lanes(inputs[1], source_bits)
        lanes = 2048 // source_bits
        if name.startswith("pdintlv"):
            low, high = _deinterleave_lanes(left, right, lanes)
        else:
            low, high = _interleave_lanes(left, right, lanes)
        return [_mask_bytes(low, source_bits), _mask_bytes(high, source_bits)]
    element = _element(typ)
    lanes = 2048 // bits
    elementwise = _elementwise(name, inputs, bits, lanes, element,
                                _bits(node.operands[-1].type))
    if elementwise is not None:
        return elementwise
    if name == "vbitcast":
        return [_view_vector(inputs[0], _bits(node.operands[0].type), bits, element)]
    if name in ("vcadd", "vcmax", "vcmin"):
        source_bits = _bits(node.operands[0].type)
        source_element = _element(node.operands[0].type)
        value = _identity(name, source_element, source_bits)
        active = _active_data_lanes(inputs[1],
                                    _bits(node.operands[1].type),
                                    source_bits)
        for lane, operand in enumerate(inputs[0]):
            if lane in active:
                value = _combine(name, value, operand)
        return [[_integer(value, element, bits)] + [0] * (lanes - 1)]
    if name in ("vcgadd", "vcgmax", "vcgmin"):
        source_bits = _bits(node.operands[0].type)
        source_element = _element(node.operands[0].type)
        if source_bits not in (16, 32):
            raise ValueError(f"{name} oracle supports 16-bit and 32-bit carriers")
        size = len(inputs[0]) // 8
        active = _active_data_lanes(inputs[1],
                                    _bits(node.operands[1].type),
                                    source_bits)
        results = []
        for group in range(8):
            value = _identity(name, source_element, source_bits)
            for lane in range(group * size, (group + 1) * size):
                if lane in active:
                    value = _combine(name, value, inputs[0][lane])
            results.append(value)
        if name == "vcgadd" and source_bits == 16 and \
                not source_element.startswith("f"):
            # The hardware sums 16-bit integers into 32 bits.  In the declared
            # 16-bit carrier group g is the low halfword at lane 2g; its high
            # halfword is padding at lane 2g+1, not another group.
            wide_element = element.replace("16", "32")
            output = [0] * lanes
            for group, value in enumerate(results):
                word = _integer(value, wide_element, 32)
                output[2 * group] = _integer(word & 0xffff, element, 16)
                output[2 * group + 1] = _integer((word >> 16) & 0xffff,
                                                 element, 16)
            return [output]
        results = [_integer(value, element, bits) for value in results]
        return [results + [0] * (lanes - 8)]
    if name == "vdup":
        # The source is either a vector (one-lane splat from an existing
        # carrier) or the scalar result of a constant; both name one value.
        value = inputs[0][0] if isinstance(inputs[0], list) else inputs[0]
        active = _active_data_lanes(inputs[1],
                                    _bits(node.operands[1].type), bits)
        return [[value if lane in active else 0 for lane in range(lanes)]]
    if name == "vsel":
        active = _active_data_lanes(inputs[2],
                                    _bits(node.operands[2].type), bits)
        return [[inputs[0][lane] if lane in active else inputs[1][lane]
                 for lane in range(lanes)]]
    active = _active_data_lanes(inputs[2],
                                _bits(node.operands[2].type), bits)
    return [[_integer(_combine(name, inputs[0][lane], inputs[1][lane]), element, bits)
             if lane in active else 0 for lane in range(lanes)]]


def _evaluate(graph, inputs):
    values = {value.name: data for value, data in zip(graph.inputs, inputs)}
    for node in graph.nodes:
        outputs = _evaluate_node(node, [values[value.name] for value in node.operands])
        values.update((value.name, output) for value, output in zip(node.results, outputs))
    return [values[value.name] for value in graph.outputs]


def _location(logical, count, bits, layout):
    """Reference index formula, independent from source_windows enumeration."""
    kind, factor, stride, slots = parse_layout(layout)
    lanes = 2048 // bits
    if kind == "num_groups":
        if slots == 0:
            return 0, logical
        return logical // slots, (logical % slots) * stride
    block = lanes // 8 if kind == "block_deinterleaved" else 1
    factor = factor if kind in ("deinterleaved", "block_deinterleaved") else 1
    channel = (logical // block) % factor
    position = ((logical // (block * factor)) * block + logical % block) * stride
    preceding = 0
    for previous in range(channel):
        full, remainder = divmod(count, block * factor)
        length = full * block + min(block, max(0, remainder - previous * block))
        preceding += max(0, ((length - 1) * stride + lanes) // lanes)
    return preceding + position // lanes, position % lanes


def _inputs(rule, graph, empty):
    element = rule.sources[0].element
    bits = int(re.search(r'[0-9]+', element).group())
    layout = rule.sources[0].layout
    arity = physical_arity(rule.count, 2048 // bits, layout)
    poison = _integer(30001, element, bits)
    vectors = [[poison] * (2048 // bits) for _ in range(arity)]
    carrier = mask_carrier(f"b{bits}", layout)
    masks = physical_parts_mask(rule.count, f"b{bits}", layout)
    mask_map = {}
    # Seed exactly the physical carrier lanes.  ``range(256)`` also
    # names the unused byte positions between wider carrier lanes; those
    # are not predicate lanes and must never alias one.
    carrier_positions = {lane * (carrier.bits // 8)
                         for lane in range(2048 // carrier.bits)}
    predicates = [set(carrier_positions) for _ in masks]
    for part, window in enumerate(mask_windows(rule.count, f"b{bits}", layout)):
        for logical, lane in window:
            if logical in mask_map:
                raise ValueError("duplicate logical predicate lane")
            mask_map[logical] = (part, lane * (carrier.bits // 8))
    logical_values = []
    logical_active = []
    for logical in range(rule.count):
        raw = (logical * 7919 + 32761) % 60013 - 30000
        value = _integer(raw, element, bits)
        active = not empty and logical % 3 != 1
        part, lane = _location(logical, rule.count, bits, layout)
        vectors[part][lane] = value
        if not active:
            mask_part, mask_lane = mask_map[logical]
            predicates[mask_part].discard(mask_lane)
        logical_values.append(value)
        logical_active.append(active)
    return vectors + predicates, logical_values, logical_active


class ReductionSemanticsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.builder = ReductionGraphTest(methodName="test_complete_finite_domain")
        ReductionGraphTest.setUpClass()

    def test_i16_full_add_wraps_low_halfword(self):
        for element, values, wrapped in (
                ("si16", [32767] * 8, -8),
                ("ui16", [65535] * 8, 65528)):
            rule = self.builder.rules[f"reduce_addi_{element}_c_to_c_8"]
            graph = self.builder.graph_for(rule)
            bits = 16
            layout = rule.sources[0].layout
            arity = physical_arity(rule.count, 2048 // bits, layout)
            vectors = [[30001] * (2048 // bits) for _ in range(arity)]
            carrier_positions = {lane * (bits // 8)
                                 for lane in range(2048 // bits)}
            predicates = [set(carrier_positions) for _ in range(arity)]
            for logical, value in enumerate(values):
                part, lane = _location(logical, rule.count, bits, layout)
                vectors[part][lane] = value
            for empty, expected in ((False, wrapped), (True, 0)):
                actual = _evaluate(graph, vectors + (
                    [set() for _ in range(arity)] if empty else predicates))
                self.assertEqual(actual[0][0], expected,
                                 f"{rule.pattern}: empty={empty}")

    def test_empty_logical_mask_with_poisoned_padding_is_identity(self):
        """An empty logical mask must ignore every poisoned padding lane."""
        for name in (
                "reduce_addf_f16_g1ls2_to_c_1",
                "reduce_addf_f16_ls4_to_c_2",
                "group_reduce_addi_si32_d2_g2s0ls1_8"):
            rule = self.builder.rules[name]
            graph = self.builder.graph_for(rule)
            inputs, values, active = _inputs(rule, graph, True)
            self.assertFalse(any(active), name)
            actual = _evaluate(graph, inputs)
            groups = dict(rule.attributes).get("num_groups", 1)
            result_count = (groups if rule.op.startswith("pto.vmi.group_reduce_")
                            else 1)
            bits = int(re.search(r'[0-9]+', rule.sources[0].element).group())
            layout = rule.results[0].layout
            for group in range(result_count):
                part, lane = _location(group, result_count, bits, layout)
                self.assertEqual(actual[part][lane], 0,
                                 f"{name}: group {group}")

    def test_signed_group_reduce_preserves_signed_partial_combines(self):
        """Signed integer combines must not degrade to unsigned bit patterns."""
        for name in (
                "group_reduce_addi_si32_d2_g2s0ls1_8",
                "group_reduce_addi_si16_d2_g2s0ls1_8"):
            rule = self.builder.rules[name]
            graph = self.builder.graph_for(rule)
            inputs, values, active = _inputs(rule, graph, False)
            actual = _evaluate(graph, inputs)
            element = rule.sources[0].element
            bits = int(re.search(r'[0-9]+', element).group())
            groups = dict(rule.attributes).get("num_groups", 1)
            size = rule.count // groups
            layout = rule.results[0].layout
            for group in range(groups):
                total = sum(values[lane]
                            for lane in range(group * size, (group + 1) * size)
                            if active[lane])
                expected = _integer(total, element, bits)
                part, lane = _location(group, groups, bits, layout)
                self.assertEqual(actual[part][lane], expected,
                                 f"{name}: group {group}")

    def test_native_vcgadd_candidates_match_logical_groups(self):
        """The native peer candidate must equal the logical group reduction."""
        natives = [rule for rule in self.builder.rules.values()
                   if "_native_vcgadd" in rule.pattern]
        # 36 eight-group peers plus 24 mainline short-group peers.
        self.assertEqual(len(natives), 60)
        f32_natives = [rule for rule in natives
                       if rule.sources[0].element == "f32"]
        self.assertEqual(len(f32_natives), 7)
        for rule in f32_natives:
            # The f32 peers are the full-VLane eight-group add peers; they
            # keep the verifier-required reassoc contract and the explicit
            # slots=8 result spelling supported by mainline.
            self.assertEqual(dict(rule.attributes),
                             {"num_groups": rule.results[0].count, "reassoc": "unit"})
            self.assertIn(f"num_groups = {rule.results[0].count}", rule.results[0].layout)
        for rule in natives:
            graph = self.builder.graph_for(rule)
            element = rule.sources[0].element
            bits = int(re.search(r"[0-9]+", element).group())
            groups = dict(rule.attributes)["num_groups"]
            size = rule.count // groups
            layout = rule.sources[0].layout
            lanes = 2048 // bits
            arity = physical_arity(rule.count, lanes, layout)
            occupied = [set() for _ in range(arity)]
            for logical in range(rule.count):
                part, lane = _location(logical, rule.count, bits, layout)
                self.assertNotIn(lane, occupied[part], rule.pattern)
                occupied[part].add(lane)
            for positions in occupied:
                # Sparse peers leave poisoned odd lanes unoccupied; incoming
                # predicates must exclude them, including under partial masks.
                stride = parse_layout(layout)[2]
                self.assertEqual(len(positions), lanes * groups // (8 * stride), rule.pattern)
            if element in ("i16", "si16", "ui16"):
                kind, factor, stride, slots = parse_layout(
                    rule.results[0].layout)
                self.assertEqual((kind, factor, stride, slots),
                                 ("num_groups", groups, 2, 8), rule.pattern)
            for empty in (False, True):
                inputs, values, active = _inputs(rule, graph, empty)
                actual = _evaluate(graph, inputs)
                for group in range(groups):
                    expected = _integer(
                        sum(values[lane]
                            for lane in range(group * size, (group + 1) * size)
                            if active[lane]), element, bits)
                    part, lane = _location(group, groups, bits,
                                           rule.results[0].layout)
                    self.assertEqual(
                        actual[part][lane], expected,
                        f"{rule.pattern}: group={group}, empty={empty}")

    def test_native_vcg_extrema_candidates_match_logical_groups(self):
        """Native extrema peers match finite logical group extrema.

        Both non-empty and empty logical masks are covered, including the
        multi-part partial combines.  The generated values are finite and
        non-zero-tie, so this oracle deliberately does not assert NaN
        propagation or signed-zero tie selection; those remain target
        instruction contracts (see the ISA reduction page and the existing
        f32 vcg-group runtime case).
        """
        natives = [rule for rule in self.builder.rules.values()
                   if "_native_vcgmax" in rule.pattern or
                   "_native_vcgmin" in rule.pattern]
        self.assertEqual(len(natives), 120)
        for rule in natives:
            graph = self.builder.graph_for(rule)
            self.assertNotIn("pto.vbitcast", [node.op for node in graph.nodes],
                             rule.pattern)
            element = rule.sources[0].element
            bits = int(re.search(r"[0-9]+", element).group())
            groups = dict(rule.attributes)["num_groups"]
            size = rule.count // groups
            operation = rule.op.rsplit("_", 1)[-1][:-1]
            layout = rule.sources[0].layout
            lanes = 2048 // bits
            arity = physical_arity(rule.count, lanes, layout)
            occupied = [set() for _ in range(arity)]
            for logical in range(rule.count):
                part, lane = _location(logical, rule.count, bits, layout)
                self.assertNotIn(lane, occupied[part], rule.pattern)
                occupied[part].add(lane)
            for positions in occupied:
                # LS2/LS4 padding must remain masked out even when poisoned.
                _, _, source_stride, _ = parse_layout(layout)
                self.assertEqual(len(positions), lanes * groups // (8 * source_stride),
                                 rule.pattern)
            kind, factor, stride, slots = parse_layout(rule.results[0].layout)
            self.assertEqual((kind, factor, stride), ("num_groups", groups, 1),
                             rule.pattern)
            self.assertEqual(slots, 8, rule.pattern)
            for empty in (False, True):
                inputs, values, active = _inputs(rule, graph, empty)
                actual = _evaluate(graph, inputs)
                for group in range(groups):
                    expected = _identity(operation, element, bits)
                    for logical in range(group * size, (group + 1) * size):
                        if active[logical]:
                            expected = _combine(operation, expected,
                                                values[logical])
                    expected = _integer(expected, element, bits)
                    part, lane = _location(group, groups, bits,
                                           rule.results[0].layout)
                    self.assertEqual(
                        actual[part][lane], expected,
                        f"{rule.pattern}: group={group}, empty={empty}")

    def test_every_signature_with_active_padding_and_empty_logical_mask(self):
        for rule in self.builder.rules.values():
            graph = self.builder.graph_for(rule)
            for empty in (False, True):
                inputs, values, active = _inputs(rule, graph, empty)
                actual = _evaluate(graph, inputs)
                groups = dict(rule.attributes).get("num_groups", 1)
                element = rule.sources[0].element
                bits = int(re.search(r'[0-9]+', element).group())
                operation = rule.op.rsplit("_", 1)[-1][:-1]
                result_layout = parse_layout(rule.results[0].layout)
                slots, stride = result_layout[3], result_layout[2]
                for group in range(groups):
                    value = _identity(operation, element, bits)
                    for logical in range(group * rule.count // groups, (group + 1) * rule.count // groups):
                        if active[logical]:
                            value = _combine(operation, value, values[logical])
                    expected = _integer(value, element, bits)
                    if slots == 0:
                        part, lane = 0, group
                    else:
                        part, lane = group // slots, (group % slots) * stride
                    self.assertEqual(actual[part][lane], expected,
                                     f"{rule.pattern}: group={group}, empty={empty}")


class PredicateSemanticsTest(unittest.TestCase):
    """Pin the predicate primitive model to the A5 CA observations."""

    def test_mask_decoder_rejects_non_carrier_positions(self):
        self.assertEqual(_mask_lanes({0, 4, 8}, 32), {0, 1, 2})
        for bits in (16, 32):
            with self.assertRaises(ValueError):
                _mask_lanes({1}, bits)
        # A b16 boundary is not a b32 boundary: the old helper silently
        # mapped byte 2 to b32 lane 0.
        with self.assertRaises(ValueError):
            _mask_lanes({2}, 32)

    def test_ppack_and_punpack_place_contiguous_halves(self):
        source = {0, 3, 63}
        self.assertEqual(_pack_lanes(source, 32, 16, "LOWER"), {0, 3, 63})
        self.assertEqual(_pack_lanes(source, 32, 16, "HIGHER"),
                         {64, 67, 127})
        wide = {0, 5, 64, 69, 127}
        self.assertEqual(_pack_lanes(wide, 16, 32, "LOWER"), {0, 5})
        self.assertEqual(_pack_lanes(wide, 16, 32, "HIGHER"), {0, 5, 63})
        with self.assertRaises(ValueError):
            _pack_lanes(source, 32, 16, "MIDDLE")

    def test_pdintlv_uses_both_sources_and_single_bits(self):
        low, high = _deinterleave_lanes({0, 2}, {0, 1}, 128)
        self.assertEqual(low, {0, 1, 64})
        self.assertEqual(high, {64})

    def test_empty_mask_inputs_poison_only_carrier_lanes(self):
        builder = ReductionGraphTest(methodName="test_complete_finite_domain")
        ReductionGraphTest.setUpClass()
        rule = builder.rules["reduce_addf_f16_g1ls2_to_c_1"]
        graph = builder.graph_for(rule)
        inputs, _, _ = _inputs(rule, graph, True)
        mask = inputs[-1]
        carrier = mask_carrier("b16", rule.sources[1].layout)
        expected = {lane * (carrier.bits // 8)
                    for lane in range(2048 // carrier.bits)}
        # The single logical lane was cleared; every other carrier lane stays
        # active as padding poison.  No byte between carrier lanes may appear.
        self.assertEqual(mask, expected - {0})


if __name__ == "__main__":
    unittest.main()
