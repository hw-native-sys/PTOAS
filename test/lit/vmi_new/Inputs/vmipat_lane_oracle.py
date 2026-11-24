# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent lane-coordinate oracle and physical graph evaluator."""

import re
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/vmipat-gen"))
from type_expansion import STORAGE_BITS
from vmipat_framework import AttrElement

POISON = object()

def _ceil(numerator, denominator):
    return (numerator + denominator - 1) // denominator


def _layout_fields(layout):
    fields = [field.strip() for field in layout.split(",")]
    head = fields.pop(0)
    if head == "contiguous":
        kind, factor = "contiguous", 1
    else:
        key, value = head.split("=")
        kind, factor = key.strip(), int(value)
    stride, slots = 1, 0
    for field in fields:
        key, value = field.split("=")
        key, value = key.strip(), int(value)
        if key == "lane_stride":
            stride = value
        elif key == "slots":
            slots = value
    return kind, factor, stride, slots


def _shape(count, element, layout):
    """Return ``(lanes, factor, block, stride, slots)`` from the public contract.

    This is a from-scratch oracle.  It does not import ``patterns.lane_mapping`` and
    does not call the pattern module's normalization helpers.
    """
    del count
    lanes = 2048 // STORAGE_BITS[element]
    kind, factor, stride, slots = _layout_fields(layout)
    if kind == "num_groups":
        # A slots=0 num_groups layout is the contiguous alias and carries no
        # group stride.  Slots>0 uses (i % S) * LS, the header contract.
        return lanes, 1, 1, (stride if slots > 0 else 1), (
            slots if slots > 0 else None)
    block = lanes // 8 if kind == "block_deinterleaved" else 1
    dense_factor = factor if kind in ("deinterleaved", "block_deinterleaved") else 1
    return lanes, dense_factor, block, stride, None


def _part_lanes(count, factor, block, part):
    whole = factor * block
    return (count // whole) * block + max(
        0, min(block, count % whole - part * block))


def _flat_map(count, element, layout):
    lanes, factor, block, stride, slots = _shape(count, element, layout)
    if slots is not None:
        return tuple((0, chunk) for chunk in range(_ceil(count, slots))), lanes
    parts = []
    for part in range(factor):
        logical = _part_lanes(count, factor, block, part)
        occupied = max(0, (logical - 1) * stride + 1)
        for chunk in range(_ceil(occupied, lanes)):
            parts.append((part, chunk))
    return tuple(parts), lanes


def _logical_physical(count, element, layout, logical):
    """Authoritative logical -> {part, chunk, lane} oracle.

    Dense packets use the documented block/factor/lane-stride decode.  Group
    packets use ``{part 0, chunk i / S, lane (i % S) * LS}``.  This is
    deliberately separate from the pattern module so a shared bug cannot make
    the oracle agree with itself.
    """
    lanes, factor, block, stride, slots = _shape(count, element, layout)
    if slots is not None:
        lane = (logical % slots) * stride
        chunk = logical // slots
        if lane >= lanes:
            raise ValueError("group-slot lane exceeds the physical carrier")
        return 0, chunk, lane
    block_index = logical // block
    part = block_index % factor
    part_block = block_index // factor
    index_in_part = part_block * block + logical % block
    physical = index_in_part * stride
    return part, physical // lanes, physical % lanes


def _physical_logical(count, element, layout, part, chunk, lane):
    """Inverse of :func:`_logical_physical`, including the group stride."""
    lanes, factor, block, stride, slots = _shape(count, element, layout)
    if slots is not None:
        if part != 0 or lane >= slots * stride or lane % stride:
            return None
        logical = chunk * slots + lane // stride
        return logical if logical < count else None
    physical = chunk * lanes + lane
    if physical % stride:
        return None
    index_in_part = physical // stride
    part_block = index_in_part // block
    logical = (part_block * factor + part) * block + index_in_part % block
    return logical if logical < count else None


def _flat(count, element, layout, part, chunk):
    parts, _ = _flat_map(count, element, layout)
    for flat, (current_part, current_chunk) in enumerate(parts):
        if current_part == part and current_chunk == chunk:
            return flat
    raise ValueError("physical part is outside the flat map")


def _lanes_of(type_name):
    match = re.fullmatch(r"!pto\.vreg<(\d+)x(.+)>", type_name)
    if match:
        return int(match.group(1))
    match = re.fullmatch(r"!pto\.mask<b(8|16|32)>", type_name)
    if match:
        return 2048 // int(match.group(1))
    raise ValueError(f"not a physical vector or mask type: {type_name}")


def _integer_width(type_name):
    match = re.fullmatch(r"[su]?i(\d+)", type_name)
    if match:
        return int(match.group(1))
    match = re.fullmatch(r"!pto\.vreg<(\d+)x[su]?i(\d+)>", type_name)
    if match:
        return int(match.group(2))
    raise ValueError(f"not an integer carrier type: {type_name}")


def _integer_signed(type_name):
    """Model the physical backend: signless integers lower as signed.

    ``getCANN900SignednessFragment`` maps only explicit unsigned types to
    ``"u"``; signless and signed both use the signed callee.  The bitwise
    operations do not care, but ``pto.vshrs`` does.
    """
    match = re.fullmatch(r"([su]?)i\d+", type_name)
    if not match:
        match = re.fullmatch(r"!pto\.vreg<\d+x([su]?)i\d+>", type_name)
    if not match:
        raise ValueError(f"not an integer carrier type: {type_name}")
    return match.group(1) != "u"


def _signed_value(value, width):
    value &= (1 << width) - 1
    sign = 1 << (width - 1)
    return value - (1 << width) if value & sign else value


def _arithmetic_shift_right(value, width, amount, signed):
    """Model one ``pto.vshrs`` lane with the carrier's actual signedness."""
    if signed:
        value = _signed_value(value, width)
    else:
        value &= (1 << width) - 1
    return (value >> amount) & ((1 << width) - 1)


def _literal_value(value):
    return int(str(value.text).split(":", 1)[0].strip())


def _evaluate(graph, inputs, indices):
    """Interpret the emitted physical graph, resolving AttrElement bindings."""
    values = dict(zip(graph.inputs, inputs))
    for node in graph.nodes:
        attrs = dict(node.attrs)
        op = node.op
        if op.startswith("pto.pset_b"):
            bits = int(op.rsplit("b", 1)[1])
            results = [[1] * (2048 // bits)]
        elif op == "pto.constant":
            value = attrs["value"]
            scalar = (indices[value.index] if isinstance(value, AttrElement)
                      else _literal_value(value))
            results = [scalar]
        elif op == "pto.trunci":
            source = values[node.operands[0]]
            width = _integer_width(node.results[0].type)
            results = [source & ((1 << width) - 1)]
        elif op in ("pto.divi", "pto.remi", "pto.muli", "pto.addi", "pto.subi"):
            lhs = values[node.operands[0]]
            rhs = values[node.operands[1]]
            if op == "pto.divi":
                scalar = lhs // rhs
            elif op == "pto.remi":
                scalar = lhs % rhs
            elif op == "pto.muli":
                scalar = lhs * rhs
            elif op == "pto.addi":
                scalar = lhs + rhs
            else:
                scalar = lhs - rhs
            width = _integer_width(node.results[0].type)
            results = [scalar & ((1 << width) - 1)]
        elif op == "pto.vci":
            base = values[node.operands[0]]
            order = attrs.get("order", "ASC")
            count = _lanes_of(node.results[0].type)
            width = _integer_width(node.results[0].type)
            step = -1 if order == "DESC" else 1
            results = [[(base + step * lane) & ((1 << width) - 1)
                        for lane in range(count)]]
        elif op == "pto.vcmps":
            source = values[node.operands[0]]
            scalar = values[node.operands[1]]
            mask = values[node.operands[2]]
            compare = {
                "eq": lambda a, b: a == b, "ne": lambda a, b: a != b,
                "lt": lambda a, b: a < b, "le": lambda a, b: a <= b,
                "gt": lambda a, b: a > b, "ge": lambda a, b: a >= b,
            }[attrs["cmp_mode"]]
            results = [[1 if mask[lane] and compare(source[lane], scalar) else 0
                        for lane in range(len(source))]]
        elif op == "pto.vdup":
            source = values[node.operands[0]]
            mask = values[node.operands[1]]
            if isinstance(source, list):
                if len(source) != 1:
                    raise ValueError("vector vdup is not expected")
                source = source[0]
            results = [[source if mask[lane] else POISON
                        for lane in range(len(mask))]]
        elif op == "pto.vselr":
            source = values[node.operands[0]]
            index = values[node.operands[1]]
            selected = []
            for lane in index:
                if lane is POISON or lane < 0 or lane >= len(source):
                    raise ValueError(f"vselr index is not a valid lane: {lane}")
                selected.append(source[lane])
            results = [selected]
        elif op == "pto.vsel":
            true_values = values[node.operands[0]]
            false_values = values[node.operands[1]]
            mask = values[node.operands[2]]
            results = [[true_values[lane] if mask[lane] else false_values[lane]
                        for lane in range(len(mask))]]
        elif op in ("pto.vand", "pto.vor"):
            lhs = values[node.operands[0]]
            rhs = values[node.operands[1]]
            mask = values[node.operands[2]]
            width = _integer_width(node.results[0].type)
            limit = (1 << width) - 1
            results = [[((lhs[lane] & rhs[lane]) if op == "pto.vand"
                         else (lhs[lane] | rhs[lane])) & limit
                        if mask[lane] else 0 for lane in range(len(mask))]]
        elif op in ("pto.vshrs", "pto.vshls"):
            source = values[node.operands[0]]
            amount = values[node.operands[1]]
            mask = values[node.operands[2]]
            width = _integer_width(node.results[0].type)
            signed = _integer_signed(node.results[0].type)
            limit = (1 << width) - 1
            def shifted(value):
                # Actual backend semantics: signless i8 is signed.  The generic
                # graph uses ui8 for index arithmetic, so its high indices are
                # logical shifts, not sign-filled.
                if op == "pto.vshrs":
                    return _arithmetic_shift_right(value, width, amount, signed)
                return (value << amount) & limit
            results = [[shifted(source[lane]) if mask[lane] else 0
                        for lane in range(len(mask))]]
        elif op == "pto.vbitcast":
            results = [list(values[node.operands[0]])]
        else:
            raise ValueError(f"unexpected lane-selection node: {op}")
        if len(results) != len(node.results):
            raise ValueError(f"result arity mismatch for {op}")
        values.update(zip(node.results, results))
    return [values[value] for value in graph.outputs]


def _assigned_selections(text):
    """Map function index -> recorded ``pto.vmipat.selected`` pattern."""
    selections = {}
    current = None
    for line in text.splitlines():
        match = re.search(r"func\.func @f(\d+)\(", line)
        if match is None:
            match = re.search(r'sym_name = "f(\d+)"', line)
        if match is not None:
            current = int(match.group(1))
        for selected in re.findall(
                r'pto\.vmipat\.selected = "([^"]+)"', line):
            if current is None:
                raise ValueError("selected pattern is outside a function")
            if current in selections:
                raise ValueError(
                    f"function f{current} records multiple selected patterns")
            selections[current] = selected
    return selections
