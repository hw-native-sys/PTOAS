#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Minimal generic-MLIR parser and logical/physical lane windows.

This module deliberately does not import the VMIPAT catalog or the producer
checker.  ``data_windows`` is a narrow copy of the layout helper used by the
assigned-module contract so the oracle can read the saved pipeline output
without running the full registration path.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

PHYSICAL_VREG_BITS = 2048
STORAGE_BITS = {"f16": 16, "f32": 32}
NODE_RE = re.compile(
    r'^(?P<result>%[\w.$]+)\s*=\s*"(?P<op>[^"]+)"\('
    r'(?P<operands>[^)]*)\)\s*(?:(?:<\{[^}]*\}>|\{[^}]*\})\s*)*:')
RETURN_RE = re.compile(r'^"func\.return"\((?P<operands>[^)]*)\)')
ATTR_RE = re.compile(r'(part|rnd|sat|pattern)\s*=\s*"([^"]+)"')
VMI_VREG_RE = re.compile(
    r'!pto\.vmi\.vreg<(\d+)x([^,>]+),\s*#pto\.vmi\.layout<(.+)>>')


class ParseError(ValueError):
    """The input is not the generic MLIR this oracle understands."""


@dataclass(frozen=True)
class Value:
    name: str
    type: str


@dataclass(frozen=True)
class Node:
    op: str
    operands: tuple
    result: str
    attrs: tuple


@dataclass(frozen=True)
class Function:
    name: str
    arguments: tuple
    results: tuple
    nodes: tuple
    returns: tuple


@dataclass(frozen=True)
class VmiSpec:
    count: int
    element: str
    layout: str


def _matching(text, start):
    pairs = {"(": ")", "[": "]", "{": "}", "<": ">"}
    opener = text[start]
    closer = pairs[opener]
    depth = 0
    for index in range(start, len(text)):
        if text[index] == opener:
            depth += 1
        elif text[index] == closer:
            depth -= 1
            if depth == 0:
                return index
    raise ParseError(f"unbalanced {opener!r} at column {start}")


def _split_top(text):
    parts = []
    depth = 0
    start = 0
    for index, char in enumerate(text):
        if char in "([{<":
            depth += 1
        elif char in ")]}>" and depth:
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(text[start:index].strip())
            start = index + 1
    parts.append(text[start:].strip())
    return [part for part in parts if part]


def _parse_value(text):
    name, separator, value_type = text.partition(":")
    if not separator:
        raise ParseError(f"not a named value: {text}")
    return Value(name.strip(), value_type.strip())


def _function_type(header):
    marker = "function_type = "
    if marker not in header:
        raise ParseError("func.func header has no function_type")
    start = header.index("(", header.index(marker))
    end = _matching(header, start)
    arguments = _split_top(header[start + 1:end])
    symbol = header.find(", sym_name = ", end)
    if symbol < 0:
        raise ParseError("func.func header has no sym_name attribute")
    rest = header[end + 1:symbol].strip()
    if not rest.startswith("-> "):
        raise ParseError(f"malformed function_type tail: {rest}")
    result_text = rest[3:].strip()
    if result_text.startswith("("):
        results = _split_top(result_text[1:_matching(result_text, 0)])
    else:
        results = [result_text]
    return arguments, [value for value in results if value]


def _function_name(header):
    match = re.search(r'sym_name = "([^"]+)"', header)
    if match is None:
        raise ParseError("func.func header has no sym_name")
    return match.group(1)


def _parse_node(line, number):
    stripped = line.strip()
    match = NODE_RE.match(stripped)
    if match is None:
        raise ParseError(f"line {number}: unsupported op syntax: {stripped[:80]}")
    operands = tuple(item.strip() for item in match.group("operands").split(",")
                     if item.strip())
    return Node(match.group("op"), operands, match.group("result"),
                tuple(ATTR_RE.findall(stripped)))


def _parse_return(line):
    match = RETURN_RE.match(line.strip())
    if match is None:
        return None
    return tuple(item.strip() for item in match.group("operands").split(",")
                 if item.strip())


def _parse_body(lines, index):
    nodes = []
    returns = ()
    while index < len(lines):
        stripped = lines[index].strip()
        if stripped.startswith("})"):
            return tuple(nodes), returns, index + 1
        if not stripped or stripped.startswith("^bb"):
            index += 1
            continue
        operands = _parse_return(lines[index])
        if operands is not None:
            returns = operands
            index += 1
            continue
        nodes.append(_parse_node(lines[index], index + 1))
        index += 1
    raise ParseError("function has no closing body")


def _parse_function(lines, index):
    header = lines[index]
    argument_types, result_types = _function_type(header)
    name = _function_name(header)
    index += 1
    while index < len(lines) and not lines[index].strip().startswith("^bb0("):
        index += 1
    if index >= len(lines):
        raise ParseError(f"{name}: no entry block")
    entry = lines[index].strip()
    start = entry.index("(")
    values = tuple(_parse_value(item)
                   for item in _split_top(entry[start + 1:_matching(entry, start)]))
    if len(values) != len(argument_types):
        raise ParseError(f"{name}: entry block arity differs from function_type")
    arguments = tuple(Value(value.name, value.type) for value in values)
    results = tuple(Value(f"%result{part}", value_type)
                    for part, value_type in enumerate(result_types))
    nodes, returns, index = _parse_body(lines, index + 1)
    if not returns:
        raise ParseError(f"{name}: function has no func.return")
    return Function(name, arguments, results, nodes, returns), index


def parse_module(text):
    """Parse the generic MLIR function bodies used by the saved pipeline output."""
    lines = text.splitlines()
    functions = []
    index = 0
    while index < len(lines):
        if '"func.func"()' in lines[index]:
            function, index = _parse_function(lines, index)
            functions.append(function)
            continue
        index += 1
    if not functions:
        raise ParseError("no func.func found")
    names = [function.name for function in functions]
    if len(names) != len(set(names)):
        raise ParseError("duplicate func.func name")
    return {function.name: function for function in functions}


def parse_layout(layout):
    fields = [field.strip() for field in layout.split(",")]
    head = fields.pop(0)
    if head == "contiguous":
        kind, factor = "contiguous", 1
    else:
        match = re.fullmatch(
            r"(deinterleaved|block_deinterleaved|num_groups)\s*=\s*(\d+)", head)
        if match is None:
            raise ValueError(f"unsupported VMI layout: {layout}")
        kind, factor = match.group(1), int(match.group(2))
    values = {}
    for field in fields:
        match = re.fullmatch(r"(slots|lane_stride)\s*=\s*(\d+)", field)
        if match is None or match.group(1) in values:
            raise ValueError(f"unsupported VMI layout field: {field}")
        values[match.group(1)] = int(match.group(2))
    return kind, factor, values.get("lane_stride", 1), values.get("slots", 0)


def _block_elems(lanes, kind):
    if kind != "block_deinterleaved":
        return 1
    if lanes <= 0 or lanes % 8:
        raise ValueError("block layout needs lanes divisible by eight")
    return lanes // 8


def _ceil_div(value, divisor):
    if divisor <= 0:
        raise ValueError("non-positive divisor")
    return (value + divisor - 1) // divisor


def _physical_arity(count, lanes, layout):
    kind, factor, stride, slots = parse_layout(layout)
    if count <= 0 or lanes <= 0:
        raise ValueError("arity requires positive count and lanes")
    if kind == "num_groups" and count != factor:
        raise ValueError("num_groups must equal the logical element count")
    if kind == "num_groups" and slots:
        return _ceil_div(factor, slots)
    factor = factor if kind in ("deinterleaved", "block_deinterleaved") else 1
    block = _block_elems(lanes, kind)
    stride = 1 if kind in ("block_deinterleaved", "num_groups") else stride
    total = 0
    for part in range(factor):
        full, remainder = divmod(count, factor * block)
        logical_lanes = full * block + min(
            block, max(0, remainder - part * block))
        occupied = max(0, (logical_lanes - 1) * stride + 1)
        total += _ceil_div(occupied, lanes)
    return total


def data_windows(count, bits, layout):
    """Logical lane and physical data lane pairs in each data part."""
    kind, factor, stride, slots = parse_layout(layout)
    lanes = PHYSICAL_VREG_BITS // bits
    windows = [[] for _ in range(_physical_arity(count, lanes, layout))]
    if kind == "num_groups" and slots:
        for logical in range(count):
            windows[logical // slots].append((logical, logical % slots * stride))
        return tuple(tuple(window) for window in windows)
    factor = factor if kind in ("deinterleaved", "block_deinterleaved") else 1
    block = _block_elems(lanes, kind)
    physical_stride = stride if kind in ("contiguous", "deinterleaved") else 1
    offset = 0
    for part in range(factor):
        full, remainder = divmod(count, block * factor)
        logical_lanes = full * block + min(block, max(0, remainder - part * block))
        for local in range(logical_lanes):
            logical = (local // block * factor + part) * block + local % block
            chunk, lane = divmod(local * physical_stride, lanes)
            windows[offset + chunk].append((logical, lane))
        offset += _ceil_div(logical_lanes * physical_stride, lanes)
    if offset != len(windows):
        raise ValueError("data windows disagree with physical arity")
    return tuple(tuple(window) for window in windows)


def vmi_spec(type_text):
    match = VMI_VREG_RE.fullmatch(type_text.strip())
    if match is None:
        raise ValueError(f"not an assigned VMI vreg: {type_text.strip()}")
    return VmiSpec(int(match.group(1)), match.group(2), match.group(3))


def physical_types(count, element, layout):
    lanes = PHYSICAL_VREG_BITS // STORAGE_BITS[element]
    arity = _physical_arity(count, lanes, layout)
    return tuple(f"!pto.vreg<{lanes}x{element}>" for _ in range(arity))
