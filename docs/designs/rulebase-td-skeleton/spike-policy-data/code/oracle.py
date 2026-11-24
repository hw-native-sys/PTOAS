# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Parse emitted pto.* IR into a typed graph, restricted to one rule's subgraph.

This is the spike's independent oracle: the inputs are real pto-test-opt output
files under data/oracle/, captured from the legacy lowering path.  Extraction
walks backward from the designated result slots, keeps ops in the VPTO work
whitelist and treats everything else (function arguments and upstream loads) as
a typed graph input.
"""

from __future__ import annotations

import re
from pathlib import Path

from model import Graph, Node, SpikeError, TypeDef, Value


class OracleError(SpikeError):
    """Raised when the captured IR cannot be parsed or does not match."""


#: VPTO ops that belong to the rule plan; anything else is an input boundary.
WORK_OPS = frozenset(
    {
        "pto.pset_b8",
        "pto.pset_b16",
        "pto.pset_b32",
        "pto.plt_b8",
        "pto.plt_b16",
        "pto.plt_b32",
        "pto.vcvt",
        "pto.vbitcast",
        "pto.vor",
        "pto.vdintlv",
        "pto.vintlv",
        "pto.vdup",
        "pto.vzunpack",
        "pto.vsunpack",
    }
)

_OP_RE = re.compile(r"^\s*(%[A-Za-z0-9_]+)\s*=\s*(pto\.[A-Za-z0-9_]+)\s+(.*)$")
_FUNC_RE = re.compile(r"^\s*func\.func\s+@([A-Za-z0-9_.]+)\s*\(")
_VALUE_RE = re.compile(r"%[A-Za-z0-9_]+")

#: Spike oracle aliases for the element spellings the captured tests use.  This
#: is parser plumbing for the oracle, not the product type system.
_ELEMENT = {
    "bf16": ("bf16", 16, 1, "bf16"),
    "f16": ("f16", 16, 1, "f16"),
    "f32": ("f32", 32, 1, "f32"),
    "!pto.bf16x2": ("bf16", 16, 2, "bf16"),
    "!pto.f16x2": ("f16", 16, 2, "f16"),
    "!pto.f4E1M2x2": ("f4", 4, 2, "f4"),
    "ui8": ("i8", 8, 1, "i8"),
    "ui16": ("i16", 16, 1, "i16"),
    "ui32": ("i32", 32, 1, "i32"),
    "i8": ("i8", 8, 1, "i8"),
    "i16": ("i16", 16, 1, "i16"),
    "i32": ("i32", 32, 1, "i32"),
}


def parse_type(text):
    """Map one printed MLIR type onto the spike's TypeDef."""
    value = text.strip()
    vector = re.match(r"!pto\.vreg<(\d+)x(.+)>$", value)
    if vector:
        lanes = int(vector.group(1))
        spelling = vector.group(2)
        if spelling not in _ELEMENT:
            raise OracleError("unknown element spelling: " + spelling)
        elem, elem_bits, packed, of = _ELEMENT[spelling]
        return TypeDef(
            name=spelling.replace("!pto.", ""),
            kind="vreg",
            elem=elem,
            elem_bits=elem_bits,
            lanes=lanes,
            packed=packed,
            of=of,
        )
    mask = re.match(r"!pto\.mask<(b\d+)>$", value)
    if mask:
        bits = int(mask.group(1)[1:])
        return TypeDef(name="mask" + str(bits), kind="mask", elem_bits=bits)
    scalar = re.match(r"^(i\d+|index)$", value)
    if scalar:
        width = 64 if value == "index" else int(value[1:])
        return TypeDef(name=value, kind="scalar", elem=value, elem_bits=width)
    raise OracleError("unsupported type in oracle IR: " + value)


def _parse_op(raw):
    match = _OP_RE.match(raw)
    if match is None:
        return None
    result_name, op, rest = match.group(1), match.group(2), match.group(3)
    if op not in WORK_OPS:
        return None
    attr_text = ""
    brace = rest.find("{")
    if brace != -1:
        close = rest.find("}", brace)
        if close == -1:
            raise OracleError("unterminated attribute dict: " + raw)
        attr_text = rest[brace + 1 : close]
        rest = rest[:brace] + rest[close + 1 :]
    before, separator, after = rest.partition(":")
    if not separator:
        raise OracleError("op without a type signature: " + raw)
    if "->" in after:
        operand_text, _, result_text = after.partition("->")
    else:
        operand_text, result_text = "", after
    attrs = {}
    for item in attr_text.split(","):
        if "=" in item:
            key, _, value = item.partition("=")
            attrs[key.strip()] = value.strip().strip('"')
    # The pset assembly format prints the StrAttr '$pattern' positionally, so
    # the quoted literal in the operand position is that attribute.
    literals = re.findall(r'"([^"]*)"', before)
    if literals and op.startswith("pto.pset_"):
        attrs["pattern"] = literals[0]
    return {
        "result": result_name,
        "op": op,
        "operands": _VALUE_RE.findall(before),
        "operand_types": [
            part.strip() for part in operand_text.split(",") if part.strip()
        ],
        "result_type": parse_type(result_text.strip()),
        "attrs": attrs,
    }


def parse_ir(text):
    """Group the op definitions by function name."""
    functions = {}
    current = None
    for raw in text.splitlines():
        function = _FUNC_RE.match(raw)
        if function:
            current = function.group(1)
            functions[current] = []
            continue
        if current is None:
            continue
        if raw.strip() == "}":
            current = None
            continue
        parsed = _parse_op(raw)
        if parsed is not None:
            functions[current].append(parsed)
    return functions


def extract(path, function_name, slot_names, forced_inputs=()):
    """Build the rule subgraph reachable backward from the result slots."""
    functions = parse_ir(Path(path).read_text(encoding="utf-8"))
    operations = functions.get(function_name)
    if operations is None:
        raise OracleError("function not found in " + str(path) + ": " + function_name)
    definitions = {operation["result"]: operation for operation in operations}
    value_types = {}
    for operation in operations:
        for name, operand_type in zip(
            operation["operands"], operation["operand_types"]
        ):
            value_types.setdefault(name, parse_type(operand_type))
        value_types[operation["result"]] = operation["result_type"]
    graph = Graph(function_name)
    inputs = {}
    produced = {}
    forced = frozenset(forced_inputs)

    def resolve(name):
        if name in inputs:
            return Value("input", inputs[name], 0, value_types[name])
        if name in produced:
            return produced[name]
        definition = definitions.get(name)
        if name in forced:
            inputs[name] = len(inputs)
            return Value("input", inputs[name], 0, value_types[name])
        if definition is None or definition["op"] not in WORK_OPS:
            inputs[name] = len(inputs)
            if name not in value_types:
                raise OracleError("no type for oracle input " + name)
            return Value("input", inputs[name], 0, value_types[name])
        operands = [resolve(operand) for operand in definition["operands"]]
        index = len(graph.nodes)
        graph.nodes.append(
            Node(
                definition["op"],
                operands,
                [definition["result_type"]],
                definition["attrs"],
            )
        )
        value = Value("node", index, 0, definition["result_type"])
        produced[name] = value
        return value

    for slot in slot_names:
        graph.slots.append(resolve(slot))
    graph.inputs = [None] * len(inputs)
    for name, index in inputs.items():
        graph.inputs[index] = Value("input", index, 0, value_types[name])
    return graph
