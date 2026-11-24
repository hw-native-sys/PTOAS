# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent physical-SSA and byte-address oracle for exact grouped stores.

Physical inputs are populated by inverse layout mapping, independently of the
production source-window mapper. Padding carries poison. The memory oracle is
only the logical grouped-row equation and compares ordered byte write events,
so overlap/zero stride cannot conceal a dropped or reordered write.
"""

from dataclasses import dataclass, replace
import re

from arity_contract import parse_layout
from type_expansion import STORAGE_BITS
from vmipat_framework import AttrLiteral


@dataclass(frozen=True)
class Vector:
    bits: int
    lanes: tuple


@dataclass(frozen=True)
class Broadcast:
    bits: int
    value: object


@dataclass(frozen=True)
class Pointer:
    base_bytes: int
    bits: int


def raw_payload(logical, seed, bits):
    return ((logical + 1) * 0x9E3779B1 + seed * 0x45D9F3B) & ((1 << bits) - 1)


def physical_inputs(count, element, layout, seed):
    """Decode each physical position back to a logical index or padding."""
    bits = STORAGE_BITS[element]
    lanes = 2048 // bits
    kind, factor, stride, slots = parse_layout(layout)
    if kind == "num_groups" and slots:
        return tuple(Vector(bits, tuple(
            raw_payload(chunk * slots + lane // stride, seed, bits)
            if lane % stride == 0 and lane // stride < slots and
            chunk * slots + lane // stride < count else None
            for lane in range(lanes)))
            for chunk in range((count + slots - 1) // slots))
    if kind == "num_groups":
        stride = 1
    factor = factor if kind in ("deinterleaved", "block_deinterleaved") else 1
    block = lanes // 8 if kind == "block_deinterleaved" else 1
    full_blocks, tail = divmod(count, block)
    cycles, extra = divmod(full_blocks, factor)
    result = []
    for channel in range(factor):
        live = cycles * block + (block if channel < extra else tail if channel == extra else 0)
        chunks = ((live - 1) * stride + lanes) // lanes if live else 0
        for chunk in range(chunks):
            values = []
            for lane in range(lanes):
                physical = chunk * lanes + lane
                ordinal = physical // stride
                logical = (ordinal // block * factor + channel) * block + ordinal % block
                valid = physical % stride == 0 and ordinal < live and logical < count
                values.append(raw_payload(logical, seed, bits) if valid else None)
            result.append(Vector(bits, tuple(values)))
    return tuple(result)


def expected_events(count, groups, bits, seed, base_bytes, offset, stride):
    width = bits // 8
    row_size = count // groups
    return tuple((base_bytes + (offset + group * stride + column) * width,
                  raw_payload(group * row_size + column, seed, bits).to_bytes(width, "little"))
                 for group in range(groups) for column in range(row_size))


def memory_image(events):
    result = {}
    for address, payload in events:
        for index, byte in enumerate(payload):
            result[address + index] = byte
    return result


def _bits(type_name):
    match = re.fullmatch(r"!pto.vreg<\d+x(.+)>", type_name)
    if not match:
        raise ValueError(f"unexpected physical vector type {type_name}")
    return STORAGE_BITS[match.group(1)]


def _lane(vector, lane):
    if not 0 <= lane < 2048 // vector.bits:
        raise ValueError("source lane index outside physical carrier")
    return vector.value if isinstance(vector, Broadcast) else vector.lanes[lane]


def _constant(node):
    literal = dict(node.attrs)["value"].text
    number, type_name = literal.split(":")
    number = int(number.strip())
    if type_name.strip() != "index":
        number &= (1 << int(type_name.strip().removeprefix("i"))) - 1
    return number


def _view(result_type, value):
    bits = _bits(result_type)
    if value.bits != bits:
        raise ValueError("same-element graph changed storage width")
    return value


def _pointer_view(result_type, pointer):
    element = result_type.split("<", 1)[1].split(",", 1)[0]
    if STORAGE_BITS[element] != pointer.bits:
        raise ValueError("pointer view changed element address units")
    return pointer


def _point_event(args, attrs):
    value, pointer, offset, _mask = args
    if attrs["dist"] != f"1PT_B{value.bits}" or pointer.bits != value.bits:
        raise ValueError("exact point write distribution/storage width mismatch")
    payload = _lane(value, 0)
    if payload is None:
        raise ValueError("physical padding poison reached memory")
    width = value.bits // 8
    # 1PT ignores the predicate: its own transfer contract writes exactly lane0.
    return pointer.base_bytes + offset * width, payload.to_bytes(width, "little")


def interpret(graph, sources, pointer, offset, stride, nodes=None):
    values = dict(zip(graph.inputs, (*sources, pointer, offset, stride)))
    events = []
    for node in graph.nodes if nodes is None else nodes:
        args = [values[value] for value in node.operands]
        attrs = {name: value.text if hasattr(value, "text") else value for name, value in node.attrs}
        result_type = node.results[0].type if node.results else None
        if node.op == "pto.constant":
            output = _constant(node)
        elif node.op == "pto.addi":
            output = args[0] + args[1]
        elif node.op == "pto.muli":
            output = args[0] * args[1]
        elif node.op == "pto.castptr":
            output = _pointer_view(result_type, args[0])
        elif node.op == "pto.vbitcast":
            output = _view(result_type, args[0])
        elif node.op.startswith("pto.pset_b"):
            output = attrs["pattern"]
        elif node.op == "pto.vdup":
            if args[1] != "PAT_ALL":
                raise ValueError("index broadcast needs a fully defined carrier")
            output = Broadcast(_bits(result_type), args[0])
        elif node.op == "pto.vselr":
            if not isinstance(args[1], Broadcast):
                raise ValueError("point selection needs uniform index lanes")
            output = Broadcast(_bits(result_type), _lane(args[0], args[1].value))
        elif node.op == "pto.vsts":
            events.append(_point_event(args, attrs))
            continue
        else:
            raise ValueError(f"unmodeled exact group-store node {node.op}")
        if len(node.results) != 1:
            raise ValueError("unexpected physical SSA result arity")
        values[node.results[0]] = output
    return tuple(events)


def check_semantics(rule, graph):
    element = rule.sources[0].element
    bits = STORAGE_BITS[element]
    groups = dict(rule.attributes)["num_groups"]
    row = rule.count // groups
    scenarios = ((0, 0), (1, -5), (-1, 3), (row - 1, 1),
                 (row, -3), (row + 7, 5), (-row, 0), (-row - 3, 2))
    checks = 0
    for seed in (17, 233):
        inputs = physical_inputs(rule.count, element, rule.sources[0].layout, seed)
        if len(inputs) != len(graph.inputs) - 3:
            raise ValueError("independent physical arity disagrees with graph")
        for stride, offset in scenarios:
            pointer = Pointer(1003, bits)
            actual = interpret(graph, inputs, pointer, offset, stride)
            expected = expected_events(rule.count, groups, bits, seed, pointer.base_bytes, offset, stride)
            if actual != expected or memory_image(actual) != memory_image(expected):
                raise ValueError(f"{rule.pattern}: wrong byte write set/order stride={stride} offset={offset}")
            checks += 1
    return checks


def check_order_sensitivity(rule, graph):
    """A valid SSA store-order mutation must be detected on overlapping rows."""
    bits = STORAGE_BITS[rule.sources[0].element]
    groups = dict(rule.attributes)["num_groups"]
    if groups < 2:
        raise ValueError("order sensitivity needs overlapping distinct groups")
    pure = [node for node in graph.nodes if node.op != "pto.vsts"]
    stores = [node for node in graph.nodes if node.op == "pto.vsts"]
    inputs = physical_inputs(rule.count, rule.sources[0].element, rule.sources[0].layout, 17)
    mutated = interpret(graph, inputs, Pointer(1003, bits), 0, 0, pure + list(reversed(stores)))
    expected = expected_events(rule.count, groups, bits, 17, 1003, 0, 0)
    if memory_image(mutated) == memory_image(expected):
        raise ValueError("oracle did not detect reversed overlapping writes")


def check_poison_sensitivity(rule, graph):
    """Changing a strided selector from lane4 to padding lane1 must fail."""
    candidates = [node for node in graph.nodes if node.op == "pto.constant" and
                  dict(node.attrs)["value"].text == "4 : i32"]
    if not candidates:
        raise ValueError("poison sensitivity requires the declared strided i32 selector")
    original = candidates[0]
    changed = replace(original, attrs=(("value", AttrLiteral("1 : i32")),))
    nodes = [changed if node is original else node for node in graph.nodes]
    inputs = physical_inputs(rule.count, rule.sources[0].element, rule.sources[0].layout, 17)
    try:
        interpret(graph, inputs, Pointer(1003, 32), 0, 3, nodes)
    except ValueError as error:
        if "padding poison" not in str(error):
            raise
        return
    raise ValueError("oracle did not detect a store of padding poison")
