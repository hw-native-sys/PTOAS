#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent lane/address oracle for combined ordinary memory layout graphs.

This checker deliberately does not import ``data_windows``, ``mask_windows`` or
any placement helper from the generator.  It rebuilds the logical ->
(physical part, lane) placement from the layout spelling, interprets every
emitted physical SSA node as byte/element-addressed token flow, and compares
the result with that independent model.

Checks per rule:

* every logical load lane carries the source token at the independently
  computed part/lane; every masked-load lane carries either the loaded token
  or the caller's passthrough token, bit-exactly;
* every store writes exactly the logical addresses and tokens; a masked store
  writes only active logical lanes and never padding lanes;
* the set of memory addresses read equals the carrier range the recipe
  declares, and the ``ReadEnvelope`` descriptor matches that range and the
  logical byte extent;
* every physical node carries an explicit cost role; layout transforms are
  visible as ``interleave``/``deinterleave``/``semantic`` nodes;
* a set of independent graph mutations (swapped deinterleave/interleave,
  shifted address, dropped mask bound, always-select-left/right, swapped mask
  parts, all-active store predicate) must be rejected.

The interpreter models the physical contracts used by the graphs:

* ``vlds`` reads one contiguous carrier (or, with ``dist = "BRC_B*"``, one
  scalar broadcast); ``vldas``/``vldus`` stream whole carriers;
* ``vdintlv``/``vintlv`` and their predicate counterparts follow the VMI ISA
  even/odd and low/high lane maps;
* ``vsts`` writes active predicate lanes; ``vstus`` writes the first count
  lanes; ``vstas`` flushes state without data.
"""

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

PASSTHRU = -(10 ** 9)
POISON = -(10 ** 8)
STORAGE_BITS = {}


def _add_generator(path):
    sys.path.insert(0, str(path))
    sys.path.insert(0, str(path / "patterns"))


def _text(value):
    return value.text if hasattr(value, "text") else str(value)


def vector_lanes(type_name):
    return int(re.match(r"!pto\.vreg<(\d+)x", type_name).group(1))


def mask_lanes(type_name):
    return 2048 // int(re.match(r"!pto\.mask<b(\d+)>", type_name).group(1))


def element_bits(type_name, storage_bits):
    element = type_name.split("x", 1)[1].removesuffix(">")
    if element in storage_bits:
        return storage_bits[element]
    prefixed = "!pto." + element
    if prefixed in storage_bits:
        return storage_bits[prefixed]
    raise ValueError(f"unknown physical element type {type_name}")


def vector_shape(type_name, storage_bits):
    """Return ``(lanes, element_bits)`` for a physical vreg type."""
    match = re.fullmatch(r"!pto\.vreg<(\d+)x.+>", type_name)
    if not match:
        raise ValueError(f"not a physical vreg type: {type_name}")
    return int(match.group(1)), element_bits(type_name, storage_bits)


def pointer_bits(type_name, storage_bits):
    """Return the addressed element width of a UB pointer type."""
    match = re.fullmatch(r"!pto\.ptr<([^,>]+),\s*[^>]+>", type_name)
    if not match:
        raise ValueError(f"not a physical pointer type: {type_name}")
    element = match.group(1)
    if element in storage_bits:
        return storage_bits[element]
    prefixed = "!pto." + element
    if prefixed in storage_bits:
        return storage_bits[prefixed]
    raise ValueError(f"unknown pointer element type {type_name}")


def wrap_bits(value, bits):
    return int(value) & ((1 << bits) - 1)


def bitcast(value, source_type, target_type, storage_bits):
    """Little-endian reinterpretation with a physical lane-count change."""
    source_bits = element_bits(source_type, storage_bits)
    target_bits = element_bits(target_type, storage_bits)
    if source_bits == target_bits:
        return tuple(value)
    if target_bits > source_bits:
        ratio = target_bits // source_bits
        mask = (1 << source_bits) - 1
        result = []
        for index in range(len(value) // ratio):
            lanes = [int(part) for part in
                     value[index * ratio:(index + 1) * ratio]]
            if any(lane < 0 for lane in lanes):
                # Padding/sentinel lanes are symbolic, not byte values: keep
                # them distinguishable from every live logical token.
                result.append(min(lanes))
                continue
            packed = 0
            for sub, lane in enumerate(lanes):
                packed |= (lane & mask) << (sub * source_bits)
            result.append(packed)
        return tuple(result)
    ratio = source_bits // target_bits
    mask = (1 << target_bits) - 1
    result = []
    for lane in value:
        if int(lane) < 0:
            result.extend([int(lane)] * ratio)
            continue
        for sub in range(ratio):
            result.append((int(lane) >> (sub * target_bits)) & mask)
    return tuple(result)


class Interpreter:
    """Execute one physical graph as token flow, reads and writes."""

    def __init__(self, graph, inputs, mutation=None):
        self.graph = graph
        self.values = dict(zip(graph.inputs, inputs))
        self.reads = set()
        self.writes = {}
        self.mutation = mutation
        self.applied = Counter()
        self.node_index = 0

    def run(self):
        for index, node in enumerate(self.graph.nodes):
            self.node_index = index
            args = [self.values[value] for value in node.operands]
            outputs = self.evaluate(node, args, dict(node.attrs))
            if len(outputs) != len(node.results):
                raise ValueError(f"{node.op}: result arity mismatch")
            self.values.update(zip(node.results, outputs))
        return self

    def _mutate(self, name):
        if self.mutation == name:
            self.applied[name] += 1
            return True
        return False

    def evaluate(self, node, args, attrs):
        op = node.op
        result = node.results[0].type if node.results else ""
        if op == "pto.constant":
            return (int(_text(attrs["value"]).split(":", 1)[0]),)
        if op == "pto.addi":
            return (args[0] + args[1],)
        if op == "pto.addptr":
            offset = args[1]
            if self._mutate("address_shift"):
                offset += 1
            return (args[0] + offset,)
        if op == "pto.castptr":
            source_bits = pointer_bits(node.operands[0].type, STORAGE_BITS)
            target_bits = pointer_bits(result, STORAGE_BITS)
            if source_bits != target_bits:
                raise ValueError(
                    f"{op}: element width change {source_bits}->{target_bits}")
            return (args[0],)
        if op == "pto.init_align":
            return (0,)
        if op.startswith("pto.pset_b"):
            pattern = _text(attrs["pattern"])
            lanes = mask_lanes(result)
            if pattern == "PAT_ALL":
                return (frozenset(range(lanes)),)
            if pattern == "PAT_ALLF":
                return (frozenset(),)
            live = int(pattern.removeprefix("PAT_VL"))
            return (frozenset(range(min(live, lanes))),)
        if op.startswith("pto.plt_b"):
            lanes = mask_lanes(result)
            live = args[0]
            return (frozenset(range(min(live, lanes))), max(0, live - lanes))
        if op == "pto.pand":
            if self._mutate("drop_bound"):
                return (args[0],)
            intersection = frozenset(
                set.intersection(*(set(arg) for arg in args)))
            return (intersection,)
        if op == "pto.por":
            return (frozenset((set(args[0]) | set(args[1])) & set(args[2])),)
        if op == "pto.vdup":
            lanes = vector_lanes(result)
            value = args[0][0] if isinstance(args[0], tuple) else args[0]
            return (tuple(value for _ in range(lanes)),)
        if op == "pto.vsel":
            left, right, active = args
            if self._mutate("select_left"):
                return (tuple(left),)
            if self._mutate("select_right"):
                return (tuple(right),)
            return (tuple(lhs if lane in active else rhs
                          for lane, (lhs, rhs) in enumerate(zip(left, right))),)
        if op == "pto.vcmps":
            vector, scalar, execution = args
            mode = _text(attrs.get("cmp_mode", ""))
            if mode == "ne":
                def compare(value):
                    return value != scalar
            elif mode == "eq":
                def compare(value):
                    return value == scalar
            else:
                raise ValueError(f"unexpected vcmps mode {mode!r}")
            return (frozenset(lane for lane in execution if compare(vector[lane])),)
        if op == "pto.vbitcast":
            return (bitcast(args[0], node.operands[0].type, result,
                            STORAGE_BITS),)
        if op == "pto.pbitcast":
            return (args[0],)
        if op == "pto.vci":
            lanes, bits = vector_shape(result, STORAGE_BITS)
            base = int(args[0])
            order = _text(attrs.get("order", "ASC"))
            if order == "ASC":
                return (tuple(wrap_bits(base + lane, bits)
                              for lane in range(lanes)),)
            if order == "DESC":
                return (tuple(wrap_bits(base - lane, bits)
                              for lane in range(lanes)),)
            raise ValueError(f"unexpected vci order {order!r}")
        if op == "pto.vzunpack":
            src_lanes, src_bits = vector_shape(node.operands[0].type,
                                               STORAGE_BITS)
            dst_lanes, dst_bits = vector_shape(result, STORAGE_BITS)
            if src_lanes != 2 * dst_lanes or dst_bits < src_bits:
                raise ValueError("vzunpack does not halve a widening carrier")
            part = int(args[1])
            if part not in (0, 1):
                raise ValueError(f"vzunpack part {part} is not a half selector")
            if self._mutate("unpack_high"):
                part ^= 1
            begin = part * dst_lanes
            narrow = (1 << src_bits) - 1
            return (tuple(int(value) if int(value) < 0 else
                          int(value) & narrow
                          for value in args[0][begin:begin + dst_lanes]),)
        if op == "pto.punpack":
            src_lanes = mask_lanes(node.operands[0].type)
            dst_lanes = mask_lanes(result)
            if src_lanes != 2 * dst_lanes:
                raise ValueError("punpack only widens by one mask step")
            part = _text(attrs["part"])
            if part == "LOWER":
                return (frozenset(lane for lane in args[0]
                                  if lane < dst_lanes),)
            if part == "HIGHER":
                return (frozenset(lane - dst_lanes for lane in args[0]
                                  if lane >= dst_lanes),)
            raise ValueError(f"unknown punpack part {part}")
        if op == "pto.vscatter":
            data, destination, offsets, active = args
            value_bits = vector_shape(node.operands[0].type,
                                      STORAGE_BITS)[1]
            destination_bits = pointer_bits(node.operands[1].type,
                                            STORAGE_BITS)
            if value_bits != destination_bits:
                raise ValueError("vscatter value/destination width mismatch")
            offset_bits = vector_shape(node.operands[2].type,
                                       STORAGE_BITS)[1]
            offset_lanes = mask_lanes(node.operands[3].type)
            if len(offsets) != offset_lanes:
                raise ValueError("vscatter offset/mask lane count mismatch")
            if self._mutate("all_active_store"):
                active = frozenset(range(offset_lanes))
            written = set()
            for request in sorted(active):
                if request >= offset_lanes:
                    raise ValueError("vscatter request outside mask")
                offset = wrap_bits(offsets[request], offset_bits)
                address = destination + offset
                if self._mutate("address_shift"):
                    address += 1
                lane = 2 * request if value_bits == 8 else request
                if self._mutate("scatter_lane"):
                    lane += 2 if value_bits == 8 else 1
                if lane >= len(data):
                    raise ValueError("vscatter request outside value")
                if address in written:
                    raise ValueError("duplicate active vscatter address")
                written.add(address)
                self.writes[address] = data[lane]
            return ()
        if op == "pto.vdintlv":
            low, high = split_halves(list(args[0]) + list(args[1]))
            if self._mutate("swap_deinterleave"):
                low, high = high, low
            return (tuple(low), tuple(high))
        if op == "pto.vintlv":
            low, high = interleave_halves(list(args[0]), list(args[1]))
            if self._mutate("swap_interleave"):
                low, high = high, low
            return (tuple(low), tuple(high))
        if op.startswith("pto.pdintlv"):
            low, high = mask_split_halves(args[0], args[1], mask_lanes(result))
            if self._mutate("swap_deinterleave"):
                low, high = high, low
            return (low, high)
        if op.startswith("pto.pintlv"):
            low, high = mask_interleave_halves(args[0], args[1],
                                               mask_lanes(result))
            if self._mutate("swap_interleave"):
                low, high = high, low
            return (low, high)
        if op == "pto.vlds":
            lanes = vector_lanes(result)
            dist = _text(attrs.get("dist", "NORM"))
            base = args[0] + args[1]
            if self._mutate("address_shift"):
                base += 1
            if dist.startswith("BRC_B"):
                self.reads.add(base)
                return (tuple(base for _ in range(lanes)),)
            self.reads.update(range(base, base + lanes))
            return (tuple(base + lane for lane in range(lanes)),)
        if op == "pto.vldas":
            return (args[0],)
        if op == "pto.vldus":
            lanes = vector_lanes(result)
            base = args[0]
            if self._mutate("address_shift"):
                base += 1
            self.reads.update(range(base, base + lanes))
            data = tuple(base + lane for lane in range(lanes))
            return (data, args[1], base + args[2])
        if op == "pto.vsts":
            data, destination, offset, active = args
            address = destination + offset
            if self._mutate("address_shift"):
                address += 1
            if self._mutate("all_active_store"):
                active = frozenset(range(len(data)))
            for lane in active:
                self.writes[address + lane] = data[lane]
            return ()
        if op == "pto.vstus":
            state, count, data, base = args
            if self._mutate("address_shift"):
                base += 1
            if self._mutate("all_active_store"):
                count = len(data)
            for lane in range(count):
                self.writes[base + lane] = data[lane]
            return (state, base + count)
        if op == "pto.vstas":
            return ()
        raise ValueError(f"unmodeled physical op {op}")


def split_halves(source):
    ordered = list(source)
    return ordered[::2], ordered[1::2]


def interleave_halves(lhs, rhs):
    half = len(lhs) // 2
    low, high = [], []
    for index in range(half):
        low.extend((lhs[index], rhs[index]))
        high.extend((lhs[half + index], rhs[half + index]))
    return low, high


def mask_split_halves(lhs, rhs, lanes):
    left = [lane in lhs for lane in range(lanes)]
    right = [lane in rhs for lane in range(lanes)]
    even = [left[lane] for lane in range(0, lanes, 2)] + [
        right[lane] for lane in range(0, lanes, 2)]
    odd = [left[lane] for lane in range(1, lanes, 2)] + [
        right[lane] for lane in range(1, lanes, 2)]
    return (frozenset(lane for lane, value in enumerate(even) if value),
            frozenset(lane for lane, value in enumerate(odd) if value))


def mask_interleave_halves(lhs, rhs, lanes):
    half = lanes // 2
    low, high = [], []
    for index in range(half):
        low.extend((index in lhs, index in rhs))
        high.extend((half + index in lhs, half + index in rhs))
    return (frozenset(lane for lane, value in enumerate(low) if value),
            frozenset(lane for lane, value in enumerate(high) if value))


# ---------------------------------------------------------------------------
# Independent placement.
# ---------------------------------------------------------------------------


def layout_of(rule):
    for spec in rule.sources + rule.results:
        layout = getattr(spec, "layout", None)
        if layout is not None:
            return layout
    raise ValueError(f"{rule.pattern}: no layout")


def element_of(rule):
    for spec in rule.sources + rule.results:
        element = getattr(spec, "element", None)
        if element is not None:
            return element
    raise ValueError(f"{rule.pattern}: no element")


def layout_fields(layout):
    match = re.fullmatch(r"deinterleaved = (\d+), lane_stride = (\d+)", layout)
    if not match:
        raise ValueError(f"unsupported combined layout {layout}")
    return int(match.group(1)), int(match.group(2))


def placement(rule, storage_bits):
    """Logical lane -> (part, lane) derived directly from the layout."""
    factor, stride = layout_fields(layout_of(rule))
    bits = storage_bits[element_of(rule)]
    lanes = 2048 // bits
    capacity = lanes // stride
    lengths = [rule.count // factor + (1 if part < rule.count % factor else 0)
               for part in range(factor)]
    parts = [((live - 1) * stride + lanes) // lanes if live else 0
             for live in lengths]
    offsets, running = [], 0
    for count in parts:
        offsets.append(running)
        running += count
    result = []
    for logical in range(rule.count):
        part = logical % factor
        local = logical // factor
        result.append((logical, offsets[part] + local // capacity,
                       (local % capacity) * stride))
    return result, lengths, parts, capacity, bits, factor, stride


def mask_placement(rule, storage_bits):
    """Logical lane -> (mask part, carrier lane) from the carrier contract."""
    placements, lengths, parts, capacity, bits, factor, stride = placement(
        rule, storage_bits)
    virtual = bits * stride
    carrier_bits = min(virtual, 32)
    residual = virtual // carrier_bits
    offsets, running = [], 0
    for count in parts:
        offsets.append(running)
        running += count
    result = []
    for logical, _, _ in placements:
        part = logical % factor
        local = logical // factor
        result.append((logical, offsets[part] + local // capacity,
                       (local % capacity) * residual))
    return result, carrier_bits, residual


def carrier_count(rule, storage_bits):
    # Count occupied contiguous input carriers directly from logical addresses.
    # This deliberately does not reproduce the generator's D2/D4 tree cases.
    lanes = 2048 // storage_bits[element_of(rule)]
    return len({logical // lanes for logical in range(rule.count)})


def expected_reads(rule, storage_bits, offset):
    bits = storage_bits[element_of(rule)]
    if rule.count == 1:
        return {offset}
    lanes = 2048 // bits
    reads = set()
    for index in range(carrier_count(rule, storage_bits)):
        base = offset + index * lanes
        reads.update(range(base, base + lanes))
    return reads


def expected_envelope(rule, storage_bits):
    bits = storage_bits[element_of(rule)]
    if rule.count == 1:
        return f"read_envelope:{bits // 8}:{bits // 8}:0"
    block = 32 if any(
        str(value) == "not_aligned32"
        for key, value in rule.operand_conditions
        if key == "source,offset") else 0
    return (f"read_envelope:{carrier_count(rule, storage_bits) * 256}:"
            f"{rule.count * bits // 8}:{block}")


# ---------------------------------------------------------------------------
# Inputs and per-rule checks.
# ---------------------------------------------------------------------------


def build_graph(rule, generator, schemas):
    groups = generator.physical_source_groups(rule)
    flat = tuple(typ for group in groups for typ in group)
    results = tuple(part for spec in rule.results
                    for part in generator.physical_part_types(spec, rule.count))
    graph = generator.Graph(schemas, flat)
    token = generator.active_graph.set(graph)
    try:
        outputs = rule.emit(graph.inputs, groups)
    finally:
        generator.active_graph.reset(token)
    graph.finish(outputs, results)
    generator.validate_root(rule, schemas, graph, groups)
    graph.cost()
    return graph, groups


def make_inputs(rule, generator, storage_bits, selected, offset, mask_swap):
    placements, _, parts, _, bits, _, _ = placement(rule, storage_bits)
    mask_map, carrier_bits, _ = mask_placement(rule, storage_bits)
    data_parts = sum(parts)
    logical_at = {(part, lane): logical for logical, part, lane in placements}
    mask_at = {(part, lane): logical for logical, part, lane in mask_map}
    values = []
    for spec in rule.sources:
        if getattr(spec, "granularity", None) is not None:
            lanes = 2048 // carrier_bits
            for part in range(data_parts):
                carriers = [True] * lanes
                for lane in range(lanes):
                    logical = mask_at.get((part, lane))
                    if logical is not None:
                        carriers[lane] = logical in selected
                values.append(frozenset(lane for lane, active in
                                        enumerate(carriers) if active))
        elif getattr(spec, "element", None) is not None and \
                getattr(spec, "layout", None) is not None:
            if rule.op in ("pto.vmi.store", "pto.vmi.masked_store"):
                for part in range(data_parts):
                    lane_values = [POISON] * (2048 // bits)
                    for lane in range(2048 // bits):
                        logical = logical_at.get((part, lane))
                        if logical is not None:
                            lane_values[lane] = logical
                    values.append(tuple(lane_values))
            else:
                for part in range(data_parts):
                    values.append(tuple(
                        PASSTHRU - (part * (2048 // bits) + lane)
                        for lane in range(2048 // bits)))
        elif getattr(spec, "type", "") == "index":
            values.append(offset)
        else:
            values.append(0)
    if mask_swap:
        indices = [index for index, value in enumerate(values)
                   if isinstance(value, frozenset)]
        if len(indices) >= 2:
            first, second = indices[0], indices[1]
            values[first], values[second] = values[second], values[first]
    return tuple(values)


def check_roles(rule, graph):
    roles = {
        "pto.vlds": "memoryRead",
        "pto.vldas": "memorySetup",
        "pto.vldus": "memoryRead",
        "pto.vsts": "memoryWrite",
        "pto.vstus": "memoryWrite",
        "pto.vstas": "memoryWrite",
        "pto.vdintlv": "deinterleave",
        "pto.vintlv": "interleave",
        "pto.pdintlv_b8": "deinterleave",
        "pto.pdintlv_b16": "deinterleave",
        "pto.pdintlv_b32": "deinterleave",
        "pto.pintlv_b8": "interleave",
        "pto.pintlv_b16": "interleave",
        "pto.pintlv_b32": "interleave",
        "pto.vsel": "semantic",
        "pto.vci": "semantic",
        "pto.vbitcast": "view",
        "pto.pbitcast": "view",
        "pto.vzunpack": "unpack",
        "pto.punpack": "unpack",
        "pto.vscatter": "memoryWrite",
        "pto.pset_b8": "predicateSetup",
        "pto.pset_b16": "predicateSetup",
        "pto.pset_b32": "predicateSetup",
        "pto.plt_b8": "predicateSetup",
        "pto.plt_b16": "predicateSetup",
        "pto.plt_b32": "predicateSetup",
        "pto.pand": "predicateSetup",
        "pto.por": "predicateSetup",
        "pto.vdup": "predicateSetup",
        "pto.vcmps": "predicateSetup",
        "pto.constant": "scalar",
        "pto.addi": "scalar",
        "pto.addptr": "scalar",
        "pto.castptr": "scalar",
        "pto.init_align": "memorySetup",
    }
    for node in graph.nodes:
        allowed = roles.get(node.op)
        if allowed is None:
            raise ValueError(f"{rule.pattern}: unclassified physical op {node.op}")
        if node.op == "pto.vsel":
            allowed = ("semantic", "predicateSetup")
        elif node.op == "pto.vdup":
            allowed = ("semantic", "predicateSetup")
        elif isinstance(allowed, str):
            allowed = (allowed,)
        if node.role not in allowed:
            raise ValueError(f"{rule.pattern}: {node.op} role {node.role} "
                             f"not in {allowed}")


def selected_variants(rule):
    return (
        ("all", set(range(rule.count))),
        ("none", set()),
        ("even", set(range(0, rule.count, 2))),
        ("odd", set(range(1, rule.count, 2))),
        ("mod3", {logical for logical in range(rule.count)
                  if logical % 3 == 0}),
    )


# ---------------------------------------------------------------------------
# Conservative symbolic proof for the dropped-bound mutation.
#
# A mask is abstracted as ``(possible, guaranteed)`` lane sets over arbitrary
# input masks.  ``possible`` over-approximates lanes that can be active for
# some input; ``guaranteed`` under-approximates lanes active for every input.
# A ``pand`` is an identity for every input only when the possible lanes of
# operand 0 are a subset of the lanes guaranteed by every other operand.
# Transfers are exact set maps for predicate shuffles and sound support maps
# for vsel(1,0,mask)->vbitcast->vcmps(ne,0).  Anything unmodeled becomes
# ``None``, which can never waive a mutation.
# ---------------------------------------------------------------------------


def _lane_summary(lanes):
    if not lanes:
        return "none"
    ordered = sorted(lanes)
    if len(ordered) == ordered[-1] - ordered[0] + 1:
        return f"{ordered[0]}..{ordered[-1]}({len(ordered)})"
    return f"{len(ordered)}lanes(max={ordered[-1]})"


def _mask_summary(domain):
    possible, guaranteed = domain
    return (f"possible={_lane_summary(possible)} "
            f"guaranteed={_lane_summary(guaranteed)}")


def _all_mask_domain(lanes):
    lanes = frozenset(range(lanes))
    return (lanes, lanes)


def _clamp_mask_domain(domain, lanes):
    possible, guaranteed = domain
    return (frozenset(lane for lane in possible if 0 <= lane < lanes),
            frozenset(lane for lane in guaranteed if 0 <= lane < lanes))


def _intersect_mask_domains(domains, lanes):
    possible = frozenset(
        set.intersection(*(set(domain[0]) for domain in domains)))
    guaranteed = frozenset(
        set.intersection(*(set(domain[1]) for domain in domains)))
    return _clamp_mask_domain((possible, guaranteed), lanes)


def _union_mask_domains(domains, lanes):
    possible = frozenset(
        set.union(*(set(domain[0]) for domain in domains)))
    guaranteed = frozenset(
        set.union(*(set(domain[1]) for domain in domains)))
    return _clamp_mask_domain((possible, guaranteed), lanes)


def _split_mask_domains(lhs, rhs, lanes):
    for domain in (lhs, rhs):
        if any(lane < 0 or lane >= lanes
               for lane in domain[0] | domain[1]):
            return None
    low_possible, high_possible = mask_split_halves(
        lhs[0], rhs[0], lanes)
    low_guaranteed, high_guaranteed = mask_split_halves(
        lhs[1], rhs[1], lanes)
    return ((low_possible, low_guaranteed),
            (high_possible, high_guaranteed))


def _interleave_mask_domains(lhs, rhs, lanes):
    for domain in (lhs, rhs):
        if any(lane < 0 or lane >= lanes
               for lane in domain[0] | domain[1]):
            return None
    low_possible, high_possible = mask_interleave_halves(
        lhs[0], rhs[0], lanes)
    low_guaranteed, high_guaranteed = mask_interleave_halves(
        lhs[1], rhs[1], lanes)
    return ((low_possible, low_guaranteed),
            (high_possible, high_guaranteed))


def _unpack_mask_domain(domain, part, dst_lanes):
    possible, guaranteed = domain
    if part == "LOWER":
        return (frozenset(lane for lane in possible if lane < dst_lanes),
                frozenset(lane for lane in guaranteed if lane < dst_lanes))
    if part == "HIGHER":
        return (frozenset(lane - dst_lanes for lane in possible
                          if lane >= dst_lanes),
                frozenset(lane - dst_lanes for lane in guaranteed
                          if lane >= dst_lanes))
    return None


def _unknown_vector(type_name, storage_bits):
    lanes, _ = vector_shape(type_name, storage_bits)
    return tuple(None for _ in range(lanes))


def _abstract_bitcast(value, source_type, target_type, storage_bits):
    """Bit-exact lane support through a physical vbitcast, or ``None``."""
    if value is None:
        return None
    source_lanes, source_bits = vector_shape(source_type, storage_bits)
    target_lanes, target_bits = vector_shape(target_type, storage_bits)
    if len(value) != source_lanes:
        return None
    if source_bits == target_bits:
        if source_lanes != target_lanes:
            return None
        return tuple(value)
    if target_bits < source_bits:
        ratio = source_bits // target_bits
        if target_lanes != source_lanes * ratio:
            return None
        mask = (1 << target_bits) - 1
        result = []
        for values in value:
            if values is None:
                result.extend([None] * ratio)
                continue
            parts = [set() for _ in range(ratio)]
            for raw in values:
                if raw < 0:
                    return None
                for sub in range(ratio):
                    parts[sub].add((raw >> (sub * target_bits)) & mask)
            result.extend(frozenset(part) for part in parts)
        return tuple(result)
    ratio = target_bits // source_bits
    if source_lanes != target_lanes * ratio:
        return None
    mask = (1 << source_bits) - 1
    result = []
    for index in range(target_lanes):
        lanes = value[index * ratio:(index + 1) * ratio]
        if any(values is None for values in lanes):
            result.append(None)
            continue
        packed = {0}
        for sub, values in enumerate(lanes):
            combined = set()
            for raw in values:
                if raw < 0:
                    return None
                for high in packed:
                    combined.add(high | ((raw & mask) << (sub * source_bits)))
            packed = combined
            if len(packed) > 256:
                return None
        result.append(frozenset(packed))
    return tuple(result)


def _abstract_vdup(value, active, result_type, storage_bits):
    if value is None or active is None:
        return None
    lanes, _ = vector_shape(result_type, storage_bits)
    if any(lane < 0 or lane >= lanes
           for lane in active[0] | active[1]):
        return None
    return tuple(frozenset((value,)) if lane in active[1] else None
                 for lane in range(lanes))


def _abstract_vsel(left, right, active, result_type, storage_bits):
    if left is None or right is None or active is None:
        return None
    lanes, _ = vector_shape(result_type, storage_bits)
    if len(left) != lanes or len(right) != lanes:
        return None
    possible_active, guaranteed_active = active
    result = []
    for lane in range(lanes):
        sources = []
        if lane in possible_active:
            sources.append(left[lane])
        if lane not in guaranteed_active:
            sources.append(right[lane])
        if not sources or any(values is None for values in sources):
            result.append(None)
            continue
        merged = set()
        for values in sources:
            merged |= values
        result.append(frozenset(merged))
    return tuple(result)


def _abstract_vcmps(vector, scalar, execution, result_type, mode):
    if vector is None or scalar is None or execution is None:
        return None
    lanes = mask_lanes(result_type)
    if len(vector) != lanes:
        return None
    if execution[1] != frozenset(range(lanes)):
        return None
    if mode == "ne":
        def predicate(value):
            return value != scalar
    elif mode == "eq":
        def predicate(value):
            return value == scalar
    else:
        return None
    possible, guaranteed = set(), set()
    for lane, values in enumerate(vector):
        if values is None:
            possible.add(lane)
            continue
        truth = [predicate(value) for value in values]
        if any(truth):
            possible.add(lane)
        if truth and all(truth):
            guaranteed.add(lane)
    return (frozenset(possible), frozenset(guaranteed))


def _abstract_vci(base, order, result_type, storage_bits):
    if base is None or order not in ("ASC", "DESC"):
        return None
    lanes, bits = vector_shape(result_type, storage_bits)
    return tuple(frozenset((wrap_bits(base + lane if order == "ASC"
                                     else base - lane, bits),))
                 for lane in range(lanes))


def _forget_results(node, masks, vectors, scalars):
    for value in node.results:
        if value.type.startswith("!pto.mask<"):
            masks[value] = None
        elif value.type.startswith("!pto.vreg<"):
            vectors[value] = None
        else:
            scalars[value] = None


def _eval_scalar_node(node, attrs, scalars):
    op = node.op
    if op == "pto.constant":
        scalars[node.results[0]] = int(_text(attrs["value"]).split(":", 1)[0])
        return True
    if op == "pto.addi":
        left = scalars.get(node.operands[0])
        right = scalars.get(node.operands[1])
        scalars[node.results[0]] = (
            None if left is None or right is None else left + right)
        return True
    if op in ("pto.addptr", "pto.castptr", "pto.init_align"):
        scalars[node.results[0]] = None
        return True
    return False


def _eval_setup_mask_node(node, attrs, result, masks, scalars):
    op = node.op
    if op.startswith("pto.pset_b"):
        lanes = mask_lanes(result)
        pattern = _text(attrs["pattern"])
        if pattern == "PAT_ALL":
            domain = _all_mask_domain(lanes)
        elif pattern == "PAT_ALLF":
            domain = (frozenset(), frozenset())
        else:
            live = min(int(pattern.removeprefix("PAT_VL")), lanes)
            domain = (frozenset(range(live)), frozenset(range(live)))
        masks[node.results[0]] = domain
        return True
    if op.startswith("pto.plt_b"):
        lanes = mask_lanes(result)
        live = scalars.get(node.operands[0])
        if live is None or not 0 <= live <= lanes:
            domain = (frozenset(range(lanes)), frozenset())
        else:
            domain = (frozenset(range(live)), frozenset(range(live)))
        masks[node.results[0]] = domain
        if len(node.results) > 1:
            scalars[node.results[1]] = None if live is None else max(0, live - lanes)
        return True
    return False


def _eval_combine_mask_node(node, result, masks):
    op = node.op
    if op == "pto.pand":
        domains = [masks.get(value) for value in node.operands]
        if any(domain is None for domain in domains):
            masks[node.results[0]] = None
        else:
            masks[node.results[0]] = _intersect_mask_domains(
                domains, mask_lanes(result))
        return True
    if op == "pto.por":
        domains = [masks.get(value) for value in node.operands]
        if any(domain is None for domain in domains):
            masks[node.results[0]] = None
        else:
            masks[node.results[0]] = _intersect_mask_domains(
                [_union_mask_domains(domains[:2], mask_lanes(result)),
                 domains[2]], mask_lanes(result))
        return True
    if op == "pto.pbitcast":
        source = node.operands[0]
        domain = masks.get(source)
        if domain is None or mask_lanes(source.type) != mask_lanes(result):
            masks[node.results[0]] = None
        else:
            masks[node.results[0]] = domain
        return True
    return False


def _eval_shuffle_mask_node(node, attrs, result, masks):
    op = node.op
    if op.startswith("pto.pdintlv"):
        lhs = masks.get(node.operands[0])
        rhs = masks.get(node.operands[1])
        pair = (None, None) if lhs is None or rhs is None else \
            _split_mask_domains(lhs, rhs, mask_lanes(result))
        if pair is None:
            pair = (None, None)
        for value, domain in zip(node.results, pair):
            masks[value] = domain
        return True
    if op.startswith("pto.pintlv"):
        lhs = masks.get(node.operands[0])
        rhs = masks.get(node.operands[1])
        pair = (None, None) if lhs is None or rhs is None else \
            _interleave_mask_domains(lhs, rhs, mask_lanes(result))
        if pair is None:
            pair = (None, None)
        for value, domain in zip(node.results, pair):
            masks[value] = domain
        return True
    if op == "pto.punpack":
        source = masks.get(node.operands[0])
        part = _text(attrs.get("part", ""))
        masks[node.results[0]] = None if source is None else \
            _unpack_mask_domain(source, part, mask_lanes(result))
        return True
    return False


def _eval_vector_node(node, attrs, result, masks, vectors, scalars,
                      storage_bits):
    op = node.op
    if op == "pto.vdup":
        value = scalars.get(node.operands[0])
        active = masks.get(node.operands[1])
        vectors[node.results[0]] = _abstract_vdup(
            value, active, result, storage_bits)
        return True
    if op == "pto.vsel":
        left = vectors.get(node.operands[0])
        right = vectors.get(node.operands[1])
        active = masks.get(node.operands[2])
        vectors[node.results[0]] = _abstract_vsel(
            left, right, active, result, storage_bits)
        return True
    if op == "pto.vbitcast":
        value = vectors.get(node.operands[0])
        vectors[node.results[0]] = _abstract_bitcast(
            value, node.operands[0].type, result, storage_bits)
        return True
    if op == "pto.vci":
        base = scalars.get(node.operands[0])
        vectors[node.results[0]] = _abstract_vci(
            base, _text(attrs.get("order", "ASC")), result, storage_bits)
        return True
    if op == "pto.vcmps":
        vector = vectors.get(node.operands[0])
        scalar = scalars.get(node.operands[1])
        execution = masks.get(node.operands[2])
        masks[node.results[0]] = _abstract_vcmps(
            vector, scalar, execution, result,
            _text(attrs.get("cmp_mode", "")))
        return True
    return False


def _symbolic_env(graph, storage_bits):
    """Evaluate mask/vector/scalar abstractions over a physical graph."""
    masks, vectors, scalars = {}, {}, {}
    for value in graph.inputs:
        if value.type.startswith("!pto.mask<"):
            masks[value] = (frozenset(range(mask_lanes(value.type))), frozenset())
        elif value.type.startswith("!pto.vreg<"):
            vectors[value] = _unknown_vector(value.type, storage_bits)
        else:
            scalars[value] = None
    for node in graph.nodes:
        attrs = dict(node.attrs)
        result = node.results[0].type if node.results else ""
        if _eval_scalar_node(node, attrs, scalars):
            continue
        if _eval_setup_mask_node(node, attrs, result, masks, scalars):
            continue
        if _eval_combine_mask_node(node, result, masks):
            continue
        if _eval_shuffle_mask_node(node, attrs, result, masks):
            continue
        if _eval_vector_node(node, attrs, result, masks, vectors, scalars,
                             storage_bits):
            continue
        _forget_results(node, masks, vectors, scalars)
    return masks


def _producer_label(value, producers):
    producer = producers.get(value)
    if producer is None:
        return "block-argument"
    index, node = producer
    if node.op.startswith("pto.pset_"):
        pattern = _text(dict(node.attrs).get("pattern", ""))
        return f"{node.op}:{pattern}@{index}"
    return f"{node.op}@{index}"


def prove_drop_bound_redundant(rule, generator, graph, storage_bits):
    """Return structural evidence that every ``pand`` is an all-input identity.

    This is a symbolic proof over arbitrary input mask lanes, not a replay of
    the selected fixtures.  ``drop_bound`` replaces every ``pand`` with its
    first operand, so each bound node must independently satisfy
    ``possible(op0) <= guaranteed(op1 & ...)``.  Unknown transfers make the
    proof fail (``None``), leaving the mutation to be tested and rejected.
    """
    del rule, generator  # The proof depends only on the emitted graph.
    masks = _symbolic_env(graph, storage_bits)
    producers = {value: (index, node)
                 for index, node in enumerate(graph.nodes)
                 for value in node.results}
    evidence = []
    for index, node in enumerate(graph.nodes):
        if node.op != "pto.pand":
            continue
        lhs = masks.get(node.operands[0])
        bounds = [masks.get(value) for value in node.operands[1:]]
        if lhs is None or not bounds or any(domain is None
                                            for domain in bounds):
            return None
        guaranteed = frozenset(
            set.intersection(*(set(domain[1]) for domain in bounds)))
        if not lhs[0] <= guaranteed:
            return None
        operands = ",".join(_producer_label(value, producers)
                            for value in node.operands)
        evidence.append(
            f"pand@{index} lhs_{_lane_summary(lhs[0])} "
            f"rhs_guaranteed={_lane_summary(guaranteed)} "
            f"operands={operands}")
    return evidence or None


def check_rule(rule, graph, generator, storage_bits, mutation=None,
               check_envelope=True, applied=None):
    placements, _, parts, _, bits, _, _ = placement(rule, storage_bits)
    checks = 0
    for name, selected in selected_variants(rule):
        offset = 32
        inputs = make_inputs(rule, generator, storage_bits, selected, offset,
                             mutation == "mask_swap")
        run = Interpreter(graph, inputs, mutation).run()
        if applied is not None:
            applied.update(run.applied)
        if rule.op in ("pto.vmi.load", "pto.vmi.masked_load"):
            outputs = [run.values[value] for value in graph.outputs]
            for logical, part, lane in placements:
                if rule.op == "pto.vmi.load":
                    want = offset + logical
                else:
                    active = logical in selected
                    want = (offset + logical if active else
                            PASSTHRU - (part * (2048 // bits) + lane))
                got = outputs[part][lane]
                if got != want:
                    raise ValueError(
                        f"{rule.pattern} {name}: logical {logical} part {part} "
                        f"lane {lane}: token {got} != {want}")
            expected = expected_reads(rule, storage_bits, offset)
            if run.reads != expected:
                missing = sorted(expected - run.reads)[:6]
                extra = sorted(run.reads - expected)[:6]
                raise ValueError(f"{rule.pattern} {name}: read addresses "
                                 f"differ missing={missing} extra={extra}")
            if check_envelope:
                descriptors = [str(value) for key, value in
                               rule.operand_conditions
                               if key == "source,offset" and
                               str(value).startswith("read_envelope:")]
                if descriptors != [expected_envelope(rule, storage_bits)]:
                    raise ValueError(f"{rule.pattern}: envelope {descriptors} "
                                     f"!= {expected_envelope(rule, storage_bits)}")
        else:
            expected = {}
            for logical in range(rule.count):
                if rule.op == "pto.vmi.store" or logical in selected:
                    expected[offset + logical] = logical
            if run.writes != expected:
                missing = sorted(set(expected) - set(run.writes))[:6]
                extra = sorted(set(run.writes) - set(expected))[:6]
                raise ValueError(f"{rule.pattern} {name}: writes differ "
                                 f"missing={missing} extra={extra}")
        checks += 1
        if rule.op in ("pto.vmi.load", "pto.vmi.store"):
            break
    check_roles(rule, graph)
    return checks


# ---------------------------------------------------------------------------
# Mutations.
# ---------------------------------------------------------------------------


MUTATIONS = ("swap_deinterleave", "swap_interleave", "address_shift",
             "select_left", "select_right", "mask_swap", "drop_bound",
             "all_active_store", "unpack_high", "scatter_lane")


def mutation_applies(rule, graph, mutation):
    masked = rule.op in ("pto.vmi.masked_load", "pto.vmi.masked_store")
    if mutation == "unpack_high":
        return any(node.op == "pto.vzunpack" for node in graph.nodes)
    if mutation == "scatter_lane":
        return any(node.op == "pto.vscatter" for node in graph.nodes)
    if mutation in ("swap_deinterleave", "swap_interleave"):
        return rule.count > 1
    if mutation in ("select_left", "select_right"):
        return masked
    if mutation == "mask_swap":
        return masked and rule.count > 1
    if mutation == "all_active_store":
        if rule.op not in ("pto.vmi.masked_store", "pto.vmi.store"):
            return False
        bits = STORAGE_BITS[element_of(rule)]
        if any(node.op == "pto.vscatter" for node in graph.nodes):
            capacity = 128 if bits <= 16 else 64
            return rule.count % capacity != 0
        return rule.count % (2048 // bits) != 0
    if mutation == "drop_bound":
        if rule.op != "pto.vmi.masked_store":
            return False
        if not any(node.op == "pto.pand" for node in graph.nodes):
            return False
        bits = STORAGE_BITS[element_of(rule)]
        if any(node.op == "pto.vscatter" for node in graph.nodes):
            capacity = 128 if bits <= 16 else 64
            return rule.count % capacity != 0
        return rule.count % (2048 // bits) != 0
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tool", nargs="?")
    parser.add_argument("--generator", type=Path)
    parser.add_argument("--ods-json", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--stride", type=int)
    args = parser.parse_args()
    script = Path(__file__).resolve()
    generator_path = args.generator or script.parents[4] / "tools/vmipat-gen"
    _add_generator(generator_path)
    global STORAGE_BITS
    import vmipat_gen as generator
    from patterns import memory_combined_layouts
    from type_expansion import LEGAL_ELEMENT_COUNTS, STORAGE_BITS as BITS
    from vmipat_framework import (Mask, N, ODSOps, Registry, Scalar, VReg)

    STORAGE_BITS = BITS
    if args.ods_json:
        ods_json = args.ods_json
    else:
        tool = args.tool or "pto-test-opt"
        resolved = Path(__import__("shutil").which(tool) or tool).resolve()
        ods_json = resolved.parents[2] / "vmipat/PTOOps.json"
    schemas = generator.load_schemas(ods_json)
    registry = Registry(LEGAL_ELEMENT_COUNTS)
    pto = ODSOps(lambda: generator.active_graph.get(), schemas)
    memory_combined_layouts.register(registry.pattern, VReg, Mask, Scalar, N,
                                     pto, BITS)
    rules = list(registry.rules)
    if args.stride:
        rules = rules[::args.stride]
    if args.limit:
        rules = rules[:args.limit]
    if len(rules) != 10368 and not (args.stride or args.limit):
        raise SystemExit(f"MEMORY_COMBINED_ORACLE wrong rule count {len(rules)}")
    if len({rule.pattern for rule in rules}) != len(rules):
        raise SystemExit("MEMORY_COMBINED_ORACLE duplicate pattern IDs")
    families = Counter()
    for rule in rules:
        factor, stride = layout_fields(layout_of(rule))
        families[f"d{factor}ls{stride}"] += 1
    checks = 0
    mutations = 0
    applicable = Counter()
    proven_redundant = []
    drop_bound_class = []
    mutation_counts = Counter()
    for rule in rules:
        graph, _ = build_graph(rule, generator, schemas)
        checks += check_rule(rule, graph, generator, BITS)
        for mutation in MUTATIONS:
            if not mutation_applies(rule, graph, mutation):
                continue
            applicable[mutation] += 1
            if mutation == "drop_bound":
                evidence = prove_drop_bound_redundant(
                    rule, generator, graph, BITS)
                if evidence:
                    proven_redundant.append((rule.pattern, evidence))
                    drop_bound_class.append(
                        (rule.pattern, "proven_redundant", evidence))
                    continue
                drop_bound_class.append((rule.pattern, "required", ()))
            applied = Counter()
            try:
                check_rule(rule, graph, generator, BITS, mutation=mutation,
                           check_envelope=False, applied=applied)
            except ValueError:
                mutations += 1
                mutation_counts[mutation] += 1
                continue
            if not applied[mutation]:
                raise SystemExit(
                    f"MEMORY_COMBINED_ORACLE mutation {mutation} did not "
                    f"apply to {rule.pattern}")
            raise SystemExit(
                f"MEMORY_COMBINED_ORACLE mutation {mutation} accepted by "
                f"{rule.pattern}")
    for mutation in MUTATIONS:
        if applicable[mutation] and not mutation_counts[mutation]:
            raise SystemExit(
                f"MEMORY_COMBINED_ORACLE mutation {mutation} never rejected")
    print(f"MEMORY_COMBINED_DOMAIN rules={len(rules)} "
          f"families={dict(families)}")
    print(f"MEMORY_COMBINED_ORACLE checks={checks} "
          f"mutations_rejected={mutations}")
    print("MEMORY_COMBINED_MUTATIONS " + " ".join(
        f"{name}={count}" for name, count in sorted(mutation_counts.items())))
    for rule_id, status, evidence in drop_bound_class:
        nodes = ",".join(detail.split(" ", 1)[0] for detail in evidence)
        suffix = f" nodes={nodes}" if nodes else ""
        print(f"MEMORY_COMBINED_DROP_BOUND rule={rule_id} status={status}"
              f"{suffix}")
    for rule_id, evidence in proven_redundant:
        for detail in evidence:
            print(f"MEMORY_COMBINED_PROVEN_REDUNDANT rule={rule_id} "
                  f"mutation=drop_bound {detail}")
    print(f"MEMORY_COMBINED_ORACLE proven_redundant={len(proven_redundant)}")
    print("MEMORY_COMBINED_OK")


if __name__ == "__main__":
    main()
