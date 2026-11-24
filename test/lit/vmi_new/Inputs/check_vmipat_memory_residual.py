#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Full residual-memory family oracle over the real generated registration.

This checker independently

* selects each residual family by its registered pattern prefix (not by the
  new gate module) and fixes the exact per-family counts;
* rejects retired masked-store scatter rows and checks all retained offsets;
* rebuilds every generated graph from the real ODS schemas;
* interprets the generated physical SSA as element addressed memory: addresses
  are reconstructed from constants/addi/muli/addptr/castptr and vldus state,
  masks are evaluated from pset/plt/pand/pnot/pintlv, and data tokens flow
  through view/interleave/select nodes.  Packed byte encodings are not
  interpreted byte-exactly here; lane-stride streams use two byte planes
  to check packing without overflowing element payloads. Full byte coverage remains the independent byte oracle's
  and the physical verifier's job;
* compares reads, writes, result tokens and mask behaviour with an expected
  model derived from the VMI root contract, for live/all/sparse/padding masks,
  partial carriers, aligned and unaligned offsets, and raw unsigned i16 block
  strides including 0x7fff/0x8000/0xffff;
* checks the physical op recipe per family (vlds/vldsx2/vldus/vsldb/vsts/
  vstsx2/vstus/vstas/PK/UNPK/DINTLV/INTLV) so a same-address graph
  with the wrong distribution cannot pass;
* verifies every emitted physical fragment with the real pto-test-opt.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/vmipat-gen"))

import vmipat_gen as g  # noqa: E402
from vmipat_framework import AttrLiteral
from memory_residual_defaults import (  # noqa: E402
    derive_memory_residual_default_gate)
from patterns import memory_basic  # noqa: E402
from vmipat_framework import (IdentityMemRefSpec, MaskSpec,  # noqa: E402
                              ScalarSpec)


BLOCK_BYTES = 32
OFFSETS = (0, 1, 3, 32)
SENTINEL = -10_000


@dataclass(frozen=True)
class Family:
    name: str
    prefix: tuple
    expected: int
    recipe: tuple
    exclude_prefixes: tuple = ()
    exclude_substrings: tuple = ()


# Independent prefix partition. Counts include index/i32/i64 offsets.
# Dedicated stride and masked-store checkers own the families without recipes.
FAMILIES = (
    Family('scalar-load', ('memory_scalar_load_',), 75, ('pto.vlds',)),
    Family('bounded-load', ('memory_bounded_load_',), 321, ('pto.vsldb',)),
    Family('aligned-block-load', ('memory_aligned_load_',), 630, ('pto.vlds',)),
    Family('stream-load', ('memory_stream_load_',), 933, ('pto.vldas', 'pto.vldus')),
    Family('lane-stride-stream-load', ('memory_lane_stride_stream_load_',), 1323, ('pto.vldas', 'pto.vldus')),
    Family('lane-stride-stream-store', ('memory_lane_stride_stream_store_',), 1323, ('pto.vstus', 'pto.vstas')),
    Family('masked-load', ('memory_masked_load_',), 546, ('pto.vlds', 'pto.vsel')),
    Family('masked-unaligned-load', ('memory_masked_unaligned_load_',), 546, ('pto.vlds', 'pto.vsel')),
    Family('lane-stride-load', ('memory_lane_stride_load_',), 1554, ('pto.vlds',)),
    Family('x2-deinterleave-load', ('memory_deinterleave_load_',), 243, ('pto.vldsx2',)),
    Family('x2-deinterleave-stream-load', ('memory_deinterleave_stream_load_',), 243, ('pto.vldas', 'pto.vldus', 'pto.vdintlv')),
    Family('d2-load', ('memory_deinterleaved_load_',), 99, ('pto.vldsx2',)),
    Family('d4-load', ('memory_deinterleaved4_load_',), 33, ('pto.vldsx2', 'pto.vdintlv')),
    Family('dense-masked-store', ('memory_masked_store_',), 1008, ('pto.vsts',)),
    Family('lane-stride-store', ('memory_lane_stride_store_',), 1554, ('pto.vsts',)),
    Family('aligned-block-store', ('memory_aligned_store_',), 1008, ('pto.vsts',)),
    Family('stream-store', ('memory_stream_store_',), 1008, ('pto.vstus', 'pto.vstas')),
    Family('d2-store', ('memory_deinterleaved_store_',), 99, ('pto.vstsx2',)),
    Family('x2-interleave-store', ('memory_interleave_store_',), 243, ('pto.vstsx2',)),
    Family('x2-interleave-stream', ('memory_interleave_stream_',), 243, ('pto.vintlv', 'pto.vstus', 'pto.vstas')),
    Family('stride-block-load', ('memory_stride_load_',), 525, ()),
    Family('lane-stride-masked-store', ('memory_lane_stride_masked_store_',), 1323, ()),
    Family('d-masked-store', ('memory_masked_d',), 1584, ()),
)

def family_matches(pattern, family):
    if not any(pattern.startswith(prefix) for prefix in family.prefix):
        return False
    if any(pattern.startswith(prefix)
           for prefix in family.exclude_prefixes):
        return False
    return not any(part in pattern for part in family.exclude_substrings)


def family_of(pattern):
    matched = [family for family in FAMILIES
               if family_matches(pattern, family)]
    if len(matched) > 1:
        raise ValueError(
            f"{pattern}: matches several residual memory families: "
            + ", ".join(family.name for family in matched))
    return matched[0] if matched else None


def element_of(rule):
    for spec in rule.sources + rule.results:
        element = getattr(spec, "element", None)
        if element is not None:
            return element
    return None


def bits_of(rule):
    return g.STORAGE_BITS[element_of(rule)]


def lanes_of(rule):
    return 2048 // bits_of(rule)


def vector_shape(type_name):
    match = re.fullmatch(r"!pto\.vreg<(\d+)x(.+)>", type_name)
    if not match:
        raise ValueError(f"not a physical vreg type: {type_name}")
    return int(match.group(1)), g.STORAGE_BITS[match.group(2)]


def mask_lanes(type_name):
    match = re.fullmatch(r"!pto\.mask<b(\d+)>", type_name)
    if not match:
        raise ValueError(f"not a physical mask type: {type_name}")
    return 2048 // int(match.group(1))


def text(value):
    return value.text if isinstance(value, AttrLiteral) else str(value)


def constant(node):
    return int(text(dict(node.attrs)["value"]).split(":", maxsplit=1)[0])


def build_graph(rule, schemas):
    groups = g.physical_source_groups(rule)
    flat = tuple(typ for group in groups for typ in group)
    results = tuple(part for spec in rule.results
                    for part in g.physical_part_types(spec, rule.count))
    graph = g.Graph(schemas, flat)
    token = g.active_graph.set(graph)
    try:
        outputs = rule.emit(graph.inputs, groups)
    finally:
        g.active_graph.reset(token)
    graph.finish(outputs, results)
    g.validate_root(rule, schemas, graph)
    graph.cost()
    return graph, groups


def layout_of(rule):
    for spec in rule.sources + rule.results:
        if getattr(spec, "layout", None) is not None:
            return spec.layout
    return "contiguous"


def lane_stride(rule):
    match = re.search(r"lane_stride = (\d+)", layout_of(rule))
    return int(match.group(1)) if match else 1


def deinterleave_factor(rule):
    match = re.search(r"deinterleaved = (\d+)", layout_of(rule))
    return int(match.group(1)) if match else 1


def port_of(rule):
    if any(isinstance(spec, IdentityMemRefSpec) for spec in rule.sources):
        return "identity_memref"
    return "pointer"


def source_channel(rule, spec_index):
    if rule.op != "pto.vmi.interleave_store":
        return 0
    return 1 if spec_index > 0 else 0


def data_part(rule, spec_index, part_index, lanes):
    stride = lane_stride(rule)
    factor = deinterleave_factor(rule)
    if stride > 1:
        capacity = lanes // stride
        return tuple(part_index * capacity + lane // stride
                     if lane % stride == 0 and lane // stride < capacity
                     else SENTINEL for lane in range(lanes))
    if factor > 1:
        groups = rule.count // (factor * lanes)
        chunk = part_index % groups
        channel = part_index // groups
        return tuple((chunk * lanes + lane) * factor + channel
                     for lane in range(lanes))
    channel = source_channel(rule, spec_index)
    return tuple((part_index * lanes + lane) * 2 + channel
                 if rule.op == "pto.vmi.interleave_store"
                 else part_index * lanes + lane for lane in range(lanes))


def mask_variant(rule, name):
    lanes = lanes_of(rule)
    parts = len(g.physical_parts_mask(rule.count, f"b{bits_of(rule)}",
                                     layout_of(rule)))
    stride = lane_stride(rule)
    factor = deinterleave_factor(rule)
    masks = []
    for part in range(parts):
        if factor > 1:
            logical = [lane * factor + part % factor for lane in range(lanes)]
            active = set()
            if name == "all":
                active = set(logical)
            elif name == "live":
                active = {value for value in logical if value < rule.count}
            elif name == "sparse":
                active = {value for value in logical if value % 3 == 0}
            elif name == "pad":
                active = {value for value in logical if value >= rule.count}
            masks.append(tuple(value in active for value in logical))
            continue
        if stride > 1:
            capacity = lanes // stride
            logical = [part * capacity + lane for lane in range(capacity)]
            positions = [lane * stride for lane in range(capacity)]
            active = set()
            if name == "all":
                active = set(range(lanes))
            elif name == "live":
                active = {pos for pos, value in zip(positions, logical)
                          if value < rule.count}
            elif name == "sparse":
                active = {pos for pos, value in zip(positions, logical)
                          if value % 3 == 0}
            elif name == "pad":
                active = {pos for pos, value in zip(positions, logical)
                          if value >= rule.count}
            masks.append(tuple(lane in active for lane in range(lanes)))
            continue
        live = min(lanes, rule.count - part * lanes)
        if name == "all":
            masks.append(tuple(True for _ in range(lanes)))
        elif name == "live":
            masks.append(tuple(lane < live for lane in range(lanes)))
        elif name == "sparse":
            masks.append(tuple(lane < live and lane % 3 == 0
                               for lane in range(lanes)))
        elif name == "pad":
            masks.append(tuple(lane >= live for lane in range(lanes)))
        else:
            raise ValueError(f"unknown mask variant {name}")
    return masks


def make_inputs(rule, groups, offset, stride, masks):
    values = []
    mask_index = 0
    vreg_index = 0
    for spec, part_types in zip(rule.sources, groups):
        if isinstance(spec, MaskSpec):
            for _ in part_types:
                values.append(masks[mask_index])
                mask_index += 1
            continue
        if isinstance(spec, ScalarSpec):
            if spec.type in ("index", "i32", "i64"):
                values.append(offset)
            elif spec.type == "i16":
                values.append(stride)
            elif spec.type.startswith("!pto.ptr<"):
                values.append(0)
            else:
                raise ValueError(f"unexpected scalar {spec.type}")
            continue
        lanes = 2048 // g.STORAGE_BITS[spec.element]
        for part in range(len(part_types)):
            values.append(data_part(rule, vreg_index, part, lanes))
        vreg_index += 1
    return tuple(values)


def cast(value, source_type, target_type, signedness):
    source_bits = 64 if source_type == "index" else int(re.search(
        r"i(\d+)", source_type).group(1))
    target_bits = 64 if target_type == "index" else int(re.search(
        r"i(\d+)", target_type).group(1))
    masked = value & ((1 << source_bits) - 1)
    if "signed" in signedness and masked & (1 << (source_bits - 1)):
        masked -= 1 << source_bits
    if target_bits < source_bits:
        masked &= (1 << target_bits) - 1
    return masked


def prefix_mask(type_name, pattern):
    lanes = mask_lanes(type_name)
    if pattern == "PAT_ALL":
        return tuple(True for _ in range(lanes))
    if pattern == "PAT_ALLF":
        return tuple(False for _ in range(lanes))
    if pattern.startswith("PAT_VL"):
        count = int(pattern.removeprefix("PAT_VL"))
        if not 0 <= count <= lanes:
            raise ValueError(f"invalid prefix pattern {pattern}")
        return tuple(lane < count for lane in range(lanes))
    raise ValueError(f"unknown predicate pattern {pattern}")


def join_halves(low, high):
    joined = [value for pair in zip(low, high) for value in pair]
    half = len(low)
    return joined[:half], joined[half:]


def split_halves(source):
    ordered = list(source)
    return ordered[::2], ordered[1::2]


def payload(value, phase):
    """Two byte planes preserve address identity across 8-bit packing.

    Addresses and write footprints remain full integers. The tested domain
    fits 16 bits; the two runs distinguish positions 0 and 256, unlike modulo
    truncation alone. Invalid input lanes carry a nonzero poison byte.
    """
    if phase is None:
        return value
    if value == SENTINEL:
        return 0xA5
    if not 0 <= value < 65536:
        raise ValueError(f"payload identity exceeds two byte planes: {value}")
    return (value >> (phase * 8)) & 255


class Memory:
    def __init__(self, phase=None):
        self.cells = {}
        self.phase = phase

    def read(self, address):
        return self.cells.get(address, payload(address, self.phase))

    def write(self, address, value):
        if address in self.cells:
            raise ValueError(f"overlapping write at {address}")
        self.cells[address] = value


class Interpreter:
    def __init__(self, rule, graph, inputs, phase=None):
        self.rule = rule
        self.graph = graph
        self.values = dict(zip(graph.inputs, inputs))
        self.memory = Memory(phase)
        self.reads = set()
        self.writes = {}
        self.ops = []
        self.vsts_index = 0

    def read_range(self, base, count):
        self.reads.update(range(base, base + count))
        return tuple(self.memory.read(base + lane) for lane in range(count))

    def store(self, address, value):
        if address in self.writes:
            raise ValueError(f"overlapping store at {address}")
        self.writes[address] = value

    def run(self):
        for node in self.graph.nodes:
            args = [self.values[value] for value in node.operands]
            attrs = dict(node.attrs)
            self.ops.append(node.op)
            outputs = self.evaluate(node, args, attrs)
            if len(outputs) != len(node.results):
                raise ValueError(f"{node.op}: result arity mismatch")
            self.values.update(zip(node.results, outputs))
        return self

    def evaluate(self, node, args, attrs):
        op = node.op
        if op in ("pto.constant", "arith.constant"):
            return (constant(node),)
        if op in ("pto.index_cast", "pto.exti"):
            return (cast(args[0], node.operands[0].type,
                         node.results[0].type,
                         text(attrs.get("signedness", ""))),)
        if op in ("arith.index_cast", "arith.extsi", "arith.trunci"):
            return (cast(args[0], node.operands[0].type,
                         node.results[0].type, "signed"),)
        if op in ("pto.muli", "pto.addi", "pto.subi",
                  "arith.muli", "arith.addi", "arith.subi"):
            return (self.binary_int(op, args),)
        if op == "pto.addptr":
            return (args[0] + args[1],)
        if op in ("pto.castptr", "pto.pbitcast"):
            return (args[0],)
        if op == "pto.vbitcast":
            return (self.bitcast(args[0], node.operands[0].type,
                                 node.results[0].type),)
        if op == "pto.vpack":
            lanes, bits = vector_shape(node.results[0].type)
            if lanes != 2 * len(args[0]):
                raise ValueError("vpack requires twice the source lane count")
            part = text(attrs["part"])
            if part not in ("LOWER", "HIGHER"):
                raise ValueError(f"invalid vpack part {part}")
            data = tuple(value & ((1 << bits) - 1) for value in args[0])
            zeros = (0,) * len(data)
            return (data + zeros if part == "LOWER" else zeros + data,)
        if op == "pto.vzunpack":
            lanes, _ = vector_shape(node.results[0].type)
            selector = args[1]
            if selector not in (0, 1):
                raise ValueError(f"invalid vzunpack selector {selector}")
            return (tuple(args[0][selector * lanes:(selector + 1) * lanes]),)
        if op == "pto.vci":
            lanes, _ = vector_shape(node.results[0].type)
            return (tuple(args[0] + lane for lane in range(lanes)),)
        if op == "pto.vdup":
            lanes, _ = vector_shape(node.results[0].type)
            return (tuple(args[0] for _ in range(lanes)),)
        if op in ("pto.vand", "pto.vor", "pto.vadd", "pto.vmul", "pto.vsub"):
            return (self.vector_binary(op, args),)
        if op == "pto.vsel":
            return (tuple(left if active else right
                          for left, right, active in zip(args[0], args[1],
                                                         args[2])),)
        if op == "pto.vcmps":
            mode = text(attrs["cmp_mode"])
            if mode == "eq":
                return (tuple(left == right for left, right in zip(args[0],
                                                                   args[1])),)
            if mode == "ne":
                return (tuple(left != right for left, right in zip(args[0],
                                                                   args[1])),)
            raise ValueError(f"unknown compare mode {mode}")
        if op.startswith("pto.pset_b"):
            return (prefix_mask(node.results[0].type, text(attrs["pattern"])),)
        if op.startswith("pto.plt_b"):
            lanes = mask_lanes(node.results[0].type)
            count = args[0]
            return (tuple(lane < count for lane in range(lanes)), args[0])
        if op == "pto.pand":
            return (tuple(all(row) for row in zip(*args)),)
        if op == "pto.por":
            return (tuple(any(row) for row in zip(*args)),)
        if op == "pto.pxor":
            return (tuple(sum(bool(value) for value in row) % 2 == 1
                          for row in zip(*args)),)
        if op == "pto.pnot":
            return (tuple((not left) and right for left, right in
                          zip(args[0], args[1])),)
        if op == "pto.pintlv":
            return join_halves(args[0], args[1])
        if op == "pto.punpack":
            half = len(args[0]) // 2
            return (tuple(args[0][:half] if text(attrs["part"]) == "LOWER"
                          else args[0][half:]),)
        if op == "pto.vintlv":
            return join_halves(args[0], args[1])
        if op == "pto.vdintlv":
            return split_halves(args[0] + args[1])
        if op == "pto.vsldb":
            lanes, _ = vector_shape(node.results[0].type)
            base, block_stride, _, mask = args
            block_elems = BLOCK_BYTES // (bits_of(self.rule) // 8)
            raw = block_stride & 0xFFFF
            tokens = [SENTINEL] * lanes
            for block in range(lanes // block_elems):
                low = block * block_elems
                if not any(mask[low:low + block_elems]):
                    continue
                start = base + raw * block * block_elems
                self.reads.update(range(start, start + block_elems))
                for lane in range(block_elems):
                    tokens[low + lane] = self.memory.read(start + lane)
            return (tuple(tokens),)
        if op == "pto.vlds":
            lanes, _ = vector_shape(node.results[0].type)
            base = args[0] + args[1]
            dist = text(attrs.get("dist", "NORM"))
            if dist.startswith("BRC"):
                return (self.read_range(base, 1) * lanes,)
            if dist.startswith("UNPK"):
                stride = 2 if dist.startswith("UNPK_B") else 4
                tokens = [SENTINEL] * lanes
                for lane in range(0, lanes, stride):
                    token = self.memory.read(base + lane // stride)
                    self.reads.add(base + lane // stride)
                    tokens[lane] = token
                return (tuple(tokens),)
            return (self.read_range(base, lanes),)
        if op == "pto.vldsx2":
            lanes, _ = vector_shape(node.results[0].type)
            base = args[0] + args[1]
            self.reads.update(range(base, base + 2 * lanes))
            low = tuple(self.memory.read(base + 2 * lane)
                        for lane in range(lanes))
            high = tuple(self.memory.read(base + 2 * lane + 1)
                         for lane in range(lanes))
            return (low, high)
        if op == "pto.vgather2_bc":
            offsets = args[1]
            mask = args[2]
            base = args[0]
            lanes, _ = vector_shape(node.results[0].type)
            tokens = []
            for lane in range(lanes):
                if lane < len(mask) and mask[lane]:
                    address = base + offsets[lane]
                    self.reads.add(address)
                    tokens.append(self.memory.read(address))
                else:
                    tokens.append(SENTINEL)
            return (tuple(tokens),)
        if op == "pto.vldas":
            return (args[0],)
        if op == "pto.vldus":
            lanes, _ = vector_shape(node.results[0].type)
            base, _, increment = args
            data = self.read_range(base, lanes)
            return (data, base, base + increment)
        if op == "pto.vsts":
            self.store_node(node, args, attrs)
            return ()
        if op == "pto.vstsx2":
            self.store_x2(args, attrs)
            return ()
        if op == "pto.init_align":
            return (0,)
        if op == "pto.vstus":
            _, count, data, base = args
            if count < 0 or count > len(data):
                raise ValueError(f"invalid vstus count {count}")
            for lane in range(count):
                self.store(base + lane, data[lane])
            return (base + count, base + count)
        if op == "pto.vstas":
            return ()
        raise ValueError(f"unmodeled physical op {op}")

    @staticmethod
    def binary_int(op, args):
        if op in ("pto.muli", "arith.muli"):
            return args[0] * args[1]
        if op in ("pto.addi", "arith.addi"):
            return args[0] + args[1]
        return args[0] - args[1]

    @staticmethod
    def vector_binary(op, args):
        if op == "pto.vand":
            return tuple(left & right for left, right in zip(args[0], args[1]))
        if op == "pto.vor":
            return tuple(left | right for left, right in zip(args[0], args[1]))
        if op == "pto.vadd":
            return tuple(left + right for left, right in zip(args[0], args[1]))
        if op == "pto.vsub":
            return tuple(left - right for left, right in zip(args[0], args[1]))
        return tuple(left * right for left, right in zip(args[0], args[1]))

    @staticmethod
    def bitcast(values, source_type, target_type):
        source_lanes, source_bits = vector_shape(source_type)
        target_lanes, target_bits = vector_shape(target_type)
        if len(values) != source_lanes:
            raise ValueError("vbitcast source lane count disagrees")
        if source_bits == target_bits:
            if target_lanes != source_lanes:
                raise ValueError("vbitcast changed lanes at equal width")
            return tuple(values)
        if target_bits < source_bits:
            ratio = source_bits // target_bits
            if target_lanes != source_lanes * ratio:
                raise ValueError("vbitcast narrow lane count disagrees")
            low_mask = (1 << source_bits) - 1
            part_mask = (1 << target_bits) - 1
            return tuple((value & low_mask) >> (part * target_bits) & part_mask
                         for value in values for part in range(ratio))
        ratio = target_bits // source_bits
        if target_lanes * ratio != source_lanes:
            raise ValueError("vbitcast wide lane count disagrees")
        part_mask = (1 << source_bits) - 1
        return tuple(
            sum((values[index + part] & part_mask) << (part * source_bits)
                for part in range(ratio))
            for index in range(0, source_lanes, ratio))

    def store_node(self, node, args, attrs):
        data, base, offset, mask = args
        dist = text(attrs.get("dist", ""))
        if dist.startswith("PK"):
            self.store_packed(data, base + offset, dist)
            return
        for lane, active in enumerate(mask):
            if active:
                self.store(base + offset + lane, data[lane])

    def store_packed(self, data, base, dist):
        stride = lane_stride(self.rule)
        if not dist:
            raise ValueError("packed store lacks a distribution")
        capacity = len(data) // stride
        part = self.vsts_index
        self.vsts_index += 1
        live = min(capacity, self.rule.count - part * capacity)
        for lane in range(live):
            self.store(base + lane, data[lane * stride])

    def store_x2(self, args, attrs):
        low, high, base, offset, _ = args
        dist = text(attrs.get("dist", ""))
        if not dist.startswith("INTLV"):
            raise ValueError(f"unexpected vstsx2 distribution {dist}")
        for lane in range(len(low)):
            self.store(base + offset + 2 * lane, low[lane])
            self.store(base + offset + 2 * lane + 1, high[lane])


def expected_reads(rule, family, offset):
    lanes = lanes_of(rule)
    block_elems = BLOCK_BYTES // (bits_of(rule) // 8)
    name = family.name
    if name == "scalar-load":
        return {offset}
    if name == "bounded-load":
        blocks = (rule.count * bits_of(rule) + 255) // 256
        return {offset + block * block_elems + lane
                for block in range(blocks) for lane in range(block_elems)}
    if name in ("aligned-block-load", "masked-load", "stream-load",
                "masked-unaligned-load", "lane-stride-stream-load"):
        parts = (rule.count + lanes - 1) // lanes
        return {offset + part * lanes + lane
                for part in range(parts) for lane in range(lanes)}
    if name == "lane-stride-load":
        capacity = lanes // lane_stride(rule)
        parts = (rule.count + capacity - 1) // capacity
        return {offset + part * capacity + lane
                for part in range(parts) for lane in range(capacity)}
    if name in ("x2-deinterleave-load", "x2-deinterleave-stream-load"):
        return {offset + lane for lane in range(2 * rule.count)}
    if name in ("d2-load", "d4-load"):
        return {offset + lane for lane in range(rule.count)}
    raise ValueError(f"no read model for {name}")


def expected_writes(rule, family, offset, masks):
    lanes = lanes_of(rule)
    stride = lane_stride(rule)
    name = family.name
    writes = {}
    if name == "dense-masked-store":
        # Active logical lanes write exactly offset+i; padding never writes.
        parts = (rule.count + lanes - 1) // lanes
        for part in range(parts):
            live = min(lanes, rule.count - part * lanes)
            for lane in range(live):
                if masks[part][lane]:
                    writes[offset + part * lanes + lane] = part * lanes + lane
        return writes
    if name in ("lane-stride-store", "lane-stride-stream-store"):
        capacity = lanes // stride
        parts = (rule.count + capacity - 1) // capacity
        for part in range(parts):
            live = min(capacity, rule.count - part * capacity)
            for lane in range(live):
                writes[offset + part * capacity + lane] = part * capacity + lane
        return writes
    if name in ("aligned-block-store", "stream-store"):
        parts = (rule.count + lanes - 1) // lanes
        for part in range(parts):
            live = min(lanes, rule.count - part * lanes)
            for lane in range(live):
                writes[offset + part * lanes + lane] = part * lanes + lane
        return writes
    if name == "d2-store":
        for lane in range(rule.count):
            writes[offset + lane] = lane
        return writes
    if name in ("x2-interleave-store", "x2-interleave-stream"):
        for lane in range(2 * rule.count):
            writes[offset + lane] = lane
        return writes
    raise ValueError(f"no write model for {name}")


def expected_outputs(rule, family, graph, offset, masks, values):
    lanes = lanes_of(rule)
    stride = lane_stride(rule)
    factor = deinterleave_factor(rule)
    name = family.name
    outputs = [values[value] for value in graph.outputs]
    expected = []
    if name == "scalar-load":
        expected.append(tuple(offset for _ in range(lanes)))
        return expected
    if name == "bounded-load":
        blocks = (rule.count * bits_of(rule) + 255) // 256
        block_elems = BLOCK_BYTES // (bits_of(rule) // 8)
        loaded = min(lanes, blocks * block_elems)
        expected.append(tuple(offset + lane if lane < loaded else SENTINEL
                              for lane in range(lanes)))
        return expected
    if name in ("aligned-block-load", "stream-load"):
        for part in range(len(outputs)):
            expected.append(tuple(offset + part * lanes + lane
                                  for lane in range(lanes)))
        return expected
    if name in ("masked-load", "masked-unaligned-load"):
        pass_index = len(graph.inputs) - len(outputs)
        for part in range(len(outputs)):
            passthru = values[graph.inputs[pass_index + part]]
            live = rule.count - part * lanes
            expected.append(tuple(
                offset + part * lanes + lane
                if lane < live and masks[part][lane] else passthru[lane]
                for lane in range(lanes)))
        return expected
    if name in ("lane-stride-load", "lane-stride-stream-load"):
        capacity = lanes // stride
        for part in range(len(outputs)):
            live = min(capacity, rule.count - part * capacity)
            expected.append(tuple(offset + part * capacity + lane // stride
                                  if lane % stride == 0 and lane // stride < live
                                  else SENTINEL for lane in range(lanes)))
        return expected
    if name in ("x2-deinterleave-load", "x2-deinterleave-stream-load"):
        groups = max(1, rule.count // lanes)
        for channel in (0, 1):
            for group in range(groups):
                expected.append(tuple(offset + (group * lanes + lane) * 2 + channel
                                      for lane in range(lanes)))
        return expected
    if name == "d2-load":
        groups = max(1, rule.count // (factor * lanes))
        for channel in (0, 1):
            for group in range(groups):
                expected.append(tuple(offset + (group * lanes + lane) * factor + channel
                                      for lane in range(lanes)))
        return expected
    if name == "d4-load":
        groups = max(1, rule.count // (factor * lanes))
        for channel in range(4):
            for group in range(groups):
                expected.append(tuple(offset + (group * lanes + lane) * factor + channel
                                      for lane in range(lanes)))
        return expected
    raise ValueError(f"no output model for {name}")


def check_recipe(rule, family, graph):
    ops = [node.op for node in graph.nodes]
    for required in family.recipe:
        if required not in ops:
            raise ValueError(f"{rule.pattern}: missing physical op {required}")
    if family.name == "scalar-load":
        loads = [node for node in graph.nodes if node.op == "pto.vlds"]
        if len(loads) != 1 or not text(dict(loads[0].attrs)["dist"]).startswith(
                "BRC"):
            raise ValueError(f"{rule.pattern}: scalar load is not one BRC vlds")
    if family.name == "bounded-load":
        if sum(op == "pto.vsldb" for op in ops) != 1:
            raise ValueError(f"{rule.pattern}: bounded load needs one vsldb")
    if family.name == "lane-stride-load":
        loads = [node for node in graph.nodes if node.op == "pto.vlds"]
        for node in loads:
            if not text(dict(node.attrs).get("dist", "")).startswith("UNPK"):
                raise ValueError(f"{rule.pattern}: lane-stride load is not UNPK")
    if family.name == "lane-stride-store":
        stores = [node for node in graph.nodes if node.op == "pto.vsts"]
        for node in stores:
            dist = text(dict(node.attrs).get("dist", ""))
            if not dist.startswith("PK"):
                raise ValueError(f"{rule.pattern}: lane-stride store is not PK")
    if family.name in ("d2-store", "x2-interleave-store"):
        stores = [node for node in graph.nodes if node.op == "pto.vstsx2"]
        for node in stores:
            dist = text(dict(node.attrs).get("dist", ""))
            if not dist.startswith("INTLV"):
                raise ValueError(f"{rule.pattern}: x2 store is not INTLV")
    if family.name in ("stream-store", "lane-stride-stream-store", "x2-interleave-stream"):
        if sum(op == "pto.vstas" for op in ops) != 1:
            raise ValueError(f"{rule.pattern}: stream store lacks one flush")


def check_outputs(rule, family, actual, expected):
    if len(actual) != len(expected):
        raise ValueError(f"{rule.pattern}: output arity mismatch")
    for part, (got, want) in enumerate(zip(actual, expected)):
        for lane in range(len(want)):
            if want[lane] == SENTINEL:
                continue
            if family.name in ("masked-load", "masked-unaligned-load"):
                if lane >= rule.count - part * lanes_of(rule):
                    continue
            if got[lane] != want[lane]:
                raise ValueError(
                    f"{rule.pattern} part={part} lane={lane}: token "
                    f"{got[lane]} != {want[lane]}")


def check_rule(rule, family, graph, schemas, phase=None):
    for variant in ("live", "all", "sparse", "pad"):
        masks = mask_variant(rule, variant)
        for offset in OFFSETS:
            inputs = make_inputs(rule, g.physical_source_groups(rule),
                                 offset, 0, masks)
            if phase is not None:
                inputs = tuple(tuple(payload(value, phase) for value in item)
                               if isinstance(item, tuple) else item
                               for item in inputs)
            run = Interpreter(rule, graph, inputs, phase).run()
            if family.name in ("scalar-load", "bounded-load",
                               "aligned-block-load", "stream-load",
                               "masked-load", "masked-unaligned-load",
                               "lane-stride-load", "lane-stride-stream-load",
                               "x2-deinterleave-load",
                               "x2-deinterleave-stream-load",
                               "d2-load", "d4-load"):
                wanted = expected_reads(rule, family, offset)
                if run.reads != wanted:
                    missing = sorted(wanted - run.reads)[:8]
                    extra = sorted(run.reads - wanted)[:8]
                    raise ValueError(
                        f"{rule.pattern} variant={variant} offset={offset}: "
                        f"reads differ, missing={missing} extra={extra}")
                outputs = [run.values[value] for value in graph.outputs]
                expected = expected_outputs(rule, family, graph, offset,
                                            masks, run.values)
                if phase is not None:
                    expected = [tuple(payload(value, phase)
                                      if value != SENTINEL else SENTINEL
                                      for value in part) for part in expected]
                check_outputs(rule, family, outputs, expected)
            else:
                requested = expected_writes(rule, family, offset, masks)
                if phase is not None:
                    requested = {address: payload(value, phase)
                                 for address, value in requested.items()}
                if run.writes != requested:
                    address = next(address for address in sorted(
                        set(run.writes) | set(requested))
                        if run.writes.get(address) != requested.get(address))
                    raise ValueError(
                        f"{rule.pattern} variant={variant} offset={offset}: "
                        f"write mismatch at {address}: "
                        f"got={run.writes.get(address)} "
                        f"want={requested.get(address)}")
            if variant == "all" and family.name in (
                    "dense-masked-store",):
                if any(address >= offset + rule.count for address in run.writes):
                    raise ValueError(f"{rule.pattern}: padding write escaped")
    check_recipe(rule, family, graph)


def physical_verify(tool, fragments):
    module = "module {\n" + "\n".join(fragments) + "\n}\n"
    result = subprocess.run(
        (str(tool), "-", "-verify-each", "-mlir-print-op-generic"),
        input=module, text=True, capture_output=True, timeout=1800,
        check=False)
    if result.returncode:
        raise ValueError("physical verifier failed:\n" + result.stderr[:8000])
    names = re.findall(r'sym_name = "fragment_([^"]+)"', result.stdout)
    if len(names) != len(fragments):
        raise ValueError(f"verified {len(names)} fragments != {len(fragments)}")


def build_selection(registry):
    selected = {}
    for rule in registry.rules:
        family = family_of(rule.pattern)
        if family is not None:
            selected.setdefault(family.name, []).append(rule)
    return selected


def verify_family_counts(selected):
    for family in FAMILIES:
        count = len(selected.get(family.name, ()))
        if count != family.expected:
            raise ValueError(
                f"{family.name}: registered residual domain {count} != "
                f"{family.expected}")
    total = sum(family.expected for family in FAMILIES)
    if total != 16464:
        raise ValueError(f"residual domain total {total} != 16464")
    return total


def verify_exact_partition(registry, selected):
    """Every registered residual rule must belong to exactly one family."""
    assigned = {}
    for family in FAMILIES:
        for rule in selected.get(family.name, ()):
            if rule.pattern in assigned:
                raise ValueError(
                    f"{rule.pattern}: assigned to both {assigned[rule.pattern]} "
                    f"and {family.name}")
            assigned[rule.pattern] = family.name
    rederived = {rule.pattern for rule in registry.rules
                 if family_of(rule.pattern) is not None}
    if frozenset(assigned) != rederived:
        raise ValueError("family selection lost or duplicated a registered rule")
    return frozenset(assigned)


def verify_address_contracts(selected):
    """Keep the retained masked-store destination alignment contract."""
    for rule in selected.get("dense-masked-store", ()):
        if layout_of(rule) != "contiguous":
            raise ValueError(
                f"{rule.pattern}: aligned masked store layout {layout_of(rule)}")
        contract = tuple((key, str(value))
                         for key, value in rule.operand_conditions)
        if contract != (("destination,offset", "aligned32"),):
            raise ValueError(
                f"{rule.pattern}: aligned masked store contract {contract}")


def verify_gate_refinement(selected_ids, selected):
    """Check the gate set and its per-width refinement of every family."""
    gate = derive_memory_residual_default_gate()
    if selected_ids != gate.default_ids:
        missing = sorted(gate.default_ids - selected_ids)[:8]
        extra = sorted(selected_ids - gate.default_ids)[:8]
        raise ValueError(f"residual gate disagrees with the registered family "
                         f"set, missing={missing} extra={extra}")

    gate_families = dict(gate.families)
    gate_owner = {}
    for gate_name, ids in gate.families:
        if not ids:
            raise ValueError(f"gate family {gate_name} is empty")
        for pattern in ids:
            if pattern in gate_owner:
                raise ValueError(
                    f"gate family {gate_name} reuses {pattern} from "
                    f"{gate_owner[pattern]}")
            gate_owner[pattern] = gate_name
    if frozenset(gate_owner) != gate.default_ids:
        raise ValueError("gate families do not partition gate.default_ids")
    for family in FAMILIES:
        family_ids = frozenset(rule.pattern
                               for rule in selected.get(family.name, ()))
        owners = [name for name, ids in gate.families
                  if ids <= family_ids]
        if not owners:
            raise ValueError(f"{family.name}: no gate family refines it")
        covered = frozenset().union(*(gate_families[name] for name in owners))
        if covered != family_ids:
            raise ValueError(
                f"{family.name}: gate refinement covers {len(covered)} of "
                f"{len(family_ids)} IDs")
        if sum(len(gate_families[name]) for name in owners) != len(family_ids):
            raise ValueError(f"{family.name}: gate refinement duplicates IDs")


def run_oracle(selected, schemas, tool, skip_physical):
    fragments = []
    cases = 0
    for family in FAMILIES:
        if not family.recipe:
            continue
        for rule in sorted(selected[family.name], key=lambda item: item.pattern):
            graph, _ = build_graph(rule, schemas)
            phases = ((0, 1) if family.name in (
                "lane-stride-stream-load", "lane-stride-stream-store") else (None,))
            for phase in phases:
                check_rule(rule, family, graph, schemas, phase)
                cases += 4 * len(OFFSETS)
            fragments.append(graph.mlir_function(rule.pattern))
    if not skip_physical:
        physical_verify(tool, fragments)
    return fragments, cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool", help="pto-test-opt executable")
    parser.add_argument("--skip-physical", action="store_true")
    args = parser.parse_args()
    resolved = shutil.which(args.tool) or args.tool
    tool = Path(resolved).resolve(strict=True)
    schemas = g.load_schemas(tool.parents[2] / "vmipat/PTOOps.json")
    registry = g.Registry(g.LEGAL_ELEMENT_COUNTS)
    ops = g.ODSOps(lambda: g.active_graph.get(), schemas)
    memory_basic.register(registry.pattern, g.VReg, g.Mask, g.Scalar, g.N, ops,
                          g.physical_type)

    selected = build_selection(registry)
    total = verify_family_counts(selected)
    selected_ids = verify_exact_partition(registry, selected)
    if any("scatter" in rule.pattern for rule in registry.rules
           if rule.op == "pto.vmi.masked_store"):
        raise ValueError("retired masked-store scatter family returned")
    verify_address_contracts(selected)
    verify_gate_refinement(selected_ids, selected)
    fragments, cases = run_oracle(selected, schemas, tool, args.skip_physical)
    print("RESIDUAL_MEMORY_ORACLE "
          f"families={len(FAMILIES)} rules={total} oracle_rules={len(fragments)} "
          f"cases={cases} physical={'skipped' if args.skip_physical else 'pass'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
