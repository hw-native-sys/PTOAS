# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent logical-lane and read-address oracle for dense group loads.

The dense placement formula is written here from the public dense lane-map
contract, not imported from the production data-window mapper.  The graph
interpreter models every physical node in the exact dense graph: scalar
arithmetic, broadcast scalar loads, mask construction, and lane select.  It
also models the direct block-load nodes (``addptr``/``divi``/``index_cast``/
``vsldb``) used by optimized candidates that share a dense signature.  It then
proves that every logical element is read exactly once and that every valid
destination lane carries the address of its own logical element.
"""

from dataclasses import dataclass
import re

from type_expansion import STORAGE_BITS


LEGAL_COUNTS = (1, 2, 4, 8, 64, 128, 256)
GROUP_LABEL_COUNTS = (1, 2, 4, 8)
STORAGE_ELEMENTS = (
    "f8E4M3", "f8E4M3FN", "f8E4M3FNUZ", "f8E4M3B11FNUZ",
    "f8E5M2", "f8E5M2FNUZ", "!pto.hif8", "!pto.f8E8M0",
    "!pto.f4E1M2x2", "!pto.f4E2M1x2", "i8", "si8", "ui8",
    "f16", "bf16", "!pto.hif8x2", "si16", "ui16", "i16",
    "f32", "tf32", "si32", "ui32", "i32", "!pto.bf16x2",
)
MEMREF_INCOMPATIBLE_ELEMENTS = ("!pto.hif8x2", "!pto.bf16x2")
DENSE_LAYOUTS = (
    "contiguous, lane_stride = 2",
    "contiguous, lane_stride = 4",
    "deinterleaved = 2",
    "deinterleaved = 2, lane_stride = 2",
    "deinterleaved = 2, lane_stride = 4",
    "deinterleaved = 4",
    "deinterleaved = 4, lane_stride = 2",
    "deinterleaved = 4, lane_stride = 4",
    "block_deinterleaved = 2",
    "block_deinterleaved = 4",
)

# The dense graph accepts every row stride, including zero and negative values.
# Optimized candidates that share a dense signature restrict the row stride to
# a positive multiple of eight.  Their overlap oracle therefore uses legal
# points from that reduced domain instead of requesting an unsupported one.
DENSE_STRIDES = ((0, 1), (4097, 0), (4097, -3), (31, 37))
NON_DENSE_STRIDES = ((0, 8), (4097, 16), (31, 24), (64, 8))


@dataclass(frozen=True)
class Placement:
    logical: int
    part: int
    lane: int


def operation_groups(count):
    """Every positive divisor accepted by verifyNumGroups."""
    return tuple(group for group in range(1, count + 1) if count % group == 0)


def expected_domain():
    """Missing dense signatures reconstructed from the public axes."""
    return {(count, element, layout, groups, memref)
            for count in LEGAL_COUNTS
            for element in STORAGE_ELEMENTS
            for layout in DENSE_LAYOUTS
            for groups in operation_groups(count)
            for memref in (False, True)
            if not memref or element not in MEMREF_INCOMPATIBLE_ELEMENTS}


def parse_dense_layout(layout):
    """Return (factor, block_elems, lane_stride) for one dense spelling."""
    fields = [field.strip() for field in layout.split(",")]
    head = fields[0]
    if head == "contiguous":
        kind, factor = "contiguous", 1
    else:
        match = re.fullmatch(r"(deinterleaved|block_deinterleaved) = ([24])", head)
        if not match:
            raise ValueError(f"unsupported dense layout: {layout}")
        kind, factor = match.group(1), int(match.group(2))
    stride = 1
    for field in fields[1:]:
        match = re.fullmatch(r"lane_stride = ([24])", field)
        if not match:
            raise ValueError(f"unsupported dense layout field: {field}")
        stride = int(match.group(1))
    if kind == "block_deinterleaved" and stride != 1:
        raise ValueError("block_deinterleaved has no lane stride")
    return factor, stride, kind


def dense_placements(count, element, layout):
    """Logical -> physical placement using only the public dense lane map.

    For each logical lane the dense map assigns a layout channel and an index
    inside that channel; the channel's physical chunks are flattened in
    channel-major order.  This intentionally does not call the production
    data-window mapper.
    """
    bits = STORAGE_BITS[element]
    lanes = 2048 // bits
    factor, stride, kind = parse_dense_layout(layout)
    block_elems = lanes // 8 if kind == "block_deinterleaved" else 1
    raw = []
    for logical in range(count):
        block = logical // block_elems
        in_block = logical % block_elems
        channel = block % factor
        index_in_part = (block // factor) * block_elems + in_block
        physical = index_in_part * stride
        raw.append((logical, channel, physical // lanes, physical % lanes))
    chunks = [0] * factor
    for _, channel, chunk, _ in raw:
        chunks[channel] = max(chunks[channel], chunk + 1)
    offsets = [0] * factor
    for channel in range(1, factor):
        offsets[channel] = offsets[channel - 1] + chunks[channel - 1]
    placements = tuple(Placement(logical, offsets[channel] + chunk, lane)
                       for logical, channel, chunk, lane in raw)
    if sorted(placement.logical for placement in placements) != list(range(count)):
        raise ValueError("dense placement drops or repeats a logical lane")
    if len({(placement.part, placement.lane) for placement in placements}) != count:
        raise ValueError("dense placement maps two logical lanes to one position")
    return placements, sum(chunks)


def _constant(node):
    literal = dict(node.attrs)["value"].text
    number, _ = literal.split(":", 1)
    return int(number.strip())


def _pset(node):
    attrs = dict(node.attrs)
    match = re.fullmatch(r"pto\.pset_b(8|16|32)", node.op)
    if not match:
        raise ValueError(f"unexpected predicate op {node.op}")
    width = int(match.group(1))
    size = 2048 // width
    token = attrs["pattern"]
    active = size if token == "PAT_ALL" else 0 if token == "PAT_ALLF" else int(token[6:])
    return (1 << active) - 1


def _trunc_div(numerator, denominator):
    """C signed division used by ``pto.divi`` for the candidate block stride."""
    if denominator == 0:
        raise ValueError("pto.divi by zero in candidate graph")
    quotient = abs(numerator) // abs(denominator)
    return -quotient if (numerator < 0) != (denominator < 0) else quotient


def _block_load_value(base, block_stride, repeat, lane, block_lanes):
    """One lane address of an all-active ``pto.vsldb`` block load.

    The direct block-deinterleaved candidates use ``repeat = 0``.  A non-zero
    repeat is not modeled here because no overlapping candidate emits it; the
    caller reports that as an oracle gap instead of guessing its semantics.
    """
    if repeat != 0:
        raise ValueError("pto.vsldb repeat stride is not modeled by the oracle")
    block, within = divmod(lane, block_lanes)
    return base + block * block_stride * block_lanes + within


def evaluate(rule, graph, outputs, offset, stride):
    """Interpret the graph and compare every valid lane with its read address."""
    element = rule.results[0].element
    bits = STORAGE_BITS[element]
    lanes = 2048 // bits
    groups = dict(rule.attributes)["num_groups"]
    group_size = rule.count // groups
    expected_address = {
        logical: offset + (logical // group_size) * stride + logical % group_size
        for logical in range(rule.count)
    }
    values = dict(zip(graph.inputs, (0, offset, stride)))
    reads = []
    for node in graph.nodes:
        args = [values[value] for value in node.operands]
        if node.op == "pto.constant":
            result = [_constant(node)]
        elif node.op == "pto.addi":
            result = [sum(args)]
        elif node.op == "pto.muli":
            result = [args[0] * args[1]]
        elif node.op == "pto.vlds":
            if dict(node.attrs)["dist"] != f"BRC_B{bits}":
                raise ValueError(f"{rule.pattern}: unexpected load distribution")
            reads.append(args[1])
            result = [[args[1]] * lanes]
        elif node.op == "pto.vsldb":
            base, block_stride, repeat, mask = args
            if mask != (1 << lanes) - 1:
                raise ValueError(
                    f"{rule.pattern}: partially active vsldb is not modeled")
            block_lanes = 32 * 8 // bits
            addresses = [_block_load_value(base, block_stride, repeat, lane,
                                           block_lanes)
                         for lane in range(lanes)]
            reads.extend(addresses)
            result = [addresses]
        elif node.op == "pto.addptr":
            result = [args[0] + args[1]]
        elif node.op == "pto.divi":
            result = [_trunc_div(args[0], args[1])]
        elif node.op == "pto.index_cast":
            result = [args[0]]
        elif node.op == "pto.vbitcast":
            result = args
        elif node.op.startswith("pto.pset_b"):
            result = [_pset(node)]
        elif node.op.startswith("pto.plt_b"):
            width = int(re.fullmatch(r"pto\.plt_b(8|16|32)", node.op).group(1))
            size = 2048 // width
            live = min(args[0], size)
            result = [(1 << live) - 1, max(0, args[0] - size)]
        elif node.op == "pto.pnot":
            result = [args[1] & ~args[0]]
        elif node.op == "pto.pand":
            result = [args[0] & args[1] & args[2]]
        elif node.op == "pto.vsel":
            truth, falsy, mask = args
            result = [[x if (mask >> lane) & 1 else y
                       for lane, (x, y) in enumerate(zip(truth, falsy))]]
        else:
            raise ValueError(f"{rule.pattern}: unmodeled physical node {node.op}")
        values.update(zip(node.results, result))

    if sorted(reads) != sorted(expected_address.values()):
        raise ValueError(f"{rule.pattern}: reads are not one per logical element")
    placements, parts = dense_placements(rule.count, element, rule.results[0].layout)
    if parts != len(outputs):
        raise ValueError(f"{rule.pattern}: physical output count disagrees with the oracle")
    for placement in placements:
        actual = values[outputs[placement.part]][placement.lane]
        if actual != expected_address[placement.logical]:
            raise ValueError(
                f"{rule.pattern}: logical lane {placement.logical} at part "
                f"{placement.part} lane {placement.lane} reads {actual}, "
                f"expected {expected_address[placement.logical]}")
    return len(placements)


def check_rule(rule, graph, outputs, *, strides=DENSE_STRIDES):
    """Check an actual candidate graph, not just the expected dense graph.

    Dense candidates are exercised with positive, zero and negative row
    strides.  An optimized non-dense candidate that shares a dense signature
    has a reduced row-stride domain, so callers pass ``NON_DENSE_STRIDES``.
    """
    checks = 0
    for offset, stride in strides:
        checks += evaluate(rule, graph, outputs, offset, stride)
    return checks


def coerce_arity(rule, outputs):
    """Return the same physical part count the oracle expects for the layout."""
    placements, parts = dense_placements(
        rule.count, rule.results[0].element, rule.results[0].layout)
    if len(outputs) != parts:
        raise ValueError(f"{rule.pattern}: graph arity {len(outputs)} != oracle {parts}")
    return outputs
