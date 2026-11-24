# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exhaustive indexed/compress family check: graphs, physical IR, semantics, oracle.

For every generated `indexed_memory` signature this script

* rebuilds the physical SSA graph and validates it against the ODS schemas;
* verifies all physical fragments with the externally built physical verifier
  (`pto-test-opt-zip-check` when present);
* interprets the graph byte-for-byte against an independent reference model of
  the VMI gather/scatter/expand_load/compress/compress_store semantics,
  including an exact memory-read trace, with invalid physical padding mask
  lanes deliberately active;
* models the implicit `SPR AR` / `SPR SQZN` state that `compress_store`
  depends on: `vstur` addresses at `base + AR`, `POST_UPDATE` advances `AR`,
  and the store byte count is the `SQZN` value established by the directly
  store-coupled `vsqz`.  Every rule is interpreted with a deliberately dirty
  initial `AR`; the graph's explicit `pto.sprclr "AR"` must make each
  independent sequence start at `AR = 0`;
* checks that every gather/expand-load graph declares the exact masked indexed
  read contract, so the registered runtime-indexed reads cannot silently fall
  back to an unbounded static envelope;
* emits LLVM for every physical recipe added by the family extension through
  the real `ptoas` CLI and requires the expected callees: packed `i32` view
  gather and full-width scatter, native scatter with
  `vzunpack`, multi-chunk vector-carry expand, cross-part `vselr` compress
  placement, chained multi-part `vsqz -> vstur` stores, and the `i32`/`i16`
  view expands for `!pto.bf16x2` and `!pto.hif8x2`.  Store squeezes must carry
  the direct-store `#st=1` hint (`i32 1`) and register squeezes the non-store
  hint (`i32 0`);
* proves the multi-chunk runtime expand-load rebase is load-bearing: the graph
  must keep one `vusqz`/gather per physical part, and rewiring the second
  gather to its local prefix only (the per-part reset bug) must fail the read
  oracle;
* proves multi-chunk register `compress` placement is load-bearing: one local
  squeeze per part, one `vusqz` count per earlier part, and one runtime
  `vselr` placement per (source part, destination chunk) pair, and the oracle
  must reject a dropped cumulative carry, a reversed placement direction, and
  a dropped validity mask;
* proves the multi-chunk `compress_store` chain is load-bearing: the oracle
  must reject a missing `SPR AR` reset, swapped source-part payloads, and a
  store whose value is not the direct `vsqz` producer (SQZN coupling);
* proves the 16-bit-to-32-bit scatter index conversion is a zero-extension:
  offsets above `0x7fff` must address the exact zero-extended elements, and a
  sign-extending `vsunpack` control must produce different addresses;
* offers `--legacy-defects` to compare a pre-takeover native binary with the
  historical rejection partitions.  The default and migration modes do not
  require old defects: once the indexed roots are in `DEFAULT_ROOTS` the
  unflagged lowering is itself generated, so those probes are diagnostic only.

The checker feeds active physical padding mask lanes on purpose: every
memory operation must bound itself to the live logical lanes, and the oracle
compares the exact read/write address multiset against the logical mask.

The canonical comparison used by the migration modes ignores scheduling and
duplicate constants, but not operation kind, attributes, SSA connectivity,
input types, or result types.

`--assigned` checks roots with supplied layouts. `--unassigned` strips the
layout annotations and checks distinct logical signatures. `--default` also
compares the layout-free physical DAG. All modes use default catalog-backed
assignment and lowering.
"""

import argparse
import copy
import dataclasses
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from contextvars import ContextVar
from pathlib import Path

# ruff: noqa: E402
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/vmipat-gen"))

from arity_contract import physical_parts_mask, physical_parts_vreg
from patterns import indexed_memory
from type_expansion import LEGAL_ELEMENT_COUNTS, STORAGE_BITS, physical_type
from vmipat_framework import (
    AttrLiteral, ContiguousMemRefSpec, Graph, IdentityMemRefSpec, Mask, MaskSpec, N,
    Node, ODSOps, Registry, Scalar, ScalarSpec, Value, VReg, VRegSpec, load_schemas,
)
from arity_contract import data_windows, mask_carrier, mask_windows
from vmipat_gen import validate_root, validate_unique_signatures
from matrix_shard import (  # noqa: E402
    add_shard_arguments, resolve_shard, write_record,
)
from check_vmipat_graph_composition import (  # noqa: E402
    build_rule_graph, composition_graph, ensure_candidates,
    query_bridge_rules, verify_bridge_insertion,
)


EXPECTED_RULES = 1330
EXPECTED_LAYOUT_RULES = 15052
EXPECTED_ROOTS = {
    "pto.vmi.gather": 224,
    "pto.vmi.scatter": 420,
    "pto.vmi.expand_load": 336,
    "pto.vmi.compress": 175,
    "pto.vmi.compress_store": 175,
}


COMPRESS_ROOTS = ("pto.vmi.compress", "pto.vmi.compress_store")
# `compress_store` lowers through implicit SPR state (`AR` and `SQZN`); the
# old native path omits the `sprclr` reset, so its canonical DAG is not an
# equivalent reference for any store signature.
STORE_ROOT = "pto.vmi.compress_store"
AMBIENT_AR = 37  # deliberately dirty, non-granule byte offset
LAYOUT_SUFFIX = re.compile(r", #pto\.vmi\.layout<[^>]*>")
VMI_TYPE = re.compile(r"!pto\.vmi\.(?:vreg|mask)<[^>]*>")


def resolve_tool(name):
    if "/" in name:
        path = Path(name).resolve()
        if path.is_file():
            return str(path)
    found = shutil.which(name)
    if found:
        return found
    fallback = shutil.which("pto-test-opt")
    if fallback:
        print(f"note: {name} is unavailable; physical verification uses pto-test-opt")
        return fallback
    raise ValueError(f"physical verifier is missing: {name}")


def run(tool, program, passes):
    result = subprocess.run(
        (tool, "-", *passes), input=program, text=True, capture_output=True,
        timeout=300, check=False)
    if result.returncode:
        raise ValueError(
            f"command failed: {tool} {' '.join(passes)}\n{result.stderr[:6000]}")
    return result.stdout


def parts(spec, count):
    if isinstance(spec, ScalarSpec):
        return (spec.type,)
    if isinstance(spec, VRegSpec):
        return physical_parts_vreg(count, spec.element, spec.layout, STORAGE_BITS)
    return physical_parts_mask(count, spec.granularity, spec.layout)


def make_graph(rule, schemas, active):
    sources = tuple(parts(spec, rule.count) for spec in rule.sources)
    results = tuple(parts(spec, rule.count) for spec in rule.results)
    graph = Graph(schemas, tuple(part for group in sources for part in group))
    token = active.set(graph)
    try:
        outputs = rule.emit(graph.inputs, sources)
    finally:
        active.reset(token)
    graph.finish(outputs, tuple(part for group in results for part in group))
    validate_root(rule, schemas, graph)
    graph.cost()
    return graph


def verification_fragment(graph, pattern):
    """Render one fragment so the physical verifier sees its real context.

    `pto.sprclr` is part of the vecscope control sequence
    (`VPTO.cpp:verifyNestedInVecScope`), and real kernels lower a
    `compress_store` inside `pto.vecscope`.  Only fragments that carry the
    reset are wrapped; every other fragment stays a plain function body.
    """
    text = graph.mlir_function(pattern)
    if not any(node.op == "pto.sprclr" for node in graph.nodes):
        return text
    lines = text.splitlines()
    return "\n".join(
        [lines[0], "    pto.vecscope {", *lines[1:-2], "    }", *lines[-2:]]) + "\n"


def physical_part_count(rule):
    """Number of physical chunks in the root's data operand/result."""
    element = (rule.results[0].element if rule.results
               else rule.sources[0].element)
    lanes = 2048 // STORAGE_BITS[element]
    return (rule.count + lanes - 1) // lanes


def check_state_setup(rule, graph):
    """Assert the explicit reset / store-coupling shape of the graph."""
    reset_positions = [index for index, node in enumerate(graph.nodes)
                       if node.op == "pto.sprclr"]
    store_positions = [index for index, node in enumerate(graph.nodes)
                       if node.op == "pto.vstur"]
    if rule.op == "pto.vmi.compress_store":
        if len(reset_positions) != 1:
            raise ValueError(f"{rule.pattern}: expected one pto.sprclr")
        if not store_positions or reset_positions[0] > store_positions[0]:
            raise ValueError(f"{rule.pattern}: pto.sprclr follows the first pto.vstur")
        reset = graph.nodes[reset_positions[0]]
        if dict(reset.attrs).get("spr") != "AR":
            raise ValueError(f"{rule.pattern}: sprclr target is not AR")
        if reset.role != "memorySetup":
            raise ValueError(
                f"{rule.pattern}: sprclr role is {reset.role}, expected memorySetup")
        parts_count = physical_part_count(rule)
        squeezes = [node for node in graph.nodes if node.op == "pto.vsqz"]
        stores = [graph.nodes[position] for position in store_positions]
        if len(squeezes) != parts_count or len(stores) != parts_count:
            raise ValueError(
                f"{rule.pattern}: expected {parts_count} squeeze/store pairs, "
                f"got {len(squeezes)}/{len(stores)}")
        for part, store in enumerate(stores):
            # A view between squeeze and store would drop the VSQZ #st=1 hint.
            if store.operands[1] != squeezes[part].results[0]:
                raise ValueError(
                    f"{rule.pattern}: vstur part {part} value is not its direct "
                    f"vsqz result")
        stars = [index for index, node in enumerate(graph.nodes)
                 if node.op == "pto.vstar"]
        if len(stars) != 1 or stars[0] < store_positions[-1]:
            raise ValueError(
                f"{rule.pattern}: expected one final pto.vstar after the stores")
        cost = graph.cost()
        if cost["memorySetup"] != 2 or cost["memoryWrite"] != parts_count + 1:
            raise ValueError(
                f"{rule.pattern}: sprclr must stay in the memorySetup cost "
                f"bucket and each store adds one write: {cost}")
    elif reset_positions:
        raise ValueError(f"{rule.pattern}: unexpected pto.sprclr in {rule.op}")


def logical_port_type(spec, count):
    """Concrete logical port type, including a real identity memref source.

    The generator's ``IdentityMemRefSpec`` names the physical pointer the
    adapter materializes.  A lowering fixture must instead carry a ranked
    memref whose element type and PTO memory space match that pointer; the
    matcher requires an identity layout.  A rank-1 contiguous shape is
    sufficient for these flat streams.  A non-identity subview result (for
    example a non-zero offset or stride) is not an identity layout and is
    deliberately outside this fixture domain. ContiguousMemRefSpec also uses
    this identity fixture; nonzero view offsets require separate address tests.
    """
    if not isinstance(spec, (IdentityMemRefSpec, ContiguousMemRefSpec)):
        return spec.type_name(count)
    inner = spec.type.removeprefix("!pto.ptr<").removesuffix(">")
    element, space = inner.rsplit(", ", 1)
    space = {"ub": "vec"}.get(space, space)
    return f"memref<8192x{element}, #pto.address_space<{space}>>"


def logical_function(rule, name, selected=None):
    types = [logical_port_type(spec, rule.count) for spec in rule.sources]
    result_types = [spec.type_name(rule.count) for spec in rule.results]
    arguments = ", ".join(f"%arg{i}: {ty}" for i, ty in enumerate(types))
    result_text = ", ".join(result_types)
    signature = f"-> {result_text}" if result_types else ""
    if rule.op == "pto.vmi.gather":
        body = (f"  %r = pto.vmi.gather %arg0[%arg1], %arg2, %arg3 : "
                f"{', '.join(types)} -> {result_text}")
        ret = f"  return %r : {result_text}"
    elif rule.op == "pto.vmi.expand_load":
        op_types = [types[0], types[2], types[3]]
        body = (f"  %r = pto.vmi.expand_load %arg0[%arg1], %arg2, %arg3 : "
                f"{', '.join(op_types)} -> {result_text}")
        ret = f"  return %r : {result_text}"
    elif rule.op == "pto.vmi.compress":
        body = (f"  %r = pto.vmi.compress %arg0, %arg1 : "
                f"{', '.join(types)} -> {result_text}")
        ret = f"  return %r : {result_text}"
    elif rule.op == "pto.vmi.scatter":
        body = (f"  pto.vmi.scatter %arg0, %arg1[%arg2], %arg3 : "
                f"{', '.join(types)}")
        ret = "  return"
    elif rule.op == "pto.vmi.compress_store":
        op_types = [types[0], types[1], types[3]]
        store = (f"    pto.vmi.compress_store %arg0, %arg1[%arg2], %arg3 : "
                 f"{', '.join(op_types)}")
        # `compress_store` carries an explicit SPR-AR reset, and `pto.sprclr`
        # is only valid inside a vecscope.  Real kernels place the VMI store
        # in `pto.vecscope`, so the generated lowering must be checked there.
        body = f"  pto.vecscope {{\n{store}\n  }}"
        ret = "  return"
    else:
        raise ValueError(f"unexpected root {rule.op}")
    if selected is not None:
        if '"' in selected:
            raise ValueError("selected ID cannot contain a quote")
        body = body.replace(
            " : ", f' {{pto.vmipat.selected = "{selected}"}} : ', 1)
    return (f"  func.func @{name}({arguments}) {signature} {{\n"
            f"{body}\n{ret}\n  }}\n")


class PhysicalPointer:
    def __init__(self, identity, base, element_width):
        self.identity = identity
        self.base = base
        self.element_width = element_width


class PhysicalVector:
    def __init__(self, data, element, active=None):
        self.data = bytearray(data)
        self.element = element
        self.width = STORAGE_BITS[element] // 8
        self.active = active

    @property
    def lanes(self):
        return 256 // self.width


class PhysicalMask:
    def __init__(self, lanes):
        self.lanes = list(lanes)


class AlignState:
    def __init__(self, base, active_bytes):
        self.base = base
        self.active_bytes = active_bytes


def vreg_layout(vreg_type):
    match = re.fullmatch(r"!pto\.vreg<(\d+)x(.+)>", vreg_type)
    if not match:
        raise ValueError(f"bad physical vreg {vreg_type}")
    return int(match.group(1)), match.group(2)



def encode(value, width):
    return list(int(value).to_bytes(width, "little"))


def memory_image(identity):
    return bytearray(((i * 37 + 11) & 0xFF) for i in range(8192))


def logical_position(spec, count, logical):
    """Physical (part, lane) of one logical lane under the assigned layout."""
    if isinstance(spec, VRegSpec):
        windows = data_windows(count, STORAGE_BITS[spec.element], spec.layout)
    elif isinstance(spec, MaskSpec):
        windows = mask_windows(count, spec.granularity, spec.layout)
    else:
        raise ValueError("logical position needs a vector or mask")
    for part, window in enumerate(windows):
        for lane_logical, lane in window:
            if lane_logical == logical:
                return part, lane
    raise ValueError(f"logical lane {logical} is missing from {spec.layout}")


def input_specs(rule):
    """Return flattened graph inputs plus the independent reference inputs.

    Logical lanes are placed with the same layout contract the lowering uses:
    ``data_windows`` for values and ``mask_windows`` for predicates.  Padding
    bytes/bits are deliberately dirty, so a graph that touches them fails the
    read/write trace or the output comparison.
    """
    count = rule.count
    inputs = []
    reference = {}
    pointer_identities = []
    index_position = {"pto.vmi.gather": 1, "pto.vmi.scatter": 2}.get(rule.op)
    for position, spec in enumerate(rule.sources):
        if isinstance(spec, ScalarSpec) and spec.type == "index":
            inputs.append(5)
            reference["offset"] = 5
            continue
        if isinstance(spec, ScalarSpec):
            element = spec.type.removeprefix("!pto.ptr<").split(",")[0]
            identity = f"{rule.pattern}:p{len(pointer_identities)}"
            pointer_identities.append(identity)
            inputs.append(PhysicalPointer(
                identity, 0, STORAGE_BITS[element] // 8))
            continue
        if isinstance(spec, MaskSpec):
            active = [(lane * 5 + 1) % 7 != 1 for lane in range(count)]
            if not any(active):
                active[0] = True
            reference["mask"] = active
            parts = physical_parts_mask(count, spec.granularity, spec.layout)
            carrier_bits = mask_carrier(spec.granularity, spec.layout).bits
            capacity = 2048 // carrier_bits
            buffers = [[True] * capacity for _ in parts]
            for logical in range(count):
                part, lane = logical_position(spec, count, logical)
                buffers[part][lane] = active[logical]
            inputs.extend(PhysicalMask(buffer) for buffer in buffers)
            continue
        width = STORAGE_BITS[spec.element] // 8
        if position == index_position:
            values = [(lane * 3) % count for lane in range(count)]
            lane_data = [bytes(encode(value, width)) for value in values]
            reference["indices"] = values
        elif (rule.op in ("pto.vmi.scatter", "pto.vmi.compress",
                          "pto.vmi.compress_store") and position == 0):
            lane_data = [bytes([((lane * 13 + lane_byte * 7 + 17) & 0xFF)
                                for lane_byte in range(width)])
                         for lane in range(count)]
            reference["value"] = lane_data
        else:
            lane_data = [bytes([((lane * 11 + lane_byte * 5 + 3) & 0xFF)
                                for lane_byte in range(width)])
                         for lane in range(count)]
            reference["passthru"] = lane_data
        parts = physical_parts_vreg(count, spec.element, spec.layout,
                                    STORAGE_BITS)
        buffers = [bytearray(((index * 29 + 7) & 0xFF) for index in range(256))
                   for _ in parts]
        for logical in range(count):
            part, lane = logical_position(spec, count, logical)
            buffers[part][lane * width:(lane + 1) * width] = lane_data[logical]
        inputs.extend(PhysicalVector(bytes(buffer), spec.element)
                      for buffer in buffers)
    return inputs, reference, pointer_identities


def interpret(graph, inputs, memories, ambient_ar=0):
    """Interpret a physical graph, including the implicit SPR AR/SQZN state.

    `pto.vstur` addresses at `base_bytes + SPR AR` and, for `POST_UPDATE`,
    advances `AR` by the `SQZN` byte count established by its directly
    store-coupled `vsqz` producer (`03-vector-load-store.md:703-728`,
    `determineVsqzStoreHint`).  The caller seeds `ambient_ar`; an independent
    sequence must clear it with `pto.sprclr` before its first dependent
    `vstur`.  The model stores the whole SQZN payload at `vstur` and treats
    `vstar` as an observationally empty final flush, which is exact for the
    resulting memory image when `AR = 0` and no operation observes the
    in-flight tail.
    """
    values = dict(zip(graph.inputs, inputs))
    state = {
        "ar": ambient_ar,
        "sqzn": None,
        "sqzn_owner": None,
        "stores": [],
        "traces": [],
        "reads": [],
        "writes": [],
    }

    def typed_vector(result_type, data, active=None):
        _, element = vreg_layout(result_type)
        return PhysicalVector(data, element, active)

    def attribute(node, name):
        value = dict(node.attrs)[name]
        return value.text if hasattr(value, "text") else value

    for node in graph.nodes:
        operands = [values[value] for value in node.operands]
        attrs = dict(node.attrs)
        result_type = node.results[0].type if node.results else None
        if node.op == "pto.constant":
            text = attrs["value"]
            text = text.text if hasattr(text, "text") else text
            values[node.results[0]] = int(text.split(":")[0].strip())
        elif node.op == "pto.addptr":
            pointer = operands[0]
            values[node.results[0]] = PhysicalPointer(
                pointer.identity, pointer.base + operands[1],
                pointer.element_width)
        elif node.op == "pto.castptr":
            pointer = operands[0]
            if not isinstance(pointer, PhysicalPointer):
                raise ValueError("castptr is only modeled for pointer inputs")
            match = re.fullmatch(r"!pto\.ptr<([^,]+), [^>]+>", result_type)
            if not match or match.group(1) not in STORAGE_BITS:
                raise ValueError(f"castptr result element is not modeled: {result_type}")
            values[node.results[0]] = PhysicalPointer(
                pointer.identity, pointer.base,
                STORAGE_BITS[match.group(1)] // 8)
        elif node.op == "pto.vbitcast":
            source = operands[0]
            values[node.results[0]] = typed_vector(
                result_type, source.data, source.active)
        elif node.op in ("pto.vintlv", "pto.vdintlv"):
            # Carrier-level lane interleave/deinterleave.  The ensure-layout
            # family uses the same physical contract as the standalone
            # ensure-layout oracle; both operands and both results carry the
            # same lane width.
            left, right = operands
            if left.width != right.width:
                raise ValueError(
                    f"{node.op}: operand lane width differs: "
                    f"{left.width} vs {right.width}")
            if len(node.results) != 2:
                raise ValueError(f"{node.op}: expected two results")
            low = typed_vector(node.results[0].type, b"\0" * 256)
            high = typed_vector(node.results[1].type, b"\0" * 256)
            if low.width != left.width or high.width != left.width:
                raise ValueError(f"{node.op}: result lane width differs")
            lanes = [[left.data[index * left.width:(index + 1) * left.width]
                      for index in range(left.lanes)],
                     [right.data[index * right.width:(index + 1) * right.width]
                      for index in range(right.lanes)]]
            if node.op == "pto.vintlv":
                stream = [lane for pair in zip(*lanes) for lane in pair]
            else:
                stream = lanes[0] + lanes[1]
                stream = stream[::2] + stream[1::2]
            for lane, data in enumerate(stream[:low.lanes]):
                low.data[lane * low.width:(lane + 1) * low.width] = data
            for lane, data in enumerate(stream[low.lanes:low.lanes + high.lanes]):
                high.data[lane * high.width:(lane + 1) * high.width] = data
            values[node.results[0]] = low
            values[node.results[1]] = high
        elif node.op == "pto.vpack":
            # Narrowing pack, truncating to the low target bytes.  LOWER writes
            # result lanes [0, N), HIGHER writes [N, 2N); the other half stays
            # zero.  This is the checked-in vpack-higher hardware contract.
            source = operands[0]
            target = typed_vector(result_type, b"\0" * 256)
            part = attrs["part"]
            part = part.text if hasattr(part, "text") else part
            if source.width != 2 * target.width or source.lanes != target.lanes // 2:
                raise ValueError(
                    f"{node.op}: expected a 2:1 width/lane ratio, got "
                    f"{source.width}/{target.width} and "
                    f"{source.lanes}/{target.lanes}")
            base = 0 if part == "LOWER" else source.lanes
            for lane in range(source.lanes):
                target.data[(base + lane) * target.width:
                            (base + lane + 1) * target.width] = (
                    source.data[lane * source.width:
                                lane * source.width + target.width])
            values[node.results[0]] = target
        elif node.op == "pto.vor":
            # Lane-wise bitwise OR; inactive lanes stay zero.  The generated
            # byte expand always uses a PAT_ALL b8 mask, so the merge is exact
            # for the zero-filled unused halves of the two vpack results.
            left, right, active = operands
            target = typed_vector(result_type, b"\0" * 256)
            for lane in range(target.lanes):
                if lane < len(active.lanes) and active.lanes[lane]:
                    for byte in range(target.width):
                        index = lane * target.width + byte
                        target.data[index] = left.data[index] | right.data[index]
            values[node.results[0]] = target
        elif node.op in ("pto.vzunpack", "pto.vsunpack"):
            source, part = operands
            target = typed_vector(result_type, b"\0" * 256)
            source_bits = 8 * source.width
            for lane in range(target.lanes):
                begin = (part * target.lanes + lane) * source.width
                raw = int.from_bytes(source.data[begin:begin + source.width],
                                     "little")
                if node.op == "pto.vsunpack" and raw >= (1 << (source_bits - 1)):
                    raw -= 1 << source_bits
                modulus = 1 << (8 * target.width)
                target.data[lane * target.width:(lane + 1) * target.width] = bytes(
                    encode(raw % modulus, target.width))
            values[node.results[0]] = target
        elif node.op == "pto.punpack":
            # Widening unpack at lane level: a b8 mask has 256 one-bit lanes
            # and a b16 mask has 128 two-bit lanes, so each output lane absorbs
            # one input lane.  The selected half is contiguous: LOWER maps input
            # lanes [0, N), HIGHER maps input lanes [N, 2N).
            source, = operands
            part = attrs["part"]
            part = part.text if hasattr(part, "text") else part
            result_lanes = 2048 // int(
                result_type.removeprefix("!pto.mask<b").removesuffix(">"))
            if len(source.lanes) != 2 * result_lanes:
                raise ValueError(
                    f"{node.op}: expected a 2:1 lane ratio, got "
                    f"{len(source.lanes)} -> {result_lanes}")
            offset = 0 if part == "LOWER" else result_lanes
            values[node.results[0]] = PhysicalMask(
                source.lanes[offset:offset + result_lanes])
        elif node.op.startswith("pto.plt_b"):
            bits = int(node.op.removeprefix("pto.plt_b"))
            active = operands[0]
            values[node.results[0]] = PhysicalMask(
                [lane < active for lane in range(2048 // bits)])
        elif node.op.startswith("pto.pset_b"):
            bits = int(node.op.removeprefix("pto.pset_b"))
            token = attrs["pattern"]
            token = token.text if hasattr(token, "text") else token
            values[node.results[0]] = PhysicalMask(
                [token == "PAT_ALL"] * (2048 // bits))
        elif node.op == "pto.pand":
            left, right = operands[0], operands[1]
            values[node.results[0]] = PhysicalMask(
                [a and b for a, b in zip(left.lanes, right.lanes)])
        elif node.op == "pto.vdup":
            source, mask = operands
            target = typed_vector(result_type, b"\0" * 256)
            if isinstance(source, PhysicalVector):
                position = attrs.get("position")
                position = position.text if hasattr(position, "text") else position
                lane = 0 if position in (None, "LOWEST") else source.lanes - 1
                value = source.data[lane * source.width:(lane + 1) * source.width]
            else:
                value = bytes(encode(source, target.width))
            for lane in range(target.lanes):
                if mask.lanes[lane]:
                    target.data[lane * target.width:(lane + 1) * target.width] = value
            values[node.results[0]] = target
        elif node.op == "pto.vadd":
            left, right, mask = operands
            target = typed_vector(result_type, b"\0" * 256)
            modulus = 1 << (8 * target.width)
            for lane in range(target.lanes):
                if not mask.lanes[lane]:
                    continue
                lhs = int.from_bytes(
                    left.data[lane * left.width:(lane + 1) * left.width], "little")
                rhs = int.from_bytes(
                    right.data[lane * right.width:(lane + 1) * right.width], "little")
                result = (lhs + rhs) % modulus
                target.data[lane * target.width:(lane + 1) * target.width] = bytes(
                    encode(result, target.width))
            values[node.results[0]] = target
        elif node.op == "pto.vsub":
            left, right, mask = operands
            target = typed_vector(result_type, b"\0" * 256)
            modulus = 1 << (8 * target.width)
            for lane in range(target.lanes):
                if not mask.lanes[lane]:
                    continue
                lhs = int.from_bytes(
                    left.data[lane * left.width:(lane + 1) * left.width], "little")
                rhs = int.from_bytes(
                    right.data[lane * right.width:(lane + 1) * right.width], "little")
                result = (lhs - rhs) % modulus
                target.data[lane * target.width:(lane + 1) * target.width] = bytes(
                    encode(result, target.width))
            values[node.results[0]] = target
        elif node.op == "pto.vci":
            base = operands[0]
            if not isinstance(base, int):
                raise ValueError("vci base must be a scalar integer in the oracle")
            order = attribute(node, "order") if "order" in attrs else "ASC"
            target = typed_vector(result_type, b"\0" * 256)
            modulus = 1 << (8 * target.width)
            for lane in range(target.lanes):
                value = base - lane if order == "DESC" else base + lane
                target.data[lane * target.width:(lane + 1) * target.width] = bytes(
                    encode(value % modulus, target.width))
            values[node.results[0]] = target
        elif node.op == "pto.vcmps":
            source, scalar, mask = operands
            if not isinstance(scalar, int):
                raise ValueError("vcmps scalar must be an integer in the oracle")
            mode = attribute(node, "cmp_mode")
            compare = {
                "eq": lambda lhs, rhs: lhs == rhs,
                "ne": lambda lhs, rhs: lhs != rhs,
                "lt": lambda lhs, rhs: lhs < rhs,
                "le": lambda lhs, rhs: lhs <= rhs,
                "gt": lambda lhs, rhs: lhs > rhs,
                "ge": lambda lhs, rhs: lhs >= rhs,
            }.get(mode)
            if compare is None:
                raise ValueError(f"unsupported vcmps mode {mode}")
            target = PhysicalMask([False] * source.lanes)
            for lane in range(source.lanes):
                if lane < len(mask.lanes) and not mask.lanes[lane]:
                    continue
                raw = int.from_bytes(
                    source.data[lane * source.width:(lane + 1) * source.width],
                    "little")
                bits = 8 * source.width
                if not source.element.startswith("ui") and raw >= 1 << (bits - 1):
                    raw -= 1 << bits
                target.lanes[lane] = compare(raw, scalar)
            values[node.results[0]] = target
        elif node.op == "pto.vselr":
            source, indices = operands
            target = typed_vector(result_type, b"\0" * 256)
            for lane in range(target.lanes):
                position = int.from_bytes(
                    indices.data[lane * indices.width:
                                 (lane + 1) * indices.width], "little")
                bits = 8 * indices.width
                if not indices.element.startswith("ui") and position >= 1 << (bits - 1):
                    position -= 1 << bits
                if not 0 <= position < source.lanes:
                    raise ValueError(
                        f"vselr lane {lane} selects out-of-range index {position}")
                target.data[lane * target.width:(lane + 1) * target.width] = (
                    source.data[position * source.width:
                                (position + 1) * source.width])
            values[node.results[0]] = target
        elif node.op == "pto.vusqz":
            mask = operands[1]
            target = typed_vector(result_type, b"\0" * 256)
            prefix = 0
            for lane in range(target.lanes):
                target.data[lane * target.width:(lane + 1) * target.width] = bytes(
                    encode(prefix, target.width))
                if lane < len(mask.lanes) and mask.lanes[lane]:
                    prefix += 1
            values[node.results[0]] = target
        elif node.op in ("pto.vgather2", "pto.vgather2_bc"):
            pointer, offsets, mask = operands[0], operands[1], operands[2]
            target = typed_vector(result_type, b"\0" * 256)
            memory = memories[pointer.identity]
            for lane in range(target.lanes):
                if lane < len(mask.lanes) and mask.lanes[lane]:
                    offset = int.from_bytes(
                        offsets.data[lane * offsets.width:(lane + 1) * offsets.width],
                        "little")
                    address = (pointer.base + offset) * pointer.element_width
                    state["reads"].append(
                        (pointer.identity, address, pointer.element_width))
                    element = bytes(memory[address:address + pointer.element_width])
                    if pointer.element_width == 1 and target.width == 2:
                        element += b"\0"
                    target.data[lane * target.width:(lane + 1) * target.width] = element
            values[node.results[0]] = target
        elif node.op == "pto.trunci":
            source = operands[0]
            if not isinstance(source, int):
                raise ValueError("scalar trunci expects an integer")
            bits = int(result_type.removeprefix("i"))
            values[node.results[0]] = source % (1 << bits)
        elif node.op in ("pto.vshrs", "pto.vshls"):
            source, amount, mask = operands
            if not isinstance(amount, int):
                raise ValueError("shift amount must be a scalar integer")
            target = typed_vector(result_type, b"\0" * 256)
            modulus = 1 << (8 * target.width)
            for lane in range(target.lanes):
                if not mask.lanes[lane]:
                    continue
                raw = int.from_bytes(
                    source.data[lane * source.width:(lane + 1) * source.width],
                    "little")
                if node.op == "pto.vshrs":
                    raw >>= amount
                else:
                    raw = (raw << amount) % modulus
                target.data[lane * target.width:(lane + 1) * target.width] = bytes(
                    encode(raw % modulus, target.width))
            values[node.results[0]] = target
        elif node.op in ("pto.divi", "pto.remi", "pto.muli"):
            left, right = operands
            if not isinstance(left, int) or not isinstance(right, int):
                raise ValueError(f"{node.op}: expected scalar integer operands")
            token = attrs.get("signedness")
            token = token.text if hasattr(token, "text") else token
            unsigned = token in ("unsigned", "u", "ui")
            if node.op == "pto.muli":
                result = left * right
            else:
                if right == 0:
                    raise ValueError(f"{node.op}: zero divisor")
                if unsigned:
                    left, right = left & 0xFFFFFFFFFFFFFFFF, right & 0xFFFFFFFFFFFFFFFF
                quotient = abs(left) // abs(right)
                if (left < 0) != (right < 0):
                    quotient = -quotient
                result = (quotient if node.op == "pto.divi"
                          else left - quotient * right)
            bits = int(result_type.removeprefix("i")) if result_type.startswith("i") else 64
            values[node.results[0]] = result % (1 << bits)
        elif node.op == "pto.vand":
            left, right, mask = operands
            target = typed_vector(result_type, b"\0" * 256)
            for lane in range(target.lanes):
                if not mask.lanes[lane]:
                    continue
                lhs = int.from_bytes(
                    left.data[lane * left.width:(lane + 1) * left.width], "little")
                rhs = int.from_bytes(
                    right.data[lane * right.width:(lane + 1) * right.width], "little")
                target.data[lane * target.width:(lane + 1) * target.width] = bytes(
                    encode(lhs & rhs, target.width))
            values[node.results[0]] = target
        elif node.op == "pto.por":
            left, right, mask = operands
            values[node.results[0]] = PhysicalMask(
                [a or b for a, b in zip(left.lanes, right.lanes)])
        elif node.op == "pto.pbitcast":
            source = operands[0]
            capacity = 2048 // int(
                result_type.removeprefix("!pto.mask<b").removesuffix(">"))
            source_capacity = len(source.lanes)
            # Reinterpret physical predicate bits, not logical lane numbers.
            # Refined lanes not represented by the coarse view are adversarial
            # true padding; the graph must explicitly mask them before reads.
            lanes = [True] * capacity
            for lane in range(capacity):
                position = lane * source_capacity
                if position % capacity == 0:
                    lanes[lane] = source.lanes[position // capacity]
            values[node.results[0]] = PhysicalMask(lanes)
        elif node.op == "pto.ppack":
            source = operands[0]
            part = attrs["part"]
            part = part.text if hasattr(part, "text") else part
            capacity = len(source.lanes)
            result_capacity = 2 * capacity
            values[node.results[0]] = PhysicalMask([False] * result_capacity)
            begin = 0 if part == "LOWER" else capacity
            values[node.results[0]].lanes[begin:begin + capacity] = source.lanes
        elif node.op in ("pto.pdintlv_b8", "pto.pdintlv_b16", "pto.pdintlv_b32"):
            low_source, high_source = operands
            capacity = len(low_source.lanes)
            half = capacity // 2
            low = [False] * capacity
            high = [False] * capacity
            for lane in range(half):
                if 2 * lane < len(low_source.lanes):
                    low[lane] = low_source.lanes[2 * lane]
                    high[lane] = low_source.lanes[2 * lane + 1]
                if 2 * lane < len(high_source.lanes):
                    low[half + lane] = high_source.lanes[2 * lane]
                    high[half + lane] = high_source.lanes[2 * lane + 1]
            values[node.results[0]] = PhysicalMask(low)
            values[node.results[1]] = PhysicalMask(high)
        elif node.op in ("pto.pintlv_b8", "pto.pintlv_b16", "pto.pintlv_b32"):
            low_source, high_source = operands
            capacity = len(low_source.lanes)
            half = capacity // 2
            low = [False] * capacity
            high = [False] * capacity
            for lane in range(half):
                low[2 * lane] = low_source.lanes[lane]
                low[2 * lane + 1] = high_source.lanes[lane]
                high[2 * lane] = low_source.lanes[half + lane]
                high[2 * lane + 1] = high_source.lanes[half + lane]
            values[node.results[0]] = PhysicalMask(low)
            values[node.results[1]] = PhysicalMask(high)
        elif node.op == "pto.vsel":
            first, second, mask = operands[0], operands[1], operands[2]
            target = typed_vector(result_type, b"\0" * 256)
            for lane in range(target.lanes):
                source = first if mask.lanes[lane] else second
                target.data[lane * target.width:(lane + 1) * target.width] = (
                    source.data[lane * target.width:(lane + 1) * target.width])
            values[node.results[0]] = target
        elif node.op == "pto.vscatter":
            vector, destination, offsets, mask = operands
            memory = memories[destination.identity]
            if vector.width == 1:
                for lane in range(len(mask.lanes)):
                    if mask.lanes[lane]:
                        offset = int.from_bytes(
                            offsets.data[lane * 2:(lane + 1) * 2], "little")
                        address = (destination.base + offset) * destination.element_width
                        state["writes"].append(
                            (destination.identity, address, 1))
                        memory[address] = vector.data[2 * lane]
            else:
                for lane in range(len(mask.lanes)):
                    if mask.lanes[lane]:
                        offset = int.from_bytes(
                            offsets.data[lane * offsets.width:(lane + 1) * offsets.width],
                            "little")
                        address = (destination.base + offset) * destination.element_width
                        state["writes"].append(
                            (destination.identity, address, vector.width))
                        memory[address:address + vector.width] = (
                            vector.data[lane * vector.width:(lane + 1) * vector.width])
        elif node.op == "pto.sprclr":
            token = attribute(node, "spr")
            if token != "AR":
                raise ValueError(f"unsupported sprclr target {token}")
            state["ar"] = 0
            state["traces"].append(("sprclr", 0))
        elif node.op == "pto.vsqz":
            source, mask = operands
            target = typed_vector(result_type, b"\0" * 256)
            written = 0
            for lane in range(source.lanes):
                if mask.lanes[lane]:
                    target.data[written * source.width:(written + 1) * source.width] = (
                        source.data[lane * source.width:(lane + 1) * source.width])
                    written += 1
            target.active = written
            values[node.results[0]] = target
            state["sqzn"] = written * source.width
            state["sqzn_owner"] = node.results[0]
        elif node.op == "pto.init_align":
            values[node.results[0]] = AlignState(0, 0)
        elif node.op == "pto.vstur":
            _, vector, base = operands
            if state["sqzn"] is None or node.operands[1] != state["sqzn_owner"]:
                raise ValueError(
                    f"{node.op}: value is not the direct vsqz producer; SQZN "
                    "is not established for the store (a view between vsqz "
                    "and vstur drops the store-coupled #st hint)")
            size = state["sqzn"]
            if size != vector.active * vector.width:
                raise ValueError("SQZN byte count disagrees with the squeezed payload")
            memory = memories[base.identity]
            start = base.base * base.element_width + state["ar"]
            memory[start:start + size] = vector.data[:size]
            mode = attribute(node, "mode")
            if mode == "POST_UPDATE":
                state["ar"] += size
            elif mode != "NO_POST_UPDATE":
                raise ValueError(f"unsupported vstur mode {mode}")
            state["stores"].append((start, size, state["ar"]))
            state["traces"].append(("vstur", start, size, state["ar"]))
            values[node.results[0]] = AlignState(base.base, 0)
        elif node.op == "pto.vstar":
            align = operands[0]
            if align.active_bytes:
                raise ValueError(
                    "residual align bytes are not modeled; only a complete "
                    "final flush is claimed")
            continue
        else:
            raise ValueError(f"unhandled physical operation {node.op}")
    return [values[value] for value in graph.outputs], state


def output_lane(outputs, position, width):
    part, lane = position
    return bytes(outputs[part].data[lane * width:(lane + 1) * width])


def check_read_trace(rule, reference, state):
    """Require exactly the logical active lanes to reach memory reads."""
    count = rule.count
    if rule.op == "pto.vmi.gather":
        source = rule.sources[0]
        width = STORAGE_BITS[
            source.type.removeprefix("!pto.ptr<").split(",")[0]] // 8
        expected = [(f"{rule.pattern}:p0", reference["indices"][lane] * width,
                     width)
                    for lane in range(count) if reference["mask"][lane]]
    elif rule.op == "pto.vmi.expand_load":
        width = STORAGE_BITS[rule.results[0].element] // 8
        offset = reference["offset"]
        expected = []
        rank = 0
        for lane in range(count):
            if reference["mask"][lane]:
                expected.append(
                    (f"{rule.pattern}:p0", (offset + rank) * width, width))
                rank += 1
    else:
        return
    if Counter(state["reads"]) != Counter(expected):
        raise ValueError(
            f"{rule.pattern}: memory reads differ; padding lanes were read or "
            f"an active lane was skipped: actual={state['reads'][:8]} "
            f"expected={expected[:8]}")


def check_write_trace(rule, reference, state):
    """Require scatter to write exactly the logical active lanes."""
    if rule.op != "pto.vmi.scatter":
        return
    width = STORAGE_BITS[rule.sources[0].element] // 8
    expected = [(f"{rule.pattern}:p0", reference["indices"][lane] * width,
                 width)
                for lane in range(rule.count) if reference["mask"][lane]]
    if Counter(state["writes"]) != Counter(expected):
        raise ValueError(
            f"{rule.pattern}: scatter writes differ; padding lanes were "
            f"written or an active lane was skipped: "
            f"actual={state['writes'][:8]} expected={expected[:8]}")


def check_semantics(rule, graph, outputs, reference, memories, state):
    count = rule.count
    check_read_trace(rule, reference, state)
    check_write_trace(rule, reference, state)
    if rule.op == "pto.vmi.gather":
        source = rule.sources[0]
        source_width = STORAGE_BITS[
            source.type.removeprefix("!pto.ptr<").split(",")[0]] // 8
        width = STORAGE_BITS[rule.results[0].element] // 8
        memory = memories[f"{rule.pattern}:p0"]
        positions = [logical_position(rule.results[0], count, lane)
                     for lane in range(count)]
        for lane in range(count):
            if reference["mask"][lane]:
                address = reference["indices"][lane] * source_width
                expected = bytes(memory[address:address + source_width])
                if source_width == 1 and width == 2:
                    expected += b"\0"
            else:
                expected = reference["passthru"][lane]
            actual = output_lane(outputs, positions[lane], width)
            if actual != expected:
                raise ValueError(f"{rule.pattern}: gather lane {lane} differs")
        return
    if rule.op == "pto.vmi.expand_load":
        width = STORAGE_BITS[rule.results[0].element] // 8
        memory = memories[f"{rule.pattern}:p0"]
        rank = 0
        positions = [logical_position(rule.results[0], count, lane)
                     for lane in range(count)]
        for lane in range(count):
            if reference["mask"][lane]:
                address = (reference["offset"] + rank) * width
                expected = bytes(memory[address:address + width])
                rank += 1
            else:
                expected = reference["passthru"][lane]
            actual = output_lane(outputs, positions[lane], width)
            if actual != expected:
                raise ValueError(f"{rule.pattern}: expand_load lane {lane} differs")
        return
    if rule.op == "pto.vmi.compress":
        width = STORAGE_BITS[rule.results[0].element] // 8
        payload = [reference["value"][lane] for lane in range(count)
                   if reference["mask"][lane]]
        positions = [logical_position(rule.results[0], count, lane)
                     for lane in range(len(payload))]
        for index, expected in enumerate(payload):
            actual = output_lane(outputs, positions[index], width)
            if actual != expected:
                raise ValueError(
                    f"{rule.pattern}: compression lane {index} differs")
        return
    if rule.op == "pto.vmi.compress_store":
        width = STORAGE_BITS[rule.sources[0].element] // 8
        lanes = 2048 // STORAGE_BITS[rule.sources[0].element]
        parts_count = physical_part_count(rule)
        payload = b"".join(reference["value"][lane] for lane in range(count)
                           if reference["mask"][lane])
        expected = memory_image(f"{rule.pattern}:p0")
        start = 5 * width
        expected[start:start + len(payload)] = payload
        if memories[f"{rule.pattern}:p0"] != expected:
            raise ValueError(f"{rule.pattern}: compression store differs")
        # The store must land at the addptr base, not at an ambient AR.  Each
        # part must write exactly its own SQZN payload at the running AR, in
        # source order, so the concatenation is gap- and overlap-free.
        stores = state["stores"]
        if len(stores) != parts_count:
            raise ValueError(
                f"{rule.pattern}: expected {parts_count} store steps, "
                f"got {len(stores)}")
        expected_sizes = []
        for part in range(parts_count):
            begin = part * lanes
            end = min(count, begin + lanes)
            expected_sizes.append(
                sum(1 for lane in range(begin, end)
                    if reference["mask"][lane]) * width)
        cursor = start
        for part, ((store_start, store_size, ar_after), size) in enumerate(
                zip(stores, expected_sizes)):
            if store_start != cursor:
                raise ValueError(
                    f"{rule.pattern}: store part {part} starts at byte "
                    f"{store_start}, not {cursor}; AR order or ambient SPR AR "
                    f"is wrong")
            if store_size != size:
                raise ValueError(
                    f"{rule.pattern}: store part {part} SQZN bytes {store_size} "
                    f"differ from payload {size}")
            if ar_after != cursor - start + size:
                raise ValueError(
                    f"{rule.pattern}: store part {part} AR advance {ar_after} "
                    f"differs from cumulative payload {cursor - start + size}")
            cursor += size
        if cursor - start != len(payload):
            raise ValueError(
                f"{rule.pattern}: store payload {cursor - start} differs from "
                f"logical payload {len(payload)}")
        if ("sprclr", 0) not in state["traces"]:
            raise ValueError(f"{rule.pattern}: missing explicit SPR AR reset")
        return
    if rule.op == "pto.vmi.scatter":
        width = STORAGE_BITS[rule.sources[0].element] // 8
        expected = memory_image(f"{rule.pattern}:p0")
        for lane in range(count):
            if reference["mask"][lane]:
                address = reference["indices"][lane] * width
                expected[address:address + width] = reference["value"][lane]
        if memories[f"{rule.pattern}:p0"] != expected:
            raise ValueError(f"{rule.pattern}: scatter memory differs")
        return
    raise ValueError(f"unexpected root {rule.op}")


def inputs_for_mask(rule, active):
    """Rebuild one rule's physical inputs with a chosen logical mask."""
    inputs, reference, identities = input_specs(rule)
    element = (rule.results[0].element if rule.results
               else rule.sources[0].element)
    bits = STORAGE_BITS[element]
    capacity = 2048 // bits
    positions = [index for index, value in enumerate(inputs)
                 if isinstance(value, PhysicalMask)]
    for part, position in enumerate(positions):
        chunk = active[part * capacity:(part + 1) * capacity]
        inputs[position] = PhysicalMask(
            chunk + [True] * (capacity - len(chunk)))
    reference["mask"] = list(active)
    memories = {identity: memory_image(identity) for identity in identities}
    return inputs, reference, memories


def mask_sweep_patterns(rule):
    """Boundary masks that catch per-part reset and cross-part placement bugs."""
    count = rule.count
    element = (rule.results[0].element if rule.results
               else rule.sources[0].element)
    lanes = 2048 // STORAGE_BITS[element]
    parts_count = physical_part_count(rule)
    patterns = [
        ("all_active", [True] * count),
        ("all_inactive", [False] * count),
        ("alternating", [lane % 2 == 0 for lane in range(count)]),
        ("last_lane", [lane == count - 1 for lane in range(count)]),
    ]
    for part in range(parts_count):
        begin = part * lanes
        end = min(count, begin + lanes)
        only = [False] * count
        for lane in range(begin, end):
            only[lane] = True
        patterns.append((f"part{part}_only", only))
        last = [False] * count
        last[end - 1] = True
        patterns.append((f"part{part}_last", last))
        if end < count:
            first = [False] * count
            first[end] = True
            patterns.append((f"part{part}_next_first", first))
    return patterns


def check_multichunk_mask_sweep(rule, graph):
    """Run edge-case masks through the exact multi-chunk memory oracle.

    The fixed pseudo-random mask exercises interior gaps; this sweep adds the
    boundaries that a per-part reset or a cross-part placement is most likely
    to get wrong: all active, all inactive, only one part, adjacent part
    boundaries, alternating lanes, and the final lane.  Padding lanes stay
    active in every physical mask, as in the main oracle.
    """
    patterns = mask_sweep_patterns(rule)
    for name, active in patterns:
        inputs, reference, memories = inputs_for_mask(rule, active)
        outputs, state = interpret(graph, inputs, memories, ambient_ar=AMBIENT_AR)
        try:
            check_read_trace(rule, reference, state)
            check_semantics(rule, graph, outputs, reference, memories, state)
        except ValueError as error:
            raise ValueError(
                f"{rule.pattern}: multi-chunk mask {name} failed: {error}") from error
    return len(patterns)


def check_multichunk_expand(rule, graph, schemas, inputs, memories, reference):
    """Check the per-part rebasing shape and prove it is load-bearing.

    A runtime expand_load whose physical data port spans more than one gather
    must rebase each gather's local `vusqz` prefix by the active-lane count of
    the earlier parts.  Two shapes produce multiple gathers: a wide element
    with several physical data/mask chunks, and an 8-bit element whose one b8
    mask chunk is split by `punpack` into two b16 halves.  The byte/read oracle
    already compares the exact read multiset; this negative control additionally
    rewires the second gather to its local prefix only (the classic per-part
    reset bug) and requires the oracle to reject it.  It also checks that every
    gather has one prefix producer and that the broadcast count machinery
    scales with the read count.  Returns the number of gathers and the optional
    boundary-mask sweep count.
    """
    if rule.op != "pto.vmi.expand_load":
        return 0, 0
    mask_parts = len(parts(rule.sources[2], rule.count))
    byte = STORAGE_BITS[rule.results[0].element] == 8
    # A byte result promotes to a 16-bit gather, so 256 b8 mask lanes become
    # two 128-lane b16 halves.  Every larger count in the finite domain is 256.
    expected_reads = mask_parts * (2 if byte and rule.count > 128 else 1)
    if expected_reads < 2:
        return 0, 0
    reads = [node for node in graph.nodes if node.role == "memoryRead"]
    if len(reads) != expected_reads:
        raise ValueError(
            f"{rule.pattern}: expected {expected_reads} gather reads, "
            f"got {len(reads)}")
    prefixes = [node for node in graph.nodes if node.op == "pto.vusqz"]
    if len(prefixes) != len(reads):
        raise ValueError(
            f"{rule.pattern}: expected {len(reads)} vusqz prefixes, "
            f"got {len(prefixes)}")
    broadcasts = [node for node in graph.nodes
                  if node.op == "pto.vdup" and dict(node.attrs).get("position")]
    if len(broadcasts) < 2 * (len(reads) - 1):
        raise ValueError(
            f"{rule.pattern}: missing cumulative-count broadcasts for "
            f"{len(reads)} reads")

    # Negative control: replace the second gather's rebased index with the
    # local prefix of its own mask.  The read trace must then differ from the
    # independent dense-stream oracle.
    second = reads[1]
    mask_operand = second.operands[2]
    local = next((node for node in prefixes
                  if node.operands[1] == mask_operand), None)
    if local is None:
        raise ValueError(
            f"{rule.pattern}: second gather mask has no local prefix producer")
    patched = copy.copy(graph)
    patched.nodes = [
        (dataclasses.replace(
            second,
            operands=(second.operands[0], local.results[0], second.operands[2]))
         if node is second else node)
        for node in graph.nodes
    ]
    _, broken_state = interpret(patched, inputs, memories, ambient_ar=AMBIENT_AR)
    try:
        check_read_trace(rule, reference, broken_state)
    except ValueError:
        sweep = (check_multichunk_mask_sweep(rule, graph)
                 if rule.pattern in ("indexed_expand_load_f32_128",
                                     "indexed_expand_load_i8_256") else 0)
        return len(reads), sweep
    raise ValueError(
        f"{rule.pattern}: oracle accepted a per-part prefix reset; the "
        f"multi-part rebase is not being tested")


def check_multichunk_compress(rule, graph, inputs, memories, reference):
    """Prove multi-chunk register compression placement is load-bearing.

    Structural checks require one local squeeze per part, one `vusqz` per
    earlier-part count, and one runtime `vselr` placement per (part,
    destination chunk) pair.  Three negative controls then rewire the graph:

    * dropping the cumulative carry (the per-part reset bug) must change the
      compacted result;
    * reversing the placement direction (the selector must be
      `destination_base - carry`, not `+ carry`) must change the result;
    * dropping the `vsel` validity mask under an all-active source must leak
      out-of-range placements into earlier destination chunks.

    A representative count is also swept through the boundary-mask oracle.
    Returns `(parts, sweep_count)`.
    """
    if rule.op != "pto.vmi.compress":
        return 0, 0
    parts_count = physical_part_count(rule)
    if parts_count < 2:
        return 0, 0
    operations = Counter(node.op for node in graph.nodes)
    placements = parts_count * (parts_count + 1) // 2
    if operations["pto.vsqz"] != parts_count:
        raise ValueError(
            f"{rule.pattern}: expected {parts_count} local squeezes, "
            f"got {operations['pto.vsqz']}")
    if operations["pto.vusqz"] != parts_count - 1:
        raise ValueError(
            f"{rule.pattern}: expected {parts_count - 1} cumulative-count "
            f"prefixes, got {operations['pto.vusqz']}")
    if operations["pto.vselr"] != placements:
        raise ValueError(
            f"{rule.pattern}: expected {placements} cross-part placements, "
            f"got {operations['pto.vselr']}")
    broadcasts = [node for node in graph.nodes
                  if node.op == "pto.vdup" and dict(node.attrs).get("position")]
    if len(broadcasts) < 2 * (parts_count - 1):
        raise ValueError(
            f"{rule.pattern}: missing cumulative-count broadcasts for "
            f"{parts_count} parts")
    if len(graph.outputs) != parts_count:
        raise ValueError(
            f"{rule.pattern}: expected {parts_count} result chunks, "
            f"got {len(graph.outputs)}")

    users = defaultdict(list)
    for node in graph.nodes:
        for operand in node.operands:
            users[operand].append(node)

    def is_index_add(node):
        return (node.op in ("pto.vadd", "pto.vsub") and
                any(user.op == "pto.vcmps"
                    for user in users[node.results[0]]))

    patched = copy.copy(graph)
    patched.nodes = [
        dataclasses.replace(node, op="pto.vbitcast",
                            operands=(node.operands[0],), attrs=())
        if is_index_add(node) else node
        for node in graph.nodes
    ]
    outputs, state = interpret(patched, inputs, memories, ambient_ar=AMBIENT_AR)
    try:
        check_semantics(rule, patched, outputs, reference, memories, state)
    except ValueError:
        pass
    else:
        raise ValueError(
            f"{rule.pattern}: oracle accepted a per-part placement reset; the "
            f"cumulative active count is not being tested")

    def is_index_sub(node):
        return (node.op == "pto.vsub" and
                any(user.op == "pto.vcmps"
                    for user in users[node.results[0]]))

    patched = copy.copy(graph)
    patched.nodes = [
        dataclasses.replace(node, op="pto.vadd") if is_index_sub(node) else node
        for node in graph.nodes
    ]
    outputs, state = interpret(patched, inputs, memories, ambient_ar=AMBIENT_AR)
    try:
        check_semantics(rule, patched, outputs, reference, memories, state)
    except ValueError:
        pass
    else:
        raise ValueError(
            f"{rule.pattern}: oracle accepted the reversed placement "
            f"direction; destination_base - carry is not being tested")

    pand_results = {node.results[0] for node in graph.nodes
                    if node.op == "pto.pand"}
    vselr_results = {node.results[0] for node in graph.nodes
                     if node.op == "pto.vselr"}

    def is_contribution_select(node):
        return (node.op == "pto.vsel" and len(node.operands) == 3 and
                node.operands[2] in pand_results and
                node.operands[0] in vselr_results)

    patched = copy.copy(graph)
    patched.nodes = [
        dataclasses.replace(node, op="pto.vbitcast",
                            operands=(node.operands[0],), attrs=())
        if is_contribution_select(node) else node
        for node in graph.nodes
    ]
    sweep_inputs, sweep_reference, sweep_memories = inputs_for_mask(
        rule, [True] * rule.count)
    outputs, state = interpret(patched, sweep_inputs, sweep_memories,
                               ambient_ar=AMBIENT_AR)
    try:
        check_semantics(rule, patched, outputs, sweep_reference,
                        sweep_memories, state)
    except ValueError:
        pass
    else:
        raise ValueError(
            f"{rule.pattern}: oracle accepted an unmasked placement; the "
            f"validity predicate is not being tested")

    sweep = (check_multichunk_mask_sweep(rule, graph)
             if rule.pattern == "indexed_compress_f32_256" else 0)
    return parts_count, sweep


def check_multichunk_compress_store(rule, graph, inputs, memories, reference):
    """Prove the multi-chunk store chain order and SQZN coupling are real.

    Negative controls remove the explicit `SPR AR` reset, swap the first two
    squeezed source parts, and break the direct `vsqz -> vstur` SQZN coupling
    of the second store.  Each control must be rejected by the independent
    state/memory oracle.  A representative count is also swept through the
    boundary-mask oracle.  Returns `(parts, sweep_count)`.
    """
    if rule.op != STORE_ROOT:
        return 0, 0
    parts_count = physical_part_count(rule)
    if parts_count < 2:
        return 0, 0
    operations = Counter(node.op for node in graph.nodes)
    if operations["pto.vsqz"] != parts_count or \
            operations["pto.vstur"] != parts_count:
        raise ValueError(
            f"{rule.pattern}: expected {parts_count} squeeze/store pairs, "
            f"got {operations['pto.vsqz']}/{operations['pto.vstur']}")

    patched = copy.copy(graph)
    patched.nodes = [node for node in graph.nodes if node.op != "pto.sprclr"]
    outputs, state = interpret(patched, inputs, memories, ambient_ar=AMBIENT_AR)
    try:
        check_semantics(rule, patched, outputs, reference, memories, state)
    except ValueError:
        pass
    else:
        raise ValueError(
            f"{rule.pattern}: oracle accepted a missing SPR AR reset; the "
            f"independent store base is not being tested")

    squeezes = [node for node in graph.nodes if node.op == "pto.vsqz"]
    value_positions = [
        index for index, value in enumerate(inputs)
        if isinstance(value, PhysicalVector)
        and value.element == rule.sources[0].element
    ]
    if len(value_positions) < parts_count:
        raise ValueError(
            f"{rule.pattern}: cannot locate {parts_count} physical value parts")
    swapped_inputs = list(inputs)
    first_position, second_position = value_positions[0], value_positions[1]
    swapped_inputs[first_position], swapped_inputs[second_position] = (
        swapped_inputs[second_position], swapped_inputs[first_position])
    outputs, state = interpret(graph, swapped_inputs, memories,
                               ambient_ar=AMBIENT_AR)
    try:
        check_semantics(rule, graph, outputs, reference, memories, state)
    except ValueError:
        pass
    else:
        raise ValueError(
            f"{rule.pattern}: oracle accepted swapped part payloads; the exact "
            f"write order is not being tested")

    stores = [node for node in graph.nodes if node.op == "pto.vstur"]
    squeeze_results = [node.results[0] for node in squeezes]
    patched = copy.copy(graph)
    patched.nodes = [
        dataclasses.replace(
            node,
            operands=(node.operands[0], squeeze_results[0], node.operands[2]))
        if node is stores[1] else node
        for node in graph.nodes
    ]
    try:
        interpret(patched, inputs, memories, ambient_ar=AMBIENT_AR)
    except ValueError as error:
        if "SQZN" not in str(error):
            raise
    else:
        raise ValueError(
            f"{rule.pattern}: oracle accepted a store without its direct VSQZ "
            f"producer; SQZN coupling is not being tested")

    sweep = (check_multichunk_mask_sweep(rule, graph)
             if rule.pattern == "indexed_compress_store_f32_256" else 0)
    return parts_count, sweep


def parse_functions(text):
    lines = text.splitlines()
    functions = {}
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith('  "func.func"()'):
            match = re.search(r'sym_name = "([^"]+)"', line)
            name = match.group(1) if match else "?"
            block = []
            index += 1
            while index < len(lines) and not lines[index].startswith(
                    "  }) : () -> ()"):
                block.append(lines[index].strip())
                index += 1
            functions[name] = block
        index += 1
    return functions


def function_argument_types(block):
    match = re.match(r"\^bb0\((.*)\):", block[0])
    text = match.group(1)
    arguments = []
    depth = 0
    current = ""
    for character in text:
        if character == "<":
            depth += 1
        elif character == ">":
            depth -= 1
        if character == "," and depth == 0:
            arguments.append(current.split(":", 1)[1].strip())
            current = ""
        else:
            current += character
    if current.strip():
        arguments.append(current.split(":", 1)[1].strip())
    return tuple(arguments)


def adapt_identity_memref_ports(block, rule):
    """Model the required identity-memref-to-pointer ABI adapter explicitly.

    The standalone graph takes physical pointers. The logical root preserves
    ranked memref arguments and materializes each matching pointer with one
    castptr. Build that expected wrapper from the declared signature, never
    from the actual lowered operations. Address arithmetic, element/space
    changes, non-identity layouts, and extra adapters remain DAG differences.
    """
    types = list(function_argument_types(block))
    names = re.findall(r"(%arg[0-9]+):", block[0])
    if len(names) != len(types):
        raise ValueError("cannot identify physical graph argument names")
    replacements = {}
    adapters = []
    position = 0
    for spec in rule.sources:
        if isinstance(spec, (IdentityMemRefSpec, ContiguousMemRefSpec)):
            if types[position] != spec.type:
                raise ValueError(f"{rule.pattern}: memref physical pointer type differs")
            memref = logical_port_type(spec, rule.count)
            result = f"%memref_adapter_{position}"
            replacements[names[position]] = result
            adapters.append(
                f'{result} = "pto.castptr"({names[position]}) : ({memref}) -> {spec.type}')
            types[position] = memref
        position += len(parts(spec, rule.count))
    if position != len(types):
        raise ValueError(f"{rule.pattern}: physical input arity differs")
    header = "^bb0(" + ", ".join(f"{name}: {typ}" for name, typ in zip(names, types)) + "):"
    body = [re.sub(r"%arg[0-9]+(?![A-Za-z0-9_])",
                   lambda match: replacements.get(match.group(), match.group()), line)
            for line in block[1:]]
    return [header, *adapters, *body]


# Result-producing physical memory operations must remain observable even when
# unused. Store instructions can also return updated addresses. Keep this list
# explicit alongside the indexed-memory oracle's supported physical recipes;
# SPR and SQZN operations additionally carry architectural state dependencies.
_EFFECT_RESULT_OPS = frozenset({
    "pto.vlds", "pto.vldsx2", "pto.vldas", "pto.vldus", "pto.uvld",
    "pto.vgather2", "pto.vgather2_bc", "pto.vgatherb",
    "pto.vsqz", "pto.sprsti", "pto.sprsts", "memref.load",
})


def canonical_block(block, *, interner=None):
    definitions = {}
    side_effects = []
    returns = []
    # Generic SSA names are unique per module, so the same function has
    # different %arg numbers depending on how many fragments precede it.
    # Normalize arguments by signature position before comparing DAGs.
    argument_names = re.findall(r"(%arg[0-9]+):", block[0])
    aliases = {name: f"%arg{index}"
               for index, name in enumerate(argument_names)}

    def resolve(operand):
        if operand in aliases:
            return aliases[operand]
        return definitions.get(operand, operand)

    for line in block[1:]:
        if line.startswith("^bb0"):
            continue
        # `compress_store` fragments are verified inside a `pto.vecscope`
        # because `pto.sprclr` is a vecscope control op.  The region container
        # is structural, so its delimiters are not part of the physical DAG.
        if line.startswith(('"pto.vecscope"', '"pto.strict_vecscope"')):
            continue
        if line.startswith("}) :"):
            continue
        if line.startswith('"func.return"'):
            operands = re.search(r'"func.return"\(([^)]*)\)', line)
            if operands and operands.group(1).strip():
                returns.extend(item.strip() for item in operands.group(1).split(","))
            continue
        match = re.match(
            r"(%[A-Za-z0-9_.:]+)(?:\s*,\s*(%[A-Za-z0-9_.:]+))?\s*=\s*(.*)$",
            line)
        result_names = []
        body = line
        if match:
            result_names = [name for name in (match.group(1), match.group(2))
                            if name]
            body = match.group(3)
        operation = re.match(
            r'"([^"]+)"\(([^)]*)\)\s*(<\{([^}]*)\}>)?\s*:', body)
        if not operation:
            raise ValueError(f"unsupported generic operation line: {line}")
        name = operation.group(1)
        operands = [item.strip() for item in operation.group(2).split(",")
                    if item.strip()]
        attributes = operation.group(4) or ""
        if name in ("arith.constant", "pto.constant"):
            name = "constant"
        signature = body[operation.end():].strip()
        resolved = tuple(resolve(operand) for operand in operands)
        effect = (not result_names or name in _EFFECT_RESULT_OPS or
                  name.startswith(("pto.vst", "pto.vscatter")))
        # The ordinal is shared by equal reference/native effect sequences, but
        # distinguishes two otherwise identical reads across an intervening
        # store. Their SSA results must never collapse into one interned value.
        effect_id = len(side_effects) if effect else None
        if interner is None:
            expression = f"{name}|{attributes}|{signature}|{effect_id}|" + ",".join(resolved)
        else:
            # Share exact structural keys between the reference and actual DAG.
            # Integer identities avoid repeatedly copying long cumulative SSA
            # expressions; dictionary equality still compares complete keys.
            key = (name, attributes, signature, effect_id, resolved)
            expression = interner.setdefault(key, len(interner))
        if result_names:
            definitions[result_names[0]] = expression
            base = result_names[0].split(":")[0]
            definitions[base] = expression
            second = expression + "#1" if interner is None else (expression, 1)
            if len(result_names) > 1:
                definitions[result_names[1]] = second
            else:
                # Generic MLIR prints multi-result groups as %name:N. Stream
                # loads have three results; every port must resolve by graph
                # identity rather than retaining its module-local SSA spelling.
                arity = int(result_names[0].split(":", 1)[1]) if ":" in result_names[0] else 1
                for port in range(arity):
                    definitions[base + f"#{port}"] = (
                        expression if port == 0 else
                        f"{expression}#{port}" if interner is None else
                        (expression, port))
        if effect:
            side_effects.append(expression)
    roots = [resolve(item) for item in returns]
    # Result position and effect order are observable; pure SSA scheduling is not.
    return tuple(roots), tuple(side_effects)


def compare_with_native(graph_functions, native_functions, rules):
    failures = []
    for index, rule in enumerate(rules):
        graph_name = f"fragment_{rule.pattern}"
        native_name = f"f{index}"
        if graph_name not in graph_functions or native_name not in native_functions:
            failures.append(f"{rule.pattern}: missing lowered function")
            continue
        graph_block = adapt_identity_memref_ports(graph_functions[graph_name], rule)
        native_block = native_functions[native_name]
        if function_argument_types(graph_block) != function_argument_types(
                native_block):
            failures.append(f"{rule.pattern}: physical input types differ")
            continue
        interner = {}
        if canonical_block(graph_block, interner=interner) != canonical_block(native_block, interner=interner):
            failures.append(f"{rule.pattern}: canonical physical DAG differs")
    if failures:
        raise ValueError("native comparison failed:\n" + "\n".join(failures[:8]))


def require_assigned_layouts(text, label):
    """Every surviving VMI port must carry a concrete layout after assignment."""
    for typ in VMI_TYPE.findall(text):
        if "#pto.vmi.layout<" not in typ:
            raise ValueError(
                f"{label} layout assignment left an unassigned VMI port: {typ}")


def check_lowering_residual(text, label):
    """No logical VMI or unrealized bridge op may survive lowering."""
    if "pto.vmi." in text:
        raise ValueError(f"{label} lowering left logical VMI operations")
    if "unrealized_conversion_cast" in text:
        raise ValueError(
            f"{label} lowering left unrealized_conversion_cast bridges")


def stripped_programs(rules):
    """One function per distinct logical signature, without layout annotations."""
    programs = {}
    for index, rule in enumerate(rules):
        program = LAYOUT_SUFFIX.sub("", logical_function(rule, f"f{index}"))
        key = re.sub(r"func\.func @f\d+\(", "func.func @f(", program, count=1)
        programs.setdefault(key, program)
    return list(programs.values())


def verify_unassigned(tool, rules, graph_functions=None):
    """Exercise layout assignment on distinct logical signatures, then lower."""
    programs = stripped_programs(rules)
    source = "module {\n" + "\n".join(programs) + "\n}\n"
    bound = run(tool, source,
                ("-vmi-layout-assignment", "-verify-each"))
    require_assigned_layouts(bound, "unassigned")
    lowered = run(tool, bound,
                  ("-vmi-to-vpto", "-verify-each",
                   "-mlir-print-op-generic"))
    check_lowering_residual(lowered, "unassigned")
    expected_names = {
        re.search(r"func\.func @(f\d+)\(", program).group(1)
        for program in programs
    }
    if set(parse_functions(lowered)) != expected_names:
        raise ValueError("unassigned lowering lost or added logical functions")
    if graph_functions is not None:
        if len(programs) != len(rules):
            raise ValueError("unassigned DAG comparison requires distinct signatures")
        compare_with_native(graph_functions, parse_functions(lowered), rules)
    return len(programs)


def compare_default_pipeline(tool, logical_module, graph_functions, rules):
    """Compare the default assignment/lowering DAG with every generated graph.

    Generated catalog candidates drive default assignment and lowering.
    Compare the complete physical graph and reject residual logical IR.
    """
    assigned = run(tool, logical_module,
                   ("-vmi-layout-assignment", "-verify-each"))
    require_assigned_layouts(assigned, "default")
    lowered = run(tool, assigned,
                  ("-vmi-to-vpto", "-verify-each",
                   "-mlir-print-op-generic"))
    check_lowering_residual(lowered, "default")
    compare_with_native(graph_functions, parse_functions(lowered), rules)


def native_module(rules, selected=False):
    return "module {\n" + "\n".join(
        logical_function(rule, f"f{index}",
                         rule.pattern if selected else None)
        for index, rule in enumerate(rules)) + "\n}\n"


def generate_memref_fixtures(tool, rules, path):
    """Write real identity-memref roots and verify them as logical VMI IR.

    The physical graphs materialize the memref port to a pointer, so they do
    not exercise the C++ IdentityMemRef adapter.  These fixtures do: after the
    native catalog is rebuilt, ``-vmi-layout-assignment -vmi-to-vpto`` must
    select the generated memref graphs and lower them.  Running ``-verify-each``
    here proves the fixture itself is valid VMI IR on either binary.
    """
    memref_rules = [rule for rule in rules
                    if isinstance(rule.sources[0], IdentityMemRefSpec)]
    functions = [logical_function(rule, f"fixture_{rule.pattern}")
                 for rule in memref_rules]
    module = "\n".join([
        "// Identity-memref expand_load roots generated from indexed_memory.py.",
        "// Non-identity layouts and non-zero-offset subviews are rejected by",
        "// the matcher's ranked-MemRefType identity-layout requirement.",
        "module {",
        *functions,
        "}",
        "",
    ])
    path = Path(path)
    if path.is_dir():
        path = path / "expand_load_memref_roots.mlir"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(module)
    run(tool, module, ("-verify-each",))
    return len(memref_rules), path


def native_lowering(tool, rules):
    return run(tool, native_module(rules),
               ("-vmi-to-vpto", "-verify-each", "-mlir-print-op-generic"))


def expect_legacy_rejection(tool, rules, fragments):
    try:
        native_lowering(tool, rules)
    except ValueError as error:
        text = str(error)
        missing = [fragment for fragment in fragments if fragment not in text]
        if missing:
            raise ValueError(
                f"legacy rejection lost {missing}: {rules[0].pattern}") from error
        return
    raise ValueError(f"legacy lowering unexpectedly accepted {rules[0].pattern}")


LEGACY_PARTITIONS = (
    "executable",
    "gather_guard_gap",
    "gather_partial_chunk",
    "gather_index_alias",
    "gather_low_precision",
    "scatter_index_width",
    "expand_static_only",
    "expand_low_precision",
    "compress_lowprecision_vsqz",
    "compress_partial_chunk",
    "compress_store_state",
)


def classify_gather_legacy(rule):
    """Classify one gather signature against the old executable contract."""
    result = rule.results[0]
    bits = STORAGE_BITS[result.element]
    index = rule.sources[1]
    # The old emitter lowers these directly to a packed low-precision `vsel`,
    # which the physical verifier rejects.  The generated graph selects in an
    # exact `i32` carrier instead.
    if result.element == "!pto.bf16x2":
        return "gather_low_precision"
    if bits == 32:
        if rule.count < 64:
            return "gather_partial_chunk"
        return "executable"
    if index.element == "i16":
        return "gather_index_alias"
    if rule.count < 128:
        # The old path accepts this one-chunk partial chunk but reads its
        # padding mask lanes because it has no prefix guard.
        return "gather_guard_gap"
    return "executable"


def classify_scatter_legacy(rule):
    """Classify one scatter signature against the old executable contract."""
    value_bits = STORAGE_BITS[rule.sources[0].element]
    index_bits = STORAGE_BITS[rule.sources[2].element]
    if value_bits == 32 and index_bits == 16:
        # Legal VMI, but the old preflight requires matching value/index
        # physical widths; the generated graph widens the offsets with
        # `vzunpack` instead.
        return "scatter_index_width"
    return "executable"


def classify_expand_legacy(rule):
    """Classify one expand_load signature against the old executable contract."""
    element = rule.results[0].element
    bits = STORAGE_BITS[element]
    # Same old-emitter defect as gather: the runtime path selects through a
    # packed `!pto.bf16x2` `vsel`, which the physical verifier rejects; the
    # generated graph uses the exact `i32` view/carrier.
    if element == "!pto.bf16x2":
        return "expand_low_precision"
    if bits == 32 and rule.count == 64:
        return "executable"
    # Every other signature is old-executable only through the static
    # all-active `vlds` path (or is rejected outright for a runtime mask).
    return "expand_static_only"


def classify_legacy_rules(rules):
    """Split generated signatures by the legacy lowering class they hit."""
    native_elements = set(indexed_memory.COMPRESS_NATIVE_ELEMENTS)
    partitions = {name: [] for name in LEGACY_PARTITIONS}
    for rule in rules:
        if rule.op == "pto.vmi.gather":
            partitions[classify_gather_legacy(rule)].append(rule)
            continue
        if rule.op == "pto.vmi.scatter":
            partitions[classify_scatter_legacy(rule)].append(rule)
            continue
        if rule.op == "pto.vmi.expand_load":
            partitions[classify_expand_legacy(rule)].append(rule)
            continue
        if rule.op not in COMPRESS_ROOTS:
            partitions["executable"].append(rule)
            continue
        if rule.op == STORE_ROOT:
            partitions["compress_store_state"].append(rule)
            continue
        element = rule.sources[0].element
        lanes = 2048 // STORAGE_BITS[element]
        if rule.count > lanes:
            # The old native preflight has no multi-chunk compaction, so these
            # are non-equivalent legacy signatures just like partial chunks.
            partitions["compress_partial_chunk"].append(rule)
        elif rule.count < lanes:
            partitions["compress_partial_chunk"].append(rule)
        elif element in native_elements:
            partitions["executable"].append(rule)
        else:
            partitions["compress_lowprecision_vsqz"].append(rule)
    return partitions


def rule_group_key(rule):
    if rule.op in COMPRESS_ROOTS:
        return (rule.op, rule.sources[0].element)
    return ("indexed", "")


def compare_executable_legacy(tool, graph_functions, rules):
    groups = {}
    for rule in rules:
        groups.setdefault(rule_group_key(rule), []).append(rule)
    for key in sorted(groups, key=lambda item: (item[0], str(item[1]))):
        group = groups[key]
        native_generic = native_lowering(tool, group)
        compare_with_native(graph_functions, parse_functions(native_generic),
                            group)


def first_legacy_rule(rules, op, element, count):
    def data_element(rule):
        return (rule.results[0].element if rule.results
                else rule.sources[0].element)

    return next(rule for rule in rules
                if rule.op == op and rule.count == count
                and data_element(rule) == element)


def probe_legacy_rejections(tool, low_precision, partial, store_state):
    """Prove each non-executable compress class fails for its legacy reason."""
    low_groups = {}
    for rule in low_precision:
        low_groups.setdefault(rule.sources[0].element, []).append(rule)
    for element in sorted(low_groups):
        if element not in indexed_memory.COMPRESS_LOW_PRECISION_CARRIERS:
            raise ValueError(f"unclassified low-precision element {element}")
        expect_legacy_rejection(
            tool, low_groups[element],
            ("pto.vsqz", "low-precision vector element type"))

    def first_rule(op, element, count):
        bucket = store_state if op == STORE_ROOT else partial
        return first_legacy_rule(bucket, op, element, count)

    for rule in (first_rule("pto.vmi.compress", "f32", 8),
                 first_rule("pto.vmi.compress", "f8E4M3", 8)):
        expect_legacy_rejection(
            tool, [rule], ("requires full physical chunks",))

    # Low-precision / partial store signatures fail in the same preflight
    # classes as their register counterparts; the remaining store signatures
    # are executable but inherit ambient SPR AR.
    for rule in (first_rule(STORE_ROOT, "f8E4M3", 256),):
        expect_legacy_rejection(
            tool, [rule], ("pto.vsqz", "low-precision vector element type"))
    expect_legacy_rejection(
        tool, [first_rule(STORE_ROOT, "f8E4M3", 8)],
        ("requires full physical chunks",))


def check_legacy_guard_gap(tool, rules):
    """Prove the old partial-chunk gather path has no padding prefix guard.

    These signatures are generated safely with an explicit `plt_b*` + `pand`
    bound, but the old path accepts them without a guard, so its DAG is not an
    equivalent reference.  Lower one representative B16 and one B8 signature
    and require the absence of the guard nodes.
    """
    for element, count, source_element in (("f16", 64, "f16"),
                                           ("i16", 64, "i8")):
        rule = next(rule for rule in rules
                    if rule.op == "pto.vmi.gather" and rule.count == count
                    and rule.results[0].element == element
                    and rule.sources[0].type.startswith(
                        f"!pto.ptr<{source_element}, ub>")
                    and rule.sources[1].element == "ui16")
        lowered = native_lowering(tool, [rule])
        for token in ("pto.plt_b16", "pto.pand"):
            if token in lowered:
                raise ValueError(
                    f"legacy gather now carries the prefix guard {token}; "
                    "reconcile gather_guard_gap instead of excluding it")
    return 2


def probe_indexed_legacy_gaps(tool, partitions):
    """Prove the reported old-path gaps fail for the reported reasons."""
    gather_partial = first_legacy_rule(
        partitions["gather_partial_chunk"], "pto.vmi.gather", "f32", 1)
    expect_legacy_rejection(
        tool, [gather_partial], ("requires full physical chunks",))

    gather_index = first_legacy_rule(
        partitions["gather_index_alias"], "pto.vmi.gather", "f16", 64)
    expect_legacy_rejection(
        tool, [gather_index], ("ui16 indices",))

    expand_static = first_legacy_rule(
        partitions["expand_static_only"], "pto.vmi.expand_load", "f16", 64)
    expect_legacy_rejection(
        tool, [expand_static],
        ("runtime-mask path currently requires 32-bit result",))

    scatter_width = first_legacy_rule(
        partitions["scatter_index_width"], "pto.vmi.scatter", "f32", 64)
    expect_legacy_rejection(
        tool, [scatter_width],
        ("matching value/index/mask physical shapes",))

    gather_lowp = first_legacy_rule(
        partitions["gather_low_precision"], "pto.vmi.gather",
        "!pto.bf16x2", 64)
    expect_legacy_rejection(
        tool, [gather_lowp], ("low-precision vector element type",))
    expand_lowp = first_legacy_rule(
        partitions["expand_low_precision"], "pto.vmi.expand_load",
        "!pto.bf16x2", 64)
    expect_legacy_rejection(
        tool, [expand_lowp], ("low-precision vector element type",))

    return check_legacy_guard_gap(tool, partitions["gather_guard_gap"])


def check_native_store_discrepancy(tool, store_state):
    """Prove the old native store path also omits the ISA SPR-AR reset.

    Task correction: legacy DAG equality cannot validate the implicit state,
    and the old lowering is wrong for every `compress_store` signature because
    it emits `init_align -> vstur(POST_UPDATE) -> vstar` without clearing the
    ambient `SPR AR`.  The 13 native full-chunk store signatures execute but
    start at `base + AR`; the 12 low-precision ones additionally emit a
    physically rejected `vsqz`; the 132 partial ones fail preflight.
    """
    native = [rule for rule in store_state
              if rule.sources[0].element in indexed_memory.COMPRESS_NATIVE_ELEMENTS
              and rule.count == 2048 // STORAGE_BITS[rule.sources[0].element]]
    if len(native) != 13:
        raise ValueError(f"expected 13 executable legacy stores, got {len(native)}")
    lowered = native_lowering(tool, native[:1])
    for token in ("pto.vsqz", "pto.vstur", "pto.vstar"):
        if token not in lowered:
            raise ValueError(f"legacy store lowering lost {token}")
    if "pto.sprclr" in lowered:
        raise ValueError(
            "legacy store lowering now has pto.sprclr; reconcile the legacy "
            "equality partition instead of treating it as a discrepancy")
    return len(native)


TWO_STORE_PHYSICAL_MODULE = """\
module attributes {pto.target_arch = "a5", pto.kernel_kind = #pto.kernel_kind<vector>} {
  func.func @two_independent_compress_store(
      %value_a: !pto.vreg<256xf8E4M3FN>,
      %mask_a: !pto.mask<b8>,
      %dst_a: !pto.ptr<f8E4M3FN, ub>,
      %off_a: index,
      %value_b: !pto.vreg<256x!pto.hif8>,
      %mask_b: !pto.mask<b8>,
      %dst_b: !pto.ptr<!pto.hif8, ub>,
      %off_b: index) attributes {pto.kernel} {
    pto.vecscope {
      %base_a = pto.addptr %dst_a, %off_a
          : !pto.ptr<f8E4M3FN, ub> -> !pto.ptr<f8E4M3FN, ub>
      pto.sprclr "AR"
      %view_a = pto.vbitcast %value_a
          : !pto.vreg<256xf8E4M3FN> -> !pto.vreg<256xi8>
      %sq_a = pto.vsqz %view_a, %mask_a
          : !pto.vreg<256xi8>, !pto.mask<b8> -> !pto.vreg<256xi8>
      %align_a = pto.init_align : !pto.align
      %align_a2 = pto.vstur %align_a, %sq_a, %base_a, "POST_UPDATE"
          : !pto.align, !pto.vreg<256xi8>, !pto.ptr<f8E4M3FN, ub> -> !pto.align
      pto.vstar %align_a2, %base_a
          : !pto.align, !pto.ptr<f8E4M3FN, ub>

      %base_b = pto.addptr %dst_b, %off_b
          : !pto.ptr<!pto.hif8, ub> -> !pto.ptr<!pto.hif8, ub>
      pto.sprclr "AR"
      %view_b = pto.vbitcast %value_b
          : !pto.vreg<256x!pto.hif8> -> !pto.vreg<256xi8>
      %sq_b = pto.vsqz %view_b, %mask_b
          : !pto.vreg<256xi8>, !pto.mask<b8> -> !pto.vreg<256xi8>
      %align_b = pto.init_align : !pto.align
      %align_b2 = pto.vstur %align_b, %sq_b, %base_b, "POST_UPDATE"
          : !pto.align, !pto.vreg<256xi8>, !pto.ptr<!pto.hif8, ub> -> !pto.align
      pto.vstar %align_b2, %base_b
          : !pto.align, !pto.ptr<!pto.hif8, ub>
    }
    return
  }
}
"""

# One low-precision carrier width per module: the untyped `llvm.hivm.vstur`
# declaration embeds the payload vector type, so different widths cannot share
# a module.
SINGLE_STORE_PHYSICAL_MODULE = """\
module attributes {{pto.target_arch = "a5", pto.kernel_kind = #pto.kernel_kind<vector>}} {{
  func.func @single_lowp_compress_store(
      %value: !pto.vreg<{lanes}x{element}>,
      %mask: !pto.mask<b{bits}>,
      %dst: !pto.ptr<{element}, ub>,
      %off: index) attributes {{pto.kernel}} {{
    pto.vecscope {{
      %base = pto.addptr %dst, %off
          : !pto.ptr<{element}, ub> -> !pto.ptr<{element}, ub>
      pto.sprclr "AR"
      %view = pto.vbitcast %value
          : !pto.vreg<{lanes}x{element}> -> !pto.vreg<{lanes}x{carrier}>
      %squeezed = pto.vsqz %view, %mask
          : !pto.vreg<{lanes}x{carrier}>, !pto.mask<b{bits}> -> !pto.vreg<{lanes}x{carrier}>
      %align = pto.init_align : !pto.align
      %align2 = pto.vstur %align, %squeezed, %base, "POST_UPDATE"
          : !pto.align, !pto.vreg<{lanes}x{carrier}>, !pto.ptr<{element}, ub> -> !pto.align
      pto.vstar %align2, %base
          : !pto.align, !pto.ptr<{element}, ub>
    }}
    return
  }}
}}
"""


def two_store_graph(schemas, *, reset=True, view=False):
    """Two independent stores sharing one implicit AR/SQZN state."""
    inputs = ("!pto.vreg<256xf8E4M3FN>", "!pto.mask<b8>",
              "!pto.ptr<f8E4M3FN, ub>", "index",
              "!pto.vreg<128x!pto.hif8x2>", "!pto.mask<b16>",
              "!pto.ptr<!pto.hif8x2, ub>", "index")
    graph = Graph(schemas, inputs)
    pto = ODSOps(graph, schemas)

    def store(value, mask, dst, offset, carrier, element):
        base = pto.addptr(dst, offset, result=dst.type, role="scalar")
        if reset:
            pto.sprclr(spr="AR", role="memoryWrite")
        raw = pto.vbitcast(value, result=carrier, role="view")
        squeezed = pto.vsqz(raw, mask, result=carrier, role="semantic")
        if view:
            squeezed = pto.vbitcast(squeezed, result=element, role="view")
        align = pto.init_align(result="!pto.align", role="memorySetup")
        align = pto.vstur(align, squeezed, base, mode="POST_UPDATE",
                          align_out="!pto.align", role="memoryWrite")
        pto.vstar(align, base, role="memoryWrite")

    args = graph.inputs
    store(args[0], args[1], args[2], args[3],
          "!pto.vreg<256xi8>", "!pto.vreg<256xf8E4M3FN>")
    store(args[4], args[5], args[6], args[7],
          "!pto.vreg<128xi16>", "!pto.vreg<128x!pto.hif8x2>")
    graph.finish((), ())
    return graph


def two_store_inputs():
    data_a = [bytes([(lane * 7 + 3) & 0xFF]) for lane in range(256)]
    mask_a = PhysicalMask([lane % 3 != 0 for lane in range(256)])
    data_b = [bytes([(lane * 11 + 5) & 0xFF, (lane * 13 + 9) & 0xFF])
              for lane in range(128)]
    mask_b = PhysicalMask([lane % 5 != 0 for lane in range(128)])
    inputs = [
        PhysicalVector(b"".join(data_a), "f8E4M3FN"),
        mask_a,
        PhysicalPointer("two_store_a", 16, 1),
        3,
        PhysicalVector(b"".join(data_b), "!pto.hif8x2"),
        mask_b,
        PhysicalPointer("two_store_b", 32, 2),
        5,
    ]
    memories = {
        "two_store_a": memory_image("two_store_a"),
        "two_store_b": memory_image("two_store_b"),
    }
    payload_a = b"".join(data_a[lane] for lane in range(256)
                         if mask_a.lanes[lane])
    payload_b = b"".join(data_b[lane] for lane in range(128)
                         if mask_b.lanes[lane])
    return inputs, memories, payload_a, payload_b


class SinkMemory:
    """Write-only memory sink for address-trace tests with huge offsets."""

    def __setitem__(self, key, value):
        del key, value


def scatter_index_width_graph(schemas, unpack):
    """32-bit-value scatter whose 16-bit indices are widened by `unpack`."""
    inputs = (
        "!pto.vreg<64xf32>", "!pto.vreg<64xf32>", "!pto.ptr<f32, ub>",
        "!pto.vreg<128xi16>", "!pto.mask<b32>", "!pto.mask<b32>",
    )
    graph = Graph(schemas, inputs)
    pto = ODSOps(graph, schemas)
    zero = pto.constant(value=AttrLiteral("0 : index"), result="index",
                        role="scalar")
    one = pto.constant(value=AttrLiteral("1 : index"), result="index",
                       role="scalar")
    wide = "!pto.vreg<64xi32>"
    widen = getattr(pto, unpack)
    lower = widen(graph.inputs[3], zero, result=wide, role="unpack")
    higher = widen(graph.inputs[3], one, result=wide, role="unpack")
    pto.vscatter(graph.inputs[0], graph.inputs[2], lower, graph.inputs[4],
                 role="memoryWrite")
    pto.vscatter(graph.inputs[1], graph.inputs[2], higher, graph.inputs[5],
                 role="memoryWrite")
    graph.finish((), ())
    return graph


def check_scatter_index_widening(schemas):
    """Prove the 16->32 index widening is a zero-extension.

    The legal VMI form has 32-bit values with 16-bit offsets.  Offsets at or
    above 0x8000 distinguish `pto.vzunpack` from a sign-extending widening, and
    the oracle must see the exact zero-extended element addresses.  A
    sign-extending control must produce different addresses.
    """
    data0 = b"".join(bytes(encode((lane * 7 + 1) & 0xFF, 4))
                     for lane in range(64))
    data1 = b"".join(bytes(encode((lane * 11 + 3) & 0xFF, 4))
                     for lane in range(64))
    index_values = [0x8000 + lane for lane in range(128)]
    index_data = b"".join(bytes(encode(value, 2)) for value in index_values)
    mask0 = PhysicalMask([lane % 7 != 0 for lane in range(64)])
    mask1 = PhysicalMask([lane % 5 != 0 for lane in range(64)])
    inputs = [PhysicalVector(data0, "f32"), PhysicalVector(data1, "f32"),
              PhysicalPointer("scatter_width", 0, 4),
              PhysicalVector(index_data, "i16"), mask0, mask1]
    expected = Counter(
        ("scatter_width", index_values[part * 64 + lane] * 4, 4)
        for part, mask in enumerate((mask0, mask1))
        for lane in range(64) if mask.lanes[lane])

    _, state = interpret(scatter_index_width_graph(schemas, "vzunpack"), inputs,
                         {"scatter_width": SinkMemory()})
    if Counter(state["writes"]) != expected:
        raise ValueError(
            "16->32 scatter index widening is not an exact zero-extension")

    _, signed = interpret(scatter_index_width_graph(schemas, "vsunpack"), inputs,
                          {"scatter_width": SinkMemory()})
    if Counter(signed["writes"]) == expected:
        raise ValueError(
            "sign-extending index widening produced the zero-extended addresses")
    return len(expected)


def check_two_store_state(schemas, tool):
    """Independent two-store proof with a dirty initial AR and real SQZN.

    Both sequences are low-precision carrier stores, so the input bitcast must
    not break the byte count.  Sequence A advances AR by its SQZN payload;
    sequence B starts after that, and its own `sprclr` must reset the carry so
    its bytes land at `dst_b + offset_b`, not at `base_b + SQZN_a`.
    """
    inputs, memories, payload_a, payload_b = two_store_inputs()
    graph = two_store_graph(schemas)
    outputs, state = interpret(graph, inputs, memories, ambient_ar=AMBIENT_AR)
    if outputs:
        raise ValueError("two-store graph unexpectedly returns values")
    expected = [(19, len(payload_a), len(payload_a)),
                (74, len(payload_b), len(payload_b))]
    if state["stores"] != expected:
        raise ValueError(
            f"two-store AR trace {state['stores']} differs from {expected}")
    memory_a = memories["two_store_a"]
    memory_b = memories["two_store_b"]
    if bytes(memory_a[19:19 + len(payload_a)]) != payload_a:
        raise ValueError("two-store first sequence payload differs")
    if bytes(memory_b[74:74 + len(payload_b)]) != payload_b:
        raise ValueError("two-store second sequence payload differs")
    resets = [trace for trace in state["traces"] if trace[0] == "sprclr"]
    if len(resets) != 2:
        raise ValueError("two-store graph did not reset AR for both sequences")

    # Control 1: without the explicit resets, the ambient/advanced AR shifts
    # both stores.  This is exactly the implicit state the oracle must model.
    shifted = two_store_graph(schemas, reset=False)
    _, shifted_state = interpret(shifted, inputs,
                                 {
                                     "two_store_a": memory_image("two_store_a"),
                                     "two_store_b": memory_image("two_store_b"),
                                 }, ambient_ar=AMBIENT_AR)
    shifted_expected = [
        (19 + AMBIENT_AR, len(payload_a), AMBIENT_AR + len(payload_a)),
        (74 + AMBIENT_AR + len(payload_a), len(payload_b),
         AMBIENT_AR + len(payload_a) + len(payload_b)),
    ]
    if shifted_state["stores"] != shifted_expected:
        raise ValueError(
            f"unreset AR trace {shifted_state['stores']} differs from "
            f"{shifted_expected}")

    # Control 2: a view between squeeze and store drops the SQZN coupling.
    coupled = two_store_graph(schemas, view=True)
    try:
        interpret(coupled, inputs,
                  {
                      "two_store_a": memory_image("two_store_a"),
                      "two_store_b": memory_image("two_store_b"),
                  }, ambient_ar=AMBIENT_AR)
    except ValueError as error:
        if "SQZN" not in str(error):
            raise
    else:
        raise ValueError("view-back store incorrectly kept the SQZN coupling")

    # Physical verification of the emitted two-store sequence.
    run(tool, TWO_STORE_PHYSICAL_MODULE,
        ("-verify-each", "-mlir-print-op-generic"))
    return state


VIEW_STORE_PHYSICAL_MODULE = """\
module attributes {pto.target_arch = "a5", pto.kernel_kind = #pto.kernel_kind<vector>} {
  func.func @view_back_store(
      %value: !pto.vreg<256xf8E4M3FN>,
      %mask: !pto.mask<b8>,
      %dst: !pto.ptr<f8E4M3FN, ub>,
      %off: index) attributes {pto.kernel} {
    pto.vecscope {
      %base = pto.addptr %dst, %off
          : !pto.ptr<f8E4M3FN, ub> -> !pto.ptr<f8E4M3FN, ub>
      pto.sprclr "AR"
      %view = pto.vbitcast %value
          : !pto.vreg<256xf8E4M3FN> -> !pto.vreg<256xi8>
      %squeezed = pto.vsqz %view, %mask
          : !pto.vreg<256xi8>, !pto.mask<b8> -> !pto.vreg<256xi8>
      %restored = pto.vbitcast %squeezed
          : !pto.vreg<256xi8> -> !pto.vreg<256xf8E4M3FN>
      %align = pto.init_align : !pto.align
      %align2 = pto.vstur %align, %restored, %base, "POST_UPDATE"
          : !pto.align, !pto.vreg<256xf8E4M3FN>, !pto.ptr<f8E4M3FN, ub> -> !pto.align
      pto.vstar %align2, %base
          : !pto.align, !pto.ptr<f8E4M3FN, ub>
    }
    return
  }
}
"""


# Representative LLVM probes for every physical recipe added by the 1028
# extension plus the 36 multi-chunk compress/compress_store rules, and for the
# pre-existing full-width `!pto.bf16x2` scatter recipe that was repaired to the
# same `i32` view (the old direct `bf16x2` graph was LLVM-illegal).  Each entry
# is (group, pattern, call expectations, forbidden substrings); a call
# expectation is (callee stem, minimum, maximum), where a maximum of None means
# "at least minimum".  The probes use the real generated graph, so a
# view/carrier regression fails here even when the physical verifier and the
# independent oracle both still pass.
LLVM_RECIPE_PROBES = (
    ("lowp_gather", "indexed_gather_bf16x2_i32_64",
     (("llvm.hivm.vgather2.bc.v64s32", 1, 1),
      ("llvm.hivm.vsel.v64i32", 1, 1),
      ("llvm.hivm.vstsx1.v64bf16x2", 1, 1)),
     ("llvm.hivm.vsel.v64bf16x2",)),
    ("lowp_gather", "indexed_gather_bf16x2_ui32_1",
     (("llvm.hivm.plt.b32.v300", 1, 1),
      ("llvm.hivm.pand.z", 1, 1),
      ("llvm.hivm.vgather2.bc.v64s32", 1, 1),
      ("llvm.hivm.vsel.v64i32", 1, 1)),
     ("llvm.hivm.vsel.v64bf16x2",)),
    ("fullwidth_packed_scatter", "indexed_scatter_bf16x2_i32_64",
     (("llvm.hivm.vscatter.v64s32.v300", 1, 1),),
     ("bfloat16", "llvm.hivm.vgather")),
    ("fullwidth_packed_scatter", "indexed_scatter_bf16x2_ui32_1",
     (("llvm.hivm.plt.b32.v300", 1, 1),
      ("llvm.hivm.pand.z", 1, 1),
      ("llvm.hivm.vscatter.v64s32.v300", 1, 1)),
     ("bfloat16",)),
    ("multichunk_expand", "indexed_expand_load_f32_128",
     (("llvm.hivm.vusqz.m.v64i32", 2, 2),
      ("llvm.hivm.vgather2.bc.v64f32", 2, 2),
      ("llvm.hivm.vdupm.z.v64i32", 2, None),
      ("llvm.hivm.vadd.s.x.v64i32", 2, None)),
     ()),
    ("multichunk_expand", "indexed_expand_load_f32_256",
     (("llvm.hivm.vusqz.m.v64i32", 4, 4),
      ("llvm.hivm.vgather2.bc.v64f32", 4, 4),
      ("llvm.hivm.vdupm.z.v64i32", 4, None),
      ("llvm.hivm.vadd.s.x.v64i32", 4, None)),
     ()),
    ("multichunk_expand", "indexed_expand_load_f16_256",
     (("llvm.hivm.vusqz.m.v128i16", 2, 2),
      ("llvm.hivm.vgather2.v300.v128f16", 2, 2),
      ("llvm.hivm.vdupm.z.v128i16", 2, None),
      ("llvm.hivm.vadd.s.x.v128i16", 2, None)),
     ()),
    ("byte_expand", "indexed_expand_load_i8_256",
     (("llvm.hivm.punpack", 2, 2),
      ("llvm.hivm.vusqz.m.v128i16", 2, 2),
      ("llvm.hivm.vgather2.v300.v256s8", 2, 2),
      ("llvm.hivm.vpack.x.v128i16", 2, 2),
      ("llvm.hivm.vor.x.v256i8", 1, 1),
      ("llvm.hivm.vdupm.z.v128i16", 2, 2),
      ("llvm.hivm.vadd.s.x.v128i16", 2, 2),
      ("llvm.hivm.vsel.v128i16", 1, 1),
      ("llvm.hivm.vsel.v256i8", 1, 1)),
     ()),
    ("byte_expand", "indexed_expand_load_i8_64",
     (("llvm.hivm.punpack", 1, 1),
      ("llvm.hivm.vusqz.m.v128i16", 1, 1),
      ("llvm.hivm.vgather2.v300.v256s8", 1, 1),
      ("llvm.hivm.vpack.x.v128i16", 1, 1),
      ("llvm.hivm.vor.x.v256i8", 0, 0),
      ("llvm.hivm.vdupm.z.v128i16", 0, 0),
      ("llvm.hivm.vadd.s.x.v128i16", 0, 0),
      ("llvm.hivm.vsel.v256i8", 1, 1)),
     ()),
    ("view_expand", "indexed_expand_load_bf16x2_i32_128",
     (("llvm.hivm.vusqz.m.v64i32", 2, 2),
      ("llvm.hivm.vgather2.bc.v64s32", 2, 2),
      ("llvm.hivm.vsel.v64i32", 3, 3),
      ("llvm.hivm.vstsx1.v64bf16x2", 2, 2)),
     ("llvm.hivm.vsel.v64bf16x2",)),
    ("view_expand", "indexed_expand_load_hif8x2_i16_256",
     (("llvm.hivm.vusqz.m.v128i16", 2, 2),
      ("llvm.hivm.vgather2.v300.v128s16", 2, 2),
      ("llvm.hivm.vsel.v128i16", 3, 3),
      ("llvm.hivm.vstsx1.v128i16", 2, 2)),
     ("llvm.hivm.vsel.v128hif8x2", "llvm.hivm.vstsx1.v128hif8x2")),
    ("multichunk_compress", "indexed_compress_f32_128",
     (("llvm.hivm.vci.v64i32", 2, 2),
      ("llvm.hivm.vsqz.x.v64i32", 2, 2),
      ("llvm.hivm.vusqz.m.v64i32", 1, 1),
      ("llvm.hivm.vsub.s.x.v64i32", 3, 3),
      ("llvm.hivm.vcmps.ge.s.z.v64i32", 3, 3),
      ("llvm.hivm.vcmps.lt.s.z.v64i32", 3, 3),
      ("llvm.hivm.vselr.v64i32", 3, 3),
      ("llvm.hivm.vstsx1.v64f32", 2, 2)),
     ("llvm.hivm.vselr.v64f32",)),
    ("multichunk_compress", "indexed_compress_f32_256",
     (("llvm.hivm.vci.v64i32", 4, 4),
      ("llvm.hivm.vsqz.x.v64i32", 4, 4),
      ("llvm.hivm.vusqz.m.v64i32", 3, 3),
      ("llvm.hivm.vsub.s.x.v64i32", 10, 10),
      ("llvm.hivm.vcmps.ge.s.z.v64i32", 10, 10),
      ("llvm.hivm.vcmps.lt.s.z.v64i32", 10, 10),
      ("llvm.hivm.vselr.v64i32", 10, 10),
      ("llvm.hivm.vstsx1.v64f32", 4, 4)),
     ("llvm.hivm.vselr.v64f32",)),
    ("multichunk_compress", "indexed_compress_bf16x2_128",
     (("llvm.hivm.vci.v64i32", 2, 2),
      ("llvm.hivm.vsqz.x.v64i32", 2, 2),
      ("llvm.hivm.vsub.s.x.v64i32", 3, 3),
      ("llvm.hivm.vselr.v64i32", 3, 3),
      ("llvm.hivm.vstsx1.v64bf16x2", 2, 2)),
     ("llvm.hivm.vselr.v64bf16x2", "llvm.hivm.vsqz.x.v64bf16x2")),
    ("multichunk_compress", "indexed_compress_i16_256",
     (("llvm.hivm.vci.v128i16", 2, 2),
      ("llvm.hivm.vsqz.x.v128i16", 2, 2),
      ("llvm.hivm.vusqz.m.v128i16", 1, 1),
      ("llvm.hivm.vsub.s.x.v128i16", 3, 3),
      ("llvm.hivm.vcmps.ge.s.z.v128i16", 3, 3),
      ("llvm.hivm.vcmps.lt.s.z.v128i16", 3, 3),
      ("llvm.hivm.vselr.v128i16", 3, 3),
      ("llvm.hivm.vstsx1.v128i16", 2, 2)),
     ()),
    ("multichunk_compress_store", "indexed_compress_store_f32_128",
     (("llvm.hivm.sprclr", 1, 1),
      ("llvm.hivm.init.vector.align.data", 1, 1),
      ("llvm.hivm.vsqz.x.v64f32", 2, 2),
      ("llvm.hivm.vstur", 2, 2),
      ("llvm.hivm.vstar", 1, 1)),
     ()),
    ("multichunk_compress_store", "indexed_compress_store_f32_256",
     (("llvm.hivm.sprclr", 1, 1),
      ("llvm.hivm.init.vector.align.data", 1, 1),
      ("llvm.hivm.vsqz.x.v64f32", 4, 4),
      ("llvm.hivm.vstur", 4, 4),
      ("llvm.hivm.vstar", 1, 1)),
     ()),
    ("multichunk_compress_store", "indexed_compress_store_hif8x2_256",
     (("llvm.hivm.sprclr", 1, 1),
      ("llvm.hivm.init.vector.align.data", 1, 1),
      ("llvm.hivm.vsqz.x.v128i16", 2, 2),
      ("llvm.hivm.vstur", 2, 2),
      ("llvm.hivm.vstar", 1, 1)),
     ("llvm.hivm.vsqz.x.v128hif8x2",)),
    ("multichunk_compress_store", "indexed_compress_store_bf16x2_128",
     (("llvm.hivm.sprclr", 1, 1),
      ("llvm.hivm.init.vector.align.data", 1, 1),
      ("llvm.hivm.vsqz.x.v64i32", 2, 2),
      ("llvm.hivm.vstur", 2, 2),
      ("llvm.hivm.vstar", 1, 1)),
     ("llvm.hivm.vsqz.x.v64bf16x2",)),
)


def resolve_ptoas(tool):
    ptoas = Path(tool).resolve().parents[2] / "tools/ptoas/ptoas"
    if not ptoas.is_file():
        raise ValueError(f"ptoas is required for LLVM evidence: {ptoas}")
    return str(ptoas)


def emit_llvm(ptoas, module, label):
    with tempfile.NamedTemporaryFile("w", suffix=".pto", delete=False) as source:
        source.write(module)
        path = source.name
    try:
        result = subprocess.run(
            (ptoas, "--pto-arch=a5", "--pto-backend=vpto",
             "--emit-vpto-llvm-ir", path, "-o", "-"),
            text=True, capture_output=True, timeout=300, check=False)
    finally:
        Path(path).unlink(missing_ok=True)
    if result.returncode:
        raise ValueError(
            f"ptoas LLVM emission failed for {label}:\n{result.stderr[:6000]}")
    return result.stdout


def llvm_definitions(text):
    matches = list(re.finditer(r"define void @([^(]+)\(", text))
    definitions = {}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        definitions[match.group(1)] = text[match.start():end]
    return definitions


def recipe_function(definitions, pattern):
    found = [body for name, body in definitions.items()
             if name == pattern or name.startswith(f"{pattern}_mix")]
    if len(found) != 1:
        raise ValueError(
            f"LLVM recipe {pattern}: expected one definition, found {len(found)}")
    return found[0]


def recipe_kernel(rule, graph):
    """Wrap one generated graph in a kernel-shaped function for ptoas."""
    body = graph.mlir_function("probe").splitlines()[1:-2]
    # `pto.sprclr` (and therefore every compress_store graph) is only valid
    # inside a vecscope control sequence, just like a real kernel.
    if any(node.op == "pto.sprclr" for node in graph.nodes):
        body = ["    pto.vecscope {", *body, "    }"]
    lines = [f"  func.func @{rule.pattern}("]
    arguments = [f"      {value.name}: {value.type}" for value in graph.inputs]
    if not graph.outputs:
        lines.append(",\n".join(arguments) + ") attributes {pto.kernel} {")
        lines.extend(body)
        lines.extend(("    return", "  }"))
        return "\n".join(lines)
    element = rule.results[0].element
    bits = STORAGE_BITS[element]
    arguments.extend((f"      %dst: !pto.ptr<{element}, ub>",
                      "      %off0: index)"))
    lines.append(",\n".join(arguments) + " attributes {pto.kernel} {")
    lines.extend(body)
    lines.append(f'    %all = pto.pset_b{bits} "PAT_ALL" : !pto.mask<b{bits}>')
    for output in graph.outputs:
        lines.append(
            f"    pto.vsts {output.name}, %dst[%off0], %all : "
            f"{output.type}, !pto.ptr<{element}, ub>, !pto.mask<b{bits}>")
    lines.extend(("    return", "  }"))
    return "\n".join(lines)


def check_llvm_recipes(tool, registry, schemas, active):
    """Emit LLVM for every new physical recipe and validate its callees.

    Each probe is emitted as its own kernel module.  The untyped
    `llvm.hivm.vstur` declaration embeds the payload vector type, so several
    store recipes with different carrier widths cannot share a module.

    Register `compress` squeezes must carry the non-store hint (`i32 0`);
    `compress_store` squeezes must carry the direct-store hint (`i32 1`) and
    feed a `vstur`.  This is a second, independent check of the SQZN coupling
    on the real generated graph, not just on the synthetic state sequences.
    """
    rules = {rule.pattern: rule for rule in registry.rules}
    missing = {pattern for _, pattern, _, _ in LLVM_RECIPE_PROBES} - set(rules)
    if missing:
        raise ValueError(f"LLVM recipe probes reference unknown patterns: {missing}")
    ptoas = resolve_ptoas(tool)
    groups = Counter()
    for group, pattern, expectations, forbidden in LLVM_RECIPE_PROBES:
        graph = make_graph(rules[pattern], schemas, active)
        module = (
            'module attributes {pto.target_arch = "a5", '
            'pto.kernel_kind = #pto.kernel_kind<vector>} {\n'
            + recipe_kernel(rules[pattern], graph) + "\n}\n")
        definitions = llvm_definitions(emit_llvm(ptoas, module, pattern))
        body = recipe_function(definitions, pattern)
        for callee, minimum, maximum in expectations:
            count = body.count(callee)
            if count < minimum or (maximum is not None and count > maximum):
                raise ValueError(
                    f"LLVM recipe {pattern}: {callee} count {count} outside "
                    f"[{minimum}, {maximum}]")
        for token in forbidden:
            if token in body:
                raise ValueError(f"LLVM recipe {pattern}: unexpected {token}")
        squeezes = [line for line in body.splitlines()
                    if "llvm.hivm.vsqz" in line and "declare" not in line]
        if pattern.startswith("indexed_compress_store_"):
            hint = 1
            stores = [line for line in body.splitlines()
                      if "llvm.hivm.vstur" in line and "declare" not in line]
            for line in squeezes:
                if not line.rstrip().endswith(f"i32 {hint})"):
                    raise ValueError(
                        f"LLVM recipe {pattern}: expected store-coupled VSQZ "
                        f"hint {hint}, got: {line}")
                match = re.search(
                    r"(%[A-Za-z0-9_.]+) = call .*llvm\.hivm\.vsqz", line)
                if not match or not any(
                        f"{match.group(1)}," in call for call in stores):
                    raise ValueError(
                        f"LLVM recipe {pattern}: VSQZ is not a direct vstur "
                        f"value: {line}")
        elif pattern.startswith("indexed_compress_"):
            for line in squeezes:
                if not line.rstrip().endswith("i32 0)"):
                    raise ValueError(
                        f"LLVM recipe {pattern}: register compress VSQZ must "
                        f"not set the store hint, got: {line}")
        groups[group] += 1
    return groups


def check_tf32_llvm(tool, registry, schemas, active):
    """Require real typed LLVM emission for every TF32 indexed signature."""
    rules = [rule for rule in registry.rules
             if any(isinstance(spec, VRegSpec) and spec.element == "tf32"
                    for spec in (*rule.sources, *rule.results))]
    counts = Counter(rule.op for rule in rules)
    # The memref expand port shares the pointer physical graph, so each of the
    # seven TF32 pointer signatures also has a memref signature.
    expected = {"pto.vmi.gather": 14, "pto.vmi.scatter": 14,
                "pto.vmi.expand_load": 14, "pto.vmi.compress": 7,
                "pto.vmi.compress_store": 7}
    if counts != expected:
        raise ValueError(f"TF32 indexed LLVM domain mismatch: {counts}")
    callees = {"pto.vmi.gather": "llvm.hivm.vgather2.bc.v64s32",
               "pto.vmi.scatter": "llvm.hivm.vscatter.v64s32.v300",
               "pto.vmi.expand_load": "llvm.hivm.vgather2.bc.v64s32",
               "pto.vmi.compress": "llvm.hivm.vsqz.x.v64i32",
               "pto.vmi.compress_store": "llvm.hivm.vsqz.x.v64i32"}
    ptoas = resolve_ptoas(tool)
    for rule in rules:
        graph = make_graph(rule, schemas, active)
        module = ('module attributes {pto.target_arch = "a5", '
                  'pto.kernel_kind = #pto.kernel_kind<vector>} {\n'
                  + recipe_kernel(rule, graph) + "\n}\n")
        body = recipe_function(
            llvm_definitions(emit_llvm(ptoas, module, rule.pattern)), rule.pattern)
        calls = [line for line in body.splitlines() if "call " in line]
        if not any(callees[rule.op] in line for line in calls):
            raise ValueError(f"{rule.pattern}: missing typed storage callee")
        if any("llvm.hivm." in line and "tf32" in line for line in calls):
            raise ValueError(f"{rule.pattern}: unresolved TF32 storage ABI")
        if "<64 x i32>" not in body:
            raise ValueError(f"{rule.pattern}: missing 32-bit storage carrier")
    return len(rules)


def llvm_evidence(tool):
    """Lower the explicit state sequences to LLVM and inspect the hints."""
    ptoas = resolve_ptoas(tool)
    modules = [
        ("8", TWO_STORE_PHYSICAL_MODULE, 2, 1),
        ("16", SINGLE_STORE_PHYSICAL_MODULE.format(
            element="!pto.hif8x2", lanes=128, bits=16, carrier="i16"), 1, 1),
        ("32", SINGLE_STORE_PHYSICAL_MODULE.format(
            element="!pto.bf16x2", lanes=64, bits=32, carrier="i32"), 1, 1),
        # Contrast probe: restoring the original type between squeeze and
        # store drops the VSQZ store hint and therefore SQZN.
        ("view", VIEW_STORE_PHYSICAL_MODULE, 1, 0),
    ]
    total_reset = total_vstur = total_vsqz = 0
    view_hint = None
    for label, module, expected, hint in modules:
        llvm = emit_llvm(ptoas, module, f"carrier {label}")
        vsqz = [line for line in llvm.splitlines()
                if "llvm.hivm.vsqz" in line and "declare" not in line]
        vstur = [line for line in llvm.splitlines()
                 if "llvm.hivm.vstur" in line and "declare" not in line]
        reset = [line for line in llvm.splitlines()
                 if "llvm.hivm.sprclr" in line and "declare" not in line]
        if len(reset) != expected or len(vstur) != expected or len(vsqz) != expected:
            raise ValueError(
                f"carrier {label}: unexpected LLVM state ops resets={len(reset)} "
                f"vsqz={len(vsqz)} vstur={len(vstur)}")
        for line in vsqz:
            if not line.rstrip().endswith(f"i32 {hint})"):
                raise ValueError(
                    f"carrier {label}: expected VSQZ store hint {hint}, got: "
                    f"{line}")
            match = re.search(r"(%[A-Za-z0-9_.]+) = call .*llvm\.hivm\.vsqz", line)
            if not match:
                raise ValueError(f"carrier {label}: cannot identify vsqz: {line}")
            result_name = match.group(1)
            if not any("llvm.hivm.vstur(" in call and
                       f"{result_name}," in call for call in vstur):
                raise ValueError(
                    f"carrier {label}: vsqz {result_name} is not the direct "
                    f"vstur value: {line}")
        if label == "view":
            view_hint = hint
        total_reset += len(reset)
        total_vstur += len(vstur)
        total_vsqz += len(vsqz)
    return total_reset, total_vstur, total_vsqz, view_hint


def compare_legacy_partitions(tool, graph_functions, rules):
    """Compare executable legacy signatures; partition non-equivalent classes.

    This diagnostic requires a pre-takeover binary: once the indexed roots are
    in ``DEFAULT_ROOTS``, the unflagged ``-vmi-to-vpto`` pipeline selects the
    generated graphs and no longer exposes the old defects.  It remains
    available through ``--legacy-defects`` for a binary that still routes these
    roots through the native emitters.

    The legacy path is an oracle only where it is both executable and
    equivalent.  It is excluded for:

    * partial-chunk gather signatures, where the old path has no prefix guard
      and may read active padding mask lanes;
    * 32-bit partial-count gather and 16-bit/static expand_load shapes, where
      the old preflight rejects a runtime mask;
    * non-`ui16` gather index spellings, and `!pto.bf16x2` gather/expand_load,
      where the old path emits a physically rejected `pto.vsel`;
    * every `compress_store`, because the old path has no SPR-AR reset and does
      not keep VSQZ store-coupled.

    Every partition still runs the physical verifier and the independent
    byte-level/read oracle, with active padding mask lanes and a dirty ambient
    AR.
    """
    partitions = classify_legacy_rules(rules)
    for name in LEGACY_PARTITIONS:
        if not partitions[name]:
            raise ValueError(f"legacy partition {name} is unexpectedly empty")
    compare_executable_legacy(tool, graph_functions,
                              partitions["executable"])
    probe_legacy_rejections(tool,
                            partitions["compress_lowprecision_vsqz"],
                            partitions["compress_partial_chunk"],
                            partitions["compress_store_state"])
    probe_indexed_legacy_gaps(tool, partitions)
    check_native_store_discrepancy(tool,
                                   partitions["compress_store_state"])
    return partitions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool")
    parser.add_argument("--assigned", action="store_true",
                        help="also require generated lowering after layout assignment")
    parser.add_argument("--unassigned", action="store_true",
                        help="also test each distinct layout-stripped logical "
                             "signature through default assignment and lowering")
    parser.add_argument("--default", action="store_true",
                        help="also compare the default assignment/lowering DAG "
                             "with every generated graph")
    parser.add_argument("--legacy-defects", action="store_true",
                        help="probe historical native-rejection partitions; "
                             "only meaningful with a pre-takeover binary")
    parser.add_argument("--memref-fixtures", type=Path, metavar="PATH",
                        help="write real identity-memref logical roots for the "
                             "post-rebuild adapter/default run")
    args = parser.parse_args()
    tool = resolve_tool(args.tool)
    schemas = load_schemas(Path(tool).resolve().parents[2] / "vmipat/PTOOps.json")

    registry = Registry(LEGAL_ELEMENT_COUNTS)
    active = ContextVar("indexed_memory_graph")
    indexed_memory.register(
        registry.pattern, VReg, Mask, Scalar, N,
        ODSOps(lambda: active.get(), schemas), physical_type)
    validate_unique_signatures(registry.rules)

    counts = Counter(rule.op for rule in registry.rules)
    if len(registry.rules) != EXPECTED_RULES or dict(counts) != EXPECTED_ROOTS:
        raise ValueError(
            f"indexed family changed: {len(registry.rules)} rules, {dict(counts)}")

    byte_elements = {element for element, bits in STORAGE_BITS.items()
                     if bits == 8}
    expand_rules = [rule for rule in registry.rules
                    if rule.op == "pto.vmi.expand_load"]
    byte_pointer = [rule for rule in expand_rules
                    if rule.results[0].element in byte_elements
                    and not isinstance(rule.sources[0], IdentityMemRefSpec)]
    byte_memref = [rule for rule in expand_rules
                   if rule.results[0].element in byte_elements
                   and isinstance(rule.sources[0], IdentityMemRefSpec)]
    wide_memref = [rule for rule in expand_rules
                   if rule.results[0].element not in byte_elements
                   and isinstance(rule.sources[0], IdentityMemRefSpec)]
    if (len(byte_pointer), len(byte_memref), len(wide_memref)) != (91, 91, 70):
        raise ValueError(
            f"expand-load domain changed: byte_ptr={len(byte_pointer)} "
            f"byte_memref={len(byte_memref)} wide_memref={len(wide_memref)}")
    catalog_rules = list(registry.rules)
    byte_carry_rules = [rule for rule in expand_rules
                        if rule.results[0].element in byte_elements
                        and rule.count > 128]
    print(f"INDEXED_MEMORY_CATALOG required={len(catalog_rules)} complete=yes")

    # The physical `pto.vsqz` domain is exactly the 8/16/32-bit storage
    # element types.  Every one is covered through an explicit same-width
    # integer carrier when the element itself is low-precision, and every
    # legal logical count is registered, including counts that span more than
    # one contiguous physical chunk.
    if set(indexed_memory.COMPRESS_ELEMENTS) != set(STORAGE_BITS):
        raise ValueError("compress element domain does not cover every storage type")
    compress_domain = {
        (rule.op, rule.sources[0].element, rule.count, rule.sources[0].layout)
        for rule in registry.rules if rule.op in COMPRESS_ROOTS
    }
    required_domain = {
        (root, element, count, "contiguous")
        for root in COMPRESS_ROOTS
        for element in STORAGE_BITS
        for count in LEGAL_ELEMENT_COUNTS
    }
    if compress_domain != required_domain:
        raise ValueError(
            f"compress contract domain changed: missing "
            f"{sorted(required_domain - compress_domain)[:8]}, extra "
            f"{sorted(compress_domain - required_domain)[:8]}")

    # Independently require every legal count for native TF32 storage reads.
    # Checking signatures rather than totals catches a missing case even if a
    # different case accidentally replaces it in the registration loops.
    tf32_reads = {
        (rule.op, rule.count, tuple(spec.element for spec in rule.sources
                                  if isinstance(spec, VRegSpec)))
        for rule in registry.rules
        if rule.op in ("pto.vmi.gather", "pto.vmi.expand_load")
        and any(isinstance(spec, VRegSpec) and spec.element == "tf32"
                for spec in rule.results)
    }
    required_tf32_reads = {
        ("pto.vmi.gather", count, (index, "tf32"))
        for count in LEGAL_ELEMENT_COUNTS for index in ("i32", "ui32")
    } | {
        ("pto.vmi.expand_load", count, ("tf32",))
        for count in LEGAL_ELEMENT_COUNTS
    }
    if tf32_reads != required_tf32_reads:
        raise ValueError(f"TF32 indexed read domain changed: {tf32_reads}")

    fragments = []
    semantics = []
    gather_guards = 0
    expand_guards = 0
    multichunk_rules = 0
    multichunk_sweeps = 0
    compress_rules = 0
    compress_sweeps = 0
    compress_store_rules = 0
    compress_store_sweeps = 0
    for rule in registry.rules:
        graph = make_graph(rule, schemas, active)
        check_state_setup(rule, graph)
        if rule.op in ("pto.vmi.gather", "pto.vmi.expand_load"):
            contracts = [value for _, value in rule.operand_conditions
                         if value == "exact_masked_read"]
            if contracts != ["exact_masked_read"]:
                raise ValueError(
                    f"{rule.pattern}: runtime indexed read lacks the exact "
                    f"masked contract")
        operations = {node.op for node in graph.nodes}
        guarded = any(op.startswith("pto.plt_b") for op in operations) and \
            "pto.pand" in operations
        if rule.op == "pto.vmi.gather" and guarded:
            gather_guards += 1
        if rule.op == "pto.vmi.expand_load" and guarded:
            expand_guards += 1
        fragments.append(verification_fragment(graph, rule.pattern))
        inputs, reference, pointer_identities = input_specs(rule)
        memories = {identity: memory_image(identity)
                    for identity in pointer_identities}
        outputs, state = interpret(graph, inputs, memories, ambient_ar=AMBIENT_AR)
        check_semantics(rule, graph, outputs, reference, memories, state)
        multichunk_parts, multichunk_sweep = check_multichunk_expand(
            rule, graph, schemas, inputs, memories, reference)
        if multichunk_parts:
            multichunk_rules += 1
            multichunk_sweeps += multichunk_sweep
        compress_parts, compress_sweep = check_multichunk_compress(
            rule, graph, inputs, memories, reference)
        if compress_parts:
            compress_rules += 1
            compress_sweeps += compress_sweep
        store_parts, store_sweep = check_multichunk_compress_store(
            rule, graph, inputs, memories, reference)
        if store_parts:
            compress_store_rules += 1
            compress_store_sweeps += store_sweep
        # Partial single-chunk representatives: exercise all-false, all-true,
        # alternating and boundary masks with active physical padding lanes.
        if rule.pattern == "indexed_compress_f32_8":
            compress_sweeps += check_multichunk_mask_sweep(rule, graph)
        if rule.pattern == "indexed_compress_store_f32_8":
            compress_store_sweeps += check_multichunk_mask_sweep(rule, graph)
        semantics.append(rule.pattern)

    physical_module = "module {\n" + "\n".join(fragments) + "\n}\n"
    physical_generic = run(
        tool, physical_module, ("-verify-each", "-mlir-print-op-generic"))
    graph_functions = parse_functions(physical_generic)

    catalog_logical_module = native_module(catalog_rules)
    # Historical rejection checks are meaningful only against a pre-takeover
    # binary.  Once the indexed roots are default graphs, the unflagged
    # lowering is generated and those probes would test the new path, not the
    # old defects.  Keep them behind an explicit diagnostic flag.
    if args.legacy_defects:
        partitions = compare_legacy_partitions(
            tool, graph_functions, catalog_rules)
        print(f"INDEXED_MEMORY_LEGACY executable={len(partitions['executable'])} "
              f"lowprecision_vsqz={len(partitions['compress_lowprecision_vsqz'])} "
              f"partial={len(partitions['compress_partial_chunk'])} "
              f"store_state={len(partitions['compress_store_state'])} "
              f"gather_guard={len(partitions['gather_guard_gap'])} "
              f"gather_partial={len(partitions['gather_partial_chunk'])} "
              f"gather_index={len(partitions['gather_index_alias'])} "
              f"gather_lowp={len(partitions['gather_low_precision'])} "
              f"scatter_index={len(partitions['scatter_index_width'])} "
              f"expand_static={len(partitions['expand_static_only'])} "
              f"expand_lowp={len(partitions['expand_low_precision'])}")
    print(f"INDEXED_MEMORY_GUARDS gather_prefix={gather_guards} "
          f"expand_prefix={expand_guards} padding_lanes=active")
    print(f"INDEXED_MEMORY_MULTICHUNK expand_rules={multichunk_rules} "
          f"byte_carry_rules={len(byte_carry_rules)} rebase_negative=pass "
          f"byte_carry_negative=pass mask_sweeps={multichunk_sweeps} "
          f"padding_lanes=active")
    print(f"INDEXED_MEMORY_COMPRESS compress_rules={compress_rules} "
          f"compress_store_rules={compress_store_rules} "
          f"placement_negative=pass store_chain_negative=pass "
          f"mask_sweeps={compress_sweeps + compress_store_sweeps} "
          f"padding_lanes=active")
    widened = check_scatter_index_widening(schemas)
    print(f"INDEXED_MEMORY_SCATTER_INDEX widened={widened} "
          f"zero_extend=pass sign_extend=rejected")
    state = check_two_store_state(schemas, tool)
    print(f"INDEXED_MEMORY_AR two_store=pass ambient={AMBIENT_AR} "
          f"stores={len(state['stores'])} resets=2")
    resets, stores, squeezes, view_hint = llvm_evidence(tool)
    print(f"INDEXED_MEMORY_LLVM two_store=pass carriers=8,16,32 "
          f"sprclr={resets} vstur={stores} vsqz={squeezes} sqzn_hint=1 "
          f"view_hint={view_hint}")
    recipe_groups = check_llvm_recipes(tool, registry, schemas, active)
    group_text = " ".join(f"{group}={recipe_groups[group]}"
                          for group in sorted(recipe_groups))
    print(f"INDEXED_MEMORY_LLVM_RECIPES recipes={len(LLVM_RECIPE_PROBES)} "
          f"{group_text} emitted=pass")
    tf32_count = check_tf32_llvm(tool, registry, schemas, active)
    print(f"INDEXED_MEMORY_TF32 signatures={tf32_count} typed_llvm=pass")
    if args.memref_fixtures:
        fixture_count, fixture_path = generate_memref_fixtures(
            tool, registry.rules, args.memref_fixtures)
        print(f"INDEXED_MEMORY_MEMREF_FIXTURES roots={fixture_count} "
              f"verified=pass path={fixture_path}")
    if args.assigned:
        generated = run(tool, catalog_logical_module,
                        ("-vmi-layout-assignment", "-vmi-to-vpto",
                         "-verify-each", "-mlir-print-op-generic"))
        if '"pto.vmi.' in generated or "unrealized_conversion_cast" in generated:
            raise ValueError("generated assigned lowering left VMI or bridge operations")
        compare_with_native(graph_functions, parse_functions(generated),
                            catalog_rules)
        print(f"INDEXED_MEMORY_ASSIGNED generated=pass "
              f"rules={len(catalog_rules)}")

    if args.unassigned:
        signatures = verify_unassigned(tool, catalog_rules)
        print(f"INDEXED_MEMORY_UNASSIGNED signatures={signatures} "
              f"assigned=pass lowering=pass")

    if args.default:
        signatures = verify_unassigned(tool, catalog_rules,
                                       graph_functions=graph_functions)
        print(f"INDEXED_MEMORY_DEFAULT_UNASSIGNED signatures={signatures} "
              f"assigned=pass lowering=pass dag=pass")
        compare_default_pipeline(tool, catalog_logical_module, graph_functions,
                                 catalog_rules)
        print(f"INDEXED_MEMORY_DEFAULT rules={len(catalog_rules)} "
              f"assignment=pass lowering=pass dag=pass residual=pass")

    roots = ",".join(f"{root.removeprefix('pto.vmi.')}:{counts[root]}"
                     for root in sorted(counts))
    print(f"INDEXED_MEMORY_CHECK rules={len(registry.rules)} roots={roots} "
          f"physical=pass oracle=pass semantics=pass")




# ---------------------------------------------------------------------------
# Non-contiguous indexed layout family acceptance
# ---------------------------------------------------------------------------

def verify_forced_lowering(tool, rules, graph_functions):
    """Force each root's own selected rule through the real lowering."""
    selected = native_module(rules, selected=True)
    lowered = run(tool, selected, ("-vmi-to-vpto", "-verify-each",
                                   "-mlir-print-op-generic"))
    check_lowering_residual(lowered, "forced root")
    compare_with_native(graph_functions, parse_functions(lowered), rules)


def _selected_rule(block, candidates, rule):
    ids = re.findall(r'pto\.vmipat\.selected = "([^"]+)"', "\n".join(block))
    if len(ids) != 1:
        raise ValueError(
            f"{rule.pattern}: expected one selected ID, got {ids}")
    candidate = candidates.get(ids[0])
    if candidate is None:
        raise ValueError(
            f"{rule.pattern}: selected unknown candidate {ids[0]!r}")
    return candidate


def _append_result(graph, op, operands, result_types, role, attrs=()):
    results = tuple(Value(f"%v{graph._next_result + index}", typ)
                    for index, typ in enumerate(result_types))
    graph._next_result += len(results)
    graph.nodes.append(Node(op, tuple(operands), tuple(attrs), results, role))
    return results


def _all_false_mask(graph, typ):
    match = re.fullmatch(r"!pto\.mask<b(\d+)>", typ)
    if match is None:
        raise ValueError(f"unsupported mask bridge type {typ}")
    return _append_result(graph, f"pto.pset_b{match.group(1)}", (), (typ,),
                          "predicateSetup", (("pattern", "PAT_ALLF"),))


def _generic_block(tool, graph, pattern):
    fragment = verification_fragment(graph, pattern)
    output = run(tool, "module {\n" + fragment + "\n}\n",
                 ("-verify-each", "-mlir-print-op-generic"))
    return parse_functions(output)[f"fragment_{pattern}"]


def _rejects_numerically(rule, graph):
    inputs, reference, identities = input_specs(rule)
    memories = {identity: memory_image(identity) for identity in identities}
    try:
        outputs, state = interpret(graph, inputs, memories, ambient_ar=AMBIENT_AR)
        check_semantics(rule, graph, outputs, reference, memories, state)
    except (ValueError, KeyError, IndexError):
        return True
    return False


def run_composition_controls(tool, root, candidate, candidate_graph, sources,
                             results, bridge_graphs, schemas, active):
    """Prove the composition oracle rejects wrong bridges and write loss.

    The controls are real composition graphs, not synthetic summary checks:
    each one rebuilds the ABI-rooted graph, then rewires one value/index/mask
    bridge or duplicates/removes one memory write, and requires both a DAG
    difference and a numeric/semantic rejection.
    """
    base = composition_graph(root, candidate, candidate_graph, sources,
                             results, schemas, active, bridge_graphs)
    base_block = _generic_block(tool, base, root.pattern)
    base_key = canonical_block(base_block)
    controls = {}

    def verify(name, graph, allow_verifier_reject=False):
        try:
            block = _generic_block(tool, graph, root.pattern)
        except ValueError:
            if not allow_verifier_reject:
                raise
            controls[name] = "REJECTED"
            return
        if canonical_block(block) == base_key:
            raise ValueError(f"{root.pattern}: {name} control did not change the DAG")
        if not _rejects_numerically(root, graph):
            raise ValueError(f"{root.pattern}: {name} control was accepted")
        controls[name] = "REJECTED"

    vreg_ports = [index for index, spec in enumerate(root.sources)
                  if isinstance(spec, VRegSpec)]
    mask_ports = [index for index, spec in enumerate(root.sources)
                  if isinstance(spec, MaskSpec)]
    if len(vreg_ports) >= 2:
        value_port, index_port = vreg_ports[0], vreg_ports[1]
        value_types = port_types(candidate.sources[value_port], candidate.count)
        index_types = port_types(candidate.sources[index_port], candidate.count)
        value_element = candidate.sources[value_port].element
        index_element = candidate.sources[index_port].element
        interchangeable = (len(value_types) == len(index_types) and
                           STORAGE_BITS[value_element] == STORAGE_BITS[index_element])

        def wrong_value(graph, ports, _bridges):
            ports = list(ports)
            ports[value_port] = tuple(
                _append_result(graph, "pto.vbitcast", (source,), (typ,), "view")[0]
                for source, typ in zip(ports[index_port], value_types))
            return tuple(ports)

        def wrong_index(graph, ports, _bridges):
            ports = list(ports)
            ports[index_port] = tuple(
                _append_result(graph, "pto.vbitcast", (source,), (typ,), "view")[0]
                for source, typ in zip(ports[value_port], index_types))
            return tuple(ports)

        if interchangeable:
            verify("wrong_value_bridge", composition_graph(
                root, candidate, candidate_graph, sources, results, schemas,
                active, bridge_graphs, source_override=wrong_value))
            verify("wrong_index_bridge", composition_graph(
                root, candidate, candidate_graph, sources, results, schemas,
                active, bridge_graphs, source_override=wrong_index))
    if mask_ports:
        mask_port = mask_ports[0]
        mask_types = port_types(candidate.sources[mask_port], candidate.count)

        def wrong_mask(graph, ports, _bridges):
            ports = list(ports)
            ports[mask_port] = tuple(_all_false_mask(graph, typ)[0]
                                     for typ in mask_types)
            return tuple(ports)

        verify("wrong_mask_bridge", composition_graph(
            root, candidate, candidate_graph, sources, results, schemas,
            active, bridge_graphs, source_override=wrong_mask))

    semantic_writes = ("pto.vstur", "pto.vscatter")
    write_index = next((index for index, node in enumerate(base.nodes)
                        if node.role == "memoryWrite" and node.op in semantic_writes),
                       None)
    if write_index is None:
        write_index = next((index for index, node in enumerate(base.nodes)
                            if node.role == "memoryWrite"), None)
    if write_index is not None:
        duplicate = copy.copy(base)
        duplicate.nodes = list(base.nodes)
        victim = duplicate.nodes[write_index]
        _append_result(duplicate, victim.op, victim.operands,
                       tuple(value.type for value in victim.results),
                       victim.role, victim.attrs)
        verify("duplicate_memory_write", duplicate, allow_verifier_reject=True)

        missing = copy.copy(base)
        missing.nodes = list(base.nodes)
        del missing.nodes[write_index]
        verify("missing_memory_write", missing, allow_verifier_reject=True)
    return controls


def port_types(spec, count):
    """Physical part types for one spec, including memref ABI adapters."""
    if isinstance(spec, (IdentityMemRefSpec, ContiguousMemRefSpec)):
        return (spec.type,)
    return parts(spec, count)


def verify_natural_composition(tool, rules, assigned, candidates, flags,
                               schemas, active, label, bridge_cache,
                               ensure_state, stats):
    """Validate ABI -> bridges -> selected candidate -> ABI result bridges.

    The selected rule is read from the real assignment output, the bridges it
    requires are checked against the real assigned IR, and the expected DAG is
    rebuilt from the bridge/candidate rules rather than from the lowered text.
    Numeric interpretation then consumes the original ABI inputs through that
    composition, which has just been proven equal to the real lowering.
    """
    assigned_functions = parse_functions(assigned)
    plans = []
    selected = []
    for index, rule in enumerate(rules):
        name = f"f{index}"
        block = assigned_functions.get(name)
        if block is None:
            raise ValueError(f"{rule.pattern}: assignment lost the root")
        candidate = _selected_rule(block, candidates, rule)
        sources, results = verify_bridge_insertion(block, rule, candidate)
        selected.append((rule, candidate, sources, results))
        plans.extend(bridge for bridge in (*sources, *results)
                     if bridge is not None)
    bridge_graphs = {}
    if plans:
        if not ensure_state.get("loaded"):
            ensure_state["rules"] = ensure_candidates(schemas, active)
            ensure_state["loaded"] = True
            stats["bridge_catalog"] = len(ensure_state["rules"])
        bridge_graphs = query_bridge_rules(
            tool, plans, ensure_state["rules"], bridge_cache)
    expected_fragments = []
    expected_graphs = []
    for rule, candidate, sources, results in selected:
        candidate_graph = build_rule_graph(candidate, schemas, active)
        graph = composition_graph(rule, candidate, candidate_graph, sources,
                                  results, schemas, active, bridge_graphs)
        bridge_count = sum(bridge is not None for bridge in (*sources, *results))
        if (not stats.get("controls_done") and bridge_count >= 1 and
                rule.op in ("pto.vmi.scatter", "pto.vmi.compress_store")):
            stats["controls"] = run_composition_controls(
                tool, rule, candidate, candidate_graph, sources, results,
                bridge_graphs, schemas, active)
            stats["controls_done"] = True
        expected_fragments.append(verification_fragment(graph, rule.pattern))
        expected_graphs.append(graph)
    expected = parse_functions(run(
        tool, "module {\n" + "\n".join(expected_fragments) + "\n}\n",
        ("-verify-each", "-mlir-print-op-generic")))
    lowered = run(tool, assigned, (*flags, "-vmi-to-vpto", "-verify-each",
                                   "-mlir-print-op-generic"))
    check_lowering_residual(lowered, f"{label} natural")
    compare_with_native(expected, parse_functions(lowered), rules)
    for rule, graph in zip(rules, expected_graphs):
        inputs, reference, identities = input_specs(rule)
        memories = {identity: memory_image(identity)
                    for identity in identities}
        outputs, state = interpret(graph, inputs, memories, ambient_ar=AMBIENT_AR)
        check_semantics(rule, graph, outputs, reference, memories, state)
    stats["compositions"] += len(rules)
    stats["bridges"] += len({bridge for bridge in plans if bridge is not None})


if __name__ == "__main__":
    main()
