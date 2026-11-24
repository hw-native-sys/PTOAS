#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check the mainline-supported D2/D4 memory and block group-load graphs.

Derive supported shapes independently, interpret valid lanes and exact memory
footprints, and verify all emitted physical IR. Pattern names are diagnostics,
not the source of the expected support domain or recipe partition.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path


def _repo_root():
    for parent in Path(__file__).resolve().parents:
        if (parent / "tools/vmipat-gen/vmipat_gen.py").is_file():
            return parent
    raise RuntimeError("cannot locate the PTOAS repository root")


ROOT = _repo_root()
sys.path.insert(0, str(ROOT / "tools/vmipat-gen"))

import vmipat_gen as g  # noqa: E402
from vmipat_framework import AttrLiteral
from memory_deinterleaved_defaults import (  # noqa: E402
    derive_deinterleaved_default_gate)
from patterns import group_load, memory_deinterleaved  # noqa: E402
from vmipat_framework import (  # noqa: E402
    IdentityMemRefSpec, MaskSpec, ScalarSpec)


BLOCK_BYTES = 32
SENTINEL = -10_000
OFFSETS = (0, 1, 31)


def text(value):
    return value.text if isinstance(value, AttrLiteral) else str(value)


def element_of(rule):
    for spec in rule.results + rule.sources:
        element = getattr(spec, "element", None)
        if element is not None:
            return element
    return None


def bits_of(rule):
    return g.STORAGE_BITS[element_of(rule)]


def lanes_of(rule):
    return 2048 // bits_of(rule)


def layout_of(rule):
    for spec in rule.results + rule.sources:
        if getattr(spec, "layout", None) is not None:
            return spec.layout
    raise ValueError(f"{rule.pattern}: no layout")


def factor_of(rule):
    match = re.search(r"(?:block_)?deinterleaved = (\d+)", layout_of(rule))
    return int(match.group(1))


def num_groups_of(rule):
    return dict(rule.attributes).get("num_groups")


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


def constant(node):
    literal = text(dict(node.attrs)["value"]).split(":", maxsplit=1)[0].strip()
    return float(literal) if "." in literal else int(literal)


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


# ---------------------------------------------------------------------------
# Independent logical placement.
# ---------------------------------------------------------------------------


def part_layouts(rule):
    """Logical lane -> physical (part, chunk, lane) from the installed layout.

    The installed layout formula is read directly: for ``deinterleaved = f``
    logical ``i`` belongs to channel ``i % f`` at local index ``i // f``; for
    ``block_deinterleaved = f`` a 32-byte block (``lanes / 8`` elements) is the
    interleave unit, so ``i`` belongs to part ``(i // block) % f`` at local
    index ``(i // (block * f)) * block + i % block``.  The carrier chunk is the
    local index divided by the physical lane count.  Physical output order is
    part-major, chunk-minor, matching the arity contract.
    """
    count = rule.count
    lanes = lanes_of(rule)
    factor = factor_of(rule)
    mapping = {}
    block = lanes // 8 if "block_deinterleaved" in layout_of(rule) else 1
    for logical in range(count):
        if block == 1:
            part, local = logical % factor, logical // factor
        else:
            part = (logical // block) % factor
            local = (logical // (block * factor)) * block + logical % block
        chunk, lane = divmod(local, lanes)
        mapping.setdefault((part, chunk), {})[lane] = logical
    return tuple((key, mapping[key]) for key in sorted(mapping))


def store_inputs(rule, groups, offset):
    """Channel-major physical tokens carrying their logical index."""
    values = []
    layouts = part_layouts(rule)
    for spec, part_types in zip(rule.sources, groups):
        if isinstance(spec, MaskSpec):
            raise ValueError("memory layout oracle does not expect mask sources")
        if isinstance(spec, IdentityMemRefSpec):
            values.append(0)
            continue
        if isinstance(spec, ScalarSpec):
            if spec.type in ("index", "i32", "i64"):
                values.append(offset)
            elif spec.type.startswith("!pto.ptr<"):
                values.append(0)
            else:
                raise ValueError(f"unexpected scalar {spec.type}")
            continue
        if len(layouts) != len(part_types):
            raise ValueError(f"{rule.pattern}: part layout arity mismatch")
        lanes = 2048 // g.STORAGE_BITS[spec.element]
        for _, mapping in layouts:
            values.append(tuple(mapping.get(lane, SENTINEL)
                                for lane in range(lanes)))
    return tuple(values)


def load_inputs(rule, groups, offset, row_stride=0):
    values = []
    index_values = (offset, row_stride)
    index_index = 0
    for spec, part_types in zip(rule.sources, groups):
        if isinstance(spec, MaskSpec):
            raise ValueError("memory layout oracle does not expect mask sources")
        if isinstance(spec, IdentityMemRefSpec):
            values.append(0)
            continue
        if isinstance(spec, ScalarSpec):
            if spec.type in ("index", "i32", "i64"):
                values.append(index_values[index_index])
                index_index += 1
            elif spec.type.startswith("!pto.ptr<"):
                values.append(0)
            else:
                raise ValueError(f"unexpected scalar {spec.type}")
            continue
        lanes = 2048 // g.STORAGE_BITS[spec.element]
        parts = len(part_types)
        values.extend(tuple(0 for _ in range(lanes)) for _ in range(parts))
    return tuple(values)


# ---------------------------------------------------------------------------
# Physical SSA interpreter.
# ---------------------------------------------------------------------------


def cast(value, source_type, target_type, signedness):
    source_bits = 64 if source_type == "index" else int(
        re.search(r"i(\d+)", source_type).group(1))
    target_bits = 64 if target_type == "index" else int(
        re.search(r"i(\d+)", target_type).group(1))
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
        return tuple(lane < count for lane in range(lanes))
    raise ValueError(f"unknown predicate pattern {pattern}")


def join_halves(low, high):
    joined = [value for pair in zip(low, high) for value in pair]
    half = len(low)
    return joined[:half], joined[half:]


def split_halves(source):
    ordered = list(source)
    return ordered[::2], ordered[1::2]


class Interpreter:
    def __init__(self, rule, graph, inputs):
        self.rule = rule
        self.graph = graph
        self.values = dict(zip(graph.inputs, inputs))
        self.reads = set()
        self.writes = {}
        self.ops = []

    def read_range(self, base, count):
        self.reads.update(range(base, base + count))
        return tuple(base + lane for lane in range(count))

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
        if op == "builtin.unrealized_conversion_cast":
            return (args[0],)
        if op in ("pto.index_cast", "pto.exti", "pto.trunci",
                  "arith.index_cast", "arith.extsi", "arith.trunci"):

            return (cast(args[0], node.operands[0].type,
                         node.results[0].type,
                         "signed" if op.startswith("arith.") else
                         text(attrs.get("signedness", ""))),)
        if op in ("pto.addi", "pto.muli", "pto.subi", "pto.divi",
                  "arith.addi", "arith.muli", "arith.subi", "arith.divsi"):
            return (self.binary_int(op, args),)
        if op == "pto.addptr":
            return (args[0] + args[1],)
        if op in ("pto.castptr", "pto.vbitcast", "pto.pbitcast"):
            return (args[0],)
        if op == "pto.vdup":
            lanes, _ = vector_shape(node.results[0].type)
            return (tuple(args[0] for _ in range(lanes)),)
        if op == "pto.vsel":
            return (tuple(left if active else right
                          for left, right, active in zip(args[0], args[1],
                                                         args[2])),)
        if op.startswith("pto.pset_b"):
            return (prefix_mask(node.results[0].type, text(attrs["pattern"])),)
        if op.startswith("pto.plt_b"):
            lanes = mask_lanes(node.results[0].type)
            return (tuple(lane < args[0] for lane in range(lanes)), args[0])
        if op == "pto.pand":
            return (tuple(all(row) for row in zip(*args)),)
        if op == "pto.por":
            return (tuple(any(row) for row in zip(*args)),)
        if op == "pto.pnot":
            return (tuple((not left) and right for left, right in
                          zip(args[0], args[1])),)
        if op == "pto.pintlv":
            return join_halves(args[0], args[1])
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
                    tokens[low + lane] = start + lane
            return (tuple(tokens),)
        if op == "pto.vlds":
            lanes, _ = vector_shape(node.results[0].type)
            base = args[0] + args[1]
            dist = text(attrs.get("dist", "NORM"))
            if dist.startswith("BRC"):
                token = self.read_range(base, 1)[0]
                return (tuple(token for _ in range(lanes)),)
            if dist.startswith("NORM"):
                return (self.read_range(base, lanes),)
            raise ValueError(f"unexpected vlds distribution {dist}")
        if op == "pto.vldsx2":
            lanes, _ = vector_shape(node.results[0].type)
            base = args[0] + args[1]
            self.reads.update(range(base, base + 2 * lanes))
            low = tuple(base + 2 * lane for lane in range(lanes))
            high = tuple(base + 2 * lane + 1 for lane in range(lanes))
            return (low, high)
        if op == "pto.vldas":
            return (args[0],)
        if op == "pto.vldus":
            lanes, _ = vector_shape(node.results[0].type)
            base, _, increment = args
            data = self.read_range(base, lanes)
            return (data, base, base + increment)
        if op == "pto.vsts":
            data, base, offset, mask = args
            dist = text(attrs.get("dist", "NORM"))
            if not dist.startswith("NORM"):
                raise ValueError(f"unexpected vsts distribution {dist}")
            for lane, (token, active) in enumerate(zip(data, mask)):
                if active:
                    self.store(base + offset + lane, token)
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
        if op == "arith.divsi":
            quotient = abs(args[0]) // abs(args[1])
            return -quotient if (args[0] < 0) != (args[1] < 0) else quotient
        if op in ("pto.muli", "arith.muli"):
            return args[0] * args[1]
        if op in ("pto.addi", "arith.addi"):
            return args[0] + args[1]
        if op == "pto.divi":
            return args[0] // args[1]
        return args[0] - args[1]

    def store_x2(self, args, attrs):
        low, high, base, offset, _ = args
        dist = text(attrs.get("dist", ""))
        if not dist.startswith("INTLV"):
            raise ValueError(f"unexpected vstsx2 distribution {dist}")
        for lane in range(len(low)):
            self.store(base + offset + 2 * lane, low[lane])
            self.store(base + offset + 2 * lane + 1, high[lane])


# ---------------------------------------------------------------------------
# Expected models.
# ---------------------------------------------------------------------------


def expected_load_footprint(rule):
    lanes = lanes_of(rule)
    return ((rule.count + lanes - 1) // lanes) * lanes


def check_load_envelope(rule, graph):
    """The declared read envelope must equal the physical recipe footprint."""
    descriptors = [value for key, value in rule.operand_conditions
                   if key == "source,offset" and
                   value.startswith("read_envelope:")]
    expected_bytes = (expected_load_footprint(rule) * bits_of(rule) // 8)
    logical_bytes = rule.count * bits_of(rule) // 8
    block = 32 if any(node.op == "pto.vldus" for node in graph.nodes) else 0
    expected = (f"read_envelope:{expected_bytes}:{logical_bytes}:{block}")
    if descriptors != [expected]:
        raise ValueError(
            f"{rule.pattern}: read envelope {descriptors} != {expected}")


def check_load(rule, graph, run, offset):
    layouts = part_layouts(rule)
    outputs = [run.values[value] for value in graph.outputs]
    if len(outputs) != len(layouts):
        raise ValueError(f"{rule.pattern}: output arity mismatch")
    for (key, mapping), tokens in zip(layouts, outputs):
        for lane, logical in mapping.items():
            want = offset + logical
            if tokens[lane] != want:
                raise ValueError(
                    f"{rule.pattern} part={key} lane={lane}: token "
                    f"{tokens[lane]} != {want}")
    expected = set(range(offset, offset + expected_load_footprint(rule)))
    if run.reads != expected:
        missing = sorted(expected - run.reads)[:8]
        extra = sorted(run.reads - expected)[:8]
        raise ValueError(
            f"{rule.pattern} offset={offset}: read footprint differs, "
            f"missing={missing} extra={extra}")


def check_store(rule, run, offset):
    expected = {offset + index: index for index in range(rule.count)}
    if run.writes != expected:
        address = next(address for address in sorted(
            set(run.writes) | set(expected))
            if run.writes.get(address) != expected.get(address))
        raise ValueError(
            f"{rule.pattern} offset={offset}: write mismatch at {address}: "
            f"got={run.writes.get(address)} want={expected.get(address)}")


def check_deinterleaved_recipe(rule, graph):
    ops = [node.op for node in graph.nodes]
    if rule.op == "pto.vmi.load":
        if "pto.vldsx2" in ops or "pto.vdintlv" not in ops:
            raise ValueError(f"{rule.pattern}: expected contiguous read then channel split")
        if ("pto.vlds" in ops) == ("pto.vldus" in ops):
            raise ValueError(f"{rule.pattern}: expected exactly one read recipe")
    elif not any(op in ops for op in ("pto.vsts", "pto.vstsx2", "pto.vstus")):
        raise ValueError(f"{rule.pattern}: missing physical store")


def check_block_load(rule, graph, run, offset, row_stride):
    lanes = lanes_of(rule)
    factor = factor_of(rule)
    groups = num_groups_of(rule)
    block_elems = lanes // 8
    layouts = part_layouts(rule)
    outputs = [run.values[value] for value in graph.outputs]
    if len(outputs) != len(layouts):
        raise ValueError(f"{rule.pattern}: output arity mismatch")
    for (key, mapping), tokens in zip(layouts, outputs):
        for lane, logical in mapping.items():
            group, within = divmod(logical, rule.count // groups)
            want = offset + group * row_stride + within
            if tokens[lane] != want:
                raise ValueError(
                    f"{rule.pattern} part={key} lane={lane}: token "
                    f"{tokens[lane]} != {want}")
    expected = set()
    for group in range(groups):
        group_base = offset + group * row_stride
        for part in range(factor):
            start = group_base + part * block_elems
            expected.update(range(start, start + block_elems))
    if run.reads != expected:
        missing = sorted(expected - run.reads)[:8]
        extra = sorted(run.reads - expected)[:8]
        raise ValueError(
            f"{rule.pattern} offset={offset} stride={row_stride}: reads "
            f"differ, missing={missing} extra={extra}")
    ops = [node.op for node in graph.nodes]
    if "pto.vsldb" in ops:
        if ops.count("pto.vsldb") != factor * (rule.count // (factor * lanes)):
            raise ValueError(f"{rule.pattern}: direct vsldb count mismatch")
    else:
        if "pto.vsldb" in ops or ops.count("pto.vlds") != rule.count:
            raise ValueError(f"{rule.pattern}: scalar block recipe mismatch")
        if ops.count("pto.vsel") != rule.count - len(layouts):
            raise ValueError(f"{rule.pattern}: scalar select count mismatch")
    envelopes = [value for key, value in rule.operand_conditions
                 if key == "source,offset,row_stride"]
    expected_bytes = rule.count // groups * 4
    if sorted(envelopes) != sorted(
            f"read_envelope:{expected_bytes}:{expected_bytes}:0:{group}"
            for group in range(groups)):
        raise ValueError(f"{rule.pattern}: group read envelopes changed")


def validate_block_partition(group_loads):
    """The three native f32 shapes have direct and scalar pointer recipes."""
    rules = tuple(rule for rule in group_loads.rules
                  if "block_deinterleaved" in layout_of(rule))
    signatures = [(factor_of(rule), rule.count, num_groups_of(rule),
                   element_of(rule), isinstance(rule.sources[0], IdentityMemRefSpec),
                   rule.sources[1].type) for rule in rules]
    expected = {(factor, count, groups, "f32", False, offset)
                for factor, count, groups in BLOCK_SHAPES
                for offset in ("index", "i32", "i64")}
    if set(signatures) != expected or any(signatures.count(key) != 2 for key in expected):
        raise ValueError("block group-load shape/offset domain differs from mainline")
    return rules


# ---------------------------------------------------------------------------
# Driver.
# ---------------------------------------------------------------------------


def physical_verify(tool, fragments):
    module = "module {\n" + "\n".join(fragments) + "\n}\n"
    result = subprocess.run(
        (str(tool), "-", "-verify-each", "-mlir-print-op-generic"),
        input=module, text=True, capture_output=True, timeout=3600,
        check=False)
    if result.returncode:
        raise ValueError("physical verifier failed:\n" + result.stderr[:8000])
    names = re.findall(r'sym_name = "fragment_([^"]+)"', result.stdout)
    if len(names) != len(fragments):
        raise ValueError(f"verified {len(names)} fragments != {len(fragments)}")


LEGAL_COUNTS = (1, 2, 4, 8, 64, 128, 256)
LEGAL_BITS = (8, 16, 32)
BLOCK_SHAPES = ((2, 128, 8), (2, 256, 16), (4, 256, 8))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool", help="pto-test-opt executable")
    parser.add_argument("--skip-physical", action="store_true")
    args = parser.parse_args()
    resolved = shutil.which(args.tool) or args.tool
    tool = Path(resolved).resolve(strict=True)
    schemas = g.load_schemas(tool.parents[2] / "vmipat/PTOOps.json")

    deinterleaved = g.Registry(g.LEGAL_ELEMENT_COUNTS)
    ops = g.ODSOps(lambda: g.active_graph.get(), schemas)
    memory_deinterleaved.register(deinterleaved.pattern, g.VReg, g.Scalar, g.N,
                                  ops, g.physical_type)
    group_loads = g.Registry(g.LEGAL_ELEMENT_COUNTS)
    group_load.register(group_loads.pattern, g.VReg, g.Scalar, g.N, ops,
                        g.physical_type)

    # The block-deinterleaved load/masked-load families live in the same
    # module and are owned by check_vmipat_block_load.py.  This oracle keeps
    # its original dense D2/D4 scope and does not reinterpret a block layout
    # as a dense channel split.
    dense_rules = [rule for rule in deinterleaved.rules
                   if layout_of(rule).startswith("deinterleaved = ")]
    expected_dense = {
        (op, factor, bits, count)
        for op in ("pto.vmi.load", "pto.vmi.store")
        for factor in (2, 4)
        for bits in LEGAL_BITS
        for count in LEGAL_COUNTS
        if (count >= 2 if factor == 2 else
            (count >= 2 * (2048 // bits) if op == "pto.vmi.load"
             else count > 2048 // bits))
    }
    actual_dense = {
        (rule.op, factor_of(rule), bits_of(rule), rule.count)
        for rule in dense_rules
    }
    if actual_dense != expected_dense:
        missing = sorted(expected_dense - actual_dense)[:8]
        raise ValueError(f"dense D2/D4 legal pairs missing: {missing}")
    gate = derive_deinterleaved_default_gate()
    registered_ids = {rule.pattern for rule in deinterleaved.rules}
    if gate.default_ids != registered_ids:
        raise ValueError("deinterleaved gate does not select its registration")

    block_rules = validate_block_partition(group_loads)

    fragments = []
    cases = 0
    for rule in sorted(dense_rules, key=lambda item: item.pattern):
        graph, groups = build_graph(rule, schemas)
        if rule.op != "pto.vmi.store":
            check_load_envelope(rule, graph)
        for offset in OFFSETS:
            inputs = (store_inputs(rule, groups, offset) if
                      rule.op == "pto.vmi.store" else
                      load_inputs(rule, groups, offset))
            run = Interpreter(rule, graph, inputs).run()
            if rule.op == "pto.vmi.store":
                check_store(rule, run, offset)
            else:
                check_load(rule, graph, run, offset)
            cases += 1
        check_deinterleaved_recipe(rule, graph)
        fragments.append(graph.mlir_function(rule.pattern))

    for rule in sorted(block_rules, key=lambda item: item.pattern):
        graph, groups = build_graph(rule, schemas)
        for offset in OFFSETS:
            for stride in (8, 16, 24, 40):
                inputs = load_inputs(rule, groups, offset, stride)
                run = Interpreter(rule, graph, inputs).run()
                check_block_load(rule, graph, run, offset, stride)
                cases += 1
        fragments.append(graph.mlir_function(rule.pattern))

    if not args.skip_physical:
        physical_verify(tool, fragments)
    print("MEMORY_LAYOUT_ORACLE "
          f"dense_rules={len(dense_rules)} block_rules={len(block_rules)} "
          f"cases={cases} physical={'skipped' if args.skip_physical else 'pass'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
