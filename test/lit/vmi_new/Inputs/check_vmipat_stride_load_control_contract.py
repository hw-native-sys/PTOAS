# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check the unsigned block-stride contract of generated ``stride_load`` graphs.

The physical ``vsldb`` control word carries the block stride as a raw unsigned
16-bit field.  The backend packs it with an unsigned extension, and the CA model
zero-extends it before computing ``base + unsigned16(block_stride) * block *
lanes_per_block + lane``. Mainline separately sign-extends i16 for the
cross-carrier base advance; the oracle preserves that compiler contract.

This checker is independent of the Python pattern body.  It

* rebuilds every generated pointer-port block-strided fast graph from the real
  ODS schemas and checks that each nonzero part has a signed stride cast
  for its advance and that every ``vsldb`` receives the original ``i16`` operand.  The
  identity-memref fast twin reuses the same graph body, so it is not rebuilt
  here;
* evaluates the graph with an independent CA-model read oracle.  The oracle
  zero-extends the control field and models a full 32B carrier read when any
  lane in a block is active, zero-filling a block with no active lane;
* covers stride 0 and the raw 0x7fff/0x8000/0xffff control-field boundaries;
* includes the multichunk N=128/256 signatures where a high-bit field makes
  the signed and unsigned part bases differ; and
* verifies every resulting physical fragment with the real ``pto-test-opt``
  verifier.

The store-side live-mask intersection and ordered last-write model are covered
separately by ``check_vmipat_stride_store_live_mask.py``.  This checker uses
only live-lane masks, so it does not claim the separate partial-mask load
footprint contract.
"""

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/vmipat-gen"))

import vmipat_gen as g  # noqa: E402
from vmipat_framework import AttrLiteral
from patterns import memory_basic  # noqa: E402


REQUIRED_BITS = (8, 16, 32)
REQUIRED_COUNTS = (1, 2, 4, 8, 64, 128, 256)
# Raw i16 bit patterns, not Python-signed stride values.
STRIDES = (0, 1, 0x7FFF, 0x8000, 0xFFFF)
OFFSET = 10000


def _text(value):
    return value.text if isinstance(value, AttrLiteral) else str(value)


def _constant(node):
    for name, value in node.attrs:
        if name == "value":
            return int(_text(value).split(":", maxsplit=1)[0])
    raise ValueError("constant has no value attribute")


def _bits(rule):
    return g.STORAGE_BITS[rule.results[0].element]


def _part_count(rule):
    carrier_lanes = 2048 // _bits(rule)
    return (rule.count + carrier_lanes - 1) // carrier_lanes


def _build_graph(rule, schemas):
    groups = g.physical_source_groups(rule)
    flat = tuple(typ for group in groups for typ in group)
    result_parts = tuple(part for spec in rule.results
                         for part in g.physical_part_types(spec, rule.count))
    graph = g.Graph(schemas, flat)
    token = g.active_graph.set(graph)
    try:
        outputs = rule.emit(graph.inputs, groups)
    finally:
        g.active_graph.reset(token)
    graph.finish(outputs, result_parts)
    g.validate_root(rule, schemas, graph)
    graph.cost()
    return graph, groups, result_parts


def _inputs(rule, groups, bits, stride):
    lanes = 2048 // bits
    runtime = []
    for spec, part_types in zip(rule.sources, groups):
        if isinstance(spec, g.ScalarSpec):
            if spec.type in ("index", "i32", "i64"):
                runtime.append(OFFSET)
            elif spec.type == "i16":
                runtime.append(stride)
            elif spec.type.startswith("!pto.ptr<"):
                runtime.append(0)
            else:
                raise ValueError(f"unexpected stride_load scalar {spec.type}")
        elif isinstance(spec, g.MaskSpec):
            for part in range(len(part_types)):
                live = min(lanes, rule.count - part * lanes)
                runtime.append(tuple(lane < live for lane in range(lanes)))
        else:
            raise ValueError(f"unexpected stride_load source {spec}")
    return tuple(runtime)


def _expected_parts(rule, bits, stride):
    """CA-model physical read result for a live-lane-bounded mask."""
    raw = stride & 0xFFFF
    lanes_per_block = 256 // bits
    carrier_lanes = 2048 // bits
    parts = []
    for part in range((rule.count + carrier_lanes - 1) // carrier_lanes):
        live = min(carrier_lanes, rule.count - part * carrier_lanes)
        values = []
        for block in range(carrier_lanes // lanes_per_block):
            active = block * lanes_per_block < live
            for lane in range(lanes_per_block):
                if active:
                    values.append(OFFSET
                                  + (raw if raw < 32768 else raw - 65536) * part * carrier_lanes
                                  + raw * block * lanes_per_block
                                  + lane)
                else:
                    values.append(0)
        parts.append(tuple(values))
    return tuple(parts)


def _first_read_mismatch(actual, expected):
    for part, (got_part, want_part) in enumerate(zip(actual, expected)):
        if got_part == want_part:
            continue
        for lane, (got, want) in enumerate(zip(got_part, want_part)):
            if got != want:
                return part, lane, got, want
    return None


def _evaluate(graph, inputs, bits):
    lanes_per_block = 256 // bits
    values = dict(zip(graph.inputs, inputs))
    for node in graph.nodes:
        args = [values[value] for value in node.operands]
        attrs = dict(node.attrs)
        if node.op in ("pto.constant", "arith.constant"):
            outputs = (_constant(node),)
        elif node.op in ("pto.index_cast", "pto.exti", "arith.index_cast", "arith.extsi"):
            signedness = ("#pto.signedness<signed>" if node.op.startswith("arith.")
                          else _text(attrs["signedness"]))
            value = args[0] & 0xFFFF
            if signedness == "#pto.signedness<signed>" and value & 0x8000:
                value -= 0x10000
            outputs = (value,)
        elif node.op in ("pto.muli", "arith.muli"):
            outputs = (args[0] * args[1],)
        elif node.op in ("pto.addi", "arith.addi"):
            outputs = (args[0] + args[1],)
        elif node.op == "pto.addptr":
            outputs = (args[0] + args[1],)
        elif node.op.startswith("pto.pset_b"):
            lanes = 2048 // int(node.op.removeprefix("pto.pset_b"))
            pattern = _text(attrs["pattern"])
            if pattern == "PAT_ALL":
                live = lanes
            elif pattern == "PAT_NONE":
                live = 0
            elif pattern.startswith("PAT_VL"):
                live = int(pattern.removeprefix("PAT_VL"))
            else:
                raise ValueError(f"unmodeled predicate pattern {pattern}")
            outputs = (tuple(lane < live for lane in range(lanes)),)
        elif node.op == "pto.pand":
            outputs = (tuple(all(row) for row in zip(*args)),)
        elif node.op == "pto.vsldb":
            base, block_stride, _, mask = args
            # Independent physical field: always unsigned, whatever the graph
            # did to the same i16 for its part-advance arithmetic.
            raw = block_stride & 0xFFFF
            result = []
            for block in range(len(mask) // lanes_per_block):
                start = block * lanes_per_block
                active = any(mask[start:start + lanes_per_block])
                for lane in range(lanes_per_block):
                    if active:
                        result.append(
                            base + raw * block * lanes_per_block + lane)
                    else:
                        result.append(0)
            outputs = (tuple(result),)
        else:
            raise ValueError(f"unmodeled stride_load node {node.op}")
        if len(outputs) != len(node.results):
            raise ValueError(f"result arity mismatch for {node.op}")
        values.update(zip(node.results, outputs))
    return tuple(values[value] for value in graph.outputs)


def _check_structure(rule, graph):
    bits = _bits(rule)
    carriers = 2048 // bits
    loads = [node for node in graph.nodes if node.op == "pto.vsldb"]
    expected_parts = ((rule.count + carriers - 1) // carriers)
    if len(loads) != expected_parts:
        raise ValueError(f"{rule.pattern}: vsldb part count disagrees")
    stride_input = graph.inputs[2]
    casts = [node for node in graph.nodes
             if node.op in ("pto.index_cast", "pto.exti", "arith.index_cast", "arith.extsi")
             and node.operands[0] == stride_input]
    # Mainline createStrideChunkOffset casts separately for each nonzero part.
    expected_casts = expected_parts - 1
    if len(casts) != expected_casts:
        raise ValueError(f"{rule.pattern}: expected {expected_casts} stride casts")
    for cast in casts:
        if cast.operands[0] != stride_input:
            raise ValueError(f"{rule.pattern}: index_cast must consume block_stride")
        if not cast.op.startswith("arith.") and _text(dict(cast.attrs)["signedness"]) != "#pto.signedness<signed>":
            raise ValueError(f"{rule.pattern}: block_stride is not sign-extended")
    bases = [node for node in graph.nodes if node.op == "pto.addptr"]
    if bases[0].operands[1] != graph.inputs[1]:
        raise ValueError(f"{rule.pattern}: first part must use the original offset")
    for part, load in enumerate(loads):
        if load.operands[1] != stride_input:
            raise ValueError(f"{rule.pattern}: part {part} does not pass the raw i16")
    return expected_parts


def _physical_verify(tool, fragments):
    module = "module {\n" + "\n".join(fragments) + "\n}\n"
    result = subprocess.run(
        (tool, "-", "-verify-each", "-mlir-print-op-generic"),
        input=module, text=True, capture_output=True, timeout=300, check=False)
    if result.returncode:
        raise ValueError(
            "physical fragment verifier failed:\n" + result.stderr[:6000])
    names = re.findall(r'sym_name = "fragment_([^"]+)"', result.stdout)
    if len(names) != len(fragments):
        raise ValueError(
            f"verified fragment count {len(names)} != {len(fragments)}")
    return names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tool", help="pto-test-opt used for ODS metadata and fragments")
    args = parser.parse_args()
    tool = shutil.which(args.tool)
    if tool is None and Path(args.tool).is_file():
        tool = str(Path(args.tool).resolve())
    if tool is None:
        raise ValueError(f"missing pto-test-opt: {args.tool}")
    ods = Path(tool).resolve().parents[2] / "vmipat/PTOOps.json"
    if not ods.is_file():
        raise ValueError(f"missing ODS metadata next to {tool}: {ods}")
    schemas = g.load_schemas(ods)
    registry = g.Registry(g.LEGAL_ELEMENT_COUNTS)
    ops = g.ODSOps(lambda: g.active_graph.get(), schemas)
    memory_basic.register(registry.pattern, g.VReg, g.Mask, g.Scalar, g.N, ops,
                          g.physical_type)
    rules = [rule for rule in registry.rules
             if rule.op == "pto.vmi.stride_load"
             and rule.pattern.startswith("memory_stride_load_")
             and "_memref_" not in rule.pattern]
    if not rules:
        raise ValueError("no generated stride_load rules")
    rules.sort(key=lambda rule: (-_part_count(rule), rule.pattern))
    required = {(bits, count) for bits in REQUIRED_BITS
                for count in REQUIRED_COUNTS}
    covered = set()
    fragments = []
    cases = 0
    multichunk = 0
    for rule in rules:
        bits = _bits(rule)
        covered.add((bits, rule.count))
        graph, groups, _ = _build_graph(rule, schemas)
        for stride in STRIDES:
            inputs = _inputs(rule, groups, bits, stride)
            actual = _evaluate(graph, inputs, bits)
            expected = _expected_parts(rule, bits, stride)
            if actual != expected:
                part, lane, got, want = _first_read_mismatch(actual, expected)
                raise ValueError(
                    f"{rule.pattern} raw_stride={stride:#06x}: first mismatch "
                    f"at part {part} lane {lane}: got={got} want={want}")
            cases += 1
        part_count = _check_structure(rule, graph)
        if part_count > 1:
            multichunk += 1
        fragments.append(graph.mlir_function(rule.pattern))
    missing = required - covered
    if missing:
        raise ValueError(f"generated stride_load domain misses {sorted(missing)}")
    if multichunk == 0:
        raise ValueError("no multichunk stride_load rule was exercised")
    names = _physical_verify(tool, fragments)
    expected_names = [rule.pattern for rule in rules]
    if set(names) != set(expected_names):
        raise ValueError("physical verifier saw a different pattern set")
    print(f"STRIDE_LOAD_CONTROL_CONTRACT rules={len(rules)} "
          f"matrix={len(required)} cases={cases} multichunk={multichunk} "
          f"physical={len(fragments)} verifier=pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
