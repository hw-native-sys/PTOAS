# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Verify layout semantics and real lowering, including ordered return aliases.

The default root-mode acceptance runs both natural solver selections for every
logical signature and forced lowering of every registered candidate. Native
typed DAG comparison lives in check_vmipat_ensure_layout_native.
"""

import argparse
from collections import Counter
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools/vmipat-gen"))
import vmipat_gen as g
from patterns import ensure_layout
from vmipat_framework import AttrElement
import vmipat_lane_oracle as oracle
# The shared oracle may insert its own Inputs directory ahead of this script's
# directory.  Put this file's directory back first so the shard-aware native
# checker and phase helper are the ones imported, including in a scratch
# overlay where only a subset of the Inputs files exists.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_vmipat_ensure_layout_native import run_root_checks
import ensure_layout_shard as sharding


def evaluate_interleave(graph, payload):
    values = dict(zip(graph.inputs, payload))
    for node in graph.nodes:
        args = [values[value] for value in node.operands]
        if node.op == "pto.vbitcast":
            results = args
        elif node.op == "pto.vintlv":
            stream = [item for pair in zip(*args) for item in pair]
            size = len(args[0])
            results = [stream[:size], stream[size:]]
        elif node.op == "pto.vdintlv":
            stream = args[0] + args[1]
            results = [stream[::2], stream[1::2]]
        else:
            raise AssertionError(node.op)
        values.update(zip(node.results, results))
    return [values[value] for value in graph.outputs]



def check_pack_semantics(rule, graph):
    """Byte oracle preserves poisoned high bytes through width-changing views."""
    source, result = rule.sources[0], rule.results[0]
    size = g.STORAGE_BITS[source.element] // 8
    payload = [[None] * 256 for _ in graph.inputs]
    logical_bytes = [list(((logical * 73 + 0xABCDEF91) & ((1 << (8 * size)) - 1))
                          .to_bytes(size, "little")) for logical in range(rule.count)]
    for logical, data in enumerate(logical_bytes):
        part, chunk, lane = oracle._logical_physical(rule.count, source.element, source.layout, logical)
        flat = oracle._flat(rule.count, source.element, source.layout, part, chunk)
        payload[flat][lane * size:(lane + 1) * size] = data
    values = dict(zip(graph.inputs, payload))
    for node in graph.nodes:
        args = [values[value] for value in node.operands]
        attrs = dict(node.attrs)
        if node.op == "pto.vbitcast":
            outputs = args
        elif node.op == "pto.constant":
            outputs = [int(attrs["value"].text.split()[0])]
        elif node.op.startswith("pto.pset_"):
            assert attrs["pattern"] == "PAT_ALL"
            outputs = [True]
        elif node.op == "pto.vpack":
            width = 256 // oracle._lanes_of(node.results[0].type)
            data = [byte for start in range(0, 256, width * 2)
                    for byte in args[0][start:start + width]]
            outputs = [data + [0] * 128 if attrs["part"] == "LOWER" else [0] * 128 + data]
        elif node.op == "pto.vzunpack":
            width = 256 // oracle._lanes_of(node.operands[0].type)
            selected = args[0][args[1] * 128:(args[1] + 1) * 128]
            outputs = [[byte for start in range(0, 128, width)
                        for byte in selected[start:start + width] + [0] * width]]
        elif node.op == "pto.vor":
            assert args[2]
            outputs = [[None if a is None or b is None else a | b
                        for a, b in zip(args[0], args[1])]]
        else:
            raise AssertionError(node.op)
        values.update(zip(node.results, outputs))
    for logical, expected in enumerate(logical_bytes):
        part, chunk, lane = oracle._logical_physical(rule.count, result.element, result.layout, logical)
        flat = oracle._flat(rule.count, result.element, result.layout, part, chunk)
        actual = values[graph.outputs[flat]][lane * size:(lane + 1) * size]
        assert actual == expected, (rule.pattern, logical, actual, expected)

def check_semantics(rule, graph):
    if "_pack_" in rule.pattern:
        check_pack_semantics(rule, graph)
        return
    source, result = rule.sources[0], rule.results[0]
    count = rule.count
    lanes = 2048 // g.STORAGE_BITS[source.element]
    payload = [[oracle.POISON] * lanes for _ in graph.inputs]
    for logical in range(count):
        part, chunk, lane = oracle._logical_physical(count, source.element, source.layout, logical)
        flat = oracle._flat(count, source.element, source.layout, part, chunk)
        payload[flat][lane] = 10000 + logical
    if "_interleave_" in rule.pattern:
        output = evaluate_interleave(graph, payload)
    else:
        output = oracle._evaluate(graph, payload, ())
    for logical in range(count):
        part, chunk, lane = oracle._logical_physical(count, result.element, result.layout, logical)
        flat = oracle._flat(count, result.element, result.layout, part, chunk)
        actual = output[flat][lane]
        assert actual is not oracle.POISON, (rule.pattern, logical, "poison result")
        assert actual == 10000 + logical, (rule.pattern, logical, actual)
    # No arbitrary-index root attributes may leak in from shared arithmetic.
    assert not any(isinstance(value, AttrElement) for node in graph.nodes
                   for _, value in node.attrs)


def build_graph(rule, schemas):
    g.validate_root(rule, schemas)
    ports = g.physical_source_groups(rule)
    outputs = tuple(t for spec in rule.results
                    for t in g.physical_part_types(spec, rule.count))
    graph = g.Graph(schemas, tuple(t for port in ports for t in port))
    token = g.active_graph.set(graph)
    try:
        returned = rule.emit(graph.inputs, ports)
    finally:
        g.active_graph.reset(token)
    try:
        graph.finish(returned, outputs)
    except ValueError as error:
        raise ValueError(f"{rule.pattern}: {error}") from error
    return graph


def root_text(rule, name=None, *, forced=False):
    source, result = rule.sources[0], rule.results[0]
    src = f"!pto.vmi.vreg<{rule.count}x{source.element}, #pto.vmi.layout<{source.layout}>>"
    dst = f"!pto.vmi.vreg<{rule.count}x{result.element}, #pto.vmi.layout<{result.layout}>>"
    selection = f' {{pto.vmipat.selected = "{rule.pattern}"}}' if forced else ""
    return (f"func.func @{name or rule.pattern}(%value: {src}) -> {dst} {{\n"
            f"  %result = \"pto.vmi.ensure_layout\"(%value){selection} : ({src}) -> {dst}\n"
            f"  return %result : {dst}\n}}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tool")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--root-mode", choices=("strict", "default"))
    parser.add_argument("--selection", choices=("all", "natural", "forced"), default="all",
                        help="root-mode coverage; default checks natural and forced lowering")
    parser.add_argument("--semantics-only", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--family", choices=("pack",))
    sharding.add_shard_arguments(parser)
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    shard_requested = args.shard_index is not None or args.shard_count is not None
    if shard_requested and args.limit is not None:
        parser.error("--limit is a development subset and cannot be combined with sharding")
    if shard_requested and args.family is not None:
        parser.error("sharding requires the complete domain; --family is a subset")
    if args.root_mode and args.semantics_only:
        parser.error("--semantics-only cannot skip native root checks")
    executable = shutil.which(args.tool)
    if executable is None:
        raise RuntimeError(f"missing tool {args.tool}")
    tool = Path(executable).resolve()
    schemas = g.load_schemas(tool.parents[2] / "vmipat/PTOOps.json")
    registry = g.Registry(g.LEGAL_ELEMENT_COUNTS)
    ops = g.ODSOps(lambda: g.active_graph.get(), schemas)
    ensure_layout.register(registry.pattern, g.VReg, g.N, ops)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.root_mode:
        run_root_checks(tool, schemas, registry.rules, args,
                        build_graph, check_semantics, root_text)
        return
    if not args.limit and not args.family:
        sharding.validate_graph_domain(registry.rules)
        signatures = {sharding.signature_key(rule) for rule in registry.rules}
        if len(signatures) != sharding.EXPECTED_SIGNATURES:
            raise ValueError(f"complete ensure_layout graph domain has {len(signatures)} "
                             f"signatures, expected {sharding.EXPECTED_SIGNATURES}")
    plan, selected_rules = sharding.resolve_graph(registry.rules, args)
    if args.family:
        selected_rules = [rule for rule in selected_rules
                          if f"_{args.family}_" in rule.pattern]
    if args.limit:
        selected_rules = selected_rules[:args.limit]
    signatures = set()
    rules = batches = 0
    kinds = Counter()
    batch = []

    def verify_batch():
        nonlocal batches
        path = args.output_dir / f"physical-{batches}.mlir"
        path.write_text("module {\n" + "\n".join(batch) + "\n}\n")
        result = subprocess.run([str(tool), str(path), "-verify-each"],
                                capture_output=True, text=True, timeout=180)
        path.with_suffix(".stderr").write_text(result.stderr)
        if result.returncode:
            raise RuntimeError(f"{path}: {result.stderr}")
        batches += 1
        batch.clear()

    for rule in selected_rules:
        source, result = rule.sources[0], rule.results[0]
        signature = (rule.count, source.element, source.layout, result.layout)
        kind = ("pack" if "_pack_" in rule.pattern else
                "interleave" if "_interleave_" in rule.pattern else
                "alias" if "_alias_" in rule.pattern else "gather")
        kinds[kind] += 1
        graph = build_graph(rule, schemas)
        check_semantics(rule, graph)
        if not args.semantics_only:
            batch.append(graph.mlir(rule.pattern))
        signatures.add(signature)
        rules += 1
        if len(batch) == 128:
            verify_batch()
    if batch:
        verify_batch()
    suffix = ""
    if plan is not None:
        suffix = (f" shard={plan.shard_index}/{plan.shard_count}"
                  f" total_graphs={plan.total_rules} domain_fp={plan.domain_fingerprint}")
    print(f"ENSURE_LAYOUT signatures={len(signatures)} graphs={rules} "
          f"batches={batches} mode={args.root_mode or 'graph'} classes={dict(kinds)}" + suffix)
    if plan is not None:
        phases = ("graph",) if args.semantics_only else ("graph", "semantics", "physical")
        sharding.write_record(args.shard_record, plan, phases=phases, graphs=rules)
        print(plan.marker(), flush=True)


if __name__ == "__main__":
    main()
