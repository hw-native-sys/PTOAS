# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Verify every interleave graph against ODS, physical IR, and native lowering."""

import argparse
from contextvars import ContextVar
import difflib
import itertools
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/vmipat-gen"))

from arity_contract import physical_parts_mask, physical_parts_vreg
from patterns import interleave
from type_expansion import LEGAL_ELEMENT_COUNTS, STORAGE_BITS
from vmipat_framework import Graph, Mask, N, ODSOps, Registry, VReg, VRegSpec, load_schemas
from vmipat_gen import validate_root, validate_unique_signatures


def parts(spec, count):
    if isinstance(spec, VRegSpec):
        return physical_parts_vreg(count, spec.element, spec.layout, STORAGE_BITS)
    return physical_parts_mask(count, spec.granularity, spec.layout)


def logical_function(rule, result_groups, explicit_pmode):
    sources = [spec.type_name(rule.count) for spec in rule.sources]
    results = [spec.type_name(rule.count) for spec in rule.results]
    arguments = ", ".join(f"%arg{i}: {ty}" for i, ty in enumerate(sources))
    result_types = ", ".join(results)
    attrs = ' {pmode = "zero"}' if explicit_pmode else ""
    lines = [f"func.func @fragment_{rule.pattern}({arguments}) -> ({result_types}) {{",
             f'  %lo, %hi = "{rule.op}"(%arg0, %arg1, %arg2){attrs}'
             f' : ({", ".join(sources)}) -> ({", ".join(results)})']
    lines.extend((f"  return %lo, %hi : {result_types}", "}"))
    return "\n".join(lines)


def run(tool, program, passes):
    result = subprocess.run((tool, "-", *passes, "-verify-each"), input=program,
                            text=True, capture_output=True, timeout=120, check=False)
    if result.returncode:
        raise ValueError(f"interleave command failed: {passes}\n{result.stderr[:5000]}")
    return result.stdout


def module(functions):
    return "module {\n" + "\n".join(functions) + "\n}\n"


def compare(expected, actual, label):
    if expected != actual:
        diff = "".join(difflib.unified_diff(expected.splitlines(True), actual.splitlines(True)))
        raise ValueError(f"{label} differs from explicit graph\n{diff[:6000]}")


def evaluate(graph, inputs):
    """Interpret byte identities through physical bitcasts and lane permutations."""
    values = dict(zip(graph.inputs, inputs))
    for node in graph.nodes:
        operands = [values[value] for value in node.operands]
        if node.op == "pto.constant":
            results = [int(dict(node.attrs)["value"].text.split(":")[0])]
        elif node.op.startswith("pto.pset_b"):
            results = [[True] * (2048 // int(node.op.removeprefix("pto.pset_b")))]
        elif node.op == "pto.vdup":
            results = [[0] * 256]
        elif node.op == "pto.vci":
            lanes = int(re.fullmatch(r"!pto.vreg<(\d+)x.+>", node.results[0].type)[1])
            width = 256 // lanes
            results = [list(itertools.chain.from_iterable(
                ((operands[0] + i) % (1 << (width * 8))).to_bytes(width, "little") for i in range(lanes)))]
        elif node.op == "pto.vadds":
            width = 256 // len(operands[2])
            source = operands[0]
            results = [list(itertools.chain.from_iterable(
                ((int.from_bytes(source[i:i + width], "little") + operands[1]) % (1 << (width * 8)))
                .to_bytes(width, "little") for i in range(0, 256, width)))]
        elif node.op.startswith("pto.plt_b"):
            lanes = 2048 // int(node.op.removeprefix("pto.plt_b"))
            results = [[i < operands[0] for i in range(lanes)], max(0, operands[0] - lanes)]
        elif node.op == "pto.vselr":
            lanes = int(re.fullmatch(r"!pto.vreg<(\d+)x.+>", node.results[0].type)[1])
            width = 256 // lanes
            indices = [int.from_bytes(operands[1][i:i + width], "little") % lanes
                       for i in range(0, 256, width)]
            results = [list(itertools.chain.from_iterable(
                operands[0][index * width:(index + 1) * width] for index in indices))]
        elif node.op == "pto.vsel":
            width = 256 // len(operands[2])
            results = [[operands[0][i] if operands[2][i // width] else operands[1][i]
                        for i in range(256)]]
        elif node.op.startswith(("pto.pintlv_b", "pto.pdintlv_b")):
            left, right = operands
            if node.op.startswith("pto.pintlv_b"):
                ordered = list(itertools.chain.from_iterable(zip(left, right)))
                results = [ordered[:len(left)], ordered[len(left):]]
            else:
                ordered = left + right
                results = [ordered[::2], ordered[1::2]]
        elif node.op == "pto.vbitcast":
            results = operands
        else:
            lanes = int(re.fullmatch(r"!pto.vreg<(\d+)x.+>", node.operands[0].type)[1])
            width = 256 // lanes
            left, right = [[value[i:i + width] for i in range(0, 256, width)]
                           for value in operands]
            if node.op == "pto.vintlv":
                ordered = list(itertools.chain.from_iterable(zip(left, right)))
                halves = (ordered[:lanes], ordered[lanes:])
            elif node.op == "pto.vdintlv":
                ordered = left + right
                halves = (ordered[::2], ordered[1::2])
            else:
                raise ValueError(f"unexpected interleave model node {node.op}")
            results = [list(itertools.chain.from_iterable(half)) for half in halves]
        values.update(zip(node.results, results))
    return [values[value] for value in graph.outputs]


def logical_slots(spec, registers):
    """Read C/D2/D4 register storage as ordered logical carrier slots."""
    factor_match = re.search(r"deinterleaved = (\d+)", spec.layout)
    stride_match = re.search(r"lane_stride = (\d+)", spec.layout)
    factor = int(factor_match[1]) if factor_match else 1
    stride = int(stride_match[1]) if stride_match else 1
    width = STORAGE_BITS[spec.element] * stride // 8
    chunks = len(registers) // factor
    channels = []
    for channel in range(factor):
        stream = list(itertools.chain.from_iterable(registers[channel * chunks:(channel + 1) * chunks]))
        channels.append([stream[i:i + width] for i in range(0, len(stream), width)])
    return list(itertools.chain.from_iterable(zip(*channels)))


def check_forward_order(rule, groups, inputs, outputs):
    arity = len(groups[0])
    left = logical_slots(rule.sources[0], inputs[:arity])[:rule.count]
    right = logical_slots(rule.sources[1], inputs[arity:arity * 2])[:rule.count]
    expected = list(itertools.chain.from_iterable(zip(left, right)))
    actual = logical_slots(rule.results[0], outputs[:arity])[:rule.count]
    actual.extend(logical_slots(rule.results[1], outputs[arity:])[:rule.count])
    if actual != expected:
        raise ValueError(f"independent forward lane ordering failed: {rule.pattern}")


def check_roundtrips(records):
    """Exercise every physical byte, including strided payload and inactive padding."""
    lookup = {rule.pattern: (rule, graph, groups) for rule, graph, groups in records}
    checked = 0
    for rule, graph, groups in records:
        if rule.op != "pto.vmi.vintlv":
            continue
        _, inverse, inverse_groups = lookup[rule.pattern.replace("vintlv_", "vdintlv_", 1)]
        data_count = len(groups[0]) + len(groups[1])
        inputs = [[(index, byte) for byte in range(256)] for index in range(data_count)]
        inputs.extend([[True] * (2048 // int(re.search(r"b(\d+)", ty)[1])) for ty in groups[-1]])
        outputs = evaluate(graph, inputs)
        check_forward_order(rule, groups, inputs, outputs)
        inverse_inputs = outputs + [[True] * (2048 // int(re.search(r"b(\d+)", ty)[1]))
                                    for ty in inverse_groups[-1]]
        recovered = evaluate(inverse, inverse_inputs)
        expected = inputs[:len(groups[0]) + len(groups[1])]
        for side in (0, 1):
            begin, end = side * len(groups[0]), (side + 1) * len(groups[0])
            actual = logical_slots(rule.sources[side], recovered[begin:end])[:rule.count]
            wanted = logical_slots(rule.sources[side], expected[begin:end])[:rule.count]
            if actual != wanted:
                raise ValueError(f"logical lane-order roundtrip failed: {rule.pattern}")
        checked += 1
    return checked


def check_predication(records):
    """Compare every result lane against a logical output-index mask oracle."""
    checked = 0
    for rule, graph, groups in records:
        arity = len(groups[0])
        data = [[(index, byte) for byte in range(256)] for index in range(arity * 2)]
        lanes = 2048 // int(re.search(r"b(\d+)", groups[-1][0])[1])
        full_masks = [[True] * lanes for _ in groups[-1]]
        full = evaluate(graph, data + full_masks)
        source_factor_match = re.search(r"deinterleaved = (\d+)", rule.sources[0].layout)
        factor = int(source_factor_match[1]) if source_factor_match else 1
        chunks = arity // factor
        for mode in ("false", "partial", "true"):
            masks = []
            for part in range(arity):
                channel, chunk = divmod(part, chunks)
                indices = [channel + (chunk * lanes + lane) * factor for lane in range(lanes)]
                masks.append([mode == "true" or (mode == "partial" and i % 7 in (0, 2, 3))
                              for i in indices])
            actual = evaluate(graph, data + masks)
            for side in (0, 1):
                reference = logical_slots(rule.results[side], full[side * arity:(side + 1) * arity])[:rule.count]
                expected = [slot if mode == "true" or (mode == "partial" and i % 7 in (0, 2, 3))
                            else [0] * len(slot) for i, slot in enumerate(reference)]
                observed = logical_slots(rule.results[side], actual[side * arity:(side + 1) * arity])[:rule.count]
                if observed != expected:
                    raise ValueError(f"result predication mismatch: {rule.pattern} {mode} result={side}")
            checked += 1
    return checked


def collect_graphs(schemas):
    registry = Registry(LEGAL_ELEMENT_COUNTS)
    current = ContextVar("interleave_test_graph")
    pto = ODSOps(lambda: current.get(), schemas)
    interleave.register(registry.pattern, VReg, Mask, N, pto)
    # This harness supplies unknown mask arguments; guarded all-active graphs
    # are exercised by the constant-mask assignment/lowering lit tests.
    registry.rules[:] = [rule for rule in registry.rules if ("mask", "all_active_mask") not in rule.operand_conditions]
    validate_unique_signatures(registry.rules)
    if len({rule.pattern for rule in registry.rules}) != len(registry.rules):
        raise ValueError("duplicate interleave pattern ID")
    graphs, programs, explicit, records = [], [], [], []
    for rule in registry.rules:
        validate_root(rule, schemas)
        source_groups = tuple(parts(spec, rule.count) for spec in rule.sources)
        result_groups = tuple(parts(spec, rule.count) for spec in rule.results)
        graph = Graph(schemas, tuple(ty for group in source_groups for ty in group))
        token = current.set(graph)
        try:
            outputs = rule.emit(graph.inputs, source_groups)
        finally:
            current.reset(token)
        graph.finish(outputs, tuple(ty for group in result_groups for ty in group))
        cost = graph.cost()
        if cost["semantic"] < 1 + sum(len(group) for group in result_groups):
            raise ValueError(f"unexpected zero-select cost: {rule.pattern}")
        graphs.append(graph.mlir_function(rule.pattern))
        programs.append(logical_function(rule, result_groups, False))
        explicit.append(logical_function(rule, result_groups, True))
        records.append((rule, graph, source_groups))
    return registry.rules, graphs, programs, explicit, check_roundtrips(records), check_predication(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool")
    parser.add_argument("--assigned", action="store_true")
    parser.add_argument("--graphs-only", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    tool = shutil.which(args.tool)
    if tool is None:
        raise ValueError("pto-test-opt is missing")
    schemas = load_schemas(Path(tool).resolve().parents[2] / "vmipat/PTOOps.json")
    rules, graphs, programs, explicit, roundtrips, predication = collect_graphs(schemas)
    expected = run(tool, module(graphs), ())
    if not args.graphs_only:
        direct = run(tool, module(programs), ("-vmi-to-vpto",))
        compare(expected, direct, "direct lowering")
        compare(expected, run(tool, module(explicit), ("-vmi-to-vpto",)), "explicit zero pmode")
    if args.assigned:
        assigned = run(tool, module(programs), ("-vmi-layout-assignment",))
        if "pto.vmi.ensure_layout" in assigned:
            raise ValueError("accepted interleave relation introduced ensure_layout")
        lowered = run(tool, assigned, ("-vmi-to-vpto",))
        compare(expected, lowered, "assigned lowering")
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "interleave-graphs.mlir").write_text(expected, encoding="utf-8")
        (args.output_dir / "interleave-inputs.pto").write_text(module(programs), encoding="utf-8")
    status = "skipped" if args.graphs_only else "pass"
    print(f"INTERLEAVE_CHECK rules={len(rules)} roundtrips={roundtrips} predication={predication}"
          f" graphs=pass direct={status} pmode={status}"
          f" assigned={'pass' if args.assigned else 'skipped'}")


if __name__ == "__main__":
    main()
