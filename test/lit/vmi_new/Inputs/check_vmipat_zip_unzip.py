# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exhaustively validate width-changing zip/unzip against logical byte identity."""

import argparse
from contextvars import ContextVar
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

from check_vmipat_interleave import compare, evaluate, module, run

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/vmipat-gen"))

from arity_contract import parse_layout, physical_parts_vreg
from patterns import zip_unzip
from type_expansion import LEGAL_ELEMENT_COUNTS, STORAGE_BITS
from vmipat_framework import AttrLiteral, Graph, N, ODSOps, Registry, VReg, load_schemas
import producer_assignment as assignment
from vmipat_gen import validate_root, validate_unique_signatures
from matrix_shard import (  # noqa: E402
    add_shard_arguments, resolve_shard, write_record,
)


def lane_bytes(spec, registers):
    """Independently read logical lane storage, excluding all padding bytes."""
    kind, factor, stride, slots = parse_layout(spec.layout)
    width = STORAGE_BITS[spec.element] // 8
    lanes = 256 // width
    chunks = max(1, len(registers) // factor) if kind == "deinterleaved" else len(registers)
    results = []
    for lane in range(spec.count):
        if kind == "num_groups":
            register, position = (lane, 0) if slots == 1 else divmod(lane, slots)
            position *= stride
        else:
            phase = lane % factor if kind == "deinterleaved" else 0
            in_phase = lane // factor if kind == "deinterleaved" else lane
            chunk, position = divmod(in_phase * stride, lanes)
            register = phase * chunks + chunk
        results.append(registers[register][position * width:(position + 1) * width])
    return results


def make_graph(rule, schemas, current):
    groups = tuple(physical_parts_vreg(rule.count if spec.count is N else spec.count,
                                      spec.element, spec.layout, STORAGE_BITS)
                   for spec in rule.sources)
    outputs = tuple(physical_parts_vreg(rule.count if spec.count is N else spec.count,
                                       spec.element, spec.layout, STORAGE_BITS)
                    for spec in rule.results)
    graph = Graph(schemas, tuple(ty for group in groups for ty in group))
    token = current.set(graph)
    try:
        results = rule.emit(graph.inputs, groups)
    finally:
        current.reset(token)
    graph.finish(results, tuple(ty for group in outputs for ty in group))
    graph.cost()
    return graph, groups, outputs


def check_bytes(rule, graph, groups, output_groups):
    inputs = [[(part, byte) for byte in range(256)] for part in range(len(graph.inputs))]
    outputs = evaluate(graph, inputs)
    if rule.op == "pto.vmi.vunzip":
        original = lane_bytes(rule.sources[0], inputs)
        split = len(output_groups[0])
        low = lane_bytes(rule.results[0], outputs[:split])
        high = lane_bytes(rule.results[1], outputs[split:])
        expected = [(value[:len(value) // 2], value[len(value) // 2:]) for value in original]
        actual = list(zip(low, high))
    else:
        split = len(groups[0])
        low = lane_bytes(rule.sources[0], inputs[:split])
        high = lane_bytes(rule.sources[1], inputs[split:])
        expected = [lo + hi for lo, hi in zip(low, high)]
        actual = lane_bytes(rule.results[0], outputs)
    if actual != expected:
        raise ValueError(f"logical byte ordering differs: {rule.pattern}")


def logical_function(rule, outputs):
    types = [spec.type_name(rule.count) for spec in rule.sources]
    result_types = [spec.type_name(rule.count) for spec in rule.results]
    arguments = ", ".join(f"%arg{i}: {ty}" for i, ty in enumerate(types))
    operands = ", ".join(f"%arg{i}" for i in range(len(types)))
    results = ", ".join(f"%result{i}" for i in range(len(result_types)))
    types_text = ", ".join(result_types)
    lines = [f"func.func @fragment_{rule.pattern}({arguments}) -> ({types_text}) {{",
             f'  {results} = "{rule.op}"({operands}) : ({", ".join(types)}) -> ({", ".join(result_types)})']
    lines.extend((f"  return {results} : {types_text}", "}"))
    return "\n".join(lines)


def check_assigned_bytes(text, rules, schemas, current):
    """Validate the original signature and execute the actual lowered graph."""
    functions = assignment.parse_module(text)
    by_name = {function.name: function for function in functions}
    expected_names = {"fragment_" + rule.pattern for rule in rules}
    if len(functions) != len(rules) or set(by_name) != expected_names:
        raise ValueError("zip/unzip assigned function set differs")
    for rule in rules:
        function = by_name["fragment_" + rule.pattern]
        assignment.validate_lowered(function, rule, schemas)
        _, groups, outputs = make_graph(rule, schemas, current)
        nodes = []
        for node in function.nodes:
            if node.op == "func.return":
                continue
            if node.op not in ("pto.vbitcast", "pto.vintlv", "pto.vdintlv"):
                raise ValueError(f"unmodelled assigned zip/unzip node {node.op}")
            attrs = tuple((key, AttrLiteral(value) if key == "value"
                           else value.strip('"')) for key, value in node.attrs)
            nodes.append(SimpleNamespace(op=node.op, operands=node.operands,
                                         results=node.results, attrs=attrs))
        graph = SimpleNamespace(inputs=function.arguments, outputs=function.results,
                                nodes=nodes)
        check_bytes(rule, graph, groups, outputs)


def verify_batch(tool, fragments, logical, assigned, rules, schemas, current):
    expected = run(tool, module(fragments), ())
    if assigned:
        source = module(logical)
        bound = run(tool, source, ("-vmi-layout-assignment",))
        compare(expected, run(tool, source, ("-vmi-to-vpto",)), "zip/unzip direct")
        lowered = run(tool, bound, ("-vmi-to-vpto", "-mlir-print-op-generic"))
        check_assigned_bytes(lowered, rules, schemas, current)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool")
    parser.add_argument("--assigned", action="store_true")
    add_shard_arguments(parser)
    args = parser.parse_args()
    tool = shutil.which(args.tool)
    if tool is None:
        raise ValueError("pto-test-opt is missing")
    schemas = load_schemas(Path(tool).resolve().parents[2] / "vmipat/PTOOps.json")
    registry = Registry(LEGAL_ELEMENT_COUNTS)
    current = ContextVar("zip_unzip_graph")
    zip_unzip.register(registry.pattern, VReg, N, ODSOps(lambda: current.get(), schemas))
    validate_unique_signatures(registry.rules)
    plan, rules = resolve_shard("zip_unzip_graphs", registry.rules, args,
                                expected_count=len(registry.rules))
    fragments, logical, batch_rules = [], [], []
    for rule in rules:
        validate_root(rule, schemas)
        graph, groups, outputs = make_graph(rule, schemas, current)
        check_bytes(rule, graph, groups, outputs)
        batch_rules.append(rule)
        fragments.append(graph.mlir_function(rule.pattern))
        logical.append(logical_function(rule, outputs))
        if len(fragments) == 256:
            verify_batch(tool, fragments, logical, args.assigned, batch_rules, schemas, current)
            fragments.clear()
            logical.clear()
            batch_rules.clear()
    if fragments:
        verify_batch(tool, fragments, logical, args.assigned, batch_rules, schemas, current)
    suffix = ""
    if plan is not None:
        suffix = (f" shard={plan.shard_index}/{plan.shard_count}"
                  f" total_rules={plan.total_rules} domain_fp={plan.domain_fingerprint}")
    print(f"ZIP_UNZIP_CHECK rules={len(rules)} logical_bytes=pass physical=pass"
          f" assigned={'pass' if args.assigned else 'skipped'}" + suffix)
    if plan is not None:
        if args.shard_record:
            write_record(args.shard_record, plan, phases=("logical-bytes", "physical", "assigned"))
        print(plan.marker(), flush=True)


if __name__ == "__main__":
    main()
