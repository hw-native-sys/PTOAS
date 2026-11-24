# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Verify every ensure_mask_layout / ensure_mask_granularity graph.

The check has three independent parts:

* graph construction through the public VMIPAT ``@pattern`` API, including ODS
  root validation and concrete-signature uniqueness;
* an independent predicate-register interpreter that maps every logical mask
  lane to its physical (part, lane) position in both the source and result
  layout and compares all logical predicate bits after executing the graph's
  pset/interleave/deinterleave/merge nodes; and
* real parsing/verification of every generated graph through ``pto-test-opt``.

The interpreter starts from the layout contracts alone: it does not import any
generator-side lane map.  A single-active-lane sweep and all-lane random /
alternating patterns therefore catch a graph that merely forwards physical
carriers instead of moving the logical lanes.  All reachable relations,
including contiguous <-> block-deinterleaved, must pass; the process exits
nonzero on the first disagreement.

With ``--assigned`` the script additionally requires default generated lowering
for both roots and compares the exact physical IR with the explicit graphs.
That gate is intended for the integration build where the pattern module is
imported and linked into ``vmipat_gen.py``.
"""

import argparse
from contextvars import ContextVar
import difflib
from pathlib import Path
import shutil
import subprocess
import sys
import zlib

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/vmipat-gen"))

from arity_contract import parse_layout, physical_parts_mask
from patterns import ensure_masks
from type_expansion import LEGAL_ELEMENT_COUNTS
from vmipat_framework import Graph, Mask, N, ODSOps, Registry, load_schemas
from vmipat_gen import validate_root, validate_unique_signatures


_PHYSICAL_VREG_BITS = 2048


def _bits(granularity):
    return int(granularity.removeprefix("b"))


def _lane_count(mask_type):
    granularity = mask_type.removeprefix("!pto.mask<").removesuffix(">")
    return _PHYSICAL_VREG_BITS // _bits(granularity)


def _ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


def _layout_map(count, granularity, layout):
    """Return logical lane -> (physical part index, lane in part)."""
    kind, factor, stride, slots = parse_layout(layout)
    physical_bits = _bits(granularity) * stride
    lanes_per_part = _PHYSICAL_VREG_BITS // physical_bits
    if kind == "num_groups" and slots:
        return lambda lane: (lane // slots, lane % slots)
    if kind not in ("deinterleaved", "block_deinterleaved"):
        factor = 1
    block = lanes_per_part // 8 if kind == "block_deinterleaved" else 1
    arities = []
    for part in range(factor):
        logical = (count + factor - 1 - part) // factor
        arities.append(_ceil_div(max(0, logical), lanes_per_part))
    offsets = [0]
    for arity in arities:
        offsets.append(offsets[-1] + arity)

    def mapping(lane):
        block_index = lane // block
        in_block = lane % block
        part = block_index % factor
        part_block = block_index // factor
        index_in_part = part_block * block + in_block
        return offsets[part] + index_in_part // lanes_per_part, \
            index_in_part % lanes_per_part

    return mapping


def _all_true(mask_type):
    return [1] * _lane_count(mask_type)


def _all_false(mask_type):
    return [0] * _lane_count(mask_type)


def _interleave(left, right):
    ordered = []
    for lhs, rhs in zip(left, right):
        ordered.extend((lhs, rhs))
    return ordered


def _evaluate(graph, inputs):
    """Execute the physical mask fragment with documented predicate semantics."""
    values = dict(zip(graph.inputs, inputs))
    for node in graph.nodes:
        operands = [values[value] for value in node.operands]
        if node.op in ("pto.pset_b8", "pto.pset_b16", "pto.pset_b32"):
            pattern = dict(node.attrs)["pattern"]
            results = [_all_true(node.results[0].type) if pattern == "PAT_ALL"
                       else _all_false(node.results[0].type)]
        elif node.op == "pto.punpack":
            part = dict(node.attrs)["part"]
            result_lanes = _lane_count(node.results[0].type)
            source = operands[0]
            if len(source) != 2 * result_lanes:
                raise ValueError("punpack source is not twice the result width")
            results = [source[:result_lanes] if part == "LOWER"
                       else source[result_lanes:]]
        elif node.op == "pto.ppack":
            part = dict(node.attrs)["part"]
            source = operands[0]
            zeros = [0] * len(source)
            results = [source + zeros if part == "LOWER" else zeros + source]
        elif node.op.startswith("pto.pintlv_b"):
            low, high = operands
            ordered = _interleave(low, high)
            width = len(low)
            results = [ordered[:width], ordered[width:]]
        elif node.op.startswith("pto.pdintlv_b"):
            low, high = operands
            ordered = low + high
            results = [ordered[::2], ordered[1::2]]
        elif node.op == "pto.por":
            results = [[lhs | rhs for lhs, rhs in zip(operands[0],
                                                     operands[1])]]
        else:
            raise ValueError(f"unexpected ensure-mask physical node {node.op}")
        if len(results) != len(node.results):
            raise ValueError(f"result arity mismatch for {node.op}")
        for result, value in zip(node.results, results):
            if len(value) != _lane_count(result.type):
                raise ValueError(f"physical result width mismatch for {node.op}")
        values.update(zip(node.results, results))
    return [values[value] for value in graph.outputs]


def _random_parts(source_parts, mode, seed):
    parts = []
    for index, part in enumerate(source_parts):
        lanes = _lane_count(part)
        if mode == "ones":
            bits = [1] * lanes
        elif mode == "alternating":
            bits = [lane & 1 for lane in range(lanes)]
        else:
            rng = _random(seed + index)
            bits = [rng() for _ in range(lanes)]
        parts.append(bits)
    return parts


def _random(seed):
    state = seed & 0xFFFFFFFF

    def next_bit():
        nonlocal state
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        return (state >> 16) & 1

    return next_bit


def _single_lane_violation(rule, graph, source_parts, result_parts):
    """Find a lane a graph does not preserve using one active logical lane.

    Only same-granularity relations share one logical lane count; granularity
    conversions are validated by the mixed-width checks.
    """
    source_spec = rule.sources[0]
    result_spec = rule.results[0]
    if source_spec.granularity != result_spec.granularity:
        return None
    source_map = _layout_map(rule.count, source_spec.granularity,
                             source_spec.layout)
    result_map = _layout_map(rule.count, result_spec.granularity,
                             result_spec.layout)
    for lane in range(rule.count):
        source_part, source_lane = source_map(lane)
        result_part, result_lane = result_map(lane)
        if (source_part, source_lane) == (result_part, result_lane):
            continue
        inputs = [[0] * _lane_count(part) for part in source_parts]
        inputs[source_part][source_lane] = 1
        outputs = _evaluate(graph, inputs)
        if len(outputs) != len(result_parts):
            return {"lane": lane, "source": (source_part, source_lane),
                    "result": (result_part, result_lane), "actual": None}
        if outputs[result_part][result_lane] != 1 or \
                sum(map(sum, outputs)) != 1:
            return {"lane": lane, "source": (source_part, source_lane),
                    "result": (result_part, result_lane), "expected": 1,
                    "actual": outputs[result_part][result_lane]}
    return None


def _semantic_check(rule, graph, source_parts, result_parts):
    """Return (passed, detail) for one rule under independent lane semantics."""
    source_spec = rule.sources[0]
    result_spec = rule.results[0]
    count = rule.count
    source_map = _layout_map(count, source_spec.granularity,
                             source_spec.layout)
    result_map = _layout_map(count, result_spec.granularity,
                             result_spec.layout)
    witness = _single_lane_violation(rule, graph, source_parts,
                                     result_parts)
    if witness is not None:
        return False, {"mode": "single", **witness}
    for mode in ("ones", "alternating", "random"):
        seed = zlib.crc32(f"{rule.pattern}:{mode}".encode())
        inputs = _random_parts(source_parts, mode, seed)
        logical = [inputs[part][lane] for part, lane in
                   (source_map(index) for index in range(count))]
        outputs = _evaluate(graph, inputs)
        if len(outputs) != len(result_parts):
            return False, {"mode": mode, "lane": None,
                           "detail": "physical result arity mismatch"}
        for index in range(count):
            part, lane = result_map(index)
            if outputs[part][lane] != logical[index]:
                return False, {"mode": mode, "lane": index,
                               "source": source_map(index),
                               "result": (part, lane),
                               "expected": logical[index],
                               "actual": outputs[part][lane]}
    return True, None


def _source_part_types(rule):
    return physical_parts_mask(rule.count, rule.sources[0].granularity,
                               rule.sources[0].layout)


def _result_part_types(rule):
    return physical_parts_mask(rule.count, rule.results[0].granularity,
                               rule.results[0].layout)


def _check_strided_identity_domain(rules):
    """Pin the old executable D2/D4 identity domain independently of rows."""
    expected = {
        (root, count, granularity, factor, stride)
        for root in ("pto.vmi.ensure_mask_layout",
                     "pto.vmi.ensure_mask_granularity")
        for count in (1, 2, 4, 8, 64, 128, 256)
        for granularity, stride in (("b8", 2), ("b8", 4), ("b16", 2))
        for factor in (2, 4)
    }
    found = set()
    patterns = set()
    for rule in rules:
        source, result = rule.sources[0], rule.results[0]
        for port in (source, result):
            kind, groups, _, _ = parse_layout(port.layout)
            if kind == "num_groups" and groups != rule.count:
                raise ValueError("mask group count must equal logical lane count")
        kind, factor, stride, _ = parse_layout(source.layout)
        if source != result or kind != "deinterleaved" or stride == 1:
            continue
        found.add((rule.op, rule.count, source.granularity, factor, stride))
        patterns.add(rule.pattern)
    if found != expected or len(patterns) != 84 or len(rules) != 665:
        raise ValueError(f"ensure-mask identity domain mismatch: "
                         f"missing={sorted(expected - found)} "
                         f"extra={sorted(found - expected)} rules={len(rules)}")
    return patterns


def collect_graphs(schemas):
    registry = Registry(LEGAL_ELEMENT_COUNTS)
    current = ContextVar("ensure_mask_graph")
    pto = ODSOps(lambda: current.get(), schemas)
    ensure_masks.register(registry.pattern, Mask, N, pto)
    validate_unique_signatures(registry.rules)
    strided_identities = _check_strided_identity_domain(registry.rules)
    if len({rule.pattern for rule in registry.rules}) != len(registry.rules):
        raise ValueError("duplicate ensure-mask pattern identifier")
    graphs, programs, records = [], [], []
    failures = []
    for rule in registry.rules:
        validate_root(rule, schemas)
        source_parts = _source_part_types(rule)
        result_parts = _result_part_types(rule)
        graph = Graph(schemas, source_parts)
        token = current.set(graph)
        try:
            outputs = rule.emit(graph.inputs, (source_parts,))
            graph.finish(outputs, result_parts)
            if rule.pattern in strided_identities and (
                    graph.nodes or graph.outputs != tuple(graph.inputs)):
                raise ValueError(f"identity lost carrier aliases: {rule.pattern}")
        finally:
            current.reset(token)
        validate_root(rule, schemas, graph)
        graphs.append(graph.mlir_function(rule.pattern))
        programs.append(_logical_function(rule))
        records.append((rule, graph, source_parts, result_parts))

    rules = list(registry.rules)
    validate_unique_signatures(rules)
    semantics = 0
    for record in records:
        passed, detail = _semantic_check(*record)
        if passed:
            semantics += 1
        else:
            failures.append((record[0].pattern, detail))
    print(f"ENSURE_MASKS_DOMAIN strided_identities={len(strided_identities)} "
          "aliases=pass groups=pass")
    return rules, graphs, programs, records, semantics, failures


def _logical_function(rule):
    source = rule.sources[0].type_name(rule.count)
    result = rule.results[0].type_name(rule.count)
    return (f"func.func @fragment_{rule.pattern}(%arg0: {source}) -> "
            f"({result}) {{\n"
            f'  %result = "{rule.op}"(%arg0) : ({source}) -> ({result})\n'
            f"  return %result : {result}\n}}")


def _module(functions):
    return "module {\n" + "\n".join(functions) + "\n}\n"


def _run(tool, program, passes):
    result = subprocess.run((tool, "-", *passes, "-verify-each"),
                            input=program, text=True, capture_output=True,
                            timeout=300, check=False)
    if result.returncode:
        raise ValueError(f"ensure-mask command failed: {passes}\n"
                         f"{result.stderr[:5000]}")
    return result.stdout


def _canonical_batches(tool, graphs):
    """Print every explicit fragment through the real ODS/physical verifier."""
    outputs = []
    for start in range(0, len(graphs), 96):
        outputs.append(_run(tool, _module(graphs[start:start + 96]), ()))
    return outputs


def compare(expected, actual, label):
    if expected != actual:
        diff = "".join(difflib.unified_diff(expected.splitlines(True),
                                            actual.splitlines(True)))
        raise ValueError(f"{label} differs from explicit graph\n{diff[:6000]}")


def _counterexample_text(pattern, detail):
    if detail.get("lane") is None:
        return f"ENSURE_MASKS_COUNTEREXAMPLE {pattern} {detail['detail']}"
    source = detail.get("source")
    result = detail.get("result")
    source_text = f"{source[0]}/{source[1]}" if source else "?"
    result_text = f"{result[0]}/{result[1]}" if result else "?"
    return (f"ENSURE_MASKS_COUNTEREXAMPLE {pattern} mode={detail['mode']} "
            f"lane={detail['lane']} source={source_text} result={result_text} "
            f"expected={detail.get('expected')} actual={detail.get('actual')}")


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
    schemas = load_schemas(Path(tool).resolve().parents[2] /
                           "vmipat/PTOOps.json")
    rules, graphs, programs, records, semantics, failures = \
        collect_graphs(schemas)
    canonical = _canonical_batches(tool, graphs)
    if not args.graphs_only:
        for index, start in enumerate(range(0, len(programs), 96)):
            lowered = _run(tool, _module(programs[start:start + 96]),
                           ("-vmi-to-vpto",))
            compare(canonical[index], lowered,
                    f"direct lowering batch {start}")
    if args.assigned:
        for index, start in enumerate(range(0, len(programs), 96)):
            assigned = _run(tool, _module(programs[start:start + 96]),
                            ("-vmi-layout-assignment",))
            lowered = _run(tool, assigned, ("-vmi-to-vpto",))
            if "pto.vmi.ensure_" in lowered:
                raise ValueError("assigned lowering left an ensure-mask helper")
            compare(canonical[index], lowered,
                    f"assigned lowering batch {start}")
        print(f"ENSURE_MASKS_DEFAULT rules={len(rules)} assigned=pass lowering=pass")
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "ensure-mask-graphs.mlir").write_text(
            _module(graphs), encoding="utf-8")
    layout = sum(rule.op == "pto.vmi.ensure_mask_layout" for rule in rules)
    granularity = len(rules) - layout
    nodes = sum(len(graph.nodes) for _, graph, _, _ in records)
    print(f"ENSURE_MASKS_CHECK rules={len(rules)} layout={layout} "
          f"granularity={granularity} nodes={nodes} semantics={semantics} "
          f"physical=pass direct={'skipped' if args.graphs_only else 'pass'} "
          f"assigned={'pass' if args.assigned else 'skipped'} "
          f"failures={len(failures)}")
    for pattern, detail in failures:
        print(_counterexample_text(pattern, detail))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
