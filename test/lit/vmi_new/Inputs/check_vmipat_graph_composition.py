# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared root->bridge->candidate composition oracle for VMIPAT families.

A natural layout assignment may select a candidate whose value or predicate
operand layout differs from the root ABI layout.  Lowering then materializes an
explicit ``pto.vmi.ensure_layout`` (or ``ensure_mask_layout``) bridge, so the
real DAG is

    root ABI physical ports -> operand bridges -> selected candidate ->
    result bridges -> root ABI results

and comparing the lowered DAG with the raw selected-candidate graph is wrong:
it rejects the bridge the lowering is required to insert and accepts a lowering
that drops, duplicates or rewires a bridge.  This module owns the generic part
of the correct check so family checkers do not reimplement it:

* derive the exact per-port bridge signatures from the root and candidate rules;
* recover each bridge candidate from an independent ensure-layout assignment
  pass, batched into one solver invocation per checker batch;
* validate the bridge op inserted by the real lowering before rebuilding the
  composition, so missing and extra bridges fail closed;
* clone the bridge and candidate physical graphs into one composition graph
  rooted at the original ABI ports.

Numeric interpretation and family-specific conditions stay in the caller.  The
composition graph returned here is the exact expected DAG; a caller that has
already compared it with the real lowered function may interpret it with ABI
inputs as the actual dataflow.
"""

from __future__ import annotations

import re
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT / "tools/vmipat-gen") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools/vmipat-gen"))

import vmipat_gen as g  # noqa: E402
from patterns import ensure_layout, ensure_masks, ensure_masks_residual  # noqa: E402
from vmipat_framework import (  # noqa: E402
    ContiguousMemRefSpec, IdentityMemRefSpec, Mask, MaskSpec, N, Node, Registry,
    ScalarSpec, VReg, VRegSpec, Value,
)

ENSURE_OPS = {
    "vreg": "pto.vmi.ensure_layout",
    "mask": "pto.vmi.ensure_mask_layout",
}
MEMREF_SPECS = (IdentityMemRefSpec, ContiguousMemRefSpec)


@dataclass(frozen=True)
class Bridge:
    """One required ensure op from a root port type to a candidate port type."""

    op: str
    source: str
    result: str


def port_kind(spec):
    if isinstance(spec, VRegSpec):
        return "vreg"
    if isinstance(spec, MaskSpec):
        return "mask"
    if isinstance(spec, ScalarSpec):
        return "scalar"
    if isinstance(spec, MEMREF_SPECS):
        return "memref"
    raise ValueError(f"unsupported port specification: {type(spec).__name__}")


def port_type(spec, count):
    return spec.type_name(count)


def _resolved_count(spec, count):
    if not isinstance(spec, (VRegSpec, MaskSpec)):
        return 0
    return count if spec.count is N else spec.count


def port_parts(spec, count):
    """Physical parts for any port, including the memref ABI adapters."""
    if isinstance(spec, MEMREF_SPECS):
        return (spec.type,)
    return g.physical_part_types(spec, count)


def _layout_port_equal(root, candidate, count):
    """Same logical port except for the concrete layout spelling."""
    if port_kind(root) != port_kind(candidate):
        return False
    if _resolved_count(root, count) != _resolved_count(candidate, count):
        return False
    if isinstance(root, VRegSpec):
        return root.element == candidate.element
    if isinstance(root, MaskSpec):
        return root.granularity == candidate.granularity
    return port_type(root, count) == port_type(candidate, count)


def check_candidate_signature(root, candidate):
    """The selected candidate must preserve every non-bridged contract field."""
    if candidate.op != root.op:
        raise ValueError(
            f"{root.pattern}: selected candidate op {candidate.op} != {root.op}")
    if candidate.count != root.count:
        raise ValueError(
            f"{root.pattern}: selected candidate count {candidate.count} != {root.count}")
    if tuple(candidate.attributes) != tuple(root.attributes):
        raise ValueError(f"{root.pattern}: selected candidate attributes differ")
    if len(candidate.sources) != len(root.sources):
        raise ValueError(f"{root.pattern}: selected candidate source arity differs")
    if len(candidate.results) != len(root.results):
        raise ValueError(f"{root.pattern}: selected candidate result arity differs")
    if tuple(candidate.attribute_conditions) != tuple(root.attribute_conditions):
        raise ValueError(
            f"{root.pattern}: selected candidate attribute conditions differ")
    if tuple(candidate.state_conditions) != tuple(root.state_conditions):
        raise ValueError(
            f"{root.pattern}: selected candidate state conditions differ")
    if tuple(candidate.operand_conditions) != tuple(root.operand_conditions):
        raise ValueError(
            f"{root.pattern}: selected candidate operand conditions differ")
    for index, (before, after) in enumerate(
            zip(root.sources, candidate.sources)):
        if not _layout_port_equal(before, after, root.count):
            raise ValueError(
                f"{root.pattern}: selected candidate source {index} differs: "
                f"{port_type(before, root.count)} -> {port_type(after, candidate.count)}")
    for index, (before, after) in enumerate(
            zip(root.results, candidate.results)):
        if not _layout_port_equal(before, after, root.count):
            raise ValueError(
                f"{root.pattern}: selected candidate result {index} differs: "
                f"{port_type(before, root.count)} -> {port_type(after, candidate.count)}")


def _bridge_for(before, after, count):
    if port_type(before, count) == port_type(after, count):
        return None
    kind = port_kind(before)
    if kind != port_kind(after) or kind not in ENSURE_OPS:
        raise ValueError(
            f"no ensure bridge for {port_type(before, count)} -> "
            f"{port_type(after, count)}")
    return Bridge(ENSURE_OPS[kind], port_type(before, count),
                  port_type(after, count))


def required_bridges(root, candidate):
    """Return ``(source_bridges, result_bridges)`` with one slot per port."""
    check_candidate_signature(root, candidate)
    sources = tuple(_bridge_for(before, after, root.count)
                    for before, after in zip(root.sources, candidate.sources))
    results = tuple(_bridge_for(before, after, root.count)
                    for before, after in zip(candidate.results, root.results))
    return sources, results


def build_rule_graph(rule, schemas, active):
    """Build one registered rule's physical graph in the caller's context."""
    g.validate_root(rule, schemas)
    ports = g.physical_source_groups(rule)
    outputs = tuple(typ for spec in rule.results
                    for typ in g.physical_part_types(spec, rule.count))
    graph = g.Graph(schemas, tuple(typ for port in ports for typ in port))
    token = active.set(graph)
    try:
        returned = rule.emit(graph.inputs, ports)
    finally:
        active.reset(token)
    graph.finish(returned, outputs)
    graph.cost()
    return graph


def ensure_candidates(schemas, active):
    """The finite ensure-layout/mask candidate catalog, keyed by pattern ID."""
    pto = g.ODSOps(lambda: active.get(), schemas)
    registry = Registry(g.LEGAL_ELEMENT_COUNTS)
    ensure_layout.register(registry.pattern, VReg, N, pto)
    ensure_masks.register(registry.pattern, Mask, N, pto)
    ensure_masks_residual.register(registry.pattern, Mask, N, pto)
    return {rule.pattern: rule for rule in registry.rules}


def _selected_ids(text):
    """Map generic function symbol names to their selected VMIPAT IDs."""
    result = {}
    current = None
    for line in text.splitlines():
        if line.startswith('  "func.func"()'):
            match = re.search(r'sym_name = "([^"]+)"', line)
            current = match.group(1) if match else None
            if current is not None:
                result[current] = []
            continue
        if current is None:
            continue
        result[current].extend(
            re.findall(r'pto\.vmipat\.selected = "([^"]+)"', line))
    return result


def _bridge_probe(name, bridge):
    return (f"  func.func @{name}(%value: {bridge.source}) -> {bridge.result} {{\n"
            f'    %0 = "{bridge.op}"(%value) : ({bridge.source}) -> ({bridge.result})\n'
            f"    return %0 : {bridge.result}\n  }}\n")


def query_bridge_rules(tool, pending, candidates, cache, timeout=300):
    """Resolve each missing bridge through one default ensure-layout assignment."""
    missing = sorted({bridge for bridge in pending if bridge not in cache},
                     key=lambda bridge: (bridge.op, bridge.source, bridge.result))
    if missing:
        functions = [_bridge_probe(f"bridge_{index}", bridge)
                     for index, bridge in enumerate(missing)]
        source = "module {\n" + "\n".join(functions) + "\n}\n"
        result = subprocess.run(
            (str(tool), "-",
             "-vmi-layout-assignment", "-verify-each", "-mlir-print-op-generic"),
            input=source, text=True, capture_output=True, timeout=timeout,
            check=False)
        if result.returncode:
            raise ValueError(
                f"ensure bridge assignment failed:\n{result.stderr[:6000]}")
        selected = _selected_ids(result.stdout)
        for index, bridge in enumerate(missing):
            ids = selected.get(f"bridge_{index}", [])
            if len(ids) != 1:
                raise ValueError(
                    f"bridge {bridge.op} {bridge.source} -> {bridge.result} "
                    f"selected {len(ids)} IDs: {ids}")
            rule = candidates.get(ids[0])
            if rule is None:
                raise ValueError(f"bridge selected unknown ID {ids[0]!r}")
            if (rule.op != bridge.op or
                    port_type(rule.sources[0], rule.count) != bridge.source or
                    port_type(rule.results[0], rule.count) != bridge.result):
                raise ValueError(f"bridge {ids[0]} signature differs from request")
            cache[bridge] = rule
    return {bridge: cache[bridge] for bridge in pending}


def parse_bridge_signatures(block):
    """Return the ensure ops actually materialized by the real lowering."""
    signatures = []
    for line in block:
        match = re.search(
            r'"([^"]+)"\([^)]*\)\s*:\s*\((.*)\)\s*->\s*(.*?)\s*$', line)
        if match is None:
            continue
        op = match.group(1)
        if op not in ENSURE_OPS.values():
            continue
        source = match.group(2)
        result = match.group(3)
        if result.startswith("(") and result.endswith(")"):
            result = result[1:-1]
        signatures.append(Bridge(op, source, result))
    return tuple(signatures)


def verify_bridge_insertion(block, root, candidate):
    """Require exactly the bridges implied by the root and selected candidate."""
    sources, results = required_bridges(root, candidate)
    expected = tuple(bridge for bridge in (*sources, *results)
                     if bridge is not None)
    actual = parse_bridge_signatures(block)
    if Counter(actual) != Counter(expected):
        raise ValueError(
            f"{root.pattern}: lowering bridges {actual} differ from required "
            f"{expected}")
    return sources, results


def _new_value(graph, typ):
    value = Value(f"%v{graph._next_result}", typ)
    graph._next_result += 1
    return value


def _clone_nodes(source, target, input_map):
    values = {}
    for node in source.nodes:
        operands = []
        for operand in node.operands:
            resolved = input_map.get(id(operand), values.get(id(operand)))
            if resolved is None:
                raise ValueError(f"composition lost operand of {node.op}")
            operands.append(resolved)
        results = tuple(_new_value(target, value.type) for value in node.results)
        target.nodes.append(Node(node.op, tuple(operands), node.attrs, results,
                                 node.role))
        for old, new in zip(node.results, results):
            values[id(old)] = new
    outputs = []
    for value in source.outputs:
        resolved = input_map.get(id(value), values.get(id(value)))
        if resolved is None:
            raise ValueError("composition lost an output operand")
        outputs.append(resolved)
    return outputs


def _prune_dead(graph, outputs):
    live = set(outputs)
    kept = []
    for node in reversed(graph.nodes):
        needed = (node.role == "memoryWrite" or
                  (not node.results and node.role == "memorySetup") or
                  any(value in live for value in node.results))
        if needed:
            kept.append(node)
            live.update(node.operands)
    graph.nodes = list(reversed(kept))


def composition_graph(root, candidate, candidate_graph, sources, results,
                      schemas, walk, bridge_graphs=None, source_override=None):
    """Build ``root ABI -> source bridges -> candidate -> result bridges``.

    ``sources``/``results`` are the per-port :class:`Bridge` slots returned by
    :func:`required_bridges`.  The candidate and every bridge are cloned from
    rules, never from the lowered text, so a wrong bridge implementation or a
    wrong wiring is rejected by the caller's DAG comparison.
    """
    if len(sources) != len(root.sources) or len(results) != len(root.results):
        raise ValueError(f"{root.pattern}: composition bridge arity differs")
    bridge_graphs = {} if bridge_graphs is None else bridge_graphs
    root_ports = tuple(port_parts(spec, root.count) for spec in root.sources)
    root_inputs = tuple(typ for port in root_ports for typ in port)
    graph = g.Graph(schemas, root_inputs)
    port_values = []
    position = 0
    for source, bridge in zip(root.sources, sources):
        parts = port_parts(source, root.count)
        inputs = graph.inputs[position:position + len(parts)]
        position += len(parts)
        if bridge is None:
            port_values.append(tuple(inputs))
            continue
        rule = bridge_graphs.get(bridge)
        if rule is None:
            raise ValueError(f"{root.pattern}: missing bridge graph")
        bridge_graph = build_rule_graph(rule, schemas, walk)
        if (len(bridge_graph.inputs) != len(inputs) or
                any(before.type != after.type
                    for before, after in zip(bridge_graph.inputs, inputs))):
            raise ValueError(f"{root.pattern}: bridge input types differ")
        mapping = {id(value): inputs[index]
                   for index, value in enumerate(bridge_graph.inputs)}
        port_values.append(tuple(_clone_nodes(bridge_graph, graph, mapping)))
    if position != len(root_inputs):
        raise ValueError(f"{root.pattern}: root input arity differs")
    if source_override is not None:
        port_values = source_override(graph, port_values, sources)
    bridged = [value for port in port_values for value in port]
    if len(candidate_graph.inputs) != len(bridged):
        raise ValueError(f"{root.pattern}: candidate input arity differs")
    mapping = {id(value): bridged[index]
               for index, value in enumerate(candidate_graph.inputs)}
    selected_outputs = _clone_nodes(candidate_graph, graph, mapping)
    selected_parts = tuple(typ for spec in candidate.results
                           for typ in port_parts(spec, candidate.count))
    if len(selected_outputs) != len(selected_parts):
        raise ValueError(f"{root.pattern}: candidate output arity differs")
    outputs = []
    position = 0
    for result, bridge in zip(candidate.results, results):
        parts = port_parts(result, candidate.count)
        selected = selected_outputs[position:position + len(parts)]
        position += len(parts)
        if bridge is None:
            outputs.extend(selected)
            continue
        rule = bridge_graphs.get(bridge)
        if rule is None:
            raise ValueError(f"{root.pattern}: missing result bridge graph")
        bridge_graph = build_rule_graph(rule, schemas, walk)
        if (len(bridge_graph.inputs) != len(selected) or
                any(before.type != after.type
                    for before, after in zip(bridge_graph.inputs, selected))):
            raise ValueError(f"{root.pattern}: result bridge input types differ")
        mapping = {id(value): selected[index]
                   for index, value in enumerate(bridge_graph.inputs)}
        outputs.extend(_clone_nodes(bridge_graph, graph, mapping))
    _prune_dead(graph, outputs)
    expected = tuple(typ for spec in root.results
                     for typ in port_parts(spec, root.count))
    defined = set(graph.inputs)
    for node in graph.nodes:
        defined.update(node.results)
    undefined = [value for value in outputs if value not in defined]
    if undefined:
        raise ValueError(
            f"{root.pattern}: composition outputs are undefined: "
            f"{[(value.name, value.type) for value in undefined[:4]]}")
    graph.finish(outputs, expected)
    return graph
