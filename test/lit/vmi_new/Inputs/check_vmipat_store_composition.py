# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared composition oracle for grouped-store natural assignment.

A natural assignment may select a candidate whose operand layout differs from
the root ABI layout.  Lowering then materializes an explicit
``pto.vmi.ensure_layout`` bridge, so the real DAG is

    root ABI physical ports -> selected ensure_layout bridge ->
    selected group_store candidate -> memory writes

Comparing the lowered DAG with the raw selected candidate graph is wrong: it
rejects the bridge that the lowering is required to insert, and it would accept
a lowering that silently dropped or replaced that bridge.  This module owns the
generic part of the correct check:

* recover the bridge from an independent ensure-layout assignment pass;
* rebuild the whole composition and verify it with the existing ensure-layout
  and store oracles;
* let the caller bind scalar ports either to the root function arguments
  (fully parameterized offset/stride) or to witness constants.

The exact-family and optimized-family checkers differ only in domain
enumeration, conditional witnesses and which parameters are constants.  Keeping
the composition itself here is the merge boundary: neither family should carry
its own copy of the bridge/clone/prune logic.  The candidate graph builder,
root ABI text, tool runner and lowering comparison live in the smaller
``check_vmipat_store_graph`` module so numeric consumers can reuse them too.
"""

import dataclasses
import re

import vmipat_gen as g
from vmipat_framework import AttrLiteral, Graph, Node, Value
from check_vmipat_ensure_layout import (
    build_graph as build_ensure_graph,
    check_semantics as check_ensure_semantics,
)
from check_vmipat_indexed_memory import parse_functions
from check_vmipat_store_graph import (
    build_candidate_graph, module, run_tool,
)
from check_vmipat_store_conditions import check_conditions, witnesses

ENSURE_PREFIX = '"pto.vmi.ensure_layout"'


def bridge_required(root, candidate):
    return (root.sources[0].type_name(root.count) !=
            candidate.sources[0].type_name(candidate.count))


# ---------------------------------------------------------------------------
# Physical composition


def _new_value(graph, typ):
    value = Value(f"%v{graph._next_result}", typ)
    graph._next_result += 1
    return value


def _constant(graph, literal, typ="index"):
    value = _new_value(graph, typ)
    graph.nodes.append(Node("arith.constant", (),
                            (("value", AttrLiteral(literal)),), (value,), "scalar"))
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
        target.nodes.append(Node(node.op, tuple(operands), node.attrs, results, node.role))
        for old, new in zip(node.results, results):
            values[id(old)] = new
    outputs = []
    for value in source.outputs:
        resolved = input_map.get(id(value), values.get(id(value)))
        if resolved is None:
            raise ValueError("composition lost an output operand")
        outputs.append(resolved)
    return outputs


def compose_operand_graphs(root, candidate, candidate_graph, bridges, schemas,
                           scalar_values=None):
    """Compose independently selected value/mask bridges at operand positions.

    Each bridge entry is (rule, graph). Scalar witnesses are keyed by logical
    operand index. Every port is checked before cloning; neither candidate
    layout nor physical arity may silently change the root ABI wiring.
    """
    scalar_values = {} if scalar_values is None else scalar_values
    root_groups = g.physical_source_groups(root)
    candidate_groups = g.physical_source_groups(candidate)
    if len(root_groups) != len(candidate_groups):
        raise ValueError("composition logical operand count differs")
    if set(bridges) - set(range(len(root_groups))):
        raise ValueError("bridge index outside logical operands")
    if set(scalar_values) - set(range(len(root_groups))):
        raise ValueError("scalar index outside logical operands")
    graph = g.Graph(schemas, tuple(typ for group in root_groups for typ in group))
    inputs = []
    cursor = 0
    for index, (before, after) in enumerate(zip(root_groups, candidate_groups)):
        values = list(graph.inputs[cursor:cursor + len(before)])
        cursor += len(before)
        source_type = root.sources[index].type_name(root.count)
        target_type = candidate.sources[index].type_name(candidate.count)
        bridge = bridges.get(index)
        if bridge is not None:
            rule, bridge_graph = bridge
            if (len(rule.sources) != 1 or len(rule.results) != 1 or
                    rule.sources[0].type_name(rule.count) != source_type or
                    rule.results[0].type_name(rule.count) != target_type):
                raise ValueError("bridge logical signature differs")
            if tuple(value.type for value in bridge_graph.inputs) != before:
                raise ValueError("bridge physical inputs differ")
            values = _clone_nodes(bridge_graph, graph,
                                  {id(old): new for old, new in
                                   zip(bridge_graph.inputs, values)})
        elif source_type != target_type:
            raise ValueError("composition omitted a required operand bridge")
        if index in scalar_values:
            if bridge is not None or before != ("index",):
                raise ValueError("scalar witness requires an unbridged index port")
            values = [_constant(graph, f"{scalar_values[index]} : index")]
        if tuple(value.type for value in values) != after:
            raise ValueError("composed physical operand types differ")
        inputs.extend(values)
    if tuple(value.type for value in inputs) != tuple(
            value.type for value in candidate_graph.inputs):
        raise ValueError("candidate graph input types or arity differ")
    outputs = _clone_nodes(candidate_graph, graph,
                           {id(old): new for old, new in
                            zip(candidate_graph.inputs, inputs)})
    result_types = tuple(typ for spec in root.results
                         for typ in g.physical_part_types(spec, root.count))
    if tuple(spec.type_name(candidate.count) for spec in candidate.results) != tuple(
            spec.type_name(root.count) for spec in root.results):
        raise ValueError("result layout conversion requires an explicit result bridge")
    graph.finish(outputs, result_types)
    return graph


def _prune_dead(graph):
    live = set()
    kept = []
    for node in reversed(graph.nodes):
        needed = (node.role == "memoryWrite" or
                  (not node.results and node.role == "memorySetup") or
                  any(value in live for value in node.results))
        if needed:
            kept.append(node)
            live.update(node.operands)
    graph.nodes = list(reversed(kept))


def composition_graph(root, candidate, candidate_graph, bridge_rule, schemas,
                      scalar_values=None, value_swap=None, bridge_swap=None,
                      validated_bridges=None):
    """Build root ABI -> bridge -> selected candidate -> memory writes.

    ``scalar_values=None`` wires the candidate offset/stride ports to the root
    ABI arguments, so the comparison is parameterized over every offset and
    stride.  A two-tuple binds them to constant witnesses instead.

    ``validated_bridges`` is an optional memo set of ensure-layout pattern IDs
    whose semantic oracle already ran.  The graph construction is identical
    with or without it; only the repeated oracle work is skipped.
    """
    root_parts = g.physical_part_types(root.sources[0], root.count)
    root_inputs = tuple(part for group in g.physical_source_groups(root)
                        for part in group)
    graph = g.Graph(schemas, root_inputs)
    value_inputs = graph.inputs[:len(root_parts)]
    candidate_parts = g.physical_part_types(candidate.sources[0], candidate.count)
    candidate_inputs = candidate_graph.inputs
    if len(candidate_inputs) != len(candidate_parts) + 3:
        raise ValueError(f"{candidate.pattern}: unexpected physical operand arity")
    if bridge_rule is None:
        if bridge_required(root, candidate):
            raise ValueError(f"{root.pattern}: composition omitted a required bridge")
        bridged = list(value_inputs)
    else:
        if not bridge_required(root, candidate):
            raise ValueError(f"{root.pattern}: composition added an unneeded bridge")
        ensure_graph = build_ensure_graph(bridge_rule, schemas)
        if validated_bridges is None or bridge_rule.pattern not in validated_bridges:
            check_ensure_semantics(bridge_rule, ensure_graph)
            if validated_bridges is not None:
                validated_bridges.add(bridge_rule.pattern)
        if len(ensure_graph.inputs) != len(value_inputs):
            raise ValueError(f"{root.pattern}: bridge input arity differs")
        if len(ensure_graph.outputs) != len(candidate_parts):
            raise ValueError(f"{root.pattern}: bridge result arity differs")
        for before, after in zip(ensure_graph.inputs, value_inputs):
            if before.type != after.type:
                raise ValueError(f"{root.pattern}: bridge input type differs")
        for before, after in zip(ensure_graph.outputs, candidate_parts):
            if before.type != after:
                raise ValueError(f"{root.pattern}: bridge result type differs")
        ensure_map = {id(value): value_inputs[index]
                      for index, value in enumerate(ensure_graph.inputs)}
        bridged = _clone_nodes(ensure_graph, graph, ensure_map)
        if bridge_swap is not None:
            first, second = bridge_swap
            bridged[first], bridged[second] = bridged[second], bridged[first]
    if value_swap is not None:
        first, second = value_swap
        bridged[first], bridged[second] = bridged[second], bridged[first]
    input_map = {id(value): bridged[index]
                 for index, value in enumerate(candidate_inputs[:len(candidate_parts)])}
    used = {id(operand) for node in candidate_graph.nodes for operand in node.operands}
    base = len(root_parts)
    if id(candidate_inputs[len(candidate_parts)]) in used:
        input_map[id(candidate_inputs[len(candidate_parts)])] = graph.inputs[base]
    for position in range(2):
        value = candidate_inputs[len(candidate_parts) + 1 + position]
        if id(value) not in used:
            continue
        if scalar_values is None:
            input_map[id(value)] = graph.inputs[base + 1 + position]
        else:
            input_map[id(value)] = _constant(
                graph, f"{scalar_values[position]} : index")
    _clone_nodes(candidate_graph, graph, input_map)
    _prune_dead(graph)
    graph.finish((), ())
    return graph


@dataclasses.dataclass(frozen=True)
class StoreComposition:
    """Stable complete-graph result for full-graph numeric consumers.

    ``graph`` is the complete physical composition with the root ABI function
    inputs; ``candidate_graph`` is the selected candidate's own-layout graph.
    ``bridge`` is the recovered ensure-layout rule, or None when the root and
    candidate value layouts are already identical.
    """

    root: object
    candidate: object
    bridge: object
    candidate_graph: Graph
    graph: Graph


def build_composition(root, candidate, bridge_rule, schemas, scalar_values=None,
                      candidate_graph=None, validated_bridges=None,
                      value_swap=None, bridge_swap=None):
    """Build the stable root ABI -> bridge -> selected candidate graph.

    Numeric consumers (native975) can interpret ``StoreComposition.graph``
    directly instead of rebuilding port wiring, while ``candidate_graph``
    remains available for candidate-local checks.  ``value_swap`` and
    ``bridge_swap`` are reserved for composition negative controls.
    """
    if candidate_graph is None:
        candidate_graph = build_candidate_graph(candidate, schemas, exact=False)
    graph = composition_graph(root, candidate, candidate_graph, bridge_rule,
                              schemas, scalar_values=scalar_values,
                              validated_bridges=validated_bridges,
                              value_swap=value_swap, bridge_swap=bridge_swap)
    return StoreComposition(root, candidate, bridge_rule, candidate_graph, graph)


def expected_functions(tool, roots, candidates, candidate_graphs, bridges,
                       schemas, scalar_values=None, *, canonicalize=True,
                       value_swap=None, bridge_swap=None,
                       validated_bridges=None):
    """Return the parsed expected DAG keyed by each root's pattern ID."""
    if len(roots) != len(candidates) or len(roots) != len(candidate_graphs):
        raise ValueError("composition input arity differs")
    if len(roots) != len(bridges):
        raise ValueError("composition bridge arity differs")
    if scalar_values is not None and len(roots) != len(scalar_values):
        raise ValueError("composition witness arity differs")
    fragments = []
    for index, (root, candidate, candidate_graph, bridge) in enumerate(
            zip(roots, candidates, candidate_graphs, bridges)):
        values = None if scalar_values is None else scalar_values[index]
        composition = build_composition(root, candidate, bridge, schemas,
                                        scalar_values=values,
                                        candidate_graph=candidate_graph,
                                        validated_bridges=validated_bridges,
                                        value_swap=value_swap,
                                        bridge_swap=bridge_swap)
        fragments.append(composition.graph.mlir_function(root.pattern))
    flags = ["-", "-verify-each", "-mlir-print-op-generic"]
    if canonicalize:
        flags.insert(1, "-canonicalize")
    output = run_tool(tool, flags, module(fragments))
    expected = parse_functions(output)
    for root in roots:
        if f"fragment_{root.pattern}" not in expected:
            raise ValueError(f"{root.pattern}: physical composition was dropped")
    return expected


# ---------------------------------------------------------------------------
# Bridge recovery


def bridge_types(block, root, candidate):
    """Require exactly the root->candidate bridge the lowering materialized."""
    lines = [line for line in block if ENSURE_PREFIX in line]
    if not bridge_required(root, candidate):
        if lines:
            raise ValueError(f"{root.pattern}: unexpected operand bridge")
        return None
    if len(lines) != 1:
        raise ValueError(f"{root.pattern}: expected one operand bridge, got {len(lines)}")
    tail = lines[0].split(" : (", 1)[1]
    source, rest = tail.split(") -> ", 1)
    if rest.startswith("("):
        result = rest[1:].split(")", 1)[0]
    else:
        result = rest
    expected_source = root.sources[0].type_name(root.count)
    expected_result = candidate.sources[0].type_name(candidate.count)
    if source != expected_source or result != expected_result:
        raise ValueError(
            f"{root.pattern}: bridge types {source} -> {result} differ from "
            f"{expected_source} -> {expected_result}")
    return source, result


def bridge_probe(root, candidate):
    """A standalone ensure_layout root with the exact bridge signature."""
    source = root.sources[0].type_name(root.count)
    result = candidate.sources[0].type_name(candidate.count)
    return f"""module {{
  func.func @bridge_probe(%value: {source}) -> {result} {{
    %0 = "pto.vmi.ensure_layout"(%value) : ({source}) -> ({result})
    return %0 : {result}
  }}
}}
"""


def query_bridge(tool, root, candidate, ensure_candidates, cache):
    """Ask the independent ensure-layout solver for the bridge candidate ID."""
    if not bridge_required(root, candidate):
        return None
    key = (root.count, root.sources[0].element,
           root.sources[0].layout, candidate.sources[0].layout)
    identifier = cache.get(key)
    if identifier is None:
        output = run_tool(tool, ["-",
                                 "-vmi-layout-assignment", "-verify-each",
                                 "-mlir-print-op-generic"],
                         bridge_probe(root, candidate))
        ids = re.findall(r'pto\.vmipat\.selected = "([^"]+)"', output)
        if len(ids) != 1:
            raise ValueError(
                f"{root.pattern}: standalone bridge assignment selected "
                f"{len(ids)} IDs: {ids}")
        identifier = ids[0]
        cache[key] = identifier
    rule = ensure_candidates.get(identifier)
    if rule is None:
        raise ValueError(f"{root.pattern}: bridge selected unknown ID {identifier!r}")
    if rule.count != root.count or rule.sources[0].element != root.sources[0].element:
        raise ValueError(f"{root.pattern}: bridge {identifier} changes count/element")
    if (rule.sources[0].type_name(rule.count) !=
            root.sources[0].type_name(root.count) or
            rule.results[0].type_name(rule.count) !=
            candidate.sources[0].type_name(candidate.count)):
        raise ValueError(f"{root.pattern}: bridge {identifier} signature differs")
    check_conditions(rule, *witnesses(rule))
    return rule


def bridge_numeric(bridge_rule, schemas):
    """Numerically validate one bridge from its ABI source layout."""
    graph = build_ensure_graph(bridge_rule, schemas)
    check_ensure_semantics(bridge_rule, graph)
    return len(graph.nodes)


# ---------------------------------------------------------------------------
# End-to-end numeric composition


def numeric_composition(root, candidate, candidate_graph, bridge_rule, schemas):
    """Execute root ABI -> bridge -> selected candidate with the byte oracle.

    The previous implementation re-encoded the logical values directly into the
    candidate layout and returned ``False`` for any store form outside a small
    op set.  That both bypassed the selected bridge and let an unsupported store
    be counted as ``numeric_skipped`` rather than a failure.  The shared numeric
    helper executes the real composition graph and raises
    ``NumericContractError`` for an unknown op or an unsupported contract, so a
    skip can never be reported as a pass.
    """
    from check_vmipat_store_numeric import check_composition

    return check_composition(root, candidate, candidate_graph, bridge_rule,
                             schemas) > 0


# ---------------------------------------------------------------------------
# Comparator negative controls


def _control_block(data, address, mask):
    return [
        "^bb0(%a: !pto.vreg<64xf32>, %b: !pto.vreg<64xf32>, "
        "%p: !pto.ptr<f32, ub>):",
        f'%c = "pto.constant"() <{{value = {address} : index}}> : () -> index',
        f'%m0 = "pto.pset_b32"() <{{pattern = "{mask[0]}"}}> : () -> !pto.mask<b32>',
        f'%m1 = "pto.pset_b32"() <{{pattern = "{mask[1]}"}}> : () -> !pto.mask<b32>',
        f'"pto.vsts"({data[0]}, %p, %c, %m0) : '
        "(!pto.vreg<64xf32>, !pto.ptr<f32, ub>, index, !pto.mask<b32>) -> ()",
        f'"pto.vsts"({data[1]}, %p, %c, %m1) : '
        "(!pto.vreg<64xf32>, !pto.ptr<f32, ub>, index, !pto.mask<b32>) -> ()",
        '"func.return"() : () -> ()',
    ]


def comparator_controls():
    """Prove the shared DAG comparator rejects chunk, stride, mask and value wiring."""
    from check_vmipat_indexed_memory import canonical_block

    base = _control_block(("%a", "%b"), 0, ("PAT_ALL", "PAT_VL1"))
    native = canonical_block(base)
    mutations = {
        "chunk": _control_block(("%b", "%a"), 0, ("PAT_ALL", "PAT_VL1")),
        "stride": _control_block(("%a", "%b"), 1, ("PAT_ALL", "PAT_VL1")),
        "numeric": _control_block(("%a", "%b"), 7, ("PAT_ALL", "PAT_VL1")),
        "mask": _control_block(("%a", "%b"), 0, ("PAT_VL1", "PAT_ALL")),
    }
    passed = {}
    for name, block in mutations.items():
        if canonical_block(block) == native:
            raise ValueError(f"negative control {name} did not change the DAG")
        passed[name] = "PASS"
    return passed
