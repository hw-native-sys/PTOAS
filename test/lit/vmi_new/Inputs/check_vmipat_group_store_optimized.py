# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Verify optimized group-store roots through the complete lowering composition.

The optimized family is the non-exact/non-packed alternative catalog.  Its
large-group rows are derived independently: for N=64/128/256 every positive
divisor g>8 whose row fits one physical part becomes one contiguous row-stream
candidate per storage element and per legal port.  That is 12 (N,g) pairs *
(25 pointer + 23 memref) = 576 rows, on top of the 2896 historical candidates.
The 1/2/4/8 axis is a layout-label limit only and must not cap this operation
attribute.

Natural assignment may select a candidate whose operand layout is not the root
ABI layout.  In that case lowering materializes an explicit
``pto.vmi.ensure_layout`` bridge before the selected candidate.  The expected
DAG is therefore the composition

    root ABI physical ports -> selected ensure_layout bridge ->
    selected group_store candidate -> memory writes

and neither the raw candidate graph nor an arbitrary bridge is accepted.  The
bridge is recovered from a separate ensure-layout assignment pass, its exact
signature is checked against the root and candidate ports, and its generated
graph is verified with the existing ensure-layout oracle.  The selected
candidate's signature, operand conditions, address graph and memory writes are
still checked against the real lowered DAG.  Forced candidate lowering remains
an independent gate.

The generic condition/signature checks live in
``check_vmipat_store_conditions``, the graph primitives in
``check_vmipat_store_graph``, and the bridge/expected-DAG composition in
``check_vmipat_store_composition``.  This file keeps only the optimized domain,
the constant-witness policy, the natural-selection fixed point, and the CLI.
"""

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/vmipat-gen"))

import vmipat_gen as g  # noqa: E402
from patterns import ensure_layout, group_store  # noqa: E402
from vmipat_framework import (  # noqa: E402
    ContiguousMemRefSpec, IdentityMemRefSpec,
)
import matrix_shard  # noqa: E402
from check_vmipat_indexed_memory import parse_functions  # noqa: E402
from check_vmipat_store_conditions import (  # noqa: E402
    bind_scalars, check_candidate_signature, check_conditions, witnesses,
)
from check_vmipat_store_composition import (  # noqa: E402
    bridge_required, bridge_types, comparator_controls, expected_functions,
    query_bridge,
)
from check_vmipat_store_graph import (  # noqa: E402
    build_candidate_graph, logical_port_type, lower_and_compare, module,
    root_function, run_tool,
)
from check_vmipat_store_numeric import (  # noqa: E402
    check_composition as check_numeric_composition,
)

EXPECTED_DOMAIN = 3472
EXPECTED_LARGE_ROWS = 576
NEW_LARGE_COUNTS = (64, 128, 256)
STORAGE_ELEMENTS = (
    "f8E4M3", "f8E4M3FN", "f8E4M3FNUZ", "f8E4M3B11FNUZ",
    "f8E5M2", "f8E5M2FNUZ", "!pto.hif8", "!pto.f8E8M0",
    "!pto.f4E1M2x2", "!pto.f4E2M1x2", "i8", "si8", "ui8",
    "f16", "bf16", "!pto.hif8x2", "si16", "ui16", "i16",
    "f32", "tf32", "si32", "ui32", "i32", "!pto.bf16x2",
)
MEMREF_INCOMPATIBLE_ELEMENTS = ("!pto.hif8x2", "!pto.bf16x2")
MATRIX = "group_store_optimized_roots"
PHASES = ("domain", "forced", "natural")


def operation_groups(count):
    return tuple(group for group in range(1, count + 1) if count % group == 0)


def expected_large_rows():
    return {(count, groups, element, memref)
            for count in NEW_LARGE_COUNTS
            for groups in operation_groups(count) if groups > 8
            for element in STORAGE_ELEMENTS
            for memref in (False, True)
            if not memref or element not in MEMREF_INCOMPATIBLE_ELEMENTS}


def require_large_rows(rules):
    def is_memref(spec):
        return isinstance(spec, (IdentityMemRefSpec, ContiguousMemRefSpec))

    large = [rule for rule in rules if dict(rule.attributes)["num_groups"] > 8]
    actual = {(rule.count, dict(rule.attributes)["num_groups"],
               rule.sources[0].element, is_memref(rule.sources[1]))
              for rule in large}
    expected = expected_large_rows()
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(
            "optimized large-group rows mismatch: "
            f"missing={len(missing)} extra={len(extra)} "
            f"first_missing={missing[:2]} first_extra={extra[:2]}")
    for rule in large:
        if "_rows_stream" not in rule.pattern or rule.sources[0].layout != "contiguous":
            raise ValueError(f"{rule.pattern}: large group is not a contiguous row stream")
    return dict(large_group_rows=len(large),
                large_group_counts=sorted({count for count, *_ in actual}),
                large_operation_groups=sorted({groups for _, groups, *_ in actual}))


# ---------------------------------------------------------------------------
# Family-specific root text and selection policy


def root_text(rule, values):
    return bind_scalars(root_function(rule), ("%offset", "%stride"), values)


def bridge_root_function(root, candidate, bridge, values):
    """Logical forced composition: root ABI -> selected bridge -> selected store."""
    value_type = root.sources[0].type_name(root.count)
    bridged_type = candidate.sources[0].type_name(candidate.count)
    dst_type = logical_port_type(root.sources[1], root.count)
    groups = dict(root.attributes)["num_groups"]
    bridge_line = (
        f'  %bridged = "pto.vmi.ensure_layout"(%value) '
        f'{{pto.vmipat.selected = "{bridge.pattern}"}} : '
        f'({value_type}) -> ({bridged_type})')
    store_line = (
        f'  "pto.vmi.group_store"(%bridged, %dst, %witness0, %witness1) '
        f'{{num_groups = {groups} : i64, '
        f'pto.vmipat.selected = "{candidate.pattern}"}}')
    return (
        f'func.func @{root.pattern}(%value: {value_type}, %dst: {dst_type}, '
        f'%offset: index, %stride: index) {{\n'
        f'  %witness0 = arith.constant {values[0]} : index\n'
        f'  %witness1 = arith.constant {values[1]} : index\n'
        f'{bridge_line}\n'
        f'{store_line}\n'
        f'    : ({bridged_type}, {dst_type}, index, index) -> ()\n'
        '  return\n'
        '}'
    )


def _selected_ids(block):
    return re.findall(r'pto\.vmipat\.selected = "([^"]+)"', "\n".join(block))


def forced_verify(tool, rules, schemas, flags):
    values = [witnesses(rule) for rule in rules]
    text = module(root_text(rule, witness) for rule, witness in zip(rules, values))
    for rule, witness in zip(rules, values):
        check_conditions(rule, *witness)
    # A forced root names its own candidate.  Lowering must honor that ID: the
    # operand layout is the ABI layout, so the expected composition has no
    # bridge, and any bridge materialized by lowering is a DAG mismatch.
    candidate_graphs = [build_candidate_graph(rule, schemas, exact=False)
                        for rule in rules]
    expected = expected_functions(tool, rules, rules, candidate_graphs,
                                  [None] * len(rules), schemas,
                                  scalar_values=values)
    lower_and_compare(tool, text, flags, rules, expected,
                      "optimized group_store forced", canonicalize=True)
    numeric = 0
    for rule, graph, witness in zip(rules, candidate_graphs, values):
        numeric += check_numeric_composition(
            rule, rule, graph, None, schemas, scalar_values=witness)
    return len(rules), 0, numeric


def natural_selection(tool, rules, candidates, flags):
    values = [witnesses(rule) for rule in rules]
    text = module(root_text(rule, witness) for rule, witness in zip(rules, values))
    selected = []
    functions = {}
    assigned = None
    for _ in range(4):
        assigned = run_tool(tool, ["-", *flags, "-vmi-layout-assignment",
                                   "-verify-each", "-mlir-print-op-generic"], text)
        functions = parse_functions(assigned)
        selected = []
        for rule in rules:
            ids = _selected_ids(functions[rule.pattern])
            if len(ids) != 1 or ids[0] not in candidates:
                raise ValueError(
                    f"{rule.pattern}: missing generated solver selection {ids}")
            candidate = candidates[ids[0]]
            check_candidate_signature(rule, candidate)
            selected.append(candidate)
        changed = [witnesses(candidate) for candidate in selected]
        if changed == values:
            break
        text = module(root_text(rule, witness)
                      for rule, witness in zip(rules, changed))
        values = changed
    else:
        raise ValueError("natural solver selection did not stabilize across witnesses")
    # The root ABI only fixes types; the witness must satisfy the candidate the
    # solver actually selected.  Re-checking the root candidate's stricter
    # matching condition here would reject a legal equal-cost selection.
    for candidate, witness in zip(selected, values):
        check_conditions(candidate, *witness)
    return text, assigned, functions, selected, values


def natural_verify(tool, rules, schemas, candidates, ensure_candidates, flags,
                   cache, validated_bridges):
    text, assigned, functions, selected, values = natural_selection(
        tool, rules, candidates, flags)
    bridges = []
    bridge_ids = []
    forced_bridge_text = []
    candidate_graphs = []
    for rule, candidate in zip(rules, selected):
        bridge_types(functions[rule.pattern], rule, candidate)
        candidate_graphs.append(
            build_candidate_graph(candidate, schemas, exact=False))
        if not bridge_required(rule, candidate):
            bridges.append(None)
            bridge_ids.append(None)
            continue
        bridge = query_bridge(tool, rule, candidate, ensure_candidates, cache)
        bridges.append(bridge)
        bridge_ids.append(bridge.pattern)
        forced_bridge_text.append(
            bridge_root_function(rule, candidate, bridge, witnesses(candidate)))
    expected = expected_functions(tool, rules, selected, candidate_graphs,
                                  bridges, schemas, scalar_values=values,
                                  validated_bridges=validated_bridges)
    lower_and_compare(tool, assigned, flags, rules, expected,
                      "optimized group_store natural", canonicalize=True)
    # The same expected DAG must also appear when the recovered bridge ID is
    # forced explicitly; an arbitrary ensure implementation cannot sneak in.
    natural_bridge_rules = [rule for rule, bridge in zip(rules, bridges) if bridge]
    if forced_bridge_text:
        wanted = {f"fragment_{rule.pattern}" for rule in natural_bridge_rules}
        natural_bridge_expected = {name: expected[name] for name in wanted}
        lower_and_compare(tool, module(forced_bridge_text), flags,
                          natural_bridge_rules, natural_bridge_expected,
                          "optimized group_store natural bridge",
                          canonicalize=True)
    numeric = 0
    for rule, candidate, graph, bridge, witness in zip(
            rules, selected, candidate_graphs, bridges, values):
        numeric += check_numeric_composition(
            rule, candidate, graph, bridge, schemas, scalar_values=witness)
    return (len(rules), sum(1 for bridge in bridges if bridge is not None),
            bridge_ids, numeric)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool")
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    matrix_shard.add_shard_arguments(parser)
    args = parser.parse_args()
    executable = shutil.which(args.tool)
    if not executable:
        raise ValueError(f"missing tool: {args.tool}")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("limit must be positive")
    shard_requested = args.shard_index is not None or args.shard_count is not None
    if shard_requested and args.limit is not None:
        raise ValueError("--limit is a development subset and cannot be combined with sharding")
    tool = Path(executable).resolve()
    schemas = g.load_schemas(tool.parents[2] / "vmipat/PTOOps.json")
    registry = g.Registry(g.LEGAL_ELEMENT_COUNTS)
    ops = g.ODSOps(lambda: g.active_graph.get(), schemas)
    group_store.register(registry.pattern, g.VReg, g.Scalar, g.N, ops, g.physical_type)
    candidates = {rule.pattern: rule for rule in registry.rules}
    rules = [rule for rule in registry.rules
             if not rule.pattern.startswith(("gstore_exact_", "gstore_packed_exact_"))]
    total = len(rules)
    if total != EXPECTED_DOMAIN:
        raise ValueError(f"optimized grouped-store domain has {total} candidates, "
                         f"expected {EXPECTED_DOMAIN}")
    domain = require_large_rows(rules)
    if domain["large_group_rows"] != EXPECTED_LARGE_ROWS:
        raise ValueError(f"optimized large-group rows={domain['large_group_rows']}, "
                         f"expected={EXPECTED_LARGE_ROWS}")
    ensure_registry = g.Registry(g.LEGAL_ELEMENT_COUNTS)
    ensure_layout.register(ensure_registry.pattern, g.VReg, g.N, ops)
    ensure_candidates = {rule.pattern: rule for rule in ensure_registry.rules}
    print("GROUP_OPTIMIZED_DOMAIN "
          f"domain={total} baseline={total - domain['large_group_rows']} "
          f"large_group_rows={domain['large_group_rows']} "
          f"counts={','.join(map(str, domain['large_group_counts']))} "
          f"groups={','.join(map(str, domain['large_operation_groups']))} "
          "layouts=contiguous ports=ptr,memref domain_oracle=PASS", flush=True)
    controls = comparator_controls()
    print("GROUP_OPTIMIZED_CONTROLS "
          + " ".join(f"{name}={value}" for name, value in sorted(controls.items())),
          flush=True)
    plan, rules = matrix_shard.resolve_shard(MATRIX, rules, args,
                                             expected_count=total)
    if args.limit is not None:
        rules = rules[:args.limit]
    args.workdir.mkdir(parents=True, exist_ok=True)
    flags = []
    forced = 0
    natural = 0
    bridges = 0
    numeric_compositions = 0
    selected_layout_changes = set()
    bridge_cache = {}
    validated_bridges = set()
    for start in range(0, len(rules), 16):
        batch = rules[start:start + 16]
        try:
            forced_count, _forced_bridges, forced_numeric = forced_verify(
                tool, batch, schemas, flags)
            forced += forced_count
            numeric_compositions += forced_numeric
            count, bridged, bridge_ids, natural_numeric = natural_verify(
                tool, batch, schemas, candidates, ensure_candidates, flags,
                bridge_cache, validated_bridges)
            natural += count
            bridges += bridged
            numeric_compositions += natural_numeric
            for root, bridge_id in zip(batch, bridge_ids):
                if bridge_id is not None:
                    selected_layout_changes.add(bridge_id)
        except (ValueError, KeyError) as error:
            roots = [root_text(rule, witnesses(rule)) for rule in batch]
            (args.workdir / "failed-roots.pto").write_text(module(roots))
            (args.workdir / "failure.txt").write_text(str(error) + "\n")
            raise
        print(f"GROUP_OPTIMIZED_ROOTS progress={min(start + 16, len(rules))}/{len(rules)}",
              flush=True)
    summary = {"domain": total, "tested": len(rules), "full": len(rules) == total,
               "mode": "default",
               "forced_dag": "PASS", "assigned_dag": "PASS",
               "large_group_rows": domain["large_group_rows"],
               "domain_oracle": "PASS",
               "forced_roots": forced, "natural_roots": natural,
               "bridged_roots": bridges, "bridge_variants": len(selected_layout_changes),
               "numeric_compositions": numeric_compositions,
               "numeric_skipped": 0,
               "negative_controls": controls}
    if plan is not None:
        summary.update(shard_index=plan.shard_index, shard_count=plan.shard_count,
                       shard_rules=plan.rule_count, total_rules=plan.total_rules,
                       domain_fingerprint=plan.domain_fingerprint)
    (args.workdir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))
    if plan is not None:
        matrix_shard.write_record(args.shard_record, plan, phases=PHASES)
        print(plan.marker(), flush=True)


if __name__ == "__main__":
    main()
