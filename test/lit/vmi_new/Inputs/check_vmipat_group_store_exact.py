# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Validate the whole exact same-element grouped-store family independently.

The legal operation domain is derived from the public contract, not from the
generator: for each legal logical count N the operation attribute ``num_groups``
is every positive divisor of N.  That axis is deliberately independent of the
finite layout-label domain (``num_groups`` 1/2/4/8 is a layout spelling only).
The exact family covers every reachable layout, every storage element and both
pointer and legal ranked-memref ports, so the new g16/32/64/128/256 rows are
counted here and cannot be hidden by a g<=8 restriction.

The checker builds all 22272 physical graphs, interprets ordered byte writes
with poison-filled padding, verifies every physical function natively, and
optionally emits representative LLVM.  ``--roots`` checks forced candidates and natural solver selection through
the default assignment/lowering path once each. Stale catalogs fail and no
absent signature is skipped; fragment checks never stand in for root checks.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/vmipat-gen"))

import vmipat_gen as g  # noqa: E402
from patterns import ensure_layout, group_store, group_store_exact  # noqa: E402
from vmipat_framework import ContiguousMemRefSpec, IdentityMemRefSpec  # noqa: E402
from check_vmipat_indexed_memory import (  # noqa: E402
    check_lowering_residual, compare_with_native, parse_functions,
)
from group_store_exact_oracle import (  # noqa: E402
    check_order_sensitivity, check_poison_sensitivity, check_semantics,
)
from check_vmipat_store_conditions import check_candidate_signature  # noqa: E402
from check_vmipat_store_composition import (  # noqa: E402
    bridge_numeric, bridge_types, comparator_controls, expected_functions,
    numeric_composition, query_bridge,
)
from check_vmipat_store_graph import (  # noqa: E402
    build_candidate_graph, module, root_function, run_tool,
)
from matrix_shard import (  # noqa: E402
    add_shard_arguments, resolve_shard, write_record,
)

EXPECTED_RULES = 22272
EXPECTED_POINTERS = 11600
EXPECTED_MEMREF = 10672
EXPECTED_LARGE_GROUP_RULES = 6336
BATCH_SIZE = 64

# Public contract inputs for the independent domain oracle.  They are typed
# here instead of imported so a generator-side deletion or narrowing cannot
# silently shrink the expected set.
LEGAL_COUNTS = (1, 2, 4, 8, 64, 128, 256)
GROUP_LABEL_COUNTS = (1, 2, 4, 8)
STORAGE_ELEMENTS = (
    "f8E4M3", "f8E4M3FN", "f8E4M3FNUZ", "f8E4M3B11FNUZ",
    "f8E5M2", "f8E5M2FNUZ", "!pto.hif8", "!pto.f8E8M0",
    "!pto.f4E1M2x2", "!pto.f4E2M1x2", "i8", "si8", "ui8",
    "f16", "bf16", "!pto.hif8x2", "si16", "ui16", "i16",
    "f32", "tf32", "si32", "ui32", "i32", "!pto.bf16x2",
)
MEMREF_INCOMPATIBLE_ELEMENTS = ("!pto.hif8x2", "!pto.bf16x2")


def operation_groups(count):
    """Every positive divisor accepted as the operation attribute."""
    return tuple(group for group in range(1, count + 1) if count % group == 0)


def layout_domain(count):
    """The finite layout-label contract, independent of the operation axis."""
    layouts = ["contiguous", "contiguous, lane_stride = 2",
               "contiguous, lane_stride = 4"]
    for factor in (2, 4):
        for stride in (1, 2, 4):
            suffix = f", lane_stride = {stride}" if stride != 1 else ""
            layouts.append(f"deinterleaved = {factor}{suffix}")
        layouts.append(f"block_deinterleaved = {factor}")
    if count in GROUP_LABEL_COUNTS:
        for stride in (1, 2, 4):
            suffix = f", lane_stride = {stride}" if stride != 1 else ""
            layouts.append(f"num_groups = {count}{suffix}")
        for slots in (1, 8):
            for stride in (1, 2, 4):
                suffix = f", lane_stride = {stride}" if stride != 1 else ""
                layouts.append(f"num_groups = {count}, slots = {slots}{suffix}")
    return tuple(layouts)


def expected_domain():
    """Exact same-element signatures from the public axes only."""
    return {(count, element, layout, groups, memref)
            for count in LEGAL_COUNTS
            for element in STORAGE_ELEMENTS
            for layout in layout_domain(count)
            for groups in operation_groups(count)
            for memref in (False, True)
            if not memref or element not in MEMREF_INCOMPATIBLE_ELEMENTS}


def registered_domain(rules):
    def is_memref(spec):
        return isinstance(spec, (IdentityMemRefSpec, ContiguousMemRefSpec))

    return {(rule.count, rule.sources[0].element, rule.sources[0].layout,
             dict(rule.attributes)["num_groups"], is_memref(rule.sources[1]))
            for rule in rules}


def require_domain(rules):
    expected = expected_domain()
    actual = registered_domain(rules)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(
            "exact grouped-store domain mismatch: "
            f"missing={len(missing)} extra={len(extra)} "
            f"first_missing={missing[:2]} first_extra={extra[:2]}")
    group_counts = Counter(signature[3] for signature in actual)
    expected_groups = {group for count in LEGAL_COUNTS
                       for group in operation_groups(count)}
    if set(group_counts) != expected_groups:
        raise ValueError(f"exact grouped-store groups differ: {sorted(group_counts)}")
    large = sum(number for group, number in group_counts.items() if group > 8)
    if large != EXPECTED_LARGE_GROUP_RULES:
        raise ValueError(f"exact large-group rules={large}, expected={EXPECTED_LARGE_GROUP_RULES}")
    return dict(group_counts={str(group): group_counts[group]
                              for group in sorted(group_counts)},
                large_group_rules=large,
                layout_counts=[len(layout_domain(count)) for count in LEGAL_COUNTS],
                domain_oracle="PASS")


def build(rule, schemas, *, exact=True):
    """Backward-compatible name for the shared physical graph builder."""
    return build_candidate_graph(rule, schemas, exact=exact)


def run(tool, flags, source, *, timeout=180):
    """Backward-compatible name for the shared tool runner."""
    return run_tool(tool, flags, source, timeout=timeout)


def physical_verify(tool, fragments):
    output = run_tool(tool, ["-", "-verify-each", "-mlir-print-op-generic"],
                      module(fragments))
    if output.count('sym_name = "fragment_') != len(fragments):
        raise ValueError("native physical verifier did not preserve all fragments")
    return parse_functions(output)


def root_verify(tool, rules, graphs, schemas, candidates, ensure_candidates,
                bridge_cache, numeric_stats):
    text = module(root_function(rule) for rule in rules)
    output = run_tool(tool, ["-", "-vmi-to-vpto", "-verify-each",
                             "-mlir-print-op-generic"], text)
    check_lowering_residual(output, "group_store forced")
    native = parse_functions(output)
    renamed = {f"f{index}": native[rule.pattern] for index, rule in enumerate(rules)}
    compare_with_native(graphs, renamed, rules)
    unselected = re.sub(r', pto.vmipat.selected = "[^"]+"', "", text)
    assigned = run_tool(tool, ["-", "-vmi-layout-assignment", "-verify-each",
                          "-mlir-print-op-generic"], unselected)
    selected = []
    assigned_functions = parse_functions(assigned)
    for rule in rules:
        block = assigned_functions.get(rule.pattern, [])
        ids = re.findall(r'pto\.vmipat\.selected = "([^"]+)"', "\n".join(block))
        if len(ids) != 1 or ids[0] not in candidates:
            raise ValueError(f"{rule.pattern}: missing or unknown solver selection: {ids}")
        candidate = candidates[ids[0]]
        if candidate.operand_conditions:
            raise ValueError(
                f"{rule.pattern}: unconditional exact root selected conditional "
                f"candidate {candidate.pattern}: {candidate.operand_conditions}")
        check_candidate_signature(rule, candidate)
        selected.append(candidate)
    candidate_graphs = [build_candidate_graph(candidate, schemas, exact=False)
                        for candidate in selected]
    bridges = []
    for rule, candidate in zip(rules, selected):
        bridge_types(assigned_functions[rule.pattern], rule, candidate)
        bridges.append(query_bridge(tool, rule, candidate,
                                    ensure_candidates, bridge_cache))
    for bridge in {bridge.pattern: bridge for bridge in bridges if bridge}.values():
        bridge_numeric(bridge, schemas)
        numeric_stats["bridges"] += 1
    for rule, candidate, candidate_graph, bridge in zip(
            rules, selected, candidate_graphs, bridges):
        if not numeric_composition(rule, candidate, candidate_graph,
                                   bridge, schemas):
            raise ValueError(
                f"{rule.pattern}: numeric composition was not completed")
        numeric_stats["numeric"] += 1
    expected = expected_functions(tool, rules, selected, candidate_graphs,
                                  bridges, schemas, scalar_values=None)
    output = run_tool(tool, ["-", "-vmi-to-vpto", "-verify-each",
                        "-mlir-print-op-generic"], assigned)
    check_lowering_residual(output, "group_store natural")
    native = parse_functions(output)
    renamed = {f"f{index}": native[rule.pattern] for index, rule in enumerate(rules)}
    compare_with_native(expected, renamed, rules)


def representative(rule):
    source = rule.sources[0]
    groups = dict(rule.attributes)["num_groups"]
    if isinstance(rule.sources[1], (IdentityMemRefSpec, ContiguousMemRefSpec)):
        return False
    if rule.count == 256 and groups == 4 and source.layout == "deinterleaved = 4, lane_stride = 4":
        return True
    if source.element not in ("i8", "i16", "i32"):
        return False
    return ((rule.count == 8 and groups == 8 and source.layout in (
        "num_groups = 8, slots = 1, lane_stride = 4",
        "num_groups = 8, slots = 8, lane_stride = 4", "num_groups = 8")) or
        (rule.count == 64 and groups == 2 and source.layout in (
            "contiguous, lane_stride = 4", "deinterleaved = 2, lane_stride = 2",
            "block_deinterleaved = 2", "block_deinterleaved = 4")))


def kernel_text(rule, graph):
    text = graph.mlir_function(rule.pattern)
    return text.replace(" {\n", " attributes {pto.kernel} {\n", 1)


def llvm_verify(compiler, workdir, kernels):
    path = workdir / "representative-physical-kernels.pto"
    path.write_text('module attributes {pto.target_arch = "a5", pto.kernel_kind = #pto.kernel_kind<vector>} {\n'
                    + "\n".join(kernels) + "\n}\n")
    target = workdir / "representative.ll"
    result = subprocess.run([str(compiler), "--pto-arch=a5", "--pto-backend=vpto",
                             "--emit-vpto-llvm-ir", str(path), "-o", str(target)],
                            text=True, capture_output=True, timeout=300, check=False)
    (workdir / "representative.err").write_text(result.stderr)
    if result.returncode:
        raise ValueError(f"representative LLVM failed:\n{result.stderr[:8000]}")
    llvm = target.read_text()
    if len(re.findall(r"^define ", llvm, re.M)) != len(kernels):
        raise ValueError("representative LLVM omitted a kernel")
    if "!pto." in llvm:
        raise ValueError("representative LLVM retained a PTO type")
    return len(kernels)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool")
    parser.add_argument("--schemas", type=Path)
    parser.add_argument("--compiler")
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--roots", action="store_true", help="require default selected-ID and solver root lowering")
    parser.add_argument("--limit", type=int, help="development subset; never reported as full coverage")
    add_shard_arguments(parser)
    return parser.parse_args()


def resolve_tool(value):
    return Path(shutil.which(value) or value).resolve(strict=True)


def main():
    args = arguments()
    tool = resolve_tool(args.tool)
    schemas = g.load_schemas(args.schemas or tool.parents[2] / "vmipat/PTOOps.json")
    args.workdir.mkdir(parents=True, exist_ok=True)
    registry = g.Registry(g.LEGAL_ELEMENT_COUNTS)
    ops = g.ODSOps(lambda: g.active_graph.get(), schemas)
    group_store_exact.register(registry.pattern, g.VReg, g.Scalar, g.N, ops, g.physical_type)
    rules = registry.rules
    candidates = {}
    ensure_candidates = {}
    if args.roots:
        complete = g.Registry(g.LEGAL_ELEMENT_COUNTS)
        group_store.register(complete.pattern, g.VReg, g.Scalar, g.N, ops, g.physical_type)
        candidates = {rule.pattern: rule for rule in complete.rules}
        ensure_registry = g.Registry(g.LEGAL_ELEMENT_COUNTS)
        ensure_layout.register(ensure_registry.pattern, g.VReg, g.N, ops)
        ensure_candidates = {rule.pattern: rule for rule in ensure_registry.rules}
    pointers = sum(not isinstance(rule.sources[1], (IdentityMemRefSpec, ContiguousMemRefSpec)) for rule in rules)
    memrefs = len(rules) - pointers
    if (len(rules) != EXPECTED_RULES or pointers != EXPECTED_POINTERS or
            memrefs != EXPECTED_MEMREF):
        raise ValueError(f"domain changed: rules={len(rules)} pointers={pointers} "
                         f"memrefs={memrefs}; reconcile finite contract")
    if len({rule.pattern for rule in rules}) != len(rules):
        raise ValueError("duplicate pattern identifiers")
    domain = require_domain(rules)
    print("GROUP_STORE_EXACT_DOMAIN "
          f"rules={len(rules)} pointers={pointers} memrefs={memrefs} "
          f"large_group_rules={domain['large_group_rules']} "
          f"groups={','.join(domain['group_counts'])} "
          f"layout_counts={','.join(map(str, domain['layout_counts']))} "
          "operation_groups=positive-divisors layout_groups=1/2/4/8",
          flush=True)
    if args.limit is not None and args.shard_index is not None:
        raise ValueError("--limit is a development subset and cannot be combined with sharding")
    plan, rules = resolve_shard("group_store_exact_graphs", rules, args,
                                expected_count=len(rules))
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be positive")
        rules = rules[:args.limit]
    cases = 0
    nodes = 0
    fragments = []
    batch_rules = []
    kernels = []
    sensitivity = False
    poison_sensitivity = False
    bridge_cache = {}
    numeric_stats = {"bridges": 0, "numeric": 0, "numeric_skipped": 0}
    controls = comparator_controls() if args.roots else {}
    if args.roots:
        print("GROUP_STORE_EXACT_CONTROLS "
              + " ".join(f"dag_{name}={value}"
                         for name, value in sorted(controls.items())), flush=True)
    for number, rule in enumerate(rules, 1):
        graph = build_candidate_graph(rule, schemas)
        cases += check_semantics(rule, graph)
        nodes += len(graph.nodes)
        if not sensitivity and dict(rule.attributes)["num_groups"] > 1:
            check_order_sensitivity(rule, graph)
            sensitivity = True
        if (not poison_sensitivity and rule.count == 8 and rule.sources[0].element == "i32" and
                rule.sources[0].layout == "contiguous, lane_stride = 4"):
            check_poison_sensitivity(rule, graph)
            poison_sensitivity = True
        fragments.append(graph.mlir_function(rule.pattern))
        batch_rules.append(rule)
        if representative(rule):
            kernels.append(kernel_text(rule, graph))
        if len(fragments) == BATCH_SIZE or number == len(rules):
            graphs = physical_verify(tool, fragments)
            if args.roots:
                root_verify(tool, batch_rules, graphs, schemas, candidates,
                            ensure_candidates, bridge_cache, numeric_stats)
            fragments.clear()
            batch_rules.clear()
        if number % 256 == 0:
            print(f"GROUP_STORE_EXACT progress={number}/{len(rules)} cases={cases}", flush=True)
    llvm = llvm_verify(resolve_tool(args.compiler), args.workdir, kernels) if args.compiler and kernels else 0
    summary = dict(rules=len(rules), registered_rules=EXPECTED_RULES,
                   complete_domain=args.limit is None and plan is None, cases=cases, nodes=nodes,
                   physical="PASS", domain_oracle=domain["domain_oracle"],
                   group_counts=domain["group_counts"],
                   large_group_rules=domain["large_group_rules"],
                   layout_counts=domain["layout_counts"],
                   root_native="PASS" if args.roots else "NOT_RUN", llvm_kernels=llvm,
                   overlap_order_sensitivity=sensitivity, poison_sensitivity=poison_sensitivity,
                   composition_bridges=numeric_stats["bridges"],
                   numeric_compositions=numeric_stats["numeric"],
                   numeric_compositions_skipped=numeric_stats["numeric_skipped"],
                   negative_controls=controls if args.roots else "NOT_RUN",
                   default_forced_roots=len(rules) if args.roots else 0,
                   default_solver_roots=len(rules) if args.roots else 0)
    if plan is not None:
        summary.update(shard_index=plan.shard_index, shard_count=plan.shard_count,
                       shard_rules=plan.rule_count, total_rules=plan.total_rules,
                       domain_fingerprint=plan.domain_fingerprint)
    (args.workdir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("GROUP_STORE_EXACT " + json.dumps(summary, sort_keys=True), flush=True)
    if plan is not None:
        if args.shard_record:
            write_record(args.shard_record, plan, phases=("semantics", "physical", "roots"))
        print(plan.marker(), flush=True)


if __name__ == "__main__":
    main()
