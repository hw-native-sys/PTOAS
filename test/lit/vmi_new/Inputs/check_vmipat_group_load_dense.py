# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Validate the dense group-load domain, graphs, roots, and lowering.

The domain oracle is reconstructed from the public op and layout contracts in
``group_load_dense_oracle``.  Every registered dense rule is built and
interpreted against that oracle.  ``--roots`` additionally builds a real
logical root for every selected signature, runs layout assignment and lowering
twice, and keeps the result live in the function return:

* the forced phase carries the exact ``pto.vmipat.selected`` candidate ID and
  must assign and lower to that candidate's graph;
* the natural phase strips the ID, lets the solver choose a registered
  ``pto.vmi.group_load`` candidate, and compares the lowered graph with the
  candidate the solver actually selected.

The semantics phase also enumerates every non-dense candidate whose signature
is in the dense domain and interprets its *actual* graph with the independent
address oracle.  A natural selection outside that checked set is rejected, so
``natural_other == 0`` is not used as evidence that the non-dense branch is
correct.  An oracle that cannot model an overlapping candidate is reported as
a hard failure rather than skipped.

Every root preserves the concrete source port (pointer or ranked identity
memref), element type, logical count, ``num_groups`` attribute, and result
layout.  A lowered graph is accepted only when its SSA dataflow and returned
parts match the generated candidate graph, whose addresses are checked by the
independent oracle.  Identity-memref roots also get a constant-offset/stride
proof under ``load-safety=error`` so the declared read envelope fits the exact
memref extent instead of an invented capacity.

Sharded runs validate the complete 16320-signature domain first, then execute
only the manifest-selected shard.  A shard record is written only after every
phase of that shard passed; a single shard is never reported as full coverage.

Envelope coverage is a whole-domain property.  The static partition proves
that all 7820 identity-memref signatures belong to exactly one shard, but a
balanced shard may contain only pointer signatures (the current partition has
two such shards).  Such a shard must not require an invented memref and must
record ``envelope_status=NOT_APPLICABLE`` rather than claim an envelope proof
it did not run.  Every actual memref of every shard is still verified, and the
complementary shards carry the complete envelope acceptance.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter, namedtuple
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/vmipat-gen"))

import vmipat_gen as g  # noqa: E402
from patterns import group_load  # noqa: E402
from type_expansion import STORAGE_BITS  # noqa: E402
from vmipat_framework import IdentityMemRefSpec  # noqa: E402
from group_load_dense_oracle import (  # noqa: E402
    DENSE_LAYOUTS, NON_DENSE_STRIDES, check_rule, dense_placements,
    expected_domain,
)
from matrix_shard import (  # noqa: E402
    add_shard_arguments, load_manifest, resolve_shard, shard_bounds, write_json,
)
from check_vmipat_indexed_memory import (  # noqa: E402
    canonical_block, check_lowering_residual, function_argument_types,
    parse_functions,
)

DENSE_PREFIX = "gload_dense_"
EXPECTED_RULES = 16320
BATCH_SIZE = 32
ROOT_BATCH_SIZE = 32
PHASES = ("semantics", "physical", "forced", "natural", "envelope")
LOAD_SAFETY = "policy"


def is_dense(rule):
    return rule.pattern.startswith(DENSE_PREFIX)


CheckerContext = namedtuple(
    "CheckerContext", "tool schemas ops dense_rules candidates domain coverage")


@dataclass
class RunStats:
    """Mutable counters accumulated while the selected shard is executed."""

    cases: int = 0
    nodes: int = 0
    kernels: list = field(default_factory=list)
    cache: dict = field(default_factory=dict)
    failures: list = field(default_factory=list)
    forced_roots: int = 0
    natural_roots: int = 0
    natural_selected: Counter = field(default_factory=Counter)
    natural_other_cases: int = 0
    envelope_roots: int = 0


def is_memref(spec):
    return isinstance(spec, IdentityMemRefSpec)


def signature(rule):
    return (rule.count, rule.results[0].element, rule.results[0].layout,
            dict(rule.attributes)["num_groups"], is_memref(rule.sources[0]))


def registered_domain(rules):
    return {signature(rule) for rule in rules}


def require_domain(rules):
    expected = expected_domain()
    if len(expected) != EXPECTED_RULES:
        raise ValueError(f"dense group-load oracle={len(expected)}, "
                         f"expected={EXPECTED_RULES}")
    actual = registered_domain(rules)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(
            "dense group-load domain mismatch: "
            f"missing={len(missing)} extra={len(extra)} "
            f"first_missing={missing[:2]} first_extra={extra[:2]}")
    counts = sorted({rule.count for rule in rules})
    groups = sorted({dict(rule.attributes)["num_groups"] for rule in rules})
    group_counts = Counter(dict(rule.attributes)["num_groups"] for rule in rules)
    layout_counts = Counter(rule.results[0].layout for rule in rules)
    pointers = sum(not is_memref(rule.sources[0]) for rule in rules)
    memrefs = len(rules) - pointers
    return {"counts": counts, "groups": groups,
            "group_counts": {str(group): group_counts[group]
                             for group in sorted(group_counts)},
            "layout_counts": [layout_counts[layout] for layout in DENSE_LAYOUTS],
            "pointers": pointers, "memrefs": memrefs,
            "layouts": list(DENSE_LAYOUTS), "domain_oracle": "PASS"}


def envelope_coverage(dense_rules, shard_count):
    """Prove the static partition assigns every identity memref to one shard.

    The envelope phase is keyed by identity-memref rules, not by shards.  A
    balanced shard can legitimately contain only pointer signatures, so no
    shard may be required to own a memref.  The whole-domain accounting below
    proves those ptr-only shards are the complement of the shards that do own
    memrefs, not dropped coverage.
    """
    ordered = sorted(dense_rules, key=lambda rule: rule.pattern)
    ids = [rule.pattern for rule in ordered]
    by_id = {rule.pattern: rule for rule in ordered}
    shard_memrefs = []
    for index in range(shard_count):
        start, end = shard_bounds(len(ids), shard_count, index)
        shard_memrefs.append(sum(is_memref(by_id[rule_id].sources[0])
                                 for rule_id in ids[start:end]))
    total = sum(shard_memrefs)
    expected = sum(is_memref(rule.sources[0]) for rule in ordered)
    if total != expected:
        raise ValueError(
            f"shard envelope partition covers {total} memrefs, "
            f"domain has {expected}")
    return {
        "global_memrefs": total,
        "shard_memrefs": shard_memrefs,
        "ptr_only_shards": [index for index, count in enumerate(shard_memrefs)
                            if count == 0],
        "shard_count": shard_count,
    }


def build(rule, schemas, ops, *, dense=True):
    sources = g.physical_source_groups(rule)
    graph = g.Graph(schemas, tuple(part for group in sources for part in group))
    token = g.active_graph.set(graph)
    try:
        outputs = rule.emit(graph.inputs, sources)
    finally:
        g.active_graph.reset(token)
    results = tuple(part for spec in rule.results
                    for part in g.physical_part_types(spec, rule.count))
    graph.finish(outputs, results)
    g.validate_root(rule, schemas, graph)
    if dense:
        _, parts = dense_placements(
            rule.count, rule.results[0].element, rule.results[0].layout)
        if len(outputs) != parts:
            raise ValueError(f"{rule.pattern}: graph arity disagrees with the oracle")
    return graph, outputs


def logical_port_type(spec, count):
    """Concrete logical source type with the exact logical stream extent.

    The dense family reads exactly ``count`` storage elements when the rows are
    the legal contiguous stream ``offset = 0, stride = group_size``.  A memref
    root therefore declares that exact extent instead of an arbitrary large
    allocation.  The constant-offset/stride envelope phase proves the declared
    read envelope fits this extent under ``load-safety=error``.
    """
    if not is_memref(spec):
        return spec.type_name(count)
    inner = spec.type.removeprefix("!pto.ptr<").removesuffix(">")
    element, space = inner.rsplit(", ", 1)
    space = {"ub": "vec"}.get(space, space)
    return f"memref<{count}x{element}, #pto.address_space<{space}>>"


def root_function(rule, *, selected):
    source = logical_port_type(rule.sources[0], rule.count)
    result = rule.results[0].type_name(rule.count)
    groups = dict(rule.attributes)["num_groups"]
    selection = f', pto.vmipat.selected = "{rule.pattern}"' if selected else ""
    return (
        f"  func.func @{rule.pattern}(%src: {source}, %off: index, "
        f"%stride: index) -> {result} {{\n"
        f'    %x = "pto.vmi.group_load"(%src, %off, %stride) '
        f"{{num_groups = {groups} : i64{selection}}} "
        f": ({source}, index, index) -> {result}\n"
        f"    return %x : {result}\n"
        f"  }}\n")


def constant_root_function(rule):
    """A memref root with the exact contiguous stream and a static envelope."""
    source = logical_port_type(rule.sources[0], rule.count)
    result = rule.results[0].type_name(rule.count)
    groups = dict(rule.attributes)["num_groups"]
    group_size = rule.count // groups
    return (
        f"  func.func @{rule.pattern}(%src: {source}) -> {result} {{\n"
        f"    %c0 = arith.constant 0 : index\n"
        f"    %cs = arith.constant {group_size} : index\n"
        f'    %x = "pto.vmi.group_load"(%src, %c0, %cs) '
        f'{{num_groups = {groups} : i64, pto.vmipat.selected = "{rule.pattern}"}} '
        f": ({source}, index, index) -> {result}\n"
        f"    return %x : {result}\n"
        f"  }}\n")


def module_text(functions):
    return "module {\n" + "\n".join(functions) + "\n}\n"


def run(tool, flags, source, timeout=300):
    result = subprocess.run([str(tool), *flags], input=source, text=True,
                            capture_output=True, timeout=timeout, check=False)
    if result.returncode:
        raise ValueError(f"{tool.name} {' '.join(flags)} failed:\n"
                         f"{result.stderr[:8000]}")
    return result.stdout


def physical_verify(tool, fragments):
    text = module_text(fragments)
    output = run(tool, ["-", "-verify-each", "-mlir-print-op-generic"], text)
    if output.count('sym_name = "fragment_') != len(fragments):
        raise ValueError("native physical verifier did not preserve every fragment")
    return parse_functions(output)


def selected_ids(block, rule):
    ids = re.findall(r'pto\.vmipat\.selected = "([^"]+)"', "\n".join(block))
    if len(ids) != 1:
        raise ValueError(f"{rule.pattern}: expected one solver selection, got {ids}")
    return ids[0]


def adapt_root_memref(block, rule):
    """Adapt the expected pointer graph to the root's exact identity memref."""
    spec = rule.sources[0]
    if not is_memref(spec):
        return block
    types = list(function_argument_types(block))
    names = re.findall(r"(%arg[0-9]+):", block[0])
    if (len(types) != 3 or types[0] != spec.type or
            tuple(types[1:]) != ("index", "index")):
        raise ValueError(f"{rule.pattern}: unexpected physical root arguments")
    memref = logical_port_type(spec, rule.count)
    replacements = {names[0]: "%memref_adapter_0"}
    adapters = [
        f'%memref_adapter_0 = "pto.castptr"({names[0]}) : '
        f"({memref}) -> {spec.type}",
    ]
    types[0] = memref
    header = "^bb0(" + ", ".join(
        f"{name}: {typ}" for name, typ in zip(names, types)) + "):"
    body = [
        re.sub(r"%arg[0-9]+(?![A-Za-z0-9_])",
               lambda match: replacements.get(match.group(), match.group()), line)
        for line in block[1:]
    ]
    return [header, *adapters, *body]


def compare_root(expected, native, roots, actual):
    failures = []
    for root, candidate in zip(roots, actual):
        graph_name = f"fragment_{candidate.pattern}"
        if graph_name not in expected or root.pattern not in native:
            failures.append(f"{root.pattern}: missing candidate graph or lowered function")
            continue
        graph_block = adapt_root_memref(expected[graph_name], candidate)
        native_block = native[root.pattern]
        if function_argument_types(graph_block) != function_argument_types(
                native_block):
            failures.append(f"{root.pattern}: physical input types differ")
            continue
        interner = {}
        if canonical_block(graph_block, interner=interner) != canonical_block(
                native_block, interner=interner):
            failures.append(f"{root.pattern}: canonical physical DAG differs")
    if failures:
        raise ValueError("root lowering comparison failed:\n" +
                         "\n".join(failures[:8]))


def check_root_signature(root, candidate):
    if signature(root) != signature(candidate):
        raise ValueError(
            f"{root.pattern}: selected candidate {candidate.pattern} changes "
            f"the root signature")


def assign_roots(tool, rules, *, selected):
    """Assign layouts for one root batch, preserving or requesting the ID."""
    text = module_text(root_function(rule, selected=selected) for rule in rules)
    assigned = run(
        tool, ["-",
               "-vmi-layout-assignment", "-verify-each",
               "-mlir-print-op-generic"], text)
    return assigned, parse_functions(assigned)


def lower_assigned(tool, assigned, phase):
    """Lower one already-assigned module and reject residual VMI/casts."""
    lowered = run(
        tool, ["-",
               f"-vmi-to-vpto=load-safety={LOAD_SAFETY}", "-verify-each",
               "-mlir-print-op-generic"], assigned)
    check_lowering_residual(lowered, phase)
    return parse_functions(lowered)


def forced_verify(tool, rules, expected):
    """Force each dense candidate ID and compare its real lowered graph."""
    assigned_text, assigned = assign_roots(tool, rules, selected=True)
    for rule in rules:
        if rule.pattern not in assigned:
            raise ValueError(f"{rule.pattern}: forced assignment lost the function")
    lowered = lower_assigned(tool, assigned_text, "forced dense group-load")
    compare_root(expected, lowered, rules, rules)


def selected_candidate(rule, candidate_id, candidates):
    if candidate_id not in candidates:
        raise ValueError(
            f"{rule.pattern}: natural solver selected unknown candidate "
            f"{candidate_id!r}")
    candidate = candidates[candidate_id]
    check_root_signature(rule, candidate)
    return candidate


def candidate_oracle_cases(rule, candidate, oracle_graphs):
    """Reject a non-dense selection that the overlap oracle did not check."""
    if is_dense(candidate):
        return 0
    checked = oracle_graphs.get(candidate.pattern)
    if checked is None:
        raise ValueError(
            f"{rule.pattern}: natural solver selected non-dense candidate "
            f"{candidate.pattern} outside the independently oracle-checked "
            "dense-overlap set")
    graph, outputs, _ = checked
    return check_rule(candidate, graph, outputs, strides=NON_DENSE_STRIDES)


def natural_selection(tool, rules, candidates, oracle_graphs):
    """Let the solver choose and oracle-check every non-dense selection.

    A selected non-dense candidate is not accepted because its generated graph
    is self-consistent.  Its exact candidate graph must already be in the
    independently checked dense-overlap set, and the address oracle is run
    again on that graph for this actual selection.
    """
    assigned_text, assigned = assign_roots(tool, rules, selected=False)
    selected = []
    oracle_cases = 0
    for rule in rules:
        if rule.pattern not in assigned:
            raise ValueError(f"{rule.pattern}: natural assignment lost the function")
        candidate = selected_candidate(
            rule, selected_ids(assigned[rule.pattern], rule), candidates)
        oracle_cases += candidate_oracle_cases(rule, candidate, oracle_graphs)
        selected.append(candidate)
    return assigned_text, selected, oracle_cases


def expected_candidate_graphs(tool, selected, schemas, ops, cache,
                              oracle_graphs):
    """Physical forms of the candidates the solver actually selected."""
    unique = {candidate.pattern: candidate for candidate in selected}
    fragments = []
    for pattern, candidate in unique.items():
        if f"fragment_{pattern}" in cache:
            continue
        checked = oracle_graphs.get(pattern)
        if checked is not None:
            graph = checked[0]
        elif is_dense(candidate):
            graph, _ = build(candidate, schemas, ops)
        else:
            raise ValueError(
                f"{candidate.pattern}: non-dense candidate graph was not "
                "oracle-checked")
        fragments.append(graph.mlir_function(pattern))
    if fragments:
        cache.update(physical_verify(tool, fragments))
    missing = [pattern for pattern in unique
               if f"fragment_{pattern}" not in cache]
    if missing:
        raise ValueError(f"missing selected candidate graph for {missing[:2]}")
    return {f"fragment_{pattern}": cache[f"fragment_{pattern}"]
            for pattern in unique}


def natural_verify(tool, rules, assigned, selected, schemas, ops, cache,
                   oracle_graphs):
    """Lower the natural assignment and compare every actual selection."""
    expected = expected_candidate_graphs(
        tool, selected, schemas, ops, cache, oracle_graphs)
    lowered = lower_assigned(tool, assigned, "natural dense group-load")
    compare_root(expected, lowered, rules, selected)


def root_verify(tool, rules, expected, schemas, ops, candidates, cache,
                oracle_graphs):
    """Check forced and naturally selected roots for one batch."""
    forced_verify(tool, rules, expected)
    assigned_text, selected, oracle_cases = natural_selection(
        tool, rules, candidates, oracle_graphs)
    natural_verify(tool, rules, assigned_text, selected, schemas, ops, cache,
                   oracle_graphs)
    return selected, oracle_cases


def overlap_candidates(rules, dense_rules):
    """Every non-dense candidate whose signature is in the dense domain."""
    dense_signatures = {signature(rule) for rule in dense_rules}
    return sorted(
        (rule for rule in rules
         if not is_dense(rule) and signature(rule) in dense_signatures),
        key=lambda rule: rule.pattern)


def overlap_verify(rules, schemas, ops):
    """Run the independent address oracle on every overlapping candidate.

    These candidates are not proven by the dense rule's own graph.  A missing
    oracle model is a hard failure, never a skipped branch.
    """
    checked = {}
    cases = 0
    for rule in rules:
        try:
            graph, outputs = build(rule, schemas, ops, dense=False)
        except ValueError as error:
            raise ValueError(
                f"{rule.pattern}: cannot build overlapping candidate graph: "
                f"{error}") from error
        try:
            candidate_cases = check_rule(rule, graph, outputs,
                                         strides=NON_DENSE_STRIDES)
        except ValueError as error:
            raise ValueError(
                f"{rule.pattern}: dense-overlap oracle cannot interpret the "
                f"actual candidate graph: {error}") from error
        checked[rule.pattern] = (graph, outputs, candidate_cases)
        cases += candidate_cases
    return checked, cases


def envelope_verify(tool, rules):
    """Prove exact identity-memref capacity with constant offset and stride."""
    checked = 0
    for start in range(0, len(rules), ROOT_BATCH_SIZE):
        batch = rules[start:start + ROOT_BATCH_SIZE]
        text = module_text(constant_root_function(rule) for rule in batch)
        assigned = run(
            tool, ["-",
                   "-vmi-layout-assignment", "-verify-each",
                   "-mlir-print-op-generic"], text)
        functions = parse_functions(assigned)
        for rule in batch:
            if rule.pattern not in functions:
                raise ValueError(f"{rule.pattern}: envelope assignment lost the function")
        lowered = run(
            tool, ["-",
                   "-vmi-to-vpto=load-safety=error", "-verify-each",
                   "-mlir-print-op-generic"], assigned)
        check_lowering_residual(lowered, "dense group-load envelope")
        native = parse_functions(lowered)
        for rule in batch:
            block = native.get(rule.pattern)
            if block is None:
                raise ValueError(f"{rule.pattern}: envelope lowering lost the function")
            returned = [re.search(r'"func\.return"\(([^)]*)\)', line)
                        for line in block if '"func.return"' in line]
            if not returned or not returned[0] or not returned[0].group(1).strip():
                raise ValueError(f"{rule.pattern}: envelope result is not live")
        checked += len(batch)
    return checked


def representative(rule):
    element = rule.results[0].element
    layout = rule.results[0].layout
    groups = dict(rule.attributes)["num_groups"]
    if is_memref(rule.sources[0]):
        return False
    return ((rule.count, element, layout, groups) in {
        (8, "ui16", "deinterleaved = 4, lane_stride = 4", 2),
        (64, "f32", "deinterleaved = 2", 8),
    })


def kernel_text(rule, graph):
    """Keep every physical result live with an explicit store; no vreg escapes."""
    element = rule.results[0].element
    bits = STORAGE_BITS[element]
    mask_type = f"!pto.mask<b{bits}>"
    lines = graph.mlir_function(rule.pattern).splitlines()
    prefix = lines[0].split(") -> (", 1)[0]
    header = (f"{prefix}, %dst: !pto.ptr<{element}, ub>) -> () "
              "attributes {pto.kernel} {")
    body = [header]
    for line in lines[1:]:
        if line.strip().startswith("return "):
            body.append(f'    %vmask = "pto.pset_b{bits}"() {{pattern = "PAT_ALL"}} : () -> ({mask_type})')
            for value in graph.outputs:
                body.append(
                    f'    "pto.vsts"({value.name}, %dst, %arg1, %vmask) '
                    f'{{dist = "NORM_B{bits}"}} : ({value.type}, !pto.ptr<{element}, ub>, '
                    f'index, {mask_type}) -> ()')
            body.append("    return")
        else:
            body.append(line)
    return "\n".join(body) + "\n"


def llvm_verify(compiler, workdir, kernels):
    path = workdir / "dense-load-physical-kernels.pto"
    path.write_text(
        'module attributes {pto.target_arch = "a5", pto.kernel_kind = #pto.kernel_kind<vector>} {\n'
        + "\n".join(kernels) + "\n}\n")
    target = workdir / "dense-load-physical.ll"
    result = subprocess.run(
        [str(compiler), "--pto-arch=a5", "--pto-backend=vpto",
         "--emit-vpto-llvm-ir", str(path), "-o", str(target)],
        text=True, capture_output=True, timeout=300, check=False)
    (workdir / "dense-load-physical.err").write_text(result.stderr)
    if result.returncode:
        raise ValueError(f"representative LLVM failed:\n{result.stderr[:8000]}")
    llvm = target.read_text()
    if len(re.findall(r"^define ", llvm, re.M)) != len(kernels):
        raise ValueError("representative LLVM omitted a kernel")
    if "!pto." in llvm:
        raise ValueError("representative LLVM retained a PTO type")
    return len(kernels)


def resolve_tool(value):
    return Path(shutil.which(value) or value).resolve(strict=True)


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", help="pto-test-opt for physical and root lowering")
    parser.add_argument("--compiler", help="ptoas for representative LLVM")
    parser.add_argument("--schemas", type=Path)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="development subset; never full coverage")
    parser.add_argument("--roots", action="store_true",
                        help="require forced and natural root assignment/lowering")
    parser.add_argument("--manifest", type=Path,
                        help="family manifest whose exact shard must match this run")
    add_shard_arguments(parser)
    return parser, parser.parse_args()


def resolve_inputs(parser, args):
    if args.roots and args.tool is None:
        parser.error("--roots requires --tool")
    if args.shard_index is not None and args.limit is not None:
        parser.error("--limit cannot be combined with sharding")
    if args.shard_record is not None and not args.roots:
        parser.error("--shard-record requires --roots")
    if args.tool:
        tool = resolve_tool(args.tool)
        schemas = g.load_schemas(args.schemas or tool.parents[2] /
                                 "vmipat/PTOOps.json")
    else:
        tool = None
        if args.schemas is None:
            parser.error("--schemas is required when --tool is omitted")
        schemas = g.load_schemas(args.schemas)
    return tool, schemas


def load_registry(schemas):
    registry = g.Registry(g.LEGAL_ELEMENT_COUNTS)
    ops = g.ODSOps(lambda: g.active_graph.get(), schemas)
    group_load.register(registry.pattern, g.VReg, g.Scalar, g.N, ops,
                        g.physical_type)
    dense_rules = [rule for rule in registry.rules if is_dense(rule)]
    if len(dense_rules) != EXPECTED_RULES:
        raise ValueError(f"dense group-load rules={len(dense_rules)}, "
                         f"expected={EXPECTED_RULES}")
    if len({rule.pattern for rule in dense_rules}) != len(dense_rules):
        raise ValueError("duplicate dense group-load identifiers")
    if len({rule.pattern for rule in registry.rules}) != len(registry.rules):
        raise ValueError("duplicate group-load candidate identifiers")
    domain = require_domain(dense_rules)
    candidates = {rule.pattern: rule for rule in registry.rules}
    return ops, dense_rules, candidates, domain


def prepare_context(parser, args):
    args.workdir.mkdir(parents=True, exist_ok=True)
    tool, schemas = resolve_inputs(parser, args)
    ops, dense_rules, candidates, domain = load_registry(schemas)
    print("GROUP_LOAD_DENSE_DOMAIN "
          f"rules={len(dense_rules)} counts={','.join(map(str, domain['counts']))} "
          f"groups={','.join(map(str, domain['groups']))} "
          f"layouts={len(domain['layouts'])} pointers={domain['pointers']} "
          f"memrefs={domain['memrefs']} "
          "operation_groups=positive-divisors layout_groups=1/2/4/8 "
          "domain_oracle=PASS", flush=True)
    coverage = envelope_coverage(dense_rules, args.shard_count or 1)
    if coverage["global_memrefs"] != domain["memrefs"]:
        raise ValueError(
            "identity-memref coverage disagrees with the domain oracle: "
            f"{coverage['global_memrefs']} != {domain['memrefs']}")
    selected = (coverage["shard_memrefs"][args.shard_index]
                if (args.shard_index is not None and args.shard_count is not None
                    and 0 <= args.shard_index < args.shard_count)
                else coverage["global_memrefs"])
    print("GROUP_LOAD_DENSE_ENVELOPE_COVERAGE "
          f"global_memrefs={coverage['global_memrefs']} "
          f"shard_count={coverage['shard_count']} "
          f"ptr_only_shards={','.join(map(str, coverage['ptr_only_shards'])) or '-'} "
          f"selected_memrefs={selected}", flush=True)
    return CheckerContext(tool, schemas, ops, dense_rules, candidates, domain,
                          coverage)


def validate_manifest(path, plan):
    manifest = load_manifest(path)
    if manifest["matrix"] != "group_load_dense":
        raise ValueError(
            f"manifest matrix={manifest['matrix']!r} != 'group_load_dense'")
    if manifest["domain_fingerprint"] != plan.domain_fingerprint:
        raise ValueError(
            "manifest domain fingerprint differs from the current domain")
    planned = manifest["shards"][plan.shard_index]
    if tuple(planned["rule_ids"]) != plan.rule_ids:
        raise ValueError(
            f"manifest shard {plan.shard_index} IDs differ from the "
            "current partition")


def select_rules(parser, args, context):
    dense_rules = context.dense_rules
    plan, rules = resolve_shard("group_load_dense", dense_rules, args,
                                expected_count=len(dense_rules))
    if args.manifest is not None:
        if plan is None:
            parser.error("--manifest requires --shard-index and --shard-count")
        validate_manifest(args.manifest, plan)
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be positive")
        rules = rules[:args.limit]
    if plan is not None:
        actual = sum(is_memref(rule.sources[0]) for rule in rules)
        expected = context.coverage["shard_memrefs"][plan.shard_index]
        if actual != expected:
            raise ValueError(
                f"shard {plan.shard_index} selected {actual} identity memrefs, "
                f"whole-domain partition says {expected}")
        # A ptr-only shard is a legal partition member.  Its envelope phase is
        # explicitly not applicable; the static whole-domain coverage above
        # proves its memrefs are checked by the complementary shards.  Never
        # require or invent an identity memref here.
    return plan, rules


def failure(phase, rules, error):
    return {"phase": phase, "rules": [rule.pattern for rule in rules],
            "error": str(error)}


def verify_batch(tool, batch, schemas, ops):
    fragments = []
    kernels = []
    cases = 0
    nodes = 0
    for rule in batch:
        graph, outputs = build(rule, schemas, ops)
        cases += check_rule(rule, graph, outputs)
        nodes += len(graph.nodes)
        fragments.append(graph.mlir_function(rule.pattern))
        if representative(rule):
            kernels.append(kernel_text(rule, graph))
    expected = physical_verify(tool, fragments) if tool is not None else None
    return expected, cases, nodes, kernels


def verify_batch_roots(context, batch, expected, cache, oracle_graphs):
    try:
        selected, other_cases = root_verify(
            context.tool, batch, expected, context.schemas, context.ops,
            context.candidates, cache, oracle_graphs)
    except Exception as error:  # noqa: BLE001 - recorded for the parent fix
        return None, failure("roots", batch, error)
    memrefs = [rule for rule in batch if is_memref(rule.sources[0])]
    try:
        envelope = envelope_verify(context.tool, memrefs) if memrefs else 0
    except Exception as error:  # noqa: BLE001 - recorded for the parent fix
        return None, failure("envelope", memrefs, error)
    if envelope != len(memrefs):
        return None, failure(
            "envelope", memrefs,
            f"envelope proof checked {envelope} of {len(memrefs)} "
            "identity memrefs in this batch")
    return (selected, other_cases, envelope), None


def commit_roots(stats, batch, outcome):
    selected, other_cases, envelope = outcome
    stats.forced_roots += len(batch)
    stats.natural_roots += len(batch)
    stats.natural_other_cases += other_cases
    stats.envelope_roots += envelope
    for candidate in selected:
        stats.natural_selected[candidate.pattern] += 1


def execute_matrix(args, context, rules, oracle_graphs):
    stats = RunStats()
    for start in range(0, len(rules), BATCH_SIZE):
        batch = rules[start:start + BATCH_SIZE]
        try:
            expected, cases, nodes, kernels = verify_batch(
                context.tool, batch, context.schemas, context.ops)
        except Exception as error:  # noqa: BLE001 - recorded for the parent fix
            stats.failures.append(failure("semantics/physical", batch, error))
            continue
        stats.cases += cases
        stats.nodes += nodes
        stats.kernels.extend(kernels)
        if args.roots and context.tool is not None:
            outcome, root_failure = verify_batch_roots(
                context, batch, expected, stats.cache, oracle_graphs)
            if root_failure is not None:
                stats.failures.append(root_failure)
                continue
            commit_roots(stats, batch, outcome)
        if start + BATCH_SIZE < len(rules):
            print(f"GROUP_LOAD_DENSE progress={min(start + BATCH_SIZE, len(rules))}/"
                  f"{len(rules)} cases={stats.cases}", flush=True)
    return stats


def prepare_overlap(context):
    overlap = overlap_candidates(context.candidates.values(),
                                 context.dense_rules)
    try:
        graphs, cases = overlap_verify(overlap, context.schemas, context.ops)
    except Exception as error:  # noqa: BLE001 - recorded for the parent fix
        return overlap, {}, 0, failure("overlap", overlap, error)
    return overlap, graphs, cases, None


def representative_llvm(args, stats):
    if args.compiler and stats.kernels and not stats.failures:
        return llvm_verify(resolve_tool(args.compiler), args.workdir,
                           stats.kernels)
    return 0


def plan_summary(plan):
    if plan is None:
        return {}
    return {"shard_index": plan.shard_index, "shard_count": plan.shard_count,
            "shard_rules": plan.rule_count, "total_rules": plan.total_rules,
            "domain_fingerprint": plan.domain_fingerprint}


def overlap_summary(overlap, cases, failures):
    ok = not any(item["phase"] == "overlap" for item in failures)
    return {
        "overlap_candidates": len(overlap),
        "overlap_signatures": len({signature(rule) for rule in overlap}),
        "overlap_cases": cases,
        "overlap_oracle": "PASS" if ok else "FAIL",
        "overlap_patterns": [rule.pattern for rule in overlap],
        "natural_other_oracle": "PASS" if ok else "FAIL",
    }


def make_summary(args, context, plan, rules, stats, overlap, overlap_cases,
                 llvm):
    natural_other = sum(count for pattern, count in stats.natural_selected.items()
                        if not pattern.startswith(DENSE_PREFIX))
    domain = context.domain
    shard_memrefs = sum(is_memref(rule.sources[0]) for rule in rules)
    if not args.roots:
        envelope_status = "NOT_RUN"
    elif shard_memrefs == 0:
        # A ptr-only shard must not claim an envelope proof it did not run.
        envelope_status = ("NOT_APPLICABLE" if stats.envelope_roots == 0
                           else "FAIL")
    elif stats.envelope_roots == shard_memrefs:
        envelope_status = "PASS"
    else:
        envelope_status = "FAIL"
    summary = {
        "rules": len(rules), "registered_rules": EXPECTED_RULES,
        "complete_domain": args.limit is None and plan is None,
        "cases": stats.cases, "nodes": stats.nodes,
        "physical": "PASS" if context.tool else "NOT_RUN",
        "domain_oracle": domain["domain_oracle"],
        "counts": domain["counts"], "operation_groups": domain["groups"],
        "layouts": len(domain["layouts"]),
        "pointers": domain["pointers"], "memrefs": domain["memrefs"],
        "layout_counts": domain["layout_counts"],
        "roots": "PASS" if args.roots and not stats.failures else
                 ("FAIL" if args.roots else "NOT_RUN"),
        "forced_roots": stats.forced_roots, "natural_roots": stats.natural_roots,
        "natural_selected_dense": stats.natural_roots - natural_other,
        "natural_selected_other": natural_other,
        "natural_other_oracle_cases": stats.natural_other_cases,
        "envelope_roots": stats.envelope_roots,
        "envelope_memrefs": shard_memrefs,
        "envelope_applicable": shard_memrefs > 0,
        "envelope_status": envelope_status,
        "envelope_global_memrefs": context.coverage["global_memrefs"],
        "envelope_ptr_only_shards": context.coverage["ptr_only_shards"],
        "llvm_kernels": llvm, "status": "PASS" if not stats.failures else "FAIL",
        "failures": len(stats.failures),
    }
    summary.update(overlap_summary(overlap, overlap_cases, stats.failures))
    summary.update(plan_summary(plan))
    return summary, natural_other


def write_outputs(workdir, summary, failures):
    (workdir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n")
    if failures:
        (workdir / "failures.json").write_text(
            json.dumps(failures, indent=2, sort_keys=True) + "\n")


def report(summary, natural_other, stats):
    print("GROUP_LOAD_DENSE_ROOTS "
          f"forced={stats.forced_roots} natural={stats.natural_roots} "
          f"natural_other={natural_other} "
          f"overlap={summary['overlap_candidates']} "
          f"overlap_oracle={summary['overlap_oracle']} "
          f"envelope={stats.envelope_roots} "
          f"envelope_memrefs={summary['envelope_memrefs']} "
          f"envelope_applicable="
          f"{str(summary['envelope_applicable']).lower()} "
          f"envelope_status={summary['envelope_status']} "
          f"status={summary['status']}",
          flush=True)
    print("GROUP_LOAD_DENSE " + json.dumps(summary, sort_keys=True), flush=True)


def write_phase_record(path, plan, summary):
    """Write the roots phase record with explicit envelope applicability.

    The record keeps the exact fixed phase set required by the running
    manifest.  It adds evidence that a ptr-only shard checked zero memrefs on
    purpose instead of claiming an envelope proof it did not run.  Additional
    keys are ignored by ``shard_record.py`` acceptance, so the protocol and
    manifest are unchanged.
    """
    payload = plan.as_dict(status="pass")
    payload["phases"] = list(PHASES)
    run_id = os.environ.get("PTOAS_LIT_RUN_ID")
    if run_id:
        payload["run_id"] = run_id
    payload["phase_evidence"] = {
        "envelope": {
            "applicable": summary["envelope_applicable"],
            "status": summary["envelope_status"],
            "expected_shard_memrefs": summary["envelope_memrefs"],
            "verified_shard_memrefs": summary["envelope_roots"],
            "global_memrefs": summary["envelope_global_memrefs"],
            "ptr_only_shards": summary["envelope_ptr_only_shards"],
        }
    }
    write_json(path, payload)


def main():
    parser, args = parse_arguments()
    context = prepare_context(parser, args)
    plan, rules = select_rules(parser, args, context)
    overlap, oracle_graphs, overlap_cases, overlap_failure = prepare_overlap(
        context)
    stats = execute_matrix(args, context, rules, oracle_graphs)
    if overlap_failure is not None:
        stats.failures.append(overlap_failure)
    llvm = representative_llvm(args, stats)
    summary, natural_other = make_summary(
        args, context, plan, rules, stats, overlap, overlap_cases, llvm)
    write_outputs(args.workdir, summary, stats.failures)
    report(summary, natural_other, stats)
    if stats.failures:
        raise SystemExit(1)
    if plan is not None:
        if args.shard_record:
            write_phase_record(args.shard_record, plan, summary)
        print(plan.marker(), flush=True)


if __name__ == "__main__":
    main()
