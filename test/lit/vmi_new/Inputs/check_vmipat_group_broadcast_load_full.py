# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Complete finite group-broadcast-load domain and native pipeline acceptance."""

import argparse
import copy
import dataclasses
import json
import re
import shutil
from pathlib import Path

import check_vmipat_indexed_memory as indexed
import check_vmipat_group_broadcast_load as oracle
import group_broadcast_load_shard as sharding
from vmipat_framework import ContiguousMemRefSpec, IdentityMemRefSpec


def domain():
    # Independently enumerate the public dense layout axes and every positive
    # divisor of N. num_groups is an operation attribute, not a group layout.
    layouts = ["contiguous", "contiguous, lane_stride = 2", "contiguous, lane_stride = 4"]
    for factor in (2, 4):
        for stride in (1, 2, 4):
            layouts.append(f"deinterleaved = {factor}" +
                           (f", lane_stride = {stride}" if stride != 1 else ""))
        layouts.append(f"block_deinterleaved = {factor}")
    return {(element, count, groups, layout, memory)
            for element in indexed.STORAGE_BITS for count in (1, 2, 4, 8, 64, 128, 256)
            for groups in range(1, count + 1) if count % groups == 0 for layout in layouts
            for memory in (False, True) if not memory or element not in ("!pto.hif8x2", "!pto.bf16x2")}


def key(rule):
    spec = rule.results[0]
    return (spec.element, rule.count, dict(rule.attributes)["num_groups"], spec.layout,
            isinstance(rule.sources[0], (IdentityMemRefSpec, ContiguousMemRefSpec)))


def root(rule, name, selected=False):
    types = [indexed.logical_port_type(spec, rule.count) for spec in rule.sources]
    result = rule.results[0].type_name(rule.count)
    arguments = ", ".join(f"%arg{i}: {typ}" for i, typ in enumerate(types))
    operands = ", ".join(f"%arg{i}" for i in range(len(types)))
    attrs = f'num_groups = {dict(rule.attributes)["num_groups"]} : i64'
    if selected:
        attrs += f', pto.vmipat.selected = "{rule.pattern}"'
    return (f"func.func @{name}({arguments}) -> {result} {{\n"
            f'  %r = "pto.vmi.group_broadcast_load"({operands}) {{{attrs}}} '
            f': ({", ".join(types)}) -> {result}\n'
            f"  return %r : {result}\n}}")


def module(functions):
    return "module {\n" + "\n".join(functions) + "\n}\n"


def native(tool, rules, fragments):
    source = module(root(rule, f"f{i}") for i, rule in enumerate(rules))
    assigned = indexed.run(tool, source, ("-vmi-layout-assignment", "-verify-each",
                                             "-mlir-print-op-generic"))
    indexed.require_assigned_layouts(assigned, "group broadcast load")
    lowered = indexed.run(tool, assigned, ("-vmi-to-vpto", "-verify-each",
                                          "-mlir-print-op-generic"))
    indexed.check_lowering_residual(lowered, "group broadcast load")
    blocks = indexed.parse_functions(lowered)
    indexed.compare_with_native(fragments, blocks, rules)
    forced = module(root(rule, f"f{i}", selected=True) for i, rule in enumerate(rules))
    actual = indexed.run(tool, forced, ("-vmi-to-vpto", "-verify-each",
                                       "-mlir-print-op-generic"))
    indexed.check_lowering_residual(actual, "forced group broadcast load")
    indexed.compare_with_native(fragments, indexed.parse_functions(actual), rules)
    return blocks



def check_unassigned(tool, rules, schemas, directory, args):
    from check_vmipat_group_slot_native import reference_function
    from check_vmipat_ensure_layout_native import compare_native

    def logical_root(rule):
        return indexed.LAYOUT_SUFFIX.sub("", root(rule, "f"))

    groups = sharding.unassigned_groups(rules, key, logical_root)
    expected_ids = {sharding.unassigned_id(element, count, group_count, memory)
                    for element, count, group_count, _, memory in domain()}
    if set(groups) != expected_ids:
        raise ValueError("layout-free group broadcast domain mismatch: "
                         f"missing={len(expected_ids - set(groups))} "
                         f"extra={len(set(groups) - expected_ids)}")
    plan, selected_ids = sharding.resolve_unassigned(groups, args)
    by_id = {rule.pattern: rule
             for signature in selected_ids for rule in groups[signature]["rules"]}
    for start in range(0, len(selected_ids), 32):
        batch_ids = selected_ids[start:start + 32]
        batch = [groups[signature]["text"].replace("@f(", f"@f{i}(", 1)
                 for i, signature in enumerate(batch_ids)]
        assigned = indexed.run(tool, module(batch),
                               ("-vmi-layout-assignment", "-verify-each", "-mlir-print-op-generic"))
        indexed.require_assigned_layouts(assigned, "group broadcast unassigned")
        blocks = indexed.parse_functions(assigned)
        references = []
        for i in range(len(batch)):
            selected = re.findall(r'pto.vmipat.selected = "([^"]+)"', "\n".join(blocks[f"f{i}"]))
            if len(selected) != 1 or selected[0] not in by_id:
                raise ValueError(f"unknown group broadcast selection: {selected}")
            references.append(reference_function(by_id[selected[0]], f"f{i}", schemas))
        reference = indexed.run(tool, module(references), ("-verify-each", "-mlir-print-op-generic"))
        lowered = indexed.run(tool, assigned, ("-vmi-to-vpto", "-verify-each", "-mlir-print-op-generic"))
        indexed.check_lowering_residual(lowered, "group broadcast unassigned")
        compare_native(indexed.parse_functions(reference), indexed.parse_functions(lowered), len(batch))
        (directory / f"unassigned-{start}.mlir").write_text(lowered)
    suffix = ""
    if plan is not None:
        suffix = (f" shard={plan.shard_index}/{plan.shard_count}"
                  f" total_signatures={plan.total_rules} domain_fp={plan.domain_fingerprint}")
    print(f"GROUP_BRC_UNASSIGNED signatures={len(selected_ids)} selected_dag=PASS" + suffix,
          flush=True)
    if plan is not None:
        sharding.write_record(args.shard_record, plan, phases=("unassigned",),
                              signatures=len(selected_ids))
        print(plan.marker(), flush=True)


def mutations(rule, graph):
    reads = [node for node in graph.nodes if node.op == "pto.vlds"]
    if len(reads) < 2:
        raise ValueError("mutation probe needs at least two group reads")
    element, count, groups, layout, _ = key(rule)
    changes = {
        "wrong_address": [dataclasses.replace(node, operands=reads[0].operands)
                          if node is reads[-1] else node for node in graph.nodes],
        "extra_unused_read": [*graph.nodes, dataclasses.replace(reads[0], results=())],
    }
    for label, nodes in changes.items():
        mutant = copy.copy(graph)
        mutant.nodes = nodes
        try:
            oracle.evaluate(mutant, mutant.outputs, indexed.STORAGE_BITS[element], count,
                            groups, layout, 13, -7)
        except ValueError:
            continue
        raise ValueError(f"oracle accepted {label}")
    return len(changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool")
    parser.add_argument("--roots", action="store_true")
    parser.add_argument("--unassigned", action="store_true")
    parser.add_argument("--workdir", type=Path, required=True)
    sharding.add_shard_arguments(parser)
    args = parser.parse_args()
    args.workdir.mkdir(parents=True, exist_ok=True)
    tool = shutil.which(args.tool) or args.tool
    g = oracle.g
    schemas = g.load_schemas(Path(tool).resolve().parents[2] / "vmipat/PTOOps.json")
    registry = g.Registry(g.LEGAL_ELEMENT_COUNTS)
    oracle.group_broadcast_load.register(registry.pattern, g.VReg, g.Scalar, g.N,
                                        g.ODSOps(lambda: g.active_graph.get(), schemas), g.physical_type)
    required = domain()
    actual = {key(rule) for rule in registry.rules}
    if actual != required or len(actual) != len(registry.rules):
        raise ValueError(f"finite domain mismatch missing={len(required-actual)} extra={len(actual-required)}")
    if args.unassigned:
        check_unassigned(tool, registry.rules, schemas, args.workdir, args)
        return
    plan, shard_rules = sharding.resolve_roots(registry.rules, args)
    cases = nodes = maximum = negative = 0
    print(f"GROUP_BRC_DOMAIN required={len(required)} registered={len(registry.rules)} complete=yes", flush=True)
    for start in range(0, len(shard_rules), 32):
        rules = shard_rules[start:start + 32]
        graphs = [indexed.make_graph(rule, schemas, g.active_graph) for rule in rules]
        for rule, graph in zip(rules, graphs):
            element, count, groups, layout, _ = key(rule)
            for offset, stride in ((1, 3), (31, 0), (4096, -17), (-7, 1)):
                oracle.evaluate(graph, graph.outputs, indexed.STORAGE_BITS[element], count,
                                groups, layout, offset, stride)
                cases += 1
            if key(rule) == ("i32", 256, 256, "deinterleaved = 4, lane_stride = 4", False):
                negative += mutations(rule, graph)
            nodes += len(graph.nodes)
            maximum = max(maximum, len(graph.nodes))
        physical = module(graph.mlir_function(rule.pattern) for rule, graph in zip(rules, graphs))
        verified = indexed.run(tool, physical, ("-verify-each", "-mlir-print-op-generic"))
        fragments = indexed.parse_functions(verified)
        # Every logical row is verified, including candidates absent from an old catalog.
        indexed.run(tool, module(root(rule, f"f{i}") for i, rule in enumerate(rules)), ("-verify-each",))
        if args.roots:
            native(tool, rules, fragments)
        print(f"GROUP_BRC_PROGRESS {min(start+32, len(shard_rules))}/{len(shard_rules)}", flush=True)
    summary = dict(rules=len(shard_rules), registered_rules=len(registry.rules),
                   complete_domain=plan is None, cases=cases, nodes=nodes,
                   max_nodes=maximum, negative=negative,
                   physical="PASS", semantics="PASS", logical_verifier="PASS",
                   forced="PASS" if args.roots else "NOT_RUN",
                   assigned="PASS" if args.roots else "NOT_RUN", llvm="NOT_RUN")
    if plan is not None:
        summary.update(shard_index=plan.shard_index, shard_count=plan.shard_count,
                       shard_rules=plan.rule_count, total_rules=plan.total_rules,
                       domain_fingerprint=plan.domain_fingerprint)
    (args.workdir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    if plan is not None:
        phases = []
        if args.roots:
            phases.extend(("forced-roots", "assigned-roots"))
        sharding.write_record(args.shard_record, plan, phases=tuple(phases),
                              forced=summary["forced"], assigned=summary["assigned"])
        print(plan.marker(), flush=True)


if __name__ == "__main__":
    main()
