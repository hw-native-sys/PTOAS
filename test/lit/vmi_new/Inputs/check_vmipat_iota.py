# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Validate the independently derived iota domain through real root lowering."""

import argparse
from collections import Counter
from copy import copy
from dataclasses import replace
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/vmipat-gen"))

import vmipat_gen as g
from patterns import group_iota, iota
from type_expansion import physical_type
from vmipat_framework import AttrLiteral
from check_vmipat_ensure_layout import build_graph
from check_vmipat_ensure_layout_native import compare_native
from check_vmipat_indexed_memory import parse_functions
from check_vmipat_interleave import module, run
from vmipat_lane_oracle import _assigned_selections
from vmipat_iota_contract import check_rounding_case, check_semantics, domain, key


def logical_function(rule, index):
    attrs = ", ".join(f'{name} = "{value}"' if isinstance(value, str) else f"{name} = {value} : i64"
                      for name, value in rule.attributes)
    attrs = " {" + attrs + "}" if attrs else ""
    result = rule.results[0].type_name(rule.count)
    base = rule.sources[0].type
    return (f"func.func @f{index}(%base: {base}) -> {result} {{\n"
            f"%r = {rule.op} %base{attrs} : {base} -> {result}\n"
            f"return %r : {result}\n}}")


def registry(schemas):
    registered = g.Registry(g.LEGAL_ELEMENT_COUNTS)
    ops = g.ODSOps(lambda: g.active_graph.get(), schemas)
    for family in (iota, group_iota):
        family.register(registered.pattern, g.VReg, g.Scalar, g.N, ops, physical_type)
    return registered.rules


def check_negative_controls(schemas, rules):
    """Prove the semantic oracle rejects wrong offsets, order and aliases."""
    by_name = {rule.pattern: rule for rule in rules}
    name = "iota_f16_from_f16_d2_8"
    rule = by_name[name]
    graph = build_graph(rule, schemas)
    check_semantics(rule, graph)
    mutations = []
    swapped = copy(graph)
    swapped.outputs = tuple(reversed(graph.outputs))
    mutations.append((rule, swapped, "result order"))
    duplicated = copy(graph)
    duplicated.outputs = (graph.outputs[0],) * len(graph.outputs)
    mutations.append((rule, duplicated, "duplicate result"))
    offset = copy(graph)
    offset.nodes = list(graph.nodes)
    for index, node in enumerate(offset.nodes):
        if node.op == "arith.constant" and dict(node.attrs)["value"].text == "1.00000000e+00 : f16":
            offset.nodes[index] = replace(node, attrs=(("value", AttrLiteral("2.00000000e+00 : f16")),))
            break
    else:
        raise ValueError("offset negative-control fixture lost its unit offset")
    mutations.append((rule, offset, "lane offset"))
    descending = by_name["iota_f16_from_f16_d2_desc_8"]
    mutations.append((descending, graph, "descending order"))
    contiguous = by_name["iota_f32_from_f32_c_desc_8"]
    hardware_desc = build_graph(contiguous, schemas)
    hardware_desc.nodes = list(hardware_desc.nodes)
    for index, node in enumerate(hardware_desc.nodes):
        if node.op == "pto.vci":
            attrs = dict(node.attrs)
            attrs["order"] = "DESC"
            hardware_desc.nodes[index] = replace(node, attrs=tuple(attrs.items()))
            break
    else:
        raise ValueError("descending fixture lost its ascending carrier ramp")
    mutations.append((contiguous, hardware_desc, "hardware DESC bias"))
    for target, mutated, label in mutations:
        try:
            check_semantics(target, mutated)
        except ValueError:
            continue
        raise ValueError(f"iota semantic oracle accepted corrupted {label}")
    print(f"IOTA_NEGATIVE rejected={len(mutations)}", flush=True)


def check_rounding_controls(schemas, rules):
    """These mainline results differ from adding a complete integer index once."""
    cases = (
        ("iota_f32_from_f32_d2_128", 16777216.0, 3, 16777218.0),
        ("group_iota_f16_from_f16_c_g2_128", 2047.0, 64, 2048.0),
        ("group_iota_f32_from_f32_c_g2_64", 16777215.0, 32, 16777216.0),
    )
    by_name = {rule.pattern: rule for rule in rules}
    for name, base, logical, expected in cases:
        rule = by_name[name]
        check_rounding_case(rule, build_graph(rule, schemas), base, logical, expected)
    print(f"IOTA_ROUNDING cases={len(cases)}", flush=True)



def check_scalar_controls(schemas, rules):
    """Mainline adjusts the scalar base, without an extra vector offset add."""
    cases = (
        ("iota_si32_from_si32_c_128", {"vci": 2, "vadds": 0, "addi": 1}),
        ("iota_si32_from_si32_d2_128", {"vci": 2, "vadds": 2, "addi": 1}),
        ("iota_si32_from_si32_d2_desc_128", {"vsub": 2, "vadds": 0, "subi": 1}),
        ("group_iota_ui32_from_ui32_c_g2_256", {"vci": 2, "vadds": 0, "addi": 1}),
    )
    by_name = {rule.pattern: rule for rule in rules}
    for name, expected in cases:
        rule = by_name[name]
        graph = build_graph(rule, schemas)
        counts = Counter(node.op.removeprefix("pto.").removeprefix("arith.") for node in graph.nodes)
        if any(counts[op] != count for op, count in expected.items()):
            raise ValueError(f"{name}: scalar chunk-base recipe differs: {counts}")
        check_semantics(rule, graph)
    # The oracle must reject a general type conversion disguised as a view.
    changed = copy(graph)
    changed.nodes = list(graph.nodes)
    index = next(i for i, node in enumerate(changed.nodes)
                 if node.op == "builtin.unrealized_conversion_cast")
    node = changed.nodes[index]
    changed.nodes[index] = replace(node, results=(replace(node.results[0], type="i16"),))
    try:
        check_semantics(rule, changed)
    except ValueError:
        pass
    else:
        raise ValueError("iota oracle accepted a width-changing scalar bridge")
    print(f"IOTA_SCALAR cases={len(cases)} invalid_bridge=rejected", flush=True)


def check_batch(tool, schemas, rules, directory):
    graphs = [build_graph(rule, schemas) for rule in rules]
    failures = []
    for rule, graph in zip(rules, graphs):
        try:
            check_semantics(rule, graph)
        except ValueError as error:
            failures.append(str(error))
    roots = module(logical_function(rule, index) for index, rule in enumerate(rules))
    assigned = run(tool, roots, ("-vmi-layout-assignment",))
    expected = run(tool, module(graph.mlir_function(f"f{index}") for index, graph in enumerate(graphs)),
                   ("-canonicalize", "-cse", "-verify-each", "-mlir-print-op-generic",))
    lowered = run(tool, assigned, ("-vmi-to-vpto", "-canonicalize", "-cse", "-verify-each", "-mlir-print-op-generic"))
    if "pto.vmi." in lowered:
        raise ValueError("iota lowering left logical operations")
    # The semantic oracle bounds standard signedness bridges to equal-width
    # integers; exact typed DAG comparison also rejects any extra native cast.
    # Apply the same generic folds to both graphs: conversion runs the greedy
    # folder, while the generated reference has not yet undergone those folds.
    compare_native(parse_functions(expected), parse_functions(lowered), len(rules))
    (directory / "roots.mlir").write_text(roots, encoding="utf-8")
    (directory / "assigned.mlir").write_text(assigned, encoding="utf-8")
    (directory / "lowered.mlir").write_text(lowered, encoding="utf-8")
    return failures


def identity(rule):
    return (rule.op, rule.count, rule.sources[0].type,
            rule.results[0].element, rule.attributes)


def check_unassigned(tool, schemas, rules, out):
    """Check selected graph semantics and native DAG for every layout-free signature."""
    by_name = {r.pattern: r for r in rules}
    signatures = {}
    for rule in rules:
        signatures.setdefault(identity(rule), rule)
    out.mkdir(parents=True, exist_ok=True)
    chosen = list(signatures.values())
    for start in range(0, len(chosen), 32):
        batch = chosen[start:start+32]
        roots = []
        for index, rule in enumerate(batch):
            old = rule.results[0].type_name(rule.count)
            new = f"!pto.vmi.vreg<{rule.count}x{rule.results[0].element}>"
            roots.append(logical_function(rule, index).replace(old, new))
        source = module(roots)
        (out / f"roots-{start}.mlir").write_text(source, encoding="utf-8")
        assigned = run(tool, source, ("-vmi-layout-assignment",))
        (out / f"assigned-{start}.mlir").write_text(assigned, encoding="utf-8")
        selections = _assigned_selections(assigned)
        if set(selections) != set(range(len(batch))):
            raise ValueError("missing selected implementation on layout-free root")
        graphs = []
        for index, original in enumerate(batch):
            selected = by_name[selections[index]]
            if identity(original) != identity(selected):
                raise ValueError("solver selected a different semantic signature")
            graph = build_graph(selected, schemas)
            check_semantics(selected, graph)
            graphs.append(graph)
        expected = run(tool, module(graph.mlir_function(f"f{i}") for i, graph in enumerate(graphs)),
                         ("-canonicalize", "-cse", "-verify-each", "-mlir-print-op-generic",))
        lowered = run(tool, assigned, ("-vmi-to-vpto", "-canonicalize", "-cse", "-verify-each", "-mlir-print-op-generic"))
        (out / f"lowered-{start}.mlir").write_text(lowered, encoding="utf-8")
        if "pto.vmi." in lowered:
            raise ValueError("residual logical IR")
        compare_native(parse_functions(expected), parse_functions(lowered), len(batch))
        print(f"IOTA_UNASSIGNED checked={start+len(batch)}/{len(chosen)}", flush=True)
    print(f"IOTA_UNASSIGNED PASS signatures={len(chosen)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--ods-json", type=Path)
    parser.add_argument("--unassigned", action="store_true")
    parser.add_argument("--registered-subset", action="store_true",
                        help="debug existing graphs; never claims full-domain acceptance")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--match", default="", help="debug a pattern-name substring")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    executable = shutil.which(args.tool)
    if executable is None:
        raise RuntimeError(f"missing tool {args.tool}")
    tool = Path(executable).resolve()
    schemas = g.load_schemas(args.ods_json or tool.parents[2] / "vmipat/PTOOps.json")
    rules = registry(schemas)
    actual = {key(rule) for rule in rules}
    required = domain()
    if len(actual) != len(rules):
        raise ValueError("duplicate iota logical signatures")
    missing, extra = required - actual, actual - required
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "domain.txt").write_text(
        "missing:\n" + "\n".join(map(str, sorted(missing, key=str))) +
        "\nextra:\n" + "\n".join(map(str, sorted(extra, key=str))), encoding="utf-8")
    print(f"IOTA_DOMAIN required={dict(Counter(item[0] for item in required))} "
          f"registered={len(rules)} missing={len(missing)} extra={len(extra)}", flush=True)
    if (missing or extra) and not args.registered_subset:
        raise ValueError("iota domain is incomplete or contains out-of-domain layouts")
    check_negative_controls(schemas, rules)
    check_rounding_controls(schemas, rules)
    check_scalar_controls(schemas, rules)
    if args.unassigned:
        if args.limit or args.match or args.registered_subset:
            parser.error("unassigned acceptance requires the full domain")
        check_unassigned(tool, schemas, rules, args.output_dir)
        return
    chosen = [rule for rule in rules if key(rule) in required and args.match in rule.pattern]
    if args.limit:
        chosen = chosen[:args.limit]
    if not chosen:
        raise ValueError("no iota signatures selected")
    failures = []
    for start in range(0, len(chosen), 64):
        directory = args.output_dir / f"batch-{start:05d}"
        directory.mkdir(exist_ok=True)
        failures += check_batch(tool, schemas, chosen[start:start + 64], directory)
        print(f"IOTA_PROGRESS checked={min(start + 64, len(chosen))}/{len(chosen)} "
              f"semantic_failures={len(failures)}", flush=True)
    (args.output_dir / "semantic-failures.txt").write_text("\n".join(failures), encoding="utf-8")
    scope = "subset" if args.registered_subset or args.limit or args.match else "full"
    print(f"IOTA_NATIVE scope={scope} graphs={len(chosen)} dag=pass "
          f"semantics={'FAIL' if failures else 'pass'} mode=default")
    if failures:
        raise ValueError("iota semantic failures:\n" + "\n".join(failures[:8]))


if __name__ == "__main__":
    main()
