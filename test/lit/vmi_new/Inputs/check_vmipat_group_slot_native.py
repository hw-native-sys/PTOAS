# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Verify all registered group-slot roots through default assignment and lowering."""

import argparse
import re
from pathlib import Path

import check_vmipat_indexed_memory as indexed
from check_vmipat_ensure_layout import build_graph, g
from check_vmipat_ensure_layout_native import compare_native
from check_vmipat_expand_static_native import run, module
from patterns import group_slot_load
from arity_contract import parse_layout
from type_expansion import STORAGE_BITS, MEMREF_INCOMPATIBLE_ELEMENTS
from vmipat_framework import IdentityMemRefSpec


def validate_domain(rules):
    expected = {(element, memref, groups, slots, stride)
                for element in STORAGE_BITS for memref in (False, True)
                if not memref or element not in MEMREF_INCOMPATIBLE_ELEMENTS
                for groups in (1, 2, 4, 8) for slots in (0, 1, 8) for stride in (1, 2, 4)}
    actual = set()
    for rule in rules:
        kind, groups, stride, slots = parse_layout(rule.results[0].layout)
        if kind != "num_groups" or groups != rule.count or dict(rule.attributes)["num_groups"] != groups:
            raise ValueError("group-slot count, layout and attribute disagree")
        actual.add((rule.results[0].element, isinstance(rule.sources[0], IdentityMemRefSpec),
                    groups, slots, stride))
    if actual != expected or len(rules) != len(actual):
        raise ValueError(f"group-slot domain missing={expected - actual} extra={actual - expected}, "
                         f"duplicates={len(rules) - len(actual)}")
    g.validate_pattern_candidates(rules)


def logical(rule, name):
    source = indexed.logical_port_type(rule.sources[0], rule.count)
    result = rule.results[0].type_name(rule.count)
    groups = dict(rule.attributes)["num_groups"]
    return (f'func.func @{name}(%src: {source}, %off: index, %stride: index) -> {result} {{\n'
            f'%r = pto.vmi.group_slot_load %src[%off], %stride {{num_groups = {groups}}} : {source} -> {result}\n'
            f'return %r : {result}\n}}')


def reference_function(rule, name, schemas):
    source = indexed.logical_port_type(rule.sources[0], rule.count)
    text = build_graph(rule, schemas).mlir_function(name)
    if source.startswith("memref"):
        pointer = rule.sources[0].type
        text = text.replace(f'%arg0: {pointer}', f'%source: {source}', 1)
        text = text.replace('{\n', f'{{\n%arg0 = "pto.castptr"(%source) : ({source}) -> {pointer}\n', 1)
    return text


def check_unassigned(tool, rules, schemas, out):
    by_id = {rule.pattern: rule for rule in rules}
    functions = dict.fromkeys(indexed.LAYOUT_SUFFIX.sub("", logical(rule, "f")) for rule in rules)
    if len(functions) != 192:
        raise ValueError("group-slot logical signature domain changed")
    functions = list(functions)
    for start in range(0, len(functions), 32):
        batch = [text.replace('@f(', f'@f{i}(', 1) for i, text in enumerate(functions[start:start + 32])]
        assigned = run(tool, module(batch), out / f'u{start}.roots.mlir',
                       ('-vmi-layout-assignment', '-mlir-print-op-generic'))
        indexed.require_assigned_layouts(assigned, 'group slot unassigned')
        blocks = indexed.parse_functions(assigned)
        refs = []
        for i in range(len(batch)):
            selections = re.findall(r'pto.vmipat.selected = "([^\"]+)"', '\n'.join(blocks[f'f{i}']))
            if len(selections) != 1 or selections[0] not in by_id:
                raise ValueError(f'unknown group-slot implementation: {selections}')
            refs.append(reference_function(by_id[selections[0]], f'f{i}', schemas))
        reference = run(tool, module(refs), out / f'u{start}.reference.mlir', ('-mlir-print-op-generic',))
        lowered = run(tool, assigned, out / f'u{start}.assigned.mlir', ('-vmi-to-vpto', '-mlir-print-op-generic'))
        indexed.check_lowering_residual(lowered, 'group slot unassigned')
        compare_native(indexed.parse_functions(reference), indexed.parse_functions(lowered), len(batch))
    print('GROUP_SLOT_UNASSIGNED signatures=192 selected_dag=PASS', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--unassigned", action="store_true")
    args = parser.parse_args()
    tool = indexed.resolve_tool(args.tool)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    schemas = g.load_schemas(Path(tool).parents[2] / "vmipat/PTOOps.json")
    registry = g.Registry(g.LEGAL_ELEMENT_COUNTS)
    ops = g.ODSOps(lambda: g.active_graph.get(), schemas)
    group_slot_load.register(registry.pattern, g.VReg, g.Scalar, g.N, ops, g.physical_type)
    validate_domain(registry.rules)
    if args.unassigned:
        check_unassigned(tool, registry.rules, schemas, out)
        return
    checked = 0
    for start in range(0, len(registry.rules), 32):
        batch = registry.rules[start:start + 32]
        roots, refs = [], []
        for i, rule in enumerate(batch):
            roots.append(logical(rule, f'f{i}'))
            refs.append(reference_function(rule, f'f{i}', schemas))
        reference = run(tool, module(refs), out / f'{start}.reference.mlir', ('-mlir-print-op-generic',))
        assigned = run(tool, module(roots), out / f'{start}.roots.mlir', ('-vmi-layout-assignment',))
        lowered = run(tool, assigned, out / f'{start}.assigned.mlir', ('-vmi-to-vpto', '-mlir-print-op-generic'))
        indexed.check_lowering_residual(lowered, 'group slot full')
        compare_native(indexed.parse_functions(reference), indexed.parse_functions(lowered), len(batch))
        checked += len(batch)
        print(f'GROUP_SLOT_NATIVE {checked}/{len(registry.rules)} PASS', flush=True)


if __name__ == "__main__":
    main()
