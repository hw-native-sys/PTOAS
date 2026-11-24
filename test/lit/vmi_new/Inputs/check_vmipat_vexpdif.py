# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check all vexpdif layouts through assignment and native SSA lowering."""

import argparse
import re
import subprocess
from contextvars import ContextVar
from pathlib import Path

from check_vmipat_indexed_memory import (
    make_graph, parse_functions, compare_with_native, run,
    check_lowering_residual, require_assigned_layouts, LAYOUT_SUFFIX, resolve_tool,
)
from patterns import exp_difference
from type_expansion import LEGAL_ELEMENT_COUNTS
from vmipat_framework import Registry, ODSOps, VReg, Mask, N, load_schemas


def logical_function(rule, index):
    types = [spec.type_name(rule.count) for spec in rule.sources]
    result = rule.results[0].type_name(rule.count)
    args = ", ".join(f"%arg{i}: {typ}" for i, typ in enumerate(types))
    return (f"func.func @f{index}({args}) -> {result} {{\n"
            f'  %r = "pto.vmi.vexpdif"(%arg0, %arg1, %arg2) : '
            f"({', '.join(types)}) -> {result}\n"
            f"  return %r : {result}\n}}\n")


def selected_rules(text, rules):
    by_id = {rule.pattern: rule for rule in rules}
    functions = re.split(r"func\.func @f[0-9]+\(", text)[1:]
    selected = []
    for function in functions:
        root_lines = [line for line in function.splitlines() if "= pto.vmi.vexpdif " in line]
        if len(root_lines) != 1:
            raise ValueError("missing unique vexpdif root")
        match = re.search(r'pto.vmipat.selected = "([^"]+)"', root_lines[0])
        if match is None or match.group(1) not in by_id:
            raise ValueError("vexpdif root has no generated family selection")
        rule = by_id[match.group(1)]
        for spec in (*rule.sources, *rule.results):
            if spec.type_name(rule.count) not in root_lines[0]:
                raise ValueError("selected signature does not match assigned root")
        selected.append(rule)
    if len(selected) != len(rules):
        raise ValueError("selection lost functions")
    return selected


def run_expect_failure(tool, program, passes):
    result = subprocess.run(
        (tool, "-", *passes), input=program, text=True, capture_output=True,
        timeout=300, check=False)
    if result.returncode == 0:
        raise ValueError(
            f"command unexpectedly succeeded: {tool} {' '.join(passes)}")
    return result.stderr


def check_f16_n1_layouts(tool, mode, flags):
    """N=1 supports merged contiguous output, but not a split D2 result."""
    logical = (
        "module {\n"
        "func.func @f0(%arg0: !pto.vmi.vreg<1xf16>, %arg1: !pto.vmi.vreg<1xf16>, "
        "%arg2: !pto.vmi.mask<1xb16>) -> !pto.vmi.vreg<1xf32> {\n"
        '  %r = "pto.vmi.vexpdif"(%arg0, %arg1, %arg2) : '
        "(!pto.vmi.vreg<1xf16>, !pto.vmi.vreg<1xf16>, !pto.vmi.mask<1xb16>) -> "
        "!pto.vmi.vreg<1xf32>\n"
        "  return %r : !pto.vmi.vreg<1xf32>\n"
        "}\n"
        "}\n")
    run(tool, logical, ("-verify-each",))
    bound = run(tool, logical, (*flags, "-vmi-layout-assignment", "-verify-each"))
    require_assigned_layouts(bound, mode)
    lowered = run(tool, bound, (*flags, "-vmi-to-vpto", "-verify-each"))
    check_lowering_residual(lowered, mode)

    # A split result has no legal N=1 relation even though type verification
    # alone accepts it. Check assignment rather than relying on legacy direct
    # lowering, which also accepted shapes absent from its support table.
    assigned = logical.replace(
        "!pto.vmi.vreg<1xf16>",
        "!pto.vmi.vreg<1xf16, #pto.vmi.layout<contiguous>>")
    assigned = assigned.replace(
        "!pto.vmi.mask<1xb16>",
        "!pto.vmi.mask<1xb16, #pto.vmi.layout<contiguous>>")
    assigned = assigned.replace(
        "!pto.vmi.vreg<1xf32>",
        "!pto.vmi.vreg<1xf32, #pto.vmi.layout<deinterleaved = 2>>")
    run(tool, assigned, ("-verify-each",))
    error = run_expect_failure(
        tool, assigned, (*flags, "-vmi-layout-assignment", "-verify-each"))
    if "vexpdif" not in error and "VMIPAT-only root" not in error:
        raise ValueError(f"N1 D2 rejected without a support diagnostic: {error[:2000]}")
    print(f"VEXPDIF {mode} f16 N1 contiguous lowers; D2 assignment rejects")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool")
    parser.add_argument("--schemas", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    args.tool = resolve_tool(args.tool)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    schema_path = args.schemas or Path(args.tool).parents[2] / "vmipat/PTOOps.json"
    schemas = load_schemas(schema_path)
    active = ContextVar("vexpdif_graph")
    registry = Registry(LEGAL_ELEMENT_COUNTS)
    pto = ODSOps(active.get, schemas)
    exp_difference.register(registry.pattern, VReg, Mask, N, pto)
    merged_counts = {
        rule.count for rule in registry.rules
        if rule.sources[0].element == "f16"
        and "contiguous" in rule.results[0].type_name(rule.count)
    }
    if merged_counts != {1, 2, 4, 8, 64}:
        raise ValueError(f"unexpected f16 merged domain: {merged_counts}")
    graphs = [make_graph(rule, schemas, active) for rule in registry.rules]
    physical = "module {\n" + "\n".join(
        graph.mlir_function(rule.pattern)
        for rule, graph in zip(registry.rules, graphs)) + "\n}"
    expected = parse_functions(run(args.tool, physical, ("-mlir-print-op-generic",)))
    logical = "module {\n" + "\n".join(
        logical_function(rule, index)
        for index, rule in enumerate(registry.rules)) + "\n}"
    mode = "default"
    flags = ()
    check_f16_n1_layouts(args.tool, mode, flags)
    assigned = run(args.tool, logical, (*flags, "-vmi-layout-assignment", "-verify-each"))
    require_assigned_layouts(assigned, mode)
    lowered = run(args.tool, assigned, (*flags, "-vmi-to-vpto", "-verify-each",
                                       "-mlir-print-op-generic"))
    check_lowering_residual(lowered, mode)
    compare_with_native(expected, parse_functions(lowered), registry.rules)
    (args.output_dir / f"{mode}.mlir").write_text(lowered)
    print(f"VEXPDIF {mode} assignment+DAG PASS rules={len(registry.rules)}")
    unassigned = LAYOUT_SUFFIX.sub("", logical)
    bound = run(args.tool, unassigned, (*flags, "-vmi-layout-assignment", "-verify-each"))
    require_assigned_layouts(bound, mode)
    chosen = selected_rules(bound, registry.rules)
    selected = run(args.tool, bound, (*flags, "-vmi-to-vpto", "-verify-each",
                                     "-mlir-print-op-generic"))
    check_lowering_residual(selected, mode)
    compare_with_native(expected, parse_functions(selected), chosen)
    (args.output_dir / f"{mode}-unassigned.mlir").write_text(selected)
    print(f"VEXPDIF {mode} unassigned selected+DAG PASS functions={len(registry.rules)}")


if __name__ == "__main__":
    main()
