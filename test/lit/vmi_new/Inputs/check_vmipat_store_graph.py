# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Stable physical-graph primitives for the grouped-store checkers.

These helpers are family-neutral and deliberately small: candidate graph
construction, the logical root ABI function, module wrapping, tool execution,
and the real-lowering DAG comparison.  The composition oracle, the exact
checker, the optimized checker, and the numeric follow-up all share them so the
same graph is built and lowered in exactly one place.
"""

import subprocess
from pathlib import Path

import vmipat_gen as g
from vmipat_framework import ContiguousMemRefSpec, Graph, IdentityMemRefSpec
from check_vmipat_indexed_memory import (
    check_lowering_residual, compare_with_native, parse_functions,
)

DEFAULT_TIMEOUT = 180


def logical_port_type(spec, count):
    """The logical root ABI type for one declared operand port."""
    if isinstance(spec, (IdentityMemRefSpec, ContiguousMemRefSpec)):
        element = spec.type.split("<", 1)[1].split(",", 1)[0]
        return f"memref<8192x{element}, #pto.address_space<vec>>"
    return spec.type_name(count)


def root_function(rule):
    """The logical root ABI function for one group_store rule."""
    value, destination, _, _ = tuple(
        logical_port_type(spec, rule.count) for spec in rule.sources)
    groups = dict(rule.attributes)["num_groups"]
    return f"""func.func @{rule.pattern}(%value: {value}, %dst: {destination}, %offset: index, %stride: index) {{
  "pto.vmi.group_store"(%value, %dst, %offset, %stride)
    {{num_groups = {groups} : i64, pto.vmipat.selected = "{rule.pattern}"}}
    : ({value}, {destination}, index, index) -> ()
  return
}}"""


def build_candidate_graph(rule, schemas, *, exact=False):
    """Build and validate one candidate's physical graph from its own layout."""
    groups = g.physical_source_groups(rule)
    graph = Graph(schemas, tuple(typ for group in groups for typ in group))
    token = g.active_graph.set(graph)
    try:
        outputs = rule.emit(graph.inputs, groups)
    finally:
        g.active_graph.reset(token)
    graph.finish(outputs, ())
    g.validate_root(rule, schemas, graph)
    graph.cost()
    stores = [node for node in graph.nodes if node.op == "pto.vsts"]
    if exact and len(stores) != rule.count:
        raise ValueError(f"{rule.pattern}: expected one exact write per logical element")
    return graph


def module(functions):
    return "module {\n" + "\n".join(functions) + "\n}"


def run_tool(tool, flags, source, *, timeout=DEFAULT_TIMEOUT):
    result = subprocess.run([str(tool), *flags], input=source, text=True,
                            capture_output=True, timeout=timeout, check=False)
    if result.returncode:
        raise ValueError(f"{Path(tool).name} {' '.join(flags)} failed:\n"
                         f"{result.stderr[:8000]}")
    return result.stdout


def lower_and_compare(tool, text, flags, roots, expected, label, *,
                      canonicalize=False):
    """Lower real roots and compare their physical DAG with the expected one."""
    passes = ["-", *flags, "-vmi-to-vpto"]
    if canonicalize:
        passes.append("-canonicalize")
    passes.extend(["-verify-each", "-mlir-print-op-generic"])
    output = run_tool(tool, passes, text)
    check_lowering_residual(output, label)
    native = parse_functions(output)
    renamed = {}
    for index, root in enumerate(roots):
        if root.pattern in native:
            renamed[f"f{index}"] = native[root.pattern]
    compare_with_native(expected, renamed, roots)
    return native
