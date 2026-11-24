# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared helpers for the f32 software vdiv selector regression tests.

The helpers load the real ``patterns.binary`` catalog and emit a registered
rule through the generator's graph path.  They contain no selector table, so
the registration tests cannot drift away from the production registration.
"""

import re
import subprocess
from pathlib import Path

import vmipat_gen as generator
from patterns import binary
from vmipat_framework import Graph, Mask, N, ODSOps, Registry, VReg


NATIVE_F32_SIGNATURES = 226
# sha256(repr(sorted(native f32 layout/count/mask signatures))).
NATIVE_F32_SIGNATURE_DIGEST = (
    "5f91d23371d25579ac419de4e15cf0bf913a36ef6eb4560c962d983d85a443c8")
NAN = 0x7FC00000
POSITIVE_MAX = 0x7F7FFFFF
ZERO_COST_DIMENSIONS = (
    "layoutRearrangement", "memorySetup", "interleave", "deinterleave",
    "unpack", "pack", "merge", "memoryRead", "memoryWrite",
)
SOFTWARE_SELECTORS = (
    binary.VDIV_COMPENSATED_SELECTORS +
    tuple(selector for selector, _ in binary.VDIV_IEEE754_SELECTOR_CASES)
)
SOFTWARE_TOTALS = {
    "diff_compensation": 32,
    "precision_0ulp_ftz_true": 32,
    "precision_0ulp_ftz_false": 142,
    "precision_1ulp_ftz_false": 96,
}
_ENUM_CONDITION = re.compile(
    r"enum_equals:div_precision:([a-z0-9_]+(?:\|[a-z0-9_]+)*):([a-z0-9_]+)$")


def load_rules(schemas=None):
    """Register the real binary family and return only the vdiv rules."""
    pto = None
    if schemas is not None:
        pto = ODSOps(lambda: generator.active_graph.get(), schemas)
    registry = Registry(binary.LEGAL_COUNTS)
    binary.register(registry.pattern, VReg, Mask, N, pto)
    return tuple(rule for rule in registry.rules if rule.op == "pto.vmi.vdiv")


def precision_condition(rule):
    """Return ``(accepted cases, absent default)`` for one vdiv rule."""
    conditions = rule.attribute_conditions
    if len(conditions) != 1 or conditions[0][0] != "precisionType":
        raise AssertionError(f"unconstrained vdiv rule: {rule.pattern}")
    match = _ENUM_CONDITION.fullmatch(conditions[0][1])
    if match is None:
        raise AssertionError(f"malformed vdiv condition: {rule.pattern}")
    return tuple(match.group(1).split("|")), match.group(2)


def primary_selector(rule):
    return precision_condition(rule)[0][0]


def signature(rule):
    """Return the physical layout/count/mask signature of one rule."""
    return (rule.count, rule.sources[0].layout, rule.sources[0].element,
            len(rule.sources) == 3)


def rules_for(rules, selector, element="f32"):
    return tuple(rule for rule in rules
                 if primary_selector(rule) == selector
                 and rule.sources[0].element == element)


def select_rule(rules, selector, *, element="f32", layout="contiguous",
                count=64, masked=True):
    for rule in rules_for(rules, selector, element):
        if (rule.count == count and rule.sources[0].layout == layout
                and (len(rule.sources) == 3) == masked):
            return rule
    raise AssertionError(
        f"missing {selector} {element} {layout} count={count} masked={masked}")


def emit_graph(rule, schemas):
    """Emit one registered rule through the generator's graph path."""
    source_groups = generator.physical_source_groups(rule)
    source_parts = tuple(part for group in source_groups for part in group)
    graph = Graph(schemas, source_parts)
    token = generator.active_graph.set(graph)
    try:
        outputs = rule.emit(graph.inputs, source_groups)
    finally:
        generator.active_graph.reset(token)
    result_parts = tuple(
        part for spec in rule.results
        for part in generator.physical_part_types(spec, rule.count))
    graph.finish(outputs, result_parts)
    return graph, source_groups


def verify_with_tool(tool, graph, name, directory):
    path = Path(directory) / f"{name}.mlir"
    path.write_text(graph.mlir(name), encoding="utf-8")
    result = subprocess.run((tool, str(path)), check=False, capture_output=True,
                            text=True, timeout=120)
    if result.returncode != 0:
        raise AssertionError(
            f"{name} failed in {tool} with rc={result.returncode}: "
            f"{result.stderr.strip()}")
