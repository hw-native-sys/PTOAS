#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Verify integer-narrowing VMIPAT graphs with an independent lane oracle.

For every ``pto.vmi.trunci`` rule this checker emits the real Python physical
graph, fills the source lanes with boundary samples at their logical layout
positions, and compares every result lane with saturating truncation.  The
saturation mode comes from the rule's ``saturate`` attribute; it is never
inferred from the generated pattern ID.

The checker also parses all generated physical graphs with
``pto-test-opt -verify-each`` and rejects signed 8-bit SAT registrations,
which have no executable mainline lowering contract.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]


def _early_option(name):
    """Read a path option before importing the generator selected by it."""
    arguments = sys.argv[1:]
    for index, argument in enumerate(arguments):
        if argument == name:
            if index + 1 >= len(arguments):
                raise SystemExit(f"{name} requires a value")
            return arguments[index + 1]
        if argument.startswith(name + "="):
            return argument.split("=", 1)[1]
    return None


GENERATOR_ROOT = Path(
    _early_option("--vmipat-root")
    or os.environ.get("PTOAS_VMIPAT_GEN_ROOT")
    or ROOT / "tools/vmipat-gen"
).resolve()
if not (GENERATOR_ROOT / "vmipat_gen.py").is_file():
    raise SystemExit(f"vmipat generator is missing: {GENERATOR_ROOT}")
sys.path.insert(0, str(GENERATOR_ROOT))

import vmipat_gen as gen  # noqa: E402
from arity_contract import parse_layout, physical_parts_vreg  # noqa: E402
from type_expansion import PHYSICAL_VREG_BITS  # noqa: E402
from vmipat_framework import load_schemas  # noqa: E402


POISON = 0xA5
PHYSICAL_BYTES = PHYSICAL_VREG_BITS // 8
PHYSICAL_BATCH = 64
PART_OFFSETS = {"EVEN": 0, "ODD": 1, "P0": 0, "P1": 1, "P2": 2, "P3": 3}


class CheckerError(Exception):
    """A deterministic regression failure."""


def element_shape(element):
    match = re.fullmatch(r"(s|u)?i(\d+)", element)
    if match is None:
        raise CheckerError(f"unsupported integer element type: {element}")
    return int(match.group(2)), match.group(1) != "u"


def physical_shape(type_name):
    match = re.fullmatch(r"!pto\.vreg<(\d+)x((?:s|u)?i\d+)>", type_name)
    if match is None:
        raise CheckerError(f"unsupported physical value type: {type_name}")
    bits, signed = element_shape(match.group(2))
    return int(match.group(1)), bits, signed


def sample_values(rule):
    """Boundary samples around both the source and destination ranges."""
    source = rule.sources[0]
    bits = gen.STORAGE_BITS[source.element]
    _, signed = element_shape(source.element)
    if not signed:
        values = [0, 1, 126, 127, 128, 255, 32767, 32768, 65535, (1 << bits) - 1]
        return [value for value in values if value < (1 << bits)]
    values = [
        -(1 << (bits - 1)), -32769, -32768, -129, -128, -127, -1,
        0, 1, 127, 128, 32767, 32768, (1 << (bits - 1)) - 1,
    ]
    return [value for value in values
            if -(1 << (bits - 1)) <= value < (1 << (bits - 1))]


def logical_positions(element, layout, count):
    """Map every logical lane to its canonical physical (part, lane)."""
    kind, factor, stride, slots = parse_layout(layout)
    lanes = PHYSICAL_VREG_BITS // gen.STORAGE_BITS[element]
    if kind == "num_groups":
        return [(index // slots, (index % slots) * stride) for index in range(count)]
    channels = factor if kind in ("deinterleaved", "block_deinterleaved") else 1
    sizes = [len(range(channel, count, channels)) for channel in range(channels)]
    starts = [0]
    for size in sizes:
        starts.append(starts[-1] + (((size - 1) * stride + lanes) // lanes if size else 0))
    return [(starts[index % channels] + ((index // channels) * stride) // lanes,
             ((index // channels) * stride) % lanes) for index in range(count)]


def read_scalar(buffer, lane, bits, signed):
    width = bits // 8
    return int.from_bytes(buffer[lane * width:(lane + 1) * width], "little",
                          signed=signed)


def write_scalar(buffer, lane, bits, value):
    width = bits // 8
    buffer[lane * width:(lane + 1) * width] = (
        value % (1 << bits)).to_bytes(width, "little")


def attribute_text(value):
    return value.text if hasattr(value, "text") else str(value)


def active_mask(bits, token):
    if token == "PAT_ALL":
        return 2048 // bits
    match = re.fullmatch(r"PAT_VL(\d+)", token)
    if match is None:
        raise CheckerError(f"unsupported predicate pattern: {token}")
    return int(match.group(1))


def evaluate(rule, graph, inputs):
    """Evaluate the emitted physical graph over byte buffers."""
    values = dict(zip(graph.inputs, inputs))
    for node in graph.nodes:
        if len(node.results) != 1:
            raise CheckerError(f"{rule.pattern}: {node.op} does not have one result")
        operands = [values[value] for value in node.operands]
        attrs = dict(node.attrs)
        if node.op == "pto.constant":
            result = int(attribute_text(attrs["value"]).split(":", 1)[0].strip())
        elif re.fullmatch(r"pto\.pset_b\d+", node.op):
            bits = int(node.op.rsplit("_b", 1)[1])
            active = active_mask(bits, attrs["pattern"])
            result = [lane < active for lane in range(2048 // bits)]
        elif node.op == "pto.vbitcast":
            result = bytearray(operands[0])
        elif node.op in ("pto.vmins", "pto.vmaxs"):
            _, bits, signed = physical_shape(node.operands[0].type)
            scalar = operands[1] % (1 << bits)
            if signed and scalar >= 1 << (bits - 1):
                scalar -= 1 << bits
            result = bytearray(PHYSICAL_BYTES)
            for lane, active in enumerate(operands[2]):
                if not active:
                    continue
                value = read_scalar(operands[0], lane, bits, signed)
                value = min(value, scalar) if node.op == "pto.vmins" else max(value, scalar)
                write_scalar(result, lane, bits, value)
        elif node.op == "pto.vcvt":
            _, source_bits, source_signed = physical_shape(node.operands[0].type)
            _, target_bits, target_signed = physical_shape(node.results[0].type)
            if "part" not in attrs or "sat" not in attrs:
                raise CheckerError(f"{rule.pattern}: vcvt lacks part/sat attributes")
            if attrs["sat"] not in ("SAT", "NOSAT"):
                raise CheckerError(
                    f"{rule.pattern}: unsupported vcvt saturate {attrs['sat']}")
            part = attrs["part"]
            if part not in PART_OFFSETS:
                raise CheckerError(f"{rule.pattern}: unsupported vcvt part {part}")
            offset = PART_OFFSETS[part] * (target_bits // 8)
            result = bytearray(PHYSICAL_BYTES)
            for lane, active in enumerate(operands[1]):
                if not active:
                    continue
                value = read_scalar(operands[0], lane, source_bits, source_signed)
                if attrs["sat"] == "SAT":
                    low = -(1 << (target_bits - 1)) if target_signed else 0
                    high = (1 << (target_bits - 1)) - 1 if target_signed \
                        else (1 << target_bits) - 1
                    value = max(low, min(high, value))
                start = lane * (source_bits // 8) + offset
                result[start:start + target_bits // 8] = (
                    value % (1 << target_bits)).to_bytes(target_bits // 8, "little")
        elif node.op == "pto.vor":
            result = bytearray(left | right for left, right in zip(operands[0], operands[1]))
        else:
            raise CheckerError(f"{rule.pattern}: unsupported physical op {node.op}")
        values[node.results[0]] = result
    return [values[output] for output in graph.outputs]


def emit_graph(schemas, rule):
    source_groups = tuple(
        physical_parts_vreg(rule.count, spec.element, spec.layout, gen.STORAGE_BITS)
        for spec in rule.sources)
    result_parts = tuple(
        part for spec in rule.results
        for part in physical_parts_vreg(rule.count, spec.element, spec.layout,
                                        gen.STORAGE_BITS))
    graph = gen.Graph(schemas, tuple(part for group in source_groups for part in group))
    token = gen.active_graph.set(graph)
    try:
        outputs = rule.emit(graph.inputs, source_groups)
    finally:
        gen.active_graph.reset(token)
    graph.finish(outputs, result_parts)
    return graph, source_groups


def is_baseline(rule):
    """The 338-rule routing baseline: signed-byte targets and D4->D2."""
    source = rule.sources[0]
    result = rule.results[0]
    if result.element == "si8":
        return True
    source_kind, source_factor, _, _ = parse_layout(source.layout)
    result_kind, result_factor, _, _ = parse_layout(result.layout)
    return (source_kind == "deinterleaved" and source_factor == 4
            and result_kind == "deinterleaved" and result_factor == 2)


def expected_value(rule, value):
    target_bits, target_signed = element_shape(rule.results[0].element)
    if dict(rule.attributes)["saturate"] == "SAT":
        low = -(1 << (target_bits - 1)) if target_signed else 0
        high = (1 << (target_bits - 1)) - 1 if target_signed else (1 << target_bits) - 1
        value = max(low, min(high, value))
    return value % (1 << target_bits)


def check_mainline_domain(rules):
    """Reject unsupported signed-byte SAT composites across all layouts."""
    for rule in rules:
        if (dict(rule.attributes)["saturate"] == "SAT"
                and rule.results[0].element == "si8"):
            raise CheckerError(f"{rule.pattern}: signed-byte SAT is outside mainline domain")


def check_semantics(rules, schemas, scope):
    checked = cases = baseline_checked = baseline_cases = 0
    baseline_only = scope == "baseline"
    for rule in rules:
        baseline = is_baseline(rule)
        if baseline_only and not baseline:
            continue
        graph, source_groups = emit_graph(schemas, rule)
        source = rule.sources[0]
        source_bits = gen.STORAGE_BITS[source.element]
        target_bits = gen.STORAGE_BITS[rule.results[0].element]
        samples = sample_values(rule)
        source_positions = logical_positions(source.element, source.layout, rule.count)
        result_positions = logical_positions(rule.results[0].element,
                                             rule.results[0].layout, rule.count)
        for shift in range(len(samples)):
            inputs = [bytearray([POISON]) * PHYSICAL_BYTES
                      for _ in source_groups[0]]
            logical = [samples[(index + shift) % len(samples)]
                       for index in range(rule.count)]
            for value, (part, lane) in zip(logical, source_positions):
                write_scalar(inputs[part], lane, source_bits, value)
            actual = evaluate(rule, graph, inputs)
            for index, value in enumerate(logical):
                part, lane = result_positions[index]
                observed = read_scalar(actual[part], lane, target_bits, False)
                expected = expected_value(rule, value)
                if observed != expected:
                    raise CheckerError(
                        f"semantic mismatch: rule={rule.pattern} "
                        f"count={rule.count} sample_shift={shift} "
                        f"logical_lane={index} value={value} "
                        f"part={part} lane={lane} "
                        f"observed={observed} expected={expected}")
                cases += 1
        checked += 1
        if baseline:
            baseline_checked += 1
            baseline_cases += len(samples) * rule.count
    return checked, cases, baseline_checked, baseline_cases


def check_physical(tool, schemas, rules):
    texts = []
    for rule in rules:
        graph, _ = emit_graph(schemas, rule)
        texts.append(graph.mlir_function(rule.pattern))
    with tempfile.TemporaryDirectory(prefix="vmi-integer-narrowing-") as directory:
        workdir = Path(directory)
        for start in range(0, len(texts), PHYSICAL_BATCH):
            batch = texts[start:start + PHYSICAL_BATCH]
            path = workdir / f"integer_narrowing_{start:05d}.pto"
            path.write_text("module {\n" + "\n".join(batch) + "\n}\n",
                            encoding="utf-8")
            try:
                process = subprocess.run(
                    [str(tool), str(path), "-verify-each"],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, timeout=600, check=False)
            except subprocess.TimeoutExpired as error:
                raise CheckerError(
                    f"physical verifier timed out on {path}") from error
            if process.returncode:
                raise CheckerError(
                    f"physical verifier rejected graphs {start}-"
                    f"{start + len(batch) - 1}:\n{process.stdout}")
    return len(texts)


def register_rules(schemas):
    registry = gen.Registry(gen.LEGAL_ELEMENT_COUNTS)
    ops = gen.ODSOps(lambda: gen.active_graph.get(), schemas)
    gen.integer_narrowing.register(registry.pattern, gen.VReg, gen.N, ops,
                                   gen.physical_type)
    rules = [rule for rule in registry.rules if rule.op == "pto.vmi.trunci"]
    if not rules:
        raise CheckerError("integer-narrowing registration produced no rules")
    for rule in rules:
        if "saturate" not in dict(rule.attributes):
            raise CheckerError(f"{rule.pattern}: missing saturate rule attribute")
    return rules


def resolve_tool(value):
    candidate = Path(value)
    if candidate.is_file():
        return candidate.resolve()
    found = shutil.which(value)
    if found is None:
        raise CheckerError(f"physical verifier tool is missing: {value}")
    return Path(found).resolve()


def resolve_ods(tool, value):
    if value is not None:
        path = Path(value).resolve()
    else:
        path = tool.parents[2] / "vmipat/PTOOps.json"
    if not path.is_file():
        raise CheckerError(
            f"ODS export is missing: {path} (pass --ods or point at a build tool)")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool", nargs="?", default="pto-test-opt",
                        help="pto-test-opt used for the physical verifier")
    parser.add_argument("--scope", choices=("baseline", "all"), default="baseline",
                        help="semantic rules: historical baseline subset or all registered rules")
    parser.add_argument("--vmipat-root", help="alternative tools/vmipat-gen root")
    parser.add_argument("--ods", help="explicit PTOOps.json path")
    parser.add_argument("--skip-physical", action="store_true",
                        help="skip pto-test-opt -verify-each")
    args = parser.parse_args()

    try:
        tool = resolve_tool(args.tool)
        schemas = load_schemas(resolve_ods(tool, args.ods))
        rules = register_rules(schemas)
        check_mainline_domain(rules)
        checked, cases, baseline_checked, baseline_cases = check_semantics(
            rules, schemas, args.scope)
        if args.scope == "all":
            print(f"integer narrowing semantic all: rules={checked} "
                  f"lane_cases={cases} PASS")
        print(f"integer narrowing semantic baseline: rules={baseline_checked} "
              f"lane_cases={baseline_cases} PASS")
        if not args.skip_physical:
            graphs = check_physical(tool, schemas, rules)
            print(f"integer narrowing physical verifier: graphs={graphs} PASS")
        print("integer narrowing mainline signed-sat exclusion: PASS")
    except CheckerError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
