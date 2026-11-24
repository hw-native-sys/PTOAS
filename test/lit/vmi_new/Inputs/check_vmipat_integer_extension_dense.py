# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. See LICENSE in the root of the software repository.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent oracle for the slots=8 unit-stride integer-extension graphs.

The oracle has three separate duties:

* derive the dense family from registration and freeze its size;
* simulate the generated physical graph on boundary-valued per-group markers and
  compare every carrier lane with the group-slot placement contract;
* run the same already-assigned signatures through the current compiled lowering
  and compare the dense unpack chain with the generated graph. This is an
  integration check, not an independent mainline comparison.

The simulation is intentionally independent of ``patterns/integer_extension.py``:
it interprets ``pto.vzunpack``/``pto.vsunpack`` directly and computes the
expected carrier from ``num_groups``/``slots`` placement.  It does not treat a
generated fragment as an end-to-end pipeline witness; the compiled catalog may
predate these IDs until ``pto-test-opt`` is rebuilt.
"""

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/vmipat-gen"))

import vmipat_gen as gen  # noqa: E402
from patterns import integer_extension  # noqa: E402
from vmipat_framework import Graph, Registry, VReg, N, load_schemas  # noqa: E402
from registration_test_support import REGISTERED_IDS

DENSE_COUNT = 60
DENSE_GROUPS = (1, 2, 4, 8)
PHYSICAL_BITS = 2048
VREG_RE = re.compile(r"!pto\.vreg<(\d+)x([^>]+)>")
UNPACK_RE = re.compile(
    r"=\s*\"?pto\.(vzunpack|vsunpack)\"?\s.*?->\s*(!pto\.vreg<[^>]+>)")


def dense_rules(schemas):
    """Register the family once and return its rules keyed by pattern ID."""
    pto = gen.ODSOps(lambda: gen.active_graph.get(), schemas)
    registry = Registry(gen.LEGAL_ELEMENT_COUNTS)
    integer_extension.register_dense_completion(registry.pattern, VReg, N, pto,
                                                gen.physical_type)
    if len({rule.pattern for rule in registry.rules}) != DENSE_COUNT:
        raise SystemExit("dense family changed size")
    return {rule.pattern: rule for rule in registry.rules}


def render(rule, schemas):
    """Materialize one generated graph without executing the lowering."""
    source_groups = gen.physical_source_groups(rule)
    source_parts = tuple(part for group in source_groups for part in group)
    result_parts = tuple(part for spec in rule.results
                         for part in gen.physical_part_types(spec, rule.count))
    graph = Graph(schemas, source_parts)
    token = gen.active_graph.set(graph)
    try:
        outputs = rule.emit(graph.inputs, source_groups)
    finally:
        gen.active_graph.reset(token)
    graph.finish(outputs, result_parts)
    return graph


def vreg_signature(type_name):
    match = VREG_RE.fullmatch(type_name)
    if not match:
        raise SystemExit(f"not a physical vreg type: {type_name}")
    return int(match.group(1)), match.group(2)


def element_bits(element):
    match = re.fullmatch(r"[su]?i(\d+)", element)
    if not match:
        raise SystemExit(f"not an integer element type: {element}")
    return int(match.group(1))


def is_signed(element):
    return element.startswith("si")


def boundary_markers(element, groups):
    """Unique per-group markers that always include both range endpoints."""
    bits = element_bits(element)
    if is_signed(element):
        low, high = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
        if groups == 1:
            values = [low]
        elif groups == 2:
            values = [low, high]
        elif groups == 4:
            values = [low, high, -1, 0]
        else:
            values = [low, low + 1, -1, 0, 1, high - 1, high, -2]
    else:
        low, high = 0, (1 << bits) - 1
        if groups == 1:
            values = [low]
        elif groups == 2:
            values = [low, high]
        elif groups == 4:
            values = [low, high, 1, high // 2]
        else:
            values = [low, 1, 2, high // 2, high // 2 + 1, high - 2, high, 3]
    if len(values) != groups or len(set(values)) != groups:
        raise SystemExit(f"bad markers for {element} groups={groups}: {values}")
    if groups == 1:
        if values[0] not in (low, high):
            raise SystemExit(f"single marker for {element} is not a boundary")
    elif low not in values or high not in values:
        raise SystemExit(f"markers for {element} groups={groups} miss a boundary")
    return tuple(values)


def padding_value(element):
    """A sentinel distinct from every boundary marker."""
    bits = element_bits(element)
    return -3 if is_signed(element) else (1 << bits) - 4


def expected_carrier(source_element, result_element, groups):
    """Return (source carrier, expected result carrier) from placement alone."""
    source_bits = element_bits(source_element)
    result_bits = element_bits(result_element)
    source_lanes = PHYSICAL_BITS // source_bits
    result_lanes = PHYSICAL_BITS // result_bits
    markers = boundary_markers(source_element, groups)
    sentinel = padding_value(source_element)
    carrier = [sentinel] * source_lanes
    for group, marker in enumerate(markers):
        carrier[group] = marker
    expected = []
    for lane in range(result_lanes):
        raw = carrier[lane] & ((1 << source_bits) - 1)
        if is_signed(source_element) and raw >= (1 << (source_bits - 1)):
            raw -= 1 << source_bits
        expected.append(raw)
    return tuple(carrier), tuple(expected), markers


def simulate(graph, carrier, groups):
    """Interpret the emitted unpack chain on one physical carrier."""
    if len(graph.inputs) != 1:
        raise SystemExit("slots=8 dense graph must take one source carrier")
    values = {graph.inputs[0]: list(carrier)}
    scalars = {}
    unpacks = []
    for node in graph.nodes:
        if node.op == "pto.constant":
            value = dict(node.attrs).get("value")
            text = getattr(value, "text", value)
            if text != "0 : index":
                raise SystemExit(f"unexpected unpack index constant: {text}")
            scalars[node.results[0]] = 0
            if node.role != "scalar":
                raise SystemExit("unpack index constant must use scalar cost role")
            continue
        if node.op not in ("pto.vzunpack", "pto.vsunpack"):
            raise SystemExit(f"unexpected node in dense graph: {node.op}")
        expected_role = "compute" if groups == 1 else "rearrange"
        if node.role != expected_role:
            raise SystemExit(f"{node.op} must use {expected_role} for {groups} live groups")
        source = values[node.operands[0]]
        if scalars.get(node.operands[1]) != 0:
            raise SystemExit("dense graph unpacks a non-zero carrier half")
        source_bits = element_bits(vreg_signature(node.operands[0].type)[1])
        result = []
        for lane in range(len(source) // 2):
            raw = source[lane] & ((1 << source_bits) - 1)
            if node.op == "pto.vsunpack" and raw >= (1 << (source_bits - 1)):
                raw -= 1 << source_bits
            result.append(raw)
        values[node.results[0]] = result
        unpacks.append((node.op, node.results[0].type))
    if len(graph.outputs) != 1:
        raise SystemExit("slots=8 dense graph must return one result carrier")
    if len(unpacks) != sum(1 for node in graph.nodes if node.op != "pto.constant"):
        raise SystemExit("dense graph contains a node outside the unpack chain")
    return tuple(values[graph.outputs[0]]), tuple(unpacks)


def expected_steps(source_element, result_element):
    """Recompute the widening ladder from widths, independently of patterns."""
    sign = ("si" if result_element.startswith("si") else
            "ui" if result_element.startswith("ui") else "i")
    width = element_bits(source_element)
    final = element_bits(result_element)
    steps = []
    while width < final:
        width *= 2
        steps.append(f"{sign}{width}")
    if not steps or steps[-1] != result_element:
        raise SystemExit(f"no widening ladder {source_element} -> {result_element}")
    return tuple(steps)


def check_generated(rule, graph):
    """Check structure, placement, boundary values and lane-for-lane result."""
    source = rule.sources[0]
    result = rule.results[0]
    source_element = source.element
    result_element = result.element
    groups = rule.count
    carrier, expected, markers = expected_carrier(source_element, result_element,
                                                  groups)
    actual, unpacks = simulate(graph, carrier, groups)
    if actual != expected:
        mismatch = next((index for index, (lhs, rhs) in
                         enumerate(zip(actual, expected)) if lhs != rhs), None)
        raise SystemExit(f"{rule.pattern}: placement/value mismatch at lane {mismatch}\n"
                         f"expected={expected}\nactual={actual}")
    steps = expected_steps(source_element, result_element)
    if unpacks != tuple(("pto.vsunpack" if rule.op == "pto.vmi.extsi"
                         else "pto.vzunpack",
                         gen.physical_type(step)) for step in steps):
        raise SystemExit(f"{rule.pattern}: unpack chain {unpacks} != {steps}")
    for value in graph.inputs:
        if vreg_signature(value.type) != (PHYSICAL_BITS // element_bits(source_element),
                                          source_element):
            raise SystemExit(f"{rule.pattern}: wrong source carrier type")
    expected_result = (PHYSICAL_BITS // element_bits(result_element), result_element)
    if vreg_signature(graph.outputs[0].type) != expected_result:
        raise SystemExit(f"{rule.pattern}: wrong result carrier type")
    return markers


def verify_physical_batches(tool, texts, workdir):
    count = 0
    items = list(texts.items())
    for start in range(0, len(items), 20):
        batch = items[start:start + 20]
        path = workdir / f"physical_{start:05d}.pto"
        path.write_text("module {\n" + "\n".join(text for _, text in batch) + "\n}\n")
        proc = subprocess.run([tool, str(path), "-verify-each"], text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              timeout=600, check=False)
        if proc.returncode:
            sys.stderr.write(proc.stdout)
            raise SystemExit(f"physical graph batch failed: {path}")
        count += len(batch)
    return count


def compiled_probe(rule):
    source = rule.sources[0].type_name(rule.count)
    result = rule.results[0].type_name(rule.count)
    return f"""module {{
  func.func @probe(%arg0: {source}) -> {result} {{
    %0 = {rule.op} %arg0 : {source} -> {result}
    return %0 : {result}
  }}
}}
"""


def compiled_unpacks(text):
    """Extract the ordered unpack chain and the physical probe signature."""
    signature = re.search(
        r"func\.func @probe\(%arg0: (!pto\.vreg<[^>]+>)\) -> (!pto\.vreg<[^>]+>)",
        text)
    if not signature:
        raise SystemExit("compiled probe has no physical signature")
    return signature.group(1), signature.group(2), tuple(
        (f"pto.{match.group(1)}", match.group(2))
        for match in UNPACK_RE.finditer(text))


def simulate_compiled(unpacks, carrier):
    """Run the old executable chain through the same independent model."""
    values = list(carrier)
    for op, result_type in unpacks:
        source_bits = element_bits(vreg_signature(result_type)[1]) // 2
        result = []
        for lane in range(len(values) // 2):
            raw = values[lane] & ((1 << source_bits) - 1)
            if op == "pto.vsunpack" and raw >= (1 << (source_bits - 1)):
                raw -= 1 << source_bits
            result.append(raw)
        values = result
    return tuple(values)


def compare_compiled(tool, rules, graphs, workdir):
    compared = 0
    fallbacks = []
    for name in sorted(rules):
        rule = rules[name]
        path = workdir / f"compiled_{name}.pto"
        path.write_text(compiled_probe(rule))
        proc = subprocess.run(
            [tool, str(path), "-vmi-lower-unified-to-legacy", "-vmi-to-vpto",
             "-verify-each"],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            timeout=300, check=False)
        if proc.returncode:
            fallbacks.append((name, "lowering failed"))
            continue
        source_type, result_type, unpacks = compiled_unpacks(proc.stdout)
        generated = graphs[name]
        generated_unpacks = tuple(
            (f"pto.{node.op.removeprefix('pto.')}", node.results[0].type)
            for node in generated.nodes if node.op != "pto.constant")
        generated_source = generated.inputs[0].type
        generated_result = generated.outputs[0].type
        if (source_type, result_type) != (generated_source, generated_result):
            raise SystemExit(f"{name}: compiled signature disagrees with generated graph")
        if not unpacks:
            fallbacks.append((name, "compiled vcvt path, not the carrier move"))
            continue
        if unpacks != generated_unpacks:
            raise SystemExit(f"{name}: compiled unpack chain disagrees\n"
                             f"compiled={unpacks}\ngenerated={generated_unpacks}")
        carrier, expected, _ = expected_carrier(rule.sources[0].element,
                                                rule.results[0].element, rule.count)
        if simulate_compiled(unpacks, carrier) != expected:
            raise SystemExit(f"{name}: compiled chain disagrees with placement oracle")
        compared += 1
    allowed_fallbacks = {name for name in rules
                         if name.startswith("extsi_si8_to_si16_g8s8_")}
    unexpected = [item for item in fallbacks if item[0] not in allowed_fallbacks]
    if unexpected:
        raise SystemExit(f"unexpected compiled fallbacks: {unexpected[:4]}")
    if compared + len(fallbacks) != len(rules):
        raise SystemExit("compiled comparison did not cover every dense signature")
    return compared, fallbacks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tool", nargs="?", default="pto-test-opt")
    parser.add_argument("--skip-physical", action="store_true")
    args = parser.parse_args()

    tool = args.tool
    if not Path(tool).is_file():
        import shutil
        found = shutil.which(tool)
        if not found:
            raise SystemExit("pto-test-opt is missing")
        tool = found
    schemas_path = Path(tool).resolve().parents[2] / "vmipat/PTOOps.json"
    if not schemas_path.is_file():
        raise SystemExit(f"ODS export is missing: {schemas_path}")
    schemas = load_schemas(schemas_path)

    rules = dense_rules(schemas)
    catalog = Registry(gen.LEGAL_ELEMENT_COUNTS)
    integer_extension.register(catalog.pattern, VReg, N, None, gen.physical_type)
    not_in_catalog = sorted(set(rules) - {rule.pattern for rule in catalog.rules})
    if not_in_catalog:
        raise SystemExit(f"dense patterns are not in the main catalog: {not_in_catalog[:4]}")
    missing = sorted(set(rules) - REGISTERED_IDS)
    if missing:
        raise SystemExit(f"dense patterns are not default enabled: {missing[:4]}")
    wrong_roots = sorted(name for name, rule in rules.items()
                         if rule.op not in ("pto.vmi.extsi", "pto.vmi.extui"))
    if wrong_roots:
        raise SystemExit(f"dense patterns outside the extension roots: {wrong_roots[:4]}")

    graphs = {name: render(rule, schemas) for name, rule in sorted(rules.items())}
    for name, graph in graphs.items():
        check_generated(rules[name], graph)
    texts = {name: graph.mlir(name) for name, graph in graphs.items()}
    physical = 0 if args.skip_physical else verify_physical_batches(
        tool, texts, Path(tempfile.mkdtemp(prefix="vmi-dense-")))

    compared, fallbacks = compare_compiled(
        tool, rules, graphs, Path(tempfile.mkdtemp(prefix="vmi-dense-compiled-")))

    signed = sum(1 for name in rules if name.startswith("extsi_"))
    unsigned = len(rules) - signed
    print(f"dense group-slot patterns: {len(rules)} (extsi={signed}, extui={unsigned})")
    print(f"physical graphs verified: {physical}")
    print(f"placement oracle cases: {len(rules)}")
    print(f"compiled cases compared: {compared + len(fallbacks)}")
    print(f"compiled dense matches: {compared}")
    print(f"compiled fallbacks: {len(fallbacks)} "
          f"({','.join(sorted(name for name, _ in fallbacks))})")


if __name__ == "__main__":
    main()
