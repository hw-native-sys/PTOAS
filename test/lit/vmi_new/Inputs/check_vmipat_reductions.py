# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check the complete reduction catalog through layout assignment and lowering.

Several implementations may share one concrete reduction signature.  The gate
therefore has two distinct checks which must not be conflated:

* Every registered candidate is pinned by ID and its lowered physical DAG is
  compared with that candidate's generated graph.
* Every unassigned/default signature and every pre-assigned concrete signature
  is lowered without pinning. The selected candidate is checked for signature
  legality and absence of residual VMI, and the complete lowered DAG is
  compared with the selected candidate graph or with the ``ABI -> ensure
  bridge -> selected candidate`` composition when assignment materialized a
  layout bridge. A separate concrete re-lowering also checks the selected
  candidate's own signature.

The unflagged pipeline is used for the solver checks: a root gate must not be
used to force a particular candidate while testing default selection.
"""

import argparse
from contextvars import ContextVar
from pathlib import Path
import difflib
import re
import shutil
import subprocess

import check_vmipat_zip_unzip as common
from arity_contract import physical_parts_mask, physical_parts_vreg
from check_vmipat_histogram import make_graph
from patterns import ensure_layout, ensure_masks, reductions
from type_expansion import LEGAL_ELEMENT_COUNTS, STORAGE_BITS
from vmipat_framework import (
    Graph, Mask, MaskSpec, N, Node, ODSOps, Registry, VReg, Value, load_schemas,
)
from vmipat_gen import validate_pattern_candidates
from matrix_shard import (  # noqa: E402
    add_shard_arguments, resolve_shard, write_record,
)


BATCH_RULES = 128
BATCH_SIGNATURES = 64
EXPECTED_RULES = 930
FAILURE_LIMIT = 20
LAYOUT_SUFFIX = re.compile(r", #pto\.vmi\.layout<[^>]*>")
VMI_PORT = re.compile(r"!pto\.vmi\.(?:vreg|mask)<[^>]*>")
FUNCTION_HEADER = re.compile(r"(?m)^  func\.func @([A-Za-z0-9_.]+)\(")
FUNCTION_SIGNATURE = re.compile(
    r"(?m)^  func\.func @([A-Za-z0-9_.]+)\((.*?)\) -> \(?(.*?)\)? \{")
ENSURE_OPERATION = re.compile(
    r'^\s*(%[A-Za-z0-9_.]+) = "?pto\.vmi\.(ensure_[a-z_]+)"?\s+'
    r'(%[A-Za-z0-9_.]+)\s*:\s*(.+?)\s*->\s*(.+?)\s*$')
ROOT_OPERATION = re.compile(
    r'^\s*%[A-Za-z0-9_.]+ = "?(?P<op>[A-Za-z0-9_.]+)"?\s+'
    r'(?P<operands>.*?)\s*\{')
VREG_ABI = re.compile(
    r"!pto\.vmi\.vreg<(\d+)x([a-z0-9]+), #pto\.vmi\.layout<(.+)>>")
MASK_ABI = re.compile(
    r"!pto\.vmi\.mask<(\d+)x(b\d+), #pto\.vmi\.layout<(.+)>>")
TOOL_TIMEOUT = 600


def run_tool(tool, source, passes):
    """Run pto-test-opt with a bounded but load-tolerant command timeout."""
    result = subprocess.run(
        (tool, "-", *passes, "-verify-each"), input=source, text=True,
        capture_output=True, timeout=TOOL_TIMEOUT, check=False)
    if result.returncode:
        raise ValueError(
            f"pto-test-opt failed: {passes}\n{result.stderr[:5000]}")
    return result.stdout


class Failures:
    """Collect per-candidate failures so the report shows real coverage."""

    def __init__(self, limit=FAILURE_LIMIT):
        self.limit = limit
        self.items = []

    def add(self, label, error):
        message = str(error)
        self.items.append((label, message))
        first = message.splitlines()[0] if message else "unknown failure"
        print(f"REDUCTIONS_FAIL {label}: {first}", flush=True)

    def check(self):
        if not self.items:
            return
        details = "\n\n".join(
            f"{label}:\n{message[:4000]}"
            for label, message in self.items[:self.limit])
        raise ValueError(
            f"{len(self.items)} reduction gate failures\n{details}")


def logical_function(rule, outputs=(), selected=None):
    """Render the logical root, optionally pinning one candidate ID."""
    text = common.logical_function(rule, outputs)
    attributes = []
    for name, value in rule.attributes:
        if value == "unit":
            attributes.append(name)
        elif isinstance(value, int):
            attributes.append(f"{name} = {value} : i64")
        else:
            raise ValueError(f"unsupported reduction attribute: {name}={value}")
    if selected is not None:
        attributes.append(f'pto.vmipat.selected = "{selected}"')
    if attributes:
        text = text.replace(') : (', ') {' + ", ".join(attributes) + '} : (', 1)
    return text


def public_function(program):
    """Exercise the public alias and its real normalization pass."""
    for kind, public in (("add", "vcadd"), ("max", "vcmax"), ("min", "vcmin")):
        program = re.sub(r'"pto\.vmi\.(?:group_)?reduce_' + kind + r'[fi]"',
                         f'"pto.vmi.{public}"', program)
    return program.replace("num_groups =", "group =")


def signature(rule, concrete):
    """Canonical logical identity, with layouts retained or stripped."""
    text = logical_function(rule)
    if not concrete:
        text = LAYOUT_SUFFIX.sub("", text)
    return text.replace(f"fragment_{rule.pattern}", "signature")


PUBLIC_ROOTS = {
    "addf": "vcadd", "addi": "vcadd",
    "maxf": "vcmax", "maxi": "vcmax",
    "minf": "vcmin", "mini": "vcmin",
}


def public_legacy_root(rule):
    """Return the legacy root a layout-free public reduction normalizes to.

    With no result layout, ``getReductionNumGroups`` treats an absent public
    group as one group, so both ``reduce_*`` and ``group_reduce_*`` public
    forms normalize to the legacy ``group_reduce_*`` root.
    """
    kind = rule.op.rsplit("_", 1)[-1]
    if kind not in PUBLIC_ROOTS:
        raise ValueError(f"unsupported public reduction root: {rule.op}")
    return f"pto.vmi.group_reduce_{kind}"


def public_identity(rule):
    """Public reduction identity, including the ``vcadd {group = 1}`` alias.

    A layout-free public full reduction normalizes to a one-group reduction,
    so ``group = 1`` and an absent group describe the same public operation.
    Larger groups and every element/count/attribute difference stay distinct.
    """
    kind = rule.op.rsplit("_", 1)[-1]
    public = PUBLIC_ROOTS.get(kind)
    if public is None:
        raise ValueError(f"unsupported public reduction root: {rule.op}")
    attributes = []
    for name, value in rule.attributes:
        if name == "num_groups":
            if value != 1:
                attributes.append((name, value))
        elif value == "unit":
            attributes.append((name, None))
        elif isinstance(value, int):
            attributes.append((name, value))
        else:
            raise ValueError(f"unsupported reduction attribute: {name}={value}")
    return (public,
            tuple(LAYOUT_SUFFIX.sub("", spec.type_name(rule.count))
                  for spec in rule.sources),
            tuple(LAYOUT_SUFFIX.sub("", spec.type_name(rule.count))
                  for spec in rule.results),
            tuple(sorted(attributes)))


def _function_end(text, start):
    depth = 0
    quoted = False
    escaped = False
    for position in range(start, len(text)):
        char = text[position]
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return position + 1
    raise ValueError("unterminated lowered function")


def function_blocks(text):
    blocks = {}
    for header in FUNCTION_HEADER.finditer(text):
        name = header.group(1)
        if name in blocks:
            raise ValueError(f"duplicate lowered function: {name}")
        blocks[name] = text[header.start():_function_end(text, header.start())].rstrip()
    return blocks


def _split_top_level(text):
    """Split comma-separated MLIR items outside nested type delimiters."""
    items = []
    start = 0
    depth = 0
    for index, char in enumerate(text):
        if char in "(<[{":
            depth += 1
        elif char in ")>]}":
            depth -= 1
        elif char == "," and depth == 0:
            items.append(text[start:index].strip())
            start = index + 1
    tail = text[start:].strip()
    if tail:
        items.append(tail)
    return items


def function_signature(block):
    """Return ``(arguments, returns)`` from a lowered physical function."""
    match = FUNCTION_SIGNATURE.search(block)
    if match is None:
        raise ValueError("lowered function has no signature")
    arguments = []
    for item in _split_top_level(match.group(2)):
        name, typ = item.split(":", 1)
        arguments.append((name.strip().lstrip("%"), typ.strip()))
    returns = tuple(_split_top_level(match.group(3)))
    return tuple(arguments), returns


def ensure_operations(block):
    """Map each bridge result SSA name to ``(kind, source, src_type, dst_type)``."""
    operations = {}
    for line in block.splitlines():
        match = ENSURE_OPERATION.match(line)
        if match is not None:
            operations[match.group(1)] = match.groups()[1:]
    return operations


def root_operands(block, root):
    for line in block.splitlines():
        match = ROOT_OPERATION.match(line)
        if match is not None and match.group("op") == root:
            return tuple(_split_top_level(match.group("operands")))
    raise ValueError(f"missing reduction root {root}")


def physical_parts(spec, count):
    actual = count if spec.count is N else spec.count
    if isinstance(spec, MaskSpec):
        return physical_parts_mask(actual, spec.granularity, spec.layout)
    return physical_parts_vreg(actual, spec.element, spec.layout, STORAGE_BITS)


def bridge_registries(schemas, active):
    """Build the complete ensure families used to reconstruct a selected bridge."""
    ops = ODSOps(lambda: active.get(), schemas)
    layouts = Registry(LEGAL_ELEMENT_COUNTS)
    ensure_layout.register(layouts.pattern, VReg, N, ops)
    masks = Registry(LEGAL_ELEMENT_COUNTS)
    ensure_masks.register(masks.pattern, Mask, N, ops)
    layout_rules = {rule.pattern: rule for rule in layouts.rules}
    mask_rules = {rule.pattern: rule for rule in masks.rules}
    return {
        "ensure_layout": layout_rules,
        "ensure_mask_layout": mask_rules,
        "ensure_mask_granularity": mask_rules,
    }


def bridge_rule(tool, kind, source, result, registries, cache):
    """Recover the bridge candidate from an independent unflagged assignment."""
    key = (kind, source, result)
    identifier = cache.get(key)
    if identifier is None:
        probe = (
            f"module {{\n  func.func @bridge_probe(%value: {source}) -> "
            f"{result} {{\n    %0 = \"pto.vmi.{kind}\"(%value) : "
            f"({source}) -> ({result})\n    return %0 : {result}\n  }}\n}}\n")
        output = run_tool(tool, probe, (
            "-vmi-layout-assignment",))
        identifiers = re.findall(r'pto\.vmipat\.selected = "([^"]+)"', output)
        if len(identifiers) != 1:
            raise ValueError(f"{kind} bridge selected {identifiers}")
        identifier = identifiers[0]
        cache[key] = identifier
    rule = registries[kind].get(identifier)
    if rule is None:
        raise ValueError(f"{kind} bridge selected unknown ID {identifier}")
    if (rule.sources[0].type_name(rule.count) != source or
            rule.results[0].type_name(rule.count) != result):
        raise ValueError(f"bridge {identifier} changes the ABI signature")
    return rule


def _new_value(graph, typ):
    value = Value(f"%v{graph._next_result}", typ)
    graph._next_result += 1
    return value


def _clone_nodes(source, target, input_map):
    values = {}
    for node in source.nodes:
        operands = []
        for operand in node.operands:
            resolved = input_map.get(id(operand), values.get(id(operand)))
            if resolved is None:
                raise ValueError(f"composition lost operand of {node.op}")
            operands.append(resolved)
        results = tuple(_new_value(target, value.type) for value in node.results)
        target.nodes.append(
            Node(node.op, tuple(operands), node.attrs, results, node.role))
        for old, new in zip(node.results, results):
            values[id(old)] = new
    outputs = []
    for value in source.outputs:
        resolved = input_map.get(id(value), values.get(id(value)))
        if resolved is None:
            raise ValueError("composition lost an output")
        outputs.append(resolved)
    return outputs


def abi_ranges(assigned, lowered):
    """Map each assigned ABI argument to its lowered physical-part range."""
    arguments, _ = function_signature(assigned)
    lowered_args, lowered_returns = function_signature(lowered)
    ranges = {}
    physical = []
    for name, typ in arguments:
        vreg = VREG_ABI.fullmatch(typ)
        mask = MASK_ABI.fullmatch(typ)
        if vreg is not None:
            count, element, layout = vreg.groups()
            parts = physical_parts_vreg(
                int(count), element, layout, STORAGE_BITS)
        elif mask is not None:
            count, granularity, layout = mask.groups()
            parts = physical_parts_mask(int(count), granularity, layout)
        else:
            raise ValueError(f"unsupported assigned ABI type {typ}")
        start = len(physical)
        ranges[f"%{name}"] = (start, start + len(parts), typ, tuple(parts))
        physical.extend(parts)
    if tuple(physical) != tuple(typ for _, typ in lowered_args):
        raise ValueError("ABI physical ranges disagree with lowered arguments")
    return ranges, lowered_args, lowered_returns


def _source_record(tool, name, chosen, schemas, active, ensures, ranges,
                   operand, expected, registries, cache):
    if operand in ranges:
        start, end, _, parts = ranges[operand]
        if tuple(value.type for value in expected) != parts:
            raise ValueError(f"{name}: root operand {operand} has wrong parts")
        return start, expected, None, None
    if operand not in ensures:
        raise ValueError(f"{name}: unsupported root operand {operand}")
    kind, source, source_type, result_type = ensures[operand]
    if source not in ranges:
        raise ValueError(f"{name}: unsupported ensure source {source}")
    start, end, abi_type, parts = ranges[source]
    if abi_type != source_type:
        raise ValueError(f"{name}: bridge source {source} has wrong ABI type")
    rule = bridge_rule(tool, kind, source_type, result_type, registries, cache)
    graph, _ = make_graph(rule, schemas, active)
    if tuple(value.type for value in graph.inputs) != parts:
        raise ValueError(f"{name}: bridge input parts differ from ABI")
    if len(graph.inputs) != end - start:
        raise ValueError(f"{name}: bridge arity differs from ABI range")
    if tuple(value.type for value in graph.outputs) != tuple(
            value.type for value in expected):
        raise ValueError(f"{name}: bridge result types differ from candidate")
    return start, expected, graph, operand


def _bridge_values(graph, assigned, records):
    pending = {}
    by_result = {record[3]: record for record in records if record[3]}
    for line in assigned.splitlines():
        match = ENSURE_OPERATION.match(line)
        if match is None or match.group(1) not in by_result:
            continue
        start, expected, bridge, _ = by_result[match.group(1)]
        inputs = graph.inputs[start:start + len(bridge.inputs)]
        outputs = _clone_nodes(bridge, graph, {
            id(value): inputs[index]
            for index, value in enumerate(bridge.inputs)})
        for value, mapped in zip(expected, outputs):
            pending[id(value)] = mapped
    expected_bridges = {id(value) for record in records if record[2]
                        for value in record[1]}
    if set(pending) != expected_bridges:
        raise ValueError("composition bridge coverage differs")
    return pending


def composition_graph(name, tool, chosen, schemas, active, assigned, lowered,
                      registries, cache):
    """Rebuild ``ABI -> selected ensure bridges -> selected candidate``."""
    ranges, lowered_args, lowered_returns = abi_ranges(assigned, lowered)
    operands = root_operands(assigned, chosen.op)
    if len(operands) != len(chosen.sources):
        raise ValueError(f"{name}: root operand arity differs")
    ensures = ensure_operations(assigned)
    candidate, _ = make_graph(chosen, schemas, active)
    remaining = list(candidate.inputs)
    records = []
    for position, operand in enumerate(operands):
        parts = physical_parts(chosen.sources[position], chosen.count)
        expected = remaining[:len(parts)]
        remaining = remaining[len(parts):]
        records.append(_source_record(
            tool, name, chosen, schemas, active, ensures, ranges, operand,
            expected, registries, cache))
    used = {record[3] for record in records if record[3]}
    if set(ensures) != used:
        raise ValueError(f"{name}: unexpected ensure bridge chain")
    input_types = tuple(typ for _, typ in lowered_args)
    if tuple(lowered_returns) != tuple(
            value.type for value in candidate.outputs):
        raise ValueError(f"{name}: candidate results differ from ABI returns")
    graph = Graph(schemas, input_types)
    pending = _bridge_values(graph, assigned, records)
    for start, expected, bridge, _ in records:
        if bridge is None:
            for index, value in enumerate(expected):
                pending[id(value)] = graph.inputs[start + index]
    outputs = _clone_nodes(candidate, graph, {
        id(value): pending[id(value)] for value in candidate.inputs})
    graph.finish(tuple(outputs), lowered_returns)
    return graph


def expected_graph(tool, name, chosen, schemas, active, assigned, lowered,
                   registries, cache):
    """Return the DAG the unflagged lowering must produce for one selection."""
    if ensure_operations(assigned):
        return composition_graph(name, tool, chosen, schemas, active, assigned,
                                 lowered, registries, cache)
    graph, _ = make_graph(chosen, schemas, active)
    return graph


def selected_pattern(block, root, name):
    """Read the candidate recorded on the reduction root itself."""
    selected = []
    operation = re.compile(
        r'^\s*(?:%[^=]+\s*=\s*)?"?' + re.escape(root) + r'(?:"|\s)')
    for line in block.splitlines():
        if operation.match(line):
            selected.extend(re.findall(
                r'pto\.vmipat\.selected = "([^"]+)"', line))
    if len(selected) != 1:
        raise ValueError(
            f"{name}: expected one selected {root} candidate, got {selected}")
    return selected[0]


def require_assigned_layouts(text, label):
    for port in VMI_PORT.findall(text):
        if "#pto.vmi.layout<" not in port:
            raise ValueError(
                f"{label} left an unassigned VMI port: {port}")


def require_lowered(text, label):
    if "pto.vmi." in text:
        raise ValueError(f"{label} left logical VMI operations")
    if "unrealized_conversion_cast" in text:
        raise ValueError(f"{label} left unrealized_conversion_cast bridges")


def compare_block(name, expected, lowered, label):
    if name not in expected:
        raise ValueError(f"{label}: missing expected graph for {name}")
    if name not in lowered:
        raise ValueError(f"{label}: missing lowered function {name}")
    if expected[name] == lowered[name]:
        return
    diff = "".join(difflib.unified_diff(
        expected[name].splitlines(True), lowered[name].splitlines(True)))
    raise ValueError(
        f"{label}: {name} differs from its selected catalog graph\n{diff[:4000]}")


def graph_function(rule, name, schemas, active):
    graph, _ = make_graph(rule, schemas, active)
    return graph.mlir_function(name.removeprefix("fragment_"))


def verify_physical(tool, rules, schemas, active, failures):
    """Build and verify every generated physical fragment."""
    checked = 0
    for start in range(0, len(rules), BATCH_RULES):
        batch = rules[start:start + BATCH_RULES]
        try:
            fragments = [graph_function(rule, f"fragment_{rule.pattern}",
                                        schemas, active) for rule in batch]
            run_tool(tool, common.module(fragments), ())
            checked += len(batch)
        except (ValueError, subprocess.TimeoutExpired) as error:
            failures.add(f"physical batch {start}", error)
    return checked


def verify_selected(tool, rules, schemas, active, failures):
    """Pin each candidate ID and compare lowering with that candidate's graph."""
    checked = 0
    for start in range(0, len(rules), BATCH_RULES):
        batch = rules[start:start + BATCH_RULES]
        try:
            expected_fragments = []
            pinned = []
            for rule in batch:
                expected_fragments.append(
                    graph_function(rule, f"fragment_{rule.pattern}",
                                   schemas, active))
                pinned.append(logical_function(rule, selected=rule.pattern))
            expected = run_tool(
                tool, common.module(expected_fragments), ())
            lowered = run_tool(
                tool, common.module(pinned), ("-vmi-to-vpto",))
            require_lowered(lowered, f"selected batch {start}")
            expected_blocks = function_blocks(expected)
            lowered_blocks = function_blocks(lowered)
            for rule in batch:
                name = f"fragment_{rule.pattern}"
                try:
                    compare_block(name, expected_blocks, lowered_blocks,
                                  "selected candidate")
                    checked += 1
                except ValueError as error:
                    failures.add(rule.pattern, error)
        except (ValueError, subprocess.TimeoutExpired) as error:
            failures.add(f"selected batch {start}", error)
    return checked


def verify_concrete_rules(tool, rules, by_pattern, schemas, active, failures,
                          registries, cache, label):
    """Lower concrete signatures without pinning and compare with the selection.

    This is the exact-graph check.  It is used for every pre-assigned rule and,
    after the layout-free selection pass, for the selected candidate's concrete
    signature.  A concrete input normally selects a candidate with the same
    concrete layouts, but the expected DAG is rebuilt through the same bridge
    composition when the solver did materialize a layout conversion.
    """
    checked = 0
    for start in range(0, len(rules), BATCH_RULES):
        batch = rules[start:start + BATCH_RULES]
        try:
            source = common.module([logical_function(rule) for rule in batch])
            assigned = run_tool(
                tool, source, ("-vmi-layout-assignment",))
            require_assigned_layouts(assigned, f"{label} batch {start}")
            lowered = run_tool(tool, assigned, ("-vmi-to-vpto",))
            require_lowered(lowered, f"{label} batch {start}")
            assigned_blocks = function_blocks(assigned)
            lowered_blocks = function_blocks(lowered)
            expected_fragments = []
            for rule in batch:
                name = f"fragment_{rule.pattern}"
                selected = selected_pattern(
                    assigned_blocks[name], rule.op, name)
                chosen = by_pattern.get(selected)
                if chosen is None:
                    raise ValueError(
                        f"{name}: solver selected unknown candidate {selected}")
                if signature(chosen, True) != signature(rule, True):
                    raise ValueError(
                        f"{name}: solver selected {selected} with a different "
                        "concrete signature")
                graph = expected_graph(
                    tool, name, chosen, schemas, active, assigned_blocks[name],
                    lowered_blocks[name], registries, cache)
                expected_fragments.append(
                    graph.mlir_function(name.removeprefix("fragment_")))
            expected = run_tool(
                tool, common.module(expected_fragments), ())
            expected_blocks = function_blocks(expected)
            for rule in batch:
                name = f"fragment_{rule.pattern}"
                try:
                    compare_block(name, expected_blocks, lowered_blocks, label)
                    checked += 1
                except ValueError as error:
                    failures.add(rule.pattern, error)
        except (ValueError, subprocess.TimeoutExpired) as error:
            failures.add(f"{label} batch {start}", error)
    return checked


def verify_concrete_default(tool, rules, by_pattern, schemas, active, failures,
                            registries, cache):
    """Check every pre-assigned concrete rule through the unflagged pipeline."""
    return verify_concrete_rules(
        tool, rules, by_pattern, schemas, active, failures, registries, cache,
        "default concrete")


def unassigned_entries(rules):
    """One function per distinct layout-free logical signature."""
    entries = {}
    for rule in rules:
        text = LAYOUT_SUFFIX.sub("", logical_function(rule))
        key = text.replace(f"fragment_{rule.pattern}", "signature")
        if key not in entries:
            entries[key] = (f"fragment_{rule.pattern}", text, rule)
    return list(entries.values())


def verify_unassigned(tool, entries, by_pattern, schemas, active, failures,
                      registries, cache, public=False):
    """Check the unflagged layout-free pipeline and its selected candidate.

    Phase 1 assigns layouts and lowers the layout-free signatures without
    pinning.  The solver-selected ID must be a legal peer, and the complete
    phase-1 DAG is compared with ``ABI -> ensure bridge -> selected candidate``.
    The bridge is recovered by an independent assignment of the concrete
    ``ensure_layout`` or ``ensure_mask_layout`` signature, so a changed layout
    is verified as part of the full data flow rather than ignored.

    Phase 2 re-lowers each selected candidate's concrete signature through the
    same unflagged pipeline.  Every explicit candidate is also pinned and
    checked directly in ``verify_selected``.
    """
    normalize = ("-vmi-lower-unified-to-legacy",) if public else ()
    label = "default public" if public else "default unassigned"
    legal = []
    for start in range(0, len(entries), BATCH_SIGNATURES):
        batch = entries[start:start + BATCH_SIGNATURES]
        try:
            programs = [public_function(text) if public else text
                        for _, text, _ in batch]
            source = common.module(programs)
            assigned = run_tool(
                tool, source, normalize + ("-vmi-layout-assignment",))
            require_assigned_layouts(assigned, f"{label} batch {start}")
            lowered = run_tool(tool, assigned, ("-vmi-to-vpto",))
            require_lowered(lowered, f"{label} batch {start}")
            assigned_blocks = function_blocks(assigned)
            lowered_blocks = function_blocks(lowered)
            expected_fragments = []
            accepted = []
            for name, _, rule in batch:
                try:
                    root = public_legacy_root(rule) if public else rule.op
                    selected = selected_pattern(
                        assigned_blocks[name], root, name)
                    chosen = by_pattern.get(selected)
                    if chosen is None:
                        raise ValueError(
                            f"{name}: solver selected unknown candidate "
                            f"{selected}")
                    if public:
                        same_signature = (
                            public_identity(chosen) == public_identity(rule))
                    else:
                        same_signature = (
                            signature(chosen, False) == signature(rule, False))
                    if not same_signature:
                        raise ValueError(
                            f"{name}: solver selected {selected} outside the "
                            "original logical signature")
                    graph = expected_graph(
                        tool, name, chosen, schemas, active,
                        assigned_blocks[name], lowered_blocks[name],
                        registries, cache)
                    expected_fragments.append(
                        graph.mlir_function(name.removeprefix("fragment_")))
                    accepted.append((name, chosen))
                except ValueError as error:
                    failures.add(name, error)
            if not expected_fragments:
                continue
            expected = run_tool(
                tool, common.module(expected_fragments), ())
            expected_blocks = function_blocks(expected)
            for name, chosen in accepted:
                try:
                    compare_block(name, expected_blocks, lowered_blocks, label)
                    legal.append(chosen)
                except ValueError as error:
                    failures.add(name, error)
        except (ValueError, subprocess.TimeoutExpired) as error:
            failures.add(f"{label} batch {start}", error)
    chosen = list({rule.pattern: rule for rule in legal}.values())
    concrete = verify_concrete_rules(
        tool, chosen, by_pattern, schemas, active, failures, registries, cache,
        f"{label} selected concrete")
    if concrete == len(chosen):
        return len(legal)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool")
    parser.add_argument("--root", action="append", default=[])
    parser.add_argument("--graphs-only", action="store_true")
    parser.add_argument("--unassigned", action="store_true",
                        help="also test each logical signature without layout annotations")
    parser.add_argument("--default", action="store_true",
                        help="also check default concrete layouts and the unflagged pipeline")
    add_shard_arguments(parser)
    args = parser.parse_args()
    if args.default and (not args.unassigned or args.graphs_only):
        parser.error("--default requires --unassigned and cannot use --graphs-only")
    tool = shutil.which(args.tool)
    if tool is None:
        raise ValueError("pto-test-opt is missing")
    schemas = load_schemas(Path(tool).resolve().parents[2] / "vmipat/PTOOps.json")
    registry = Registry(LEGAL_ELEMENT_COUNTS)
    active = ContextVar("reduction_integration")
    reductions.register(registry.pattern, VReg, Mask, N, ODSOps(lambda: active.get(), schemas))
    rules = [rule for rule in registry.rules if not args.root or rule.op in args.root]
    if not rules:
        raise ValueError("root filter selected no reduction patterns")
    plan = None
    if args.shard_index is not None:
        if args.root:
            parser.error("sharding requires the complete reduction domain; --root is a subset")
        if len(registry.rules) != EXPECTED_RULES:
            raise ValueError(f"reduction domain has {len(registry.rules)} rules, "
                             f"expected {EXPECTED_RULES}")
        validate_pattern_candidates(registry.rules)
        plan, rules = resolve_shard("reductions_graphs", registry.rules, args,
                                    expected_count=len(registry.rules))
    # Distinct implementation IDs may intentionally share a matching signature.
    validate_pattern_candidates(rules)
    # Natural assignment may select a peer outside this shard.  The lookup is
    # deliberately the complete registry, while ``rules`` stays the tested
    # shard domain and the manifest keeps its full reduction partition.
    by_pattern = {rule.pattern: rule for rule in registry.rules}
    if len(by_pattern) != len(registry.rules):
        raise ValueError("reduction candidate IDs must be unique")
    failures = Failures()
    physical = 0
    selected = 0
    concrete = 0
    registries = {}
    cache = {}
    if args.unassigned and not args.graphs_only:
        registries = bridge_registries(schemas, active)
    if args.graphs_only:
        physical = verify_physical(tool, rules, schemas, active, failures)
    else:
        selected = verify_selected(tool, rules, schemas, active, failures)
        if args.default:
            concrete = verify_concrete_default(
                tool, rules, by_pattern, schemas, active, failures,
                registries, cache)
    entries = (unassigned_entries(rules)
               if args.unassigned and not args.graphs_only else [])
    internal = public = 0
    if entries:
        internal = verify_unassigned(
            tool, entries, by_pattern, schemas, active, failures,
            registries, cache)
        public = verify_unassigned(
            tool, entries, by_pattern, schemas, active, failures,
            registries, cache, public=True)
    suffix = ""
    if plan is not None:
        suffix = (f" shard={plan.shard_index}/{plan.shard_count}"
                  f" total_rules={plan.total_rules} domain_fp={plan.domain_fingerprint}")
    if args.default:
        print(f"REDUCTIONS_DEFAULT rules={len(rules)} concrete={concrete} "
              f"signatures={len(entries)}" + suffix)
    if entries:
        print(f"REDUCTIONS_PUBLIC signatures={len(entries)} normalized=pass "
              f"default={public} lowering=pass")
        print(f"REDUCTIONS_UNASSIGNED signatures={len(entries)} default={internal} "
              f"lowering=pass")
    if args.graphs_only:
        print(f"REDUCTIONS_CHECK rules={len(rules)} physical={physical} "
              f"selected=skipped concrete=skipped")
    else:
        print(f"REDUCTIONS_CHECK rules={len(rules)} physical=pass "
              f"selected={selected} concrete={concrete}")
    failures.check()
    if plan is not None:
        if args.shard_record:
            write_record(args.shard_record, plan,
                         phases=("physical", "selected", "unassigned", "default"))
        print(plan.marker(), flush=True)


if __name__ == "__main__":
    main()
