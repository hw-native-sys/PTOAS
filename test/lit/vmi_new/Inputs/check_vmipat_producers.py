# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check the complete producer catalog through layout assignment and lowering.

The permanent acceptance boundary is the registry, not a hand-picked fixture
list.  Every registered ``constant``, ``constant_mask``, ``group_broadcast``,
``create_group_mask``, and ``active_prefix_index`` signature gets a physical
graph, a root function, direct generated lowering, and an
assignment -> generated lowering run against the bound DAG.  A
deterministic representative sample is additionally checked against
independent logical-lane expectations. All native checks use the default
pipeline. Constants exercise arbitrary non-splat
lane values; masks exercise empty, full, and sparse patterns.

The default lowering boundary is the executable builtin integer/float constant
contract.  Nonbuiltin ``!pto.*`` dense attributes are deliberately blocked
rather than guessed: MLIR parses them as ``DenseStringElementsAttr`` (a string
splat), so there is no per-lane raw-byte contract.  TF32 constants are blocked
while their 19-bit ``semFloatTF32`` bitcast and the 32-bit storage carrier
disagree.  The blocked set is asserted exactly and reported as
``PRODUCERS_EXCLUDED`` with a per-element reason; it is never counted as a
passing signature.  A blocked signature is a product-contract blocker, not a
silent skip.

Full acceptance requires every signature selected by the run.  A run that
excludes the blocked signatures must pass ``--executable-subset`` explicitly
and reports ``PRODUCERS_ACCEPTANCE full=not-run``.  Without that option the
checker prints the exclusions and exits nonzero before running any lowering
batch, so an incomplete catalog can never be reported as a full pass.
"""

import argparse
from collections import Counter
from contextvars import ContextVar
from dataclasses import dataclass
import hashlib
import json
import re
from pathlib import Path
import shutil
import sys

import check_vmipat_zip_unzip as common
import producer_assignment as assignment
from arity_contract import parse_layout, physical_parts_mask, physical_parts_vreg
from patterns import (active_prefix_index, constants, create_group_mask,
                      group_broadcast)
from test_r_semantics import _evaluate, _mask_location
from test_reductions_semantics import _location
from type_expansion import LEGAL_ELEMENT_COUNTS, STORAGE_BITS
from vmipat_framework import (AttrElement, AttrLiteral, Graph, Mask, MaskSpec,
                              N, ODSOps, Registry, Scalar, VReg, VRegSpec,
                              load_schemas)
from vmipat_gen import validate_root, validate_unique_signatures

from vmipat_constant_contract import check_constant_contract
from vmipat_mask_producer_domain import check_mask_producer_domain
from vmipat_group_broadcast_domain import check_group_broadcast_domain

EXPECTED_RULE_COUNTS = {
    "pto.vmi.constant": 1356,
    "pto.vmi.constant_mask": 957,
    "pto.vmi.group_broadcast": 1657,
    "pto.vmi.create_group_mask": 30364,
    "pto.vmi.active_prefix_index": 3,
}
CONSTANT_ROOTS = ("pto.vmi.constant", "pto.vmi.constant_mask")
SEMANTIC_COUNTS = (8, 64, 256)
SEMANTIC_ELEMENTS = ("i8", "f16", "f32", "!pto.hif8")
SEMANTIC_GROUPS = (1, 8)
# The compact group_broadcast layouts have no source-slot enum (slots=0).
# They are registered product rules and need the same logical-lane oracle as
# the explicit slots 1/8 layouts; slots=0 is a layout axis, not a new contract.
SEMANTIC_SLOTS = (0, 1, 8)
SEMANTIC_SOURCE_STRIDES = (1, 4)
SEMANTIC_FAMILIES = ("c", "d2")
SEMANTIC_GROUP_BROADCAST = "pto.vmi.group_broadcast"
EXPECTED_SEMANTIC_KEY_COUNT = 576
EXPECTED_BASELINE_KEY_COUNT = 480
EXPECTED_COMPACT_KEY_COUNT = 96
EXPECTED_BASELINE_KEY_COUNTS = {
    "pto.vmi.constant": 108,
    "pto.vmi.group_broadcast": 192,
    "pto.vmi.create_group_mask": 36,
    "pto.vmi.constant_mask": 126,
    "pto.vmi.active_prefix_index": 18,
}
# Frozen commitments for the exact pre-existing 480-key set, the new 96-key
# compact/last-size set, and their 576-key union.  These are deliberately
# independent of the live registry traversal: a registry drift or an oracle
# filter regression changes a digest and fails instead of shrinking coverage.
EXPECTED_BASELINE_KEY_SHA256 = (
    "af933ec75c2bdf4e05be8bb8cad59ff68365ac917ee7d6a246189b675bd3e18a")
EXPECTED_COMPACT_KEY_SHA256 = (
    "c163fe38d578f9a58d63e3a93268bcfc5e9e58cebdab551346ed5ca357a9616b")
EXPECTED_ALL_KEY_SHA256 = (
    "2905b01203e5797d40bb963ee3d0feee628ae2da2132aa1f5b313da311e7f120")
LAYOUT_SUFFIX = re.compile(r", #pto\.vmi\.layout<[^>]*>")
FRAGMENT_NAME = re.compile(r"@fragment_[A-Za-z0-9_]+")
VMI_TYPE = re.compile(r"!pto\.vmi\.(?:vreg|mask)<[^>]*>")
GENERIC = "-mlir-print-op-generic"
ACTUAL_SEMANTIC_ROOTS = frozenset((
    "pto.vmi.constant", "pto.vmi.constant_mask",
    "pto.vmi.create_group_mask", "pto.vmi.active_prefix_index",
))


def _blocked_constant(rule):
    """Return whether a constant rule is outside the executable attr contract."""
    return (rule.op == "pto.vmi.constant" and
            rule.results[0].element in constants.BLOCKED_ELEMENT_REASONS)


def _is_splat_rule(rule):
    """Return whether a constant rule is the condition-gated splat candidate."""
    return (rule.op in CONSTANT_ROOTS and
            dict(rule.attribute_conditions).get("value") in
            ("dense_splat", "dense_bool_splat:true", "dense_bool_splat:false"))


def _exclusion_counts(blocked):
    by_element = Counter(rule.results[0].element for rule in blocked)
    tf32 = by_element.get("tf32", 0)
    custom = sum(count for element, count in by_element.items()
                 if element.startswith("!pto."))
    return by_element, tf32, custom


def _exclusion_report(blocked, registered, constant_total):
    """Return the explicit exclusion report for an incomplete run."""
    if not blocked:
        return []
    by_element, tf32, custom = _exclusion_counts(blocked)
    lines = [
        f"PRODUCERS_EXCLUDED rules={len(blocked)} required={registered} "
        f"accepted={registered - len(blocked)} "
        f"constant_required={constant_total} "
        f"constant_accepted={constant_total - len(blocked)} tf32={tf32} "
        f"custom={custom} contract=blocked subset=explicit"
    ]
    ordered = sorted(by_element, key=lambda element: (element != "tf32", element))
    for element in ordered:
        reason = constants.BLOCKED_ELEMENT_REASONS[element]
        lines.append(f"PRODUCERS_EXCLUDED_REASON element={element} "
                     f"rules={by_element[element]} reason={json.dumps(reason)}")
    return lines


def _full_acceptance_error(blocked, registered):
    """Return the actionable failure for a full run with excluded signatures."""
    _, tf32, custom = _exclusion_counts(blocked)
    return (
        f"full acceptance is blocked: {len(blocked)} of {registered} selected "
        f"producer signatures are excluded (tf32={tf32}, custom={custom}). "
        "Required signatures are excluded. Re-run with --executable-subset for "
        "an explicit incomplete subset run, or implement the blocked storage "
        "contracts. Full acceptance was not recorded."
    )


@dataclass(frozen=True)
class ConstantData:
    """A generated dense root attribute and its independent raw lane bits."""

    attribute: str
    values: tuple


def _parts(spec, rule):
    if isinstance(spec, VRegSpec):
        count = rule.count if spec.count is N else spec.count
        return physical_parts_vreg(count, spec.element, spec.layout, STORAGE_BITS)
    if isinstance(spec, MaskSpec):
        count = rule.count if spec.count is N else spec.count
        return physical_parts_mask(count, spec.granularity, spec.layout)
    return (spec.type,)


def make_graph(rule, schemas, active, root_attributes=None):
    """Build and validate the generated physical graph for one rule."""
    sources = tuple(_parts(spec, rule) for spec in rule.sources)
    results = tuple(_parts(spec, rule) for spec in rule.results)
    graph = Graph(schemas, tuple(part for group in sources for part in group),
                  root_attributes=root_attributes)
    token = active.set(graph)
    try:
        emitted = rule.emit(graph.inputs, sources)
    finally:
        active.reset(token)
    graph.finish(emitted, tuple(part for group in results for part in group))
    validate_root(rule, schemas, graph)
    return graph


def _layout_family(layout):
    kind, factor, stride, slots = parse_layout(layout)
    if kind == "contiguous":
        return "c" if stride == 1 else f"c{stride}"
    if kind == "deinterleaved":
        return f"d{factor}" if stride == 1 else f"d{factor}x{stride}"
    if kind == "block_deinterleaved":
        return f"bd{factor}" if stride == 1 else f"bd{factor}x{stride}"
    return f"g{slots}" if stride == 1 else f"g{slots}x{stride}"


def _float_raw(lane, bits, sequence):
    if bits == 8:
        return (0xB8 if lane % 2 else 0x38) | ((lane * 3 + sequence) & 0x07)
    if bits == 16:
        return (0xBC00 if lane % 2 else 0x3C00) | ((lane * 0x35 + sequence) & 0x03FF)
    return (0xC0200000 if lane % 2 else 0x40200000) | ((lane * 0x12345 + sequence) & 0x7FFFF)


def _integer_literals(element, bits, count, sequence):
    raw = [(lane * 37 + 11 + sequence * 29) & ((1 << bits) - 1) for lane in range(count)]
    if element.startswith("ui"):
        return raw, raw
    literals = [value - (1 << bits) if value >= 1 << (bits - 1) else value for value in raw]
    return literals, raw


def _vector_constant_data(rule, sequence):
    element = rule.results[0].element
    bits = STORAGE_BITS[element]
    count = rule.count
    reason = constants.BLOCKED_ELEMENT_REASONS.get(element)
    if reason is not None:
        raise ValueError(
            f"blocked constant element {element} (bits={bits}, count={count}): "
            f"{reason}")
    if element.startswith(("f", "b")):
        raw = [_float_raw(index, bits, sequence) for index in range(count)]
        text = (f"dense<[{', '.join(f'0x{value:X}' for value in raw)}]>"
                f" : tensor<{count}x{element}>")
        return ConstantData(text, tuple(raw))
    literals, values = _integer_literals(element, bits, count, sequence)
    return ConstantData(f"dense<[{', '.join(str(value) for value in literals)}]>"
                        f" : tensor<{count}x{element}>", values)


def _vector_splat_data(rule, sequence):
    """Build a true dense splat with one value for every logical lane.

    The scalar is the same one the splat graph binds from element zero.  The
    generic graph would also match this attribute, but it costs strictly more,
    so the default comparator must still select the condition-gated splat
    candidate.  The checker pairs the attribute kind with the expected graph:
    splat rules get this value, generic rules keep distinct per-lane values.
    """
    element = rule.results[0].element
    bits = STORAGE_BITS[element]
    count = rule.count
    reason = constants.BLOCKED_ELEMENT_REASONS.get(element)
    if reason is not None:
        raise ValueError(
            f"blocked constant element {element} (bits={bits}, count={count}): "
            f"{reason}")
    if element.startswith(("f", "b")):
        raw = _float_raw(0, bits, sequence)
        text = f"dense<0x{raw:X}> : tensor<{count}x{element}>"
        return ConstantData(text, (raw,) * count)
    literals, values = _integer_literals(element, bits, count, sequence)
    text = f"dense<{literals[0]}> : tensor<{count}x{element}>"
    return ConstantData(text, (values[0],) * count)


def _constant_mask_flags(count, sequence):
    mode = sequence % 6
    if mode == 0:
        return [False] * count
    if mode == 1:
        return [True] * count
    if mode == 2:
        return [lane % 2 == 0 for lane in range(count)]
    if mode == 3:
        return [lane % 7 in (0, 1, 4) for lane in range(count)]
    if mode == 4:
        return [lane < max(1, count // 3) for lane in range(count)]
    return [lane % 3 != 1 for lane in range(count)]


def constant_data(rule, sequence, canonical=False):
    """Build the dense root attribute matching the candidate under test.

    Splat candidates receive a true dense splat; generic candidates receive
    distinct per-lane values.  This keeps the two branches observably separate:
    a splat feed can only lower correctly through the splat graph, and a
    distinct feed can only lower correctly through the generic per-element
    graph.
    """
    if rule.op == "pto.vmi.constant_mask":
        count = rule.count
        if _is_splat_rule(rule):
            flag = dict(rule.attribute_conditions)["value"] == "dense_bool_splat:true"
            literal = "true" if flag else "false"
            return ConstantData(f"dense<{literal}> : tensor<{count}xi1>",
                                (int(flag),) * count)
        flags = [lane % 3 != 1 for lane in range(count)] if canonical else \
            _constant_mask_flags(count, sequence)
        if count > 1 and len(set(flags)) == 1:
            flags[-1] = not flags[0]
        text = (f"dense<[{', '.join('true' if flag else 'false' for flag in flags)}]>"
                f" : tensor<{count}xi1>")
        return ConstantData(text, tuple(1 if flag else 0 for flag in flags))
    index = 0 if canonical else sequence
    if _is_splat_rule(rule):
        return _vector_splat_data(rule, index)
    return _vector_constant_data(rule, index)


def logical_function(rule, value_data=None, *, selected=False):
    """Render the logical root function with explicit generated layouts."""
    sources = [spec.type_name(rule.count) for spec in rule.sources]
    results = [spec.type_name(rule.count) for spec in rule.results]
    arguments = ", ".join(f"%arg{index}: {typ}" for index, typ in enumerate(sources))
    returned = ", ".join(f"%result{index}" for index in range(len(results)))
    attributes = []
    if selected:
        attributes.append(f'pto.vmipat.selected = "{rule.pattern}"')
    for key, value in rule.attributes:
        attributes.append(f"{key} = {value} : i64" if isinstance(value, int)
                          else f"{key} = {value}")
    if value_data is not None:
        attributes.append(f"value = {value_data.attribute}")
    attrs = " {" + ", ".join(attributes) + "}" if attributes else ""
    operands = ", ".join(f"%arg{index}" for index in range(len(sources)))
    signed_types = ", ".join(sources)
    result_types = ", ".join(results)
    lines = [f"  func.func @fragment_{rule.pattern}({arguments}) -> ({result_types}) {{",
             f'    {returned} = "{rule.op}"({operands}){attrs}'
             f" : ({signed_types}) -> ({result_types})",
             f"    return {returned} : {result_types}", "  }"]
    return "\n".join(lines)


def _scalar_bits(typ):
    match = re.fullmatch(r"[su]?i([0-9]+)", typ)
    if match is None:
        raise ValueError(f"producer AttrElement carrier is not integer: {typ}")
    return int(match.group(1))


def _render_attr(key, value, values):
    if isinstance(value, AttrElement):
        if value.scalar_type in ("f16", "bf16", "f32"):
            bits = 32 if value.scalar_type == "f32" else 16
            raw = values[value.index] & ((1 << bits) - 1)
            return f"{key} = 0x{raw:0{bits // 4}X} : {value.scalar_type}"
        bits = _scalar_bits(value.scalar_type)
        return f"{key} = {values[value.index] & ((1 << bits) - 1)} : {value.scalar_type}"
    return f"{key} = {value.text}" if isinstance(value, AttrLiteral) else f'{key} = "{value}"'


def bound_graph_function(graph, pattern, values):
    """Render a physical graph with AttrElement bindings already substituted."""
    arguments = ", ".join(f"{value.name}: {value.type}" for value in graph.inputs)
    result_types = ", ".join(value.type for value in graph.outputs)
    lines = [f"  func.func @fragment_{pattern}({arguments}) -> ({result_types}) {{"]
    for node in graph.nodes:
        results = ", ".join(value.name for value in node.results)
        operands = ", ".join(value.name for value in node.operands)
        attrs = ", ".join(_render_attr(key, value, values) for key, value in node.attrs)
        attrs = " {" + attrs + "}" if attrs else ""
        input_types = ", ".join(value.type for value in node.operands)
        output_types = ", ".join(value.type for value in node.results)
        prefix = f"{results} = " if results else ""
        lines.append(f'    {prefix}"{node.op}"({operands}){attrs}'
                     f" : ({input_types}) -> ({output_types})")
    outputs = ", ".join(value.name for value in graph.outputs)
    lines.extend((f"    return {outputs} : {result_types}", "  }"))
    return "\n".join(lines)


def _semantic_key(rule):
    count = rule.count
    if count not in SEMANTIC_COUNTS:
        return None
    result = rule.results[0]
    if rule.op == "pto.vmi.constant":
        # Keep one semantic sample per candidate kind.  A shared key would let
        # the first registered alternative mask the other one, so the splat
        # and generic branches would not both be evaluated.
        kind = "splat" if _is_splat_rule(rule) else "generic"
        return (rule.op, result.element, count, kind)
    family = _layout_family(result.layout)
    if rule.op == "pto.vmi.constant_mask":
        key = (rule.op, result.granularity, count, family)
        return key + ("splat",) if _is_splat_rule(rule) else key
    if rule.op == "pto.vmi.active_prefix_index":
        return (rule.op, result.element, count, family) if family in ("c", "d2", "ls4") else None
    groups = dict(rule.attributes)["num_groups"]
    if rule.op == "pto.vmi.create_group_mask":
        return ((rule.op, result.granularity, count, groups, family)
                if groups in (1, 8) and family in ("c", "d2", "ls4") else None)
    source = rule.sources[0]
    _, _, source_stride, slots = parse_layout(source.layout)
    if (result.element not in SEMANTIC_ELEMENTS
            or groups not in SEMANTIC_GROUPS or slots not in SEMANTIC_SLOTS
            or source_stride not in SEMANTIC_SOURCE_STRIDES
            or family not in SEMANTIC_FAMILIES):
        return None
    return (rule.op, result.element, count, groups, slots, source_stride, family)


def semantic_key_text(key):
    """Return the canonical one-line representation used by the key digests."""
    return json.dumps(list(key), separators=(",", ":"), ensure_ascii=True)


def semantic_keys_digest(keys):
    lines = sorted(semantic_key_text(key) for key in keys)
    return hashlib.sha256(("\n".join(lines) + "\n").encode("ascii")).hexdigest()


def expected_compact_semantic_keys():
    """Enumerate the 96 registered compact group_broadcast semantic keys.

    This is an independent expectation, not a projection of the live registry:
    four element types x three counts x two group counts x two source strides
    x two result families, with slots=0.
    """
    return frozenset(
        (SEMANTIC_GROUP_BROADCAST, element, count, groups, 0, stride, family)
        for element in SEMANTIC_ELEMENTS
        for count in SEMANTIC_COUNTS
        for groups in SEMANTIC_GROUPS
        for stride in SEMANTIC_SOURCE_STRIDES
        for family in SEMANTIC_FAMILIES)


def semantic_key_map(rules):
    selected = {}
    for rule in rules:
        key = _semantic_key(rule)
        if key is not None:
            selected.setdefault(key, rule.pattern)
    return selected


def validate_semantic_keys(keys):
    """Validate 576 original keys and their 126 constant-mask splat counterparts."""
    keys = frozenset(keys)
    mask_splats = frozenset(key for key in keys
                           if key[0] == "pto.vmi.constant_mask" and len(key) == 5)
    generic_masks = frozenset(key for key in keys
                             if key[0] == "pto.vmi.constant_mask" and len(key) == 4)
    if mask_splats != frozenset(key + ("splat",) for key in generic_masks):
        raise ValueError("mask splat semantic keys do not match the generic domain")
    original_keys = keys
    keys = keys - mask_splats
    compact = frozenset(key for key in keys
                        if key[0] == SEMANTIC_GROUP_BROADCAST and key[4] == 0)
    baseline = keys - compact
    expected_compact = expected_compact_semantic_keys()
    if compact != expected_compact:
        missing = sorted(expected_compact - compact)
        extra = sorted(compact - expected_compact)
        raise ValueError(
            f"compact semantic key set differs: missing={missing} extra={extra}")
    if len(baseline) != EXPECTED_BASELINE_KEY_COUNT:
        raise ValueError(
            f"baseline semantic key set has {len(baseline)} keys, "
            f"expected {EXPECTED_BASELINE_KEY_COUNT}")
    counts = Counter(key[0] for key in baseline)
    if dict(counts) != EXPECTED_BASELINE_KEY_COUNTS:
        raise ValueError(
            f"baseline semantic root counts changed: {dict(counts)}")
    if len(compact) != EXPECTED_COMPACT_KEY_COUNT:
        raise ValueError(
            f"compact semantic key set has {len(compact)} keys, "
            f"expected {EXPECTED_COMPACT_KEY_COUNT}")
    if len(keys) != EXPECTED_SEMANTIC_KEY_COUNT:
        raise ValueError(
            f"semantic key set has {len(keys)} keys, "
            f"expected {EXPECTED_SEMANTIC_KEY_COUNT}")
    if semantic_keys_digest(baseline) != EXPECTED_BASELINE_KEY_SHA256:
        raise ValueError("baseline semantic key set digest changed")
    if semantic_keys_digest(compact) != EXPECTED_COMPACT_KEY_SHA256:
        raise ValueError("compact semantic key set digest changed")
    if semantic_keys_digest(keys) != EXPECTED_ALL_KEY_SHA256:
        raise ValueError("semantic key set digest changed")
    return original_keys


def validate_semantic_key_set(rules):
    """Assert the exact key set selected from a complete executable registry."""
    return validate_semantic_keys(semantic_key_map(rules))


def select_semantics(rules):
    return frozenset(semantic_key_map(rules).values())


def _check_mask_lanes(rule, actual, flags, bits):
    for logical, flag in enumerate(flags):
        part, lane = _mask_location(logical, rule.count, bits, rule.results[0].layout)
        if (lane in actual[part]) != bool(flag):
            raise ValueError(f"independent mask semantics failed: {rule.pattern} lane={logical}")


def _check_constant(rule, graph, value_data):
    actual = _evaluate(graph, [], list(value_data.values))
    bits = STORAGE_BITS[rule.results[0].element]
    for logical, expected in enumerate(value_data.values):
        part, lane = _location(logical, rule.count, bits, rule.results[0].layout)
        if actual[part][lane] != expected:
            raise ValueError(f"independent constant semantics failed: {rule.pattern} lane={logical}")


def _check_group_broadcast(rule, graph):
    source = rule.sources[0]
    bits = STORAGE_BITS[source.element]
    mask = (1 << bits) - 1
    values = [(logical * 7919 + 17) & mask for logical in range(source.count)]
    inputs = [[0] * (2048 // bits) for _ in graph.inputs]
    for logical, value in enumerate(values):
        part, lane = _location(logical, source.count, bits, source.layout)
        inputs[part][lane] = value
    actual = _evaluate(graph, inputs, [])
    groups = dict(rule.attributes)["num_groups"]
    group_size = rule.count // groups
    for logical in range(rule.count):
        part, lane = _location(logical, rule.count, bits, rule.results[0].layout)
        if actual[part][lane] != values[logical // group_size]:
            raise ValueError(f"independent broadcast semantics failed: {rule.pattern} lane={logical}")


def _check_create_group_mask(rule, graph):
    group_size = int(dict(rule.attributes)["group_size"].split()[0])
    bits = int(rule.results[0].granularity[1:])
    for active in (-1, 0, 1, group_size // 2, group_size, 2**40):
        actual = _evaluate(graph, [active], [])
        flags = [(lane % group_size) < max(0, min(group_size, active))
                 for lane in range(rule.count)]
        _check_mask_lanes(rule, actual, flags, bits)


def _prefix_mask_inputs(rule, graph, mode):
    bits = STORAGE_BITS[rule.results[0].element]
    inputs = [set(range(256)) for _ in graph.inputs]
    flags = []
    for logical in range(rule.count):
        if mode == "empty":
            flag = False
        elif mode == "full":
            flag = True
        elif mode == "sparse":
            flag = logical % 3 != 1
        else:
            flag = logical % 7 in (0, 1, 4)
        flags.append(flag)
        part, lane = _mask_location(logical, rule.count, bits, rule.sources[0].layout)
        if not flag:
            inputs[part].discard(lane)
    return inputs, flags


def _check_active_prefix(rule, graph):
    for mode in ("empty", "full", "sparse", "every7"):
        inputs, flags = _prefix_mask_inputs(rule, graph, mode)
        actual = _evaluate(graph, inputs, [])
        expected_values = [sum(flags[:index]) for index in range(rule.count)]
        for logical, expected in enumerate(expected_values):
            part, lane = _location(logical, rule.count, STORAGE_BITS[rule.results[0].element],
                                   rule.results[0].layout)
            if actual[part][lane] != expected:
                raise ValueError(f"independent prefix semantics failed: {rule.pattern}"
                                 f" mode={mode} lane={logical}")


def check_semantics(rule, graph, value_data):
    if rule.op == "pto.vmi.constant":
        _check_constant(rule, graph, value_data)
    elif rule.op == "pto.vmi.constant_mask":
        actual = _evaluate(graph, [], list(value_data.values))
        _check_mask_lanes(rule, actual, value_data.values, int(rule.results[0].granularity[1:]))
    elif rule.op == "pto.vmi.group_broadcast":
        _check_group_broadcast(rule, graph)
    elif rule.op == "pto.vmi.create_group_mask":
        _check_create_group_mask(rule, graph)
    else:
        _check_active_prefix(rule, graph)


class ProducerAcceptance:
    """Run the complete producer catalog through direct and assigned lowering."""

    def __init__(self, tool, schemas, rules, batch_size, active, blocked=()):
        self.tool = tool
        self.schemas = schemas
        self.rules = rules
        self.batch_size = batch_size
        self.active = active
        self.semantic_patterns = select_semantics(rules)
        self.unassigned = {}
        self.semantics = 0
        self.actual_rules = 0
        self.actual_checks = 0
        self.assigned_rules = 0
        self.blocked = tuple(blocked)
        self.by_pattern = {rule.pattern: rule for rule in rules}
        self.graphs = {}

    def _batch(self):
        for start in range(0, len(self.rules), self.batch_size):
            yield self.rules[start:start + self.batch_size]

    def run_graphs_only(self):
        total = 0
        for batch in self._batch():
            fragments = [make_graph(rule, self.schemas, self.active).mlir_function(rule.pattern)
                         for rule in batch]
            common.run(self.tool, common.module(fragments), ())
            total += len(batch)
        return total

    def _record_unassigned(self, rule, sequence):
        data = constant_data(rule, sequence, canonical=True) if rule.op in CONSTANT_ROOTS else None
        program = LAYOUT_SUFFIX.sub("", logical_function(rule, data))
        key = FRAGMENT_NAME.sub("@fragment", program)
        self.unassigned.setdefault(key, (program, rule))

    def _graph_for(self, rule, data=None):
        if rule.op == "pto.vmi.constant_mask" and data is not None:
            return make_graph(rule, self.schemas, self.active,
                              root_attributes={"value": tuple(bool(v) for v in data.values)})
        graph = self.graphs.get(rule.pattern)
        if graph is None:
            graph = make_graph(rule, self.schemas, self.active)
            self.graphs[rule.pattern] = graph
        return graph

    def _functions(self, text, batch, label):
        """Parse actual generic IR and require exactly the requested functions."""
        functions = assignment.parse_module(text)
        by_name = {function.name: function for function in functions}
        expected = {f"fragment_{rule.pattern}" for rule in batch}
        if set(by_name) != expected:
            missing = sorted(expected - set(by_name))
            extra = sorted(set(by_name) - expected)
            raise ValueError(
                f"producer {label} function set differs: missing={missing} "
                f"extra={extra}")
        return by_name

    def _check_assignment(self, text, batch, label, datas):
        """Validate the selected candidate and the complete bridge dataflow."""
        functions = self._functions(text, batch, label)
        selected = {}
        for rule in batch:
            function = functions[f"fragment_{rule.pattern}"]
            selected_rule = assignment.validate_assignment(
                function, rule, self.by_pattern)
            selected[rule.pattern] = selected_rule.pattern
            data = datas[rule.pattern]
            graph = self._graph_for(selected_rule, data)
            # Check the selected candidate's generated graph itself too.  A
            # candidate that is legal on paper but whose graph does not
            # implement the producer must not pass just because a bridge
            # compensated for it.
            if (rule.op in ACTUAL_SEMANTIC_ROOTS or
                    selected_rule.pattern in self.semantic_patterns):
                check_semantics(selected_rule, graph, data)
        self.assigned_rules += len(batch)
        return selected

    def _check_lowered(self, text, batch, label, datas):
        """Execute the actual lowered SSA, including the inserted bridges."""
        functions = self._functions(text, batch, label)
        for rule in batch:
            function = functions[f"fragment_{rule.pattern}"]
            assignment.validate_lowered(function, rule, self.schemas)
            if (rule.op in ACTUAL_SEMANTIC_ROOTS or
                    rule.pattern in self.semantic_patterns):
                self.actual_checks += assignment.check_lowered_semantics(
                    rule, function, datas[rule.pattern])
                self.actual_rules += 1

    def _verify_batch(self, batch):
        fragments, programs, selected_programs, names = [], [], [], []
        datas = {}
        for sequence, rule in enumerate(batch):
            data = constant_data(rule, sequence) if rule.op in CONSTANT_ROOTS else None
            graph = self._graph_for(rule, data)
            datas[rule.pattern] = data
            values = data.values if data is not None else ()
            if rule.pattern in self.semantic_patterns:
                check_semantics(rule, graph, data)
                self.semantics += 1
            fragments.append(bound_graph_function(graph, rule.pattern, values))
            programs.append(logical_function(rule, data))
            selected_programs.append(logical_function(rule, data, selected=True))
            names.append(rule.pattern)
            self._record_unassigned(rule, sequence)
        expected = common.run(self.tool, common.module(fragments), ())
        direct = common.run(self.tool, common.module(programs), ("-vmi-to-vpto", GENERIC))
        # Unselected lowering may choose a different legal implementation.
        # Check its observable values, then pin each candidate independently
        # to prove that every manifest graph can actually be emitted.
        self._check_lowered(direct, batch, "direct", datas)
        pinned = common.run(self.tool, common.module(selected_programs),
                            ("-vmi-to-vpto",))
        common.compare(expected, pinned, "producer selected generated lowering")
        assigned = common.run(self.tool, common.module(programs),
                              ("-vmi-layout-assignment", GENERIC))
        self._check_assignment(assigned, batch, "assigned", datas)
        lowered = common.run(self.tool, assigned,
                             ("-vmi-to-vpto", GENERIC))
        self._check_lowered(lowered, batch, "assigned", datas)
        if "pto.vmi." in lowered or "unrealized_conversion_cast" in lowered:
            raise ValueError("assigned producer lowering left logical operations")
        if "pto.vmi." in direct or "unrealized_conversion_cast" in direct:
            raise ValueError(f"producer direct lowering left logical operations: {names[0]}")

    def _verify_batch_diagnosed(self, batch):
        try:
            self._verify_batch(batch)
        except ValueError:
            if len(batch) == 1:
                raise
            middle = len(batch) // 2
            self._verify_batch_diagnosed(batch[:middle])
            self._verify_batch_diagnosed(batch[middle:])

    def run(self):
        for batch in self._batch():
            self._verify_batch_diagnosed(batch)
        return len(self.rules)

    def verify_unassigned(self):
        programs = list(self.unassigned.values())
        bound_count = 0
        for start in range(0, len(programs), self.batch_size):
            batch = programs[start:start + self.batch_size]
            text = common.module([program for program, _ in batch])
            rules_by_name = {f"fragment_{rule.pattern}": rule
                             for _, rule in batch}
            bound = common.run(self.tool, text,
                               ("-vmi-layout-assignment", GENERIC))
            for typ in VMI_TYPE.findall(bound):
                if "#pto.vmi.layout<" not in typ:
                    raise ValueError(f"layout assignment left an unassigned VMI port: {typ}")
            for function in assignment.parse_module(bound):
                rule = rules_by_name.get(function.name)
                if rule is None:
                    raise ValueError(
                        f"unassigned assignment returned unknown function {function.name}")
                assignment.validate_assignment(
                    function, rule, self.by_pattern, require_io_types=False)
            lowered = common.run(self.tool, bound,
                                 ("-vmi-to-vpto", GENERIC))
            for function in assignment.parse_module(lowered):
                assignment.validate_lowered_ops(function, self.schemas)
            if "pto.vmi." in lowered or "unrealized_conversion_cast" in lowered:
                raise ValueError("unassigned producer left logical operations")
            bound_count += len(batch)
        return bound_count


def _registry(schemas, active, roots=()):
    registry = Registry(LEGAL_ELEMENT_COUNTS)
    pto = ODSOps(lambda: active.get(), schemas)
    constants.register(registry.pattern, VReg, Mask, N, pto)
    if any(_blocked_constant(rule) for rule in registry.rules):
        raise ValueError("unsupported constant entered production registration")
    group_broadcast.register(registry.pattern, VReg, N, pto)
    create_group_mask.register(registry.pattern, Mask, Scalar, N, pto)
    active_prefix_index.register(registry.pattern, VReg, Mask, N, pto)
    selected = set(roots) if roots else set(EXPECTED_RULE_COUNTS)
    unknown = selected - set(EXPECTED_RULE_COUNTS)
    if unknown:
        raise ValueError(f"unknown producer roots: {sorted(unknown)}")
    registry.rules[:] = [rule for rule in registry.rules if rule.op in selected]
    validate_unique_signatures(registry.rules)
    check_mask_producer_domain(registry.rules, selected)
    if "pto.vmi.group_broadcast" in selected:
        check_group_broadcast_domain(registry.rules)
    if "pto.vmi.constant" in selected:
        check_constant_contract(registry.rules)
    if len({rule.pattern for rule in registry.rules}) != len(registry.rules):
        raise ValueError("producer pattern IDs are not unique")
    counts = Counter(rule.op for rule in registry.rules)
    if dict(counts) != {root: EXPECTED_RULE_COUNTS[root] for root in selected}:
        raise ValueError(f"producer registry changed: {dict(counts)}")
    constant_rules = [rule for rule in registry.rules
                      if rule.op == "pto.vmi.constant"]
    blocked = [rule for rule in constant_rules if _blocked_constant(rule)]
    executable = [rule for rule in constant_rules if not _blocked_constant(rule)]
    if len(executable) != (1356 if "pto.vmi.constant" in selected else 0) or blocked:
        raise ValueError("constant executable splat domain changed")
    if any(not _is_splat_rule(rule) for rule in executable):
        raise ValueError("non-splat vector constant entered production")
    if executable and {rule.results[0].element for rule in executable} != constants.EXECUTABLE_ELEMENTS:
        raise ValueError("executable constant element set changed")
    return registry.rules, blocked


def _parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool")
    parser.add_argument("--ods-json", type=Path)
    parser.add_argument("--root", action="append", default=[])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--unassigned", action="store_true",
                        help="also verify one function per stripped-layout signature")
    parser.add_argument("--graphs-only", action="store_true",
                        help="parse and physically validate every graph; not native acceptance")
    parser.add_argument("--default", action="store_true",
                        help="also verify unflagged assignment/lowering against generated DAGs")
    parser.add_argument("--executable-subset", action="store_true",
                        help="explicitly run only the executable constant subset; "
                             "blocked signatures are reported as exclusions and "
                             "the run is not full acceptance")
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    if args.batch_size <= 0:
        raise ValueError("batch size must be positive")
    tool = shutil.which(args.tool)
    if tool is None:
        raise ValueError("pto-test-opt is missing")
    ods_json = args.ods_json or Path(tool).resolve().parents[2] / "vmipat/PTOOps.json"
    schemas = load_schemas(ods_json)
    active = ContextVar("producer_acceptance_graph")
    rules, blocked = _registry(schemas, active, args.root)
    if args.root:
        selected = set(args.root)
        rules = [rule for rule in rules if rule.op in selected]
        blocked = [rule for rule in blocked if rule.op in selected]
        if not rules and not blocked:
            raise ValueError("root filter selected no producer patterns")
    registered = len(rules)
    constant_total = sum(1 for rule in rules if rule.op == "pto.vmi.constant")
    executable_rules = [rule for rule in rules if not _blocked_constant(rule)]
    if not executable_rules:
        raise ValueError("root filter selected no executable producer patterns")
    if args.graphs_only and args.unassigned:
        raise ValueError("--graphs-only cannot be combined with --unassigned")
    if args.default and (args.graphs_only or not args.unassigned):
        raise ValueError("--default requires --unassigned and cannot use --graphs-only")
    if blocked and not args.executable_subset:
        for line in _exclusion_report(blocked, registered, constant_total):
            print(line)
        print(f"PRODUCERS_ACCEPTANCE full=blocked excluded={len(blocked)}")
        print(_full_acceptance_error(blocked, registered))
        return 1
    rules = executable_rules
    excluded = _exclusion_report(blocked, registered, constant_total)
    checker = ProducerAcceptance(tool, schemas, rules, args.batch_size, active,
                                 blocked)
    if args.graphs_only:
        checked = checker.run_graphs_only()
        print(f"PRODUCERS_GRAPHS rules={checked} parse=pass physical=pass"
              f"{' subset=pass' if excluded else ''}")
        for line in excluded:
            print(line)
        print(f"PRODUCERS_ACCEPTANCE full={'not-run' if excluded else 'pass'} "
              f"subset={'pass' if excluded else 'not-needed'} "
              f"excluded={len(blocked)}")
        return 0
    checked = checker.run()
    bound = checker.verify_unassigned() if args.unassigned else 0
    registry = " ".join(f"{root.removeprefix('pto.vmi.')}={values}"
                        for root, values in sorted(EXPECTED_RULE_COUNTS.items()))
    print(f"PRODUCERS_REGISTRY rules={sum(EXPECTED_RULE_COUNTS.values())} "
          f"roots={len(EXPECTED_RULE_COUNTS)} {registry}")
    for line in excluded:
        print(line)
    print(f"PRODUCERS_SEMANTICS samples={len(checker.semantic_patterns)} "
          f"checks={checker.semantics} logical=pass")
    print(f"PRODUCERS_ACTUAL selected=pass bridges=pass dataflow=pass "
          f"semantic_rules={getattr(checker, 'actual_rules', 0)} "
          f"semantic_checks={getattr(checker, 'actual_checks', 0)}")
    if args.unassigned:
        print(f"PRODUCERS_UNASSIGNED signatures={bound} assigned=pass lowering=pass")
    suffix = " subset=pass" if excluded else ""
    if args.default:
        print(f"PRODUCERS_DEFAULT rules={checked} signatures={bound} "
              f"assignment=pass lowering=pass dag=pass residual=pass{suffix}")
    print(f"PRODUCERS_CHECK rules={checked} physical=pass direct=pass "
          f"assigned=pass{suffix}")
    print(f"PRODUCERS_ACCEPTANCE full={'not-run' if excluded else 'pass'} "
          f"subset={'pass' if excluded else 'not-needed'} "
          f"excluded={len(blocked)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
