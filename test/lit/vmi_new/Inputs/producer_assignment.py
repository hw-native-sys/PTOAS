# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Strict generic-MLIR acceptance helpers for the producer checker.

The layout solver is allowed to choose any registered candidate that implements
the original producer signature, not just the candidate whose layout happened
to be written in the fixture.  This module therefore parses the *actual*
generic assignment and lowering output and validates:

* every function is a single root producer plus explicit
  ``ensure_layout``/``ensure_mask_layout`` bridges;
* the selected pattern exists, belongs to the same root, has the same logical
  signature, and the root operand/result types are exactly that candidate's
  physical expansion;
* every bridge is a layout-only, single-input/single-result conversion of the
  same carrier kind and element/granularity;
* dataflow is exactly argument -> bridges -> root -> bridges -> return, with no
  unknown nodes, unused nodes, swapped results, or missing root operands;
* the lowered function's argument/result types are the original logical
  signature's physical expansion and every lowered node is a known PTO op;
* the actual lowered SSA is executed against an independent logical-lane
  oracle, with poisoned padding lanes.

Unknown operations, unknown selected IDs, malformed functions, and unsupported
lowered operations raise ``ValueError``.  There is no permissive fallback.
"""

from dataclasses import dataclass
import re
import struct
from types import SimpleNamespace as NS

from arity_contract import physical_parts_mask, physical_parts_vreg
from test_r_semantics import _evaluate, _mask_location
from test_reductions_semantics import (
    _bits as _oracle_bits, _deinterleave_lanes, _location,
    _mask_bytes, _mask_lanes, _pack_lanes,
)
from type_expansion import LEGAL_ELEMENT_COUNTS, STORAGE_BITS
from vmipat_framework import (
    AttrLiteral, Mask, MaskSpec, N, Registry, Scalar, ScalarSpec, VReg, VRegSpec,
)


BRIDGE_OPS = frozenset(("pto.vmi.ensure_layout", "pto.vmi.ensure_mask_layout"))
CONSTANT_ROOTS = frozenset(("pto.vmi.constant", "pto.vmi.constant_mask"))
VMI_VREG = re.compile(
    r"!pto\.vmi\.vreg<(\d+)x([^,>]+),\s*#pto\.vmi\.layout<(.+)>>")
VMI_MASK = re.compile(
    r"!pto\.vmi\.mask<(\d+)x(b[0-9]+),\s*#pto\.vmi\.layout<(.+)>>")
VREG_PART = re.compile(r"!pto\.vreg<(\d+)x([^>]+)>")
MASK_PART = re.compile(r"!pto\.mask<(b[0-9]+)>")
PORT_NAME = re.compile(r"%([A-Za-z0-9_]+)(?::(\d+))?")
PAIR = {"(": ")", "[": "]", "{": "}", "<": ">"}


@dataclass(frozen=True)
class Value:
    name: str
    type: str


@dataclass(frozen=True)
class Node:
    op: str
    operands: tuple
    results: tuple
    attrs: tuple
    line: int

    def attrs_dict(self):
        return dict(self.attrs)


@dataclass(frozen=True)
class Function:
    name: str
    arguments: tuple
    nodes: tuple
    results: tuple

    def op_node(self, op):
        return [node for node in self.nodes if node.op == op]


def _matching(text, start):
    """Return the index of the bracket matching ``text[start]``."""
    if start >= len(text) or text[start] not in PAIR:
        raise ValueError(f"expected a bracketed construct at {text!r}")
    stack = []
    quoted = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
            continue
        if char == '"':
            quoted = True
        elif char == ">" and index > start and text[index - 1] == "-":
            # ``->`` is an arrow, not a closing angle bracket.
            continue
        elif char in PAIR:
            stack.append(char)
        elif char in PAIR.values():
            if not stack or PAIR[stack.pop()] != char:
                raise ValueError(f"unbalanced bracket in {text!r}")
            if not stack:
                return index
    raise ValueError(f"unterminated bracket in {text!r}")


def _split_top(text, separator=","):
    """Split on a separator outside quotes and bracket pairs."""
    pieces = []
    begin = 0
    stack = []
    quoted = False
    escaped = False
    for index, char in enumerate(text):
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
            continue
        if char == '"':
            quoted = True
        elif char == ">" and index > 0 and text[index - 1] == "-":
            continue
        elif char in PAIR:
            stack.append(char)
        elif char in PAIR.values():
            if not stack or PAIR[stack.pop()] != char:
                raise ValueError(f"unbalanced bracket in {text!r}")
        elif char == separator and not stack:
            pieces.append(text[begin:index].strip())
            begin = index + 1
    if quoted or stack:
        raise ValueError(f"unterminated construct in {text!r}")
    tail = text[begin:].strip()
    if tail:
        pieces.append(tail)
    return pieces


def _scan_type_list(text):
    text = text.strip()
    if not text.startswith("(") or _matching(text, 0) != len(text) - 1:
        raise ValueError(f"expected a parenthesized type list: {text!r}")
    inner = text[1:-1].strip()
    return tuple(_split_top(inner)) if inner else ()


def _parse_attr_text(text):
    """Parse ``key = value`` pairs at top level; values stay textual."""
    attrs = {}
    for item in _split_top(text):
        match = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_.]*)\s*=\s*(.+)", item, re.S)
        if match is None:
            raise ValueError(f"malformed attribute binding: {item!r}")
        key, value = match.groups()
        if key in attrs:
            raise ValueError(f"duplicate attribute {key}")
        attrs[key] = value.strip()
    return tuple(sorted(attrs.items()))


def _consume_attrs(text, index):
    """Consume an optional ``<{...}>`` or ``{...}`` attribute dictionary."""
    while index < len(text) and text[index].isspace():
        index += 1
    if index >= len(text):
        return {}, index
    if text.startswith("<{", index):
        end = _matching(text, index)
        return dict(_parse_attr_text(text[index + 2:end - 1])), end + 1
    if text[index] == "{":
        end = _matching(text, index)
        return dict(_parse_attr_text(text[index + 1:end])), end + 1
    return {}, index


def _result_names(lhs):
    names = []
    for item in _split_top(lhs):
        match = PORT_NAME.fullmatch(item)
        if match is None:
            raise ValueError(f"malformed SSA result list: {lhs!r}")
        name, count = match.groups()
        if count is None:
            names.append(f"%{name}")
        else:
            amount = int(count)
            if amount <= 0:
                raise ValueError(f"empty multi-result group: {item!r}")
            names.extend(f"%{name}#{index}" for index in range(amount))
    return names


def _parse_op(line, number):
    results = []
    rest = line
    if line.startswith("%") and " = " in line:
        lhs, rest = line.split(" = ", 1)
        results = _result_names(lhs.strip())
    match = re.match(r'"([A-Za-z_][A-Za-z0-9_.]*)"\(', rest)
    if match is None:
        raise ValueError(f"line {number}: expected a generic operation: {line!r}")
    op = match.group(1)
    open_index = match.end() - 1
    close_index = _matching(rest, open_index)
    operand_text = rest[open_index + 1:close_index]
    operand_names = _split_top(operand_text) if operand_text.strip() else []
    attrs = {}
    index = close_index + 1
    while True:
        more, new_index = _consume_attrs(rest, index)
        if new_index == index:
            break
        for key, value in more.items():
            if key in attrs:
                raise ValueError(f"line {number}: duplicate attribute {key}")
            attrs[key] = value
        index = new_index
    attrs = tuple(sorted(attrs.items()))
    tail = rest[index:].strip()
    if not tail.startswith(":") or "->" not in tail:
        raise ValueError(f"line {number}: malformed operation type: {tail!r}")
    input_text, output_text = tail[1:].split("->", 1)
    input_text = input_text.strip()
    output_text = output_text.strip()
    input_types = (_scan_type_list(input_text) if input_text.startswith("(")
                   else (input_text,))
    output_types = (_scan_type_list(output_text) if output_text.startswith("(")
                    else (output_text,))
    if len(output_types) != len(results):
        raise ValueError(
            f"line {number}: {len(results)} SSA results but {len(output_types)} "
            f"result types for {op}")
    return op, results, operand_names, attrs, input_types, output_types, number


def parse_module(text):
    """Parse the generic block/op form emitted by ``-mlir-print-op-generic``."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines or lines[0] != '"builtin.module"() ({':
        raise ValueError("expected a generic builtin.module")
    functions = []
    index = 1
    while index < len(lines):
        if lines[index] == "}) : () -> ()":
            index += 1
            break
        header = lines[index]
        if not header.startswith('"func.func"()'):
            raise ValueError(f"unexpected module line: {header!r}")
        sym = re.search(r'sym_name = "([A-Za-z_][A-Za-z0-9_]*)"', header)
        if sym is None:
            raise ValueError("func.func is missing sym_name")
        header_attrs, offset = _consume_attrs(header, len('"func.func"()'))
        if "function_type" not in header_attrs:
            raise ValueError("func.func is missing function_type")
        function_type = header_attrs["function_type"]
        if "->" not in function_type:
            raise ValueError(f"malformed function_type: {function_type!r}")
        input_text, result_text = function_type.split("->", 1)
        input_text = input_text.strip()
        result_text = result_text.strip()
        if not input_text.startswith("("):
            raise ValueError(f"malformed function_type: {function_type!r}")
        input_types = _scan_type_list(input_text)
        result_types = (_scan_type_list(result_text) if result_text.startswith("(")
                        else (result_text,))
        index += 1
        block = re.fullmatch(r"\^bb0\((.*)\):", lines[index])
        if block is None:
            # Generic MLIR omits the entry-block label when it has no
            # arguments; the first operation follows the function header.
            arguments = []
        else:
            argument_parts = _split_top(block.group(1)) if block.group(1).strip() else []
            arguments = []
            for part in argument_parts:
                match = re.fullmatch(r"(%[A-Za-z_][A-Za-z0-9_]*)\s*:\s*(.+)", part)
                if match is None:
                    raise ValueError(f"malformed block argument: {part!r}")
                arguments.append(Value(match.group(1), match.group(2).strip()))
            index += 1
        if tuple(value.type for value in arguments) != input_types:
            raise ValueError(f"block arguments disagree with function_type in @{sym.group(1)}")
        nodes = []
        defined = {value.name: value for value in arguments}
        terms = []
        while index < len(lines):
            if lines[index] == "}) : () -> ()":
                break
            op, result_names, operand_names, attrs, input_types, output_types, number = \
                _parse_op(lines[index], index + 1)
            operands = []
            for name in operand_names:
                if name not in defined:
                    raise ValueError(f"line {number}: use before definition of {name}")
                operands.append(defined[name])
            if tuple(value.type for value in operands) != input_types:
                raise ValueError(
                    f"line {number}: {op} operand types disagree with its type signature")
            if op == "func.return":
                if output_types:
                    raise ValueError(f"line {number}: func.return has result types")
                terms.append((number, tuple(operands)))
            else:
                results = tuple(Value(name, output_types[position])
                                for position, name in enumerate(result_names))
                for value in results:
                    if value.name in defined:
                        raise ValueError(f"line {number}: duplicate definition {value.name}")
                    defined[value.name] = value
                nodes.append(Node(op, tuple(operands), results, attrs, number))
            index += 1
        if index >= len(lines) or lines[index] != "}) : () -> ()":
            raise ValueError(f"unterminated function @{sym.group(1)}")
        index += 1
        if len(terms) != 1:
            raise ValueError(f"@{sym.group(1)} must have exactly one func.return")
        return_number, returned = terms[0]
        if nodes and return_number <= nodes[-1].line:
            raise ValueError(f"@{sym.group(1)} return is not last")
        if tuple(value.type for value in returned) != result_types:
            raise ValueError(f"return types disagree with function_type in @{sym.group(1)}")
        functions.append(Function(sym.group(1), tuple(arguments), tuple(nodes), returned))
    if index != len(lines):
        raise ValueError("trailing module content")
    names = [function.name for function in functions]
    if len(names) != len(set(names)):
        raise ValueError("duplicate function name")
    return functions


def _part_types(spec, count):
    if isinstance(spec, ScalarSpec):
        return (spec.type,)
    lanes = count if spec.count is N else spec.count
    if isinstance(spec, VRegSpec):
        return physical_parts_vreg(lanes, spec.element, spec.layout, STORAGE_BITS)
    if isinstance(spec, MaskSpec):
        return physical_parts_mask(lanes, spec.granularity, spec.layout)
    raise TypeError(f"unsupported producer port: {spec!r}")


def _port_signature(spec, count):
    if isinstance(spec, ScalarSpec):
        return ("scalar", spec.type)
    lanes = count if spec.count is N else spec.count
    if isinstance(spec, VRegSpec):
        return ("vreg", lanes, spec.element)
    if isinstance(spec, MaskSpec):
        return ("mask", lanes, spec.granularity)
    raise TypeError(f"unsupported producer port: {spec!r}")


def logical_signature(rule):
    """Layout-independent identity of a producer candidate."""
    return (rule.op,
            tuple(_port_signature(spec, rule.count) for spec in rule.sources),
            tuple(_port_signature(spec, rule.count) for spec in rule.results),
            tuple(sorted((key, str(value)) for key, value in rule.attributes)))


def _attr_int(attrs, key):
    text = attrs.get(key)
    if text is None:
        return None
    if isinstance(text, int):
        return text
    match = re.match(r"\s*(-?[0-9]+)", text)
    if match is None:
        raise ValueError(f"attribute {key} is not an integer: {text!r}")
    return int(match.group(1))


def _dense_is_splat(text):
    """Match MLIR ``DenseElementsAttr::isSplat()`` for the textual payload.

    A one-element dense array is a splat even when the fixture renders the
    payload in bracket form: every element is equal to itself.  Arrays with
    distinct elements stay non-splat.  The generator's true-splat form
    (``dense<scalar>``) is always a splat.
    """
    match = re.match(r"dense<(.*)>\s*:\s*tensor<", text, re.S)
    if match is None:
        return False
    payload = match.group(1).strip()
    if not payload.startswith("["):
        return True
    if not payload.endswith("]"):
        return False
    elements = [item.strip() for item in _split_top(payload[1:-1])]
    return bool(elements) and all(item == elements[0] for item in elements)


def _condition_matches(rule, attrs):
    for name, condition in rule.attribute_conditions:
        if name not in attrs:
            return False
        if condition == "dense_splat":
            if not _dense_is_splat(attrs[name]):
                return False
        elif condition == "dense_non_splat":
            if not attrs[name].startswith("dense<") or _dense_is_splat(attrs[name]):
                return False
        elif condition in ("dense_bool_splat:true", "dense_bool_splat:false"):
            if not _dense_is_splat(attrs[name]):
                return False
            match = re.fullmatch(r"dense<\[?(true|false)(?:,\s*(?:true|false))*\]?>\s*:\s*tensor<\d+xi1>",
                                 attrs[name])
            if match is None or match.group(1) != condition.split(":")[1]:
                return False
        else:
            raise ValueError(f"unsupported producer condition {condition!r}")
    return True


def _parse_vmi_layout(typ):
    match = VMI_VREG.fullmatch(typ)
    if match is not None:
        return "vreg", int(match.group(1)), match.group(2), match.group(3)
    match = VMI_MASK.fullmatch(typ)
    if match is not None:
        return "mask", int(match.group(1)), match.group(2), match.group(3)
    raise ValueError(f"not a laid-out VMI producer type: {typ}")


def _check_bridge(node):
    if node.op not in BRIDGE_OPS:
        raise ValueError(f"unexpected node in assigned producer: {node.op}")
    if len(node.operands) != 1 or len(node.results) != 1:
        raise ValueError(f"{node.op} must be unary")
    source = _parse_vmi_layout(node.operands[0].type)
    result = _parse_vmi_layout(node.results[0].type)
    if source[0] != result[0]:
        raise ValueError(f"{node.op} changes carrier kind: {source[0]} -> {result[0]}")
    # Count and element/granularity are the transport identity; only the
    # layout component may change.
    if source[:3] != result[:3]:
        raise ValueError(f"{node.op} changes producer lanes or element/granularity")
    if node.op == "pto.vmi.ensure_layout" and source[0] != "vreg":
        raise ValueError("ensure_layout used for a mask")
    if node.op == "pto.vmi.ensure_mask_layout" and source[0] != "mask":
        raise ValueError("ensure_mask_layout used for a data vector")
    if source[3] == result[3]:
        raise ValueError(f"{node.op} is an identity layout bridge")
    return source, result


def _trace_to_argument(value, producer, arguments):
    seen = set()
    while value.name not in arguments:
        if value.name in seen:
            raise ValueError(f"bridge cycle at {value.name}")
        seen.add(value.name)
        node = producer.get(value.name)
        if node is None:
            raise ValueError(f"assigned value has no producer: {value.name}")
        if node.op not in BRIDGE_OPS:
            raise ValueError(f"root operand is not an argument or bridge: {value.name}")
        _check_bridge(node)
        value = node.operands[0]
    return value


def _trace_to_root(value, producer, root_results):
    seen = set()
    while value.name not in root_results:
        if value.name in seen:
            raise ValueError(f"bridge cycle at {value.name}")
        seen.add(value.name)
        node = producer.get(value.name)
        if node is None:
            raise ValueError(f"returned value has no producer: {value.name}")
        if node.op not in BRIDGE_OPS:
            raise ValueError(f"return is not a root result or bridge: {value.name}")
        _check_bridge(node)
        value = node.operands[0]
    return value.name


_CANDIDATE_CATALOG: dict = {}


def _is_blocked_constant(rule):
    """Keep the approved constant contract, including tf32/custom exclusions."""
    if rule.op != "pto.vmi.constant":
        return False
    from patterns import constants
    return rule.results[0].element in constants.BLOCKED_ELEMENT_REASONS


def _register_producer_candidates(op, registry):
    """Register the complete pattern family for one producer root op."""
    if op in CONSTANT_ROOTS:
        from patterns import constants
        constants.register(registry.pattern, VReg, Mask, N, None)
    elif op == "pto.vmi.group_broadcast":
        from patterns import group_broadcast
        group_broadcast.register(registry.pattern, VReg, N, None)
    elif op == "pto.vmi.create_group_mask":
        from patterns import create_group_mask
        create_group_mask.register(registry.pattern, Mask, Scalar, N, None)
    elif op == "pto.vmi.active_prefix_index":
        from patterns import active_prefix_index
        active_prefix_index.register(registry.pattern, VReg, Mask, N, None)
    else:
        return {}
    return {rule.pattern: rule for rule in registry.rules
            if rule.op == op and not _is_blocked_constant(rule)}


def producer_candidate_catalog(op):
    """Return every executable registered candidate for one producer root.

    The manifest's per-signature candidate list is keyed by a rendered
    stripped-layout function.  That rendering keeps the dense payload text, so
    a true dense splat and the equivalent one-element dense array land in
    different manifest signatures even though they share one layout-independent
    producer contract.  The layout solver is allowed to select either legal
    candidate.  Acceptance therefore resolves a missing selected ID against
    this complete per-root catalog and still applies the same signature,
    condition, type, and attribute checks below.  An unregistered, blocked, or
    contract-mismatched ID is never accepted.
    """
    if op not in _CANDIDATE_CATALOG:
        registry = Registry(LEGAL_ELEMENT_COUNTS)
        _CANDIDATE_CATALOG[op] = _register_producer_candidates(op, registry)
    return _CANDIDATE_CATALOG[op]


def validate_assignment(function, original_rule, by_pattern, require_io_types=True):
    """Validate the actual assignment output and return the selected rule."""
    root_nodes = function.op_node(original_rule.op)
    if len(root_nodes) != 1:
        raise ValueError(
            f"@{function.name}: expected exactly one {original_rule.op}, "
            f"found {len(root_nodes)}")
    root = root_nodes[0]
    attrs = root.attrs_dict()
    selected = _unquote(attrs.get("pto.vmipat.selected", ""))
    if not selected:
        raise ValueError(f"@{function.name}: root has no pto.vmipat.selected")
    selected_rule = by_pattern.get(selected)
    if selected_rule is None:
        # A legal candidate may live outside the manifest's rendered-signature
        # subset (the N=1 splat/dense payload overlap is one such case).  It is
        # only accepted when the complete registered catalog for this root op
        # contains it and every contract check below succeeds.
        selected_rule = producer_candidate_catalog(original_rule.op).get(selected)
    if selected_rule is None:
        raise ValueError(f"@{function.name}: unknown selected producer {selected!r}")
    if selected_rule.op != original_rule.op:
        raise ValueError(
            f"@{function.name}: selected {selected} belongs to "
            f"{selected_rule.op}, not {original_rule.op}")
    if logical_signature(selected_rule) != logical_signature(original_rule):
        raise ValueError(
            f"@{function.name}: selected {selected} has a different logical "
            "producer signature")
    if not _condition_matches(selected_rule, attrs):
        raise ValueError(
            f"@{function.name}: selected {selected} does not match the root "
            "attribute conditions")
    expected_sources = tuple(
        spec.type_name(selected_rule.count) for spec in selected_rule.sources)
    expected_results = tuple(
        spec.type_name(selected_rule.count) for spec in selected_rule.results)
    if tuple(value.type for value in root.operands) != expected_sources:
        raise ValueError(
            f"@{function.name}: selected {selected} root operand types differ")
    if tuple(value.type for value in root.results) != expected_results:
        raise ValueError(
            f"@{function.name}: selected {selected} root result types differ")
    required = dict(selected_rule.attributes)
    for key, expected in required.items():
        actual = attrs.get(key)
        if actual is None:
            raise ValueError(f"@{function.name}: root is missing attribute {key}")
        matches = (_attr_int(attrs, key) == expected
                   if isinstance(expected, int)
                   else _unquote(actual) == str(expected))
        if not matches:
            raise ValueError(
                f"@{function.name}: root attribute {key}={actual!r} "
                f"does not match selected {selected}")
    allowed_extra = {"pto.vmipat.selected"}
    if original_rule.op in CONSTANT_ROOTS:
        allowed_extra.add("value")
    unexpected = set(attrs) - set(required) - allowed_extra
    if unexpected:
        raise ValueError(f"@{function.name}: unexpected root attributes {sorted(unexpected)}")
    if require_io_types:
        expected_arguments = tuple(
            spec.type_name(original_rule.count) for spec in original_rule.sources)
        expected_returns = tuple(
            spec.type_name(original_rule.count) for spec in original_rule.results)
        if tuple(value.type for value in function.arguments) != expected_arguments:
            raise ValueError(f"@{function.name}: assignment changed the function arguments")
        if tuple(value.type for value in function.results) != expected_returns:
            raise ValueError(f"@{function.name}: assignment changed the function results")

    arguments = {value.name for value in function.arguments}
    producer = {value.name: node for node in function.nodes
                for value in node.results}
    for node in function.nodes:
        if node is root:
            continue
        if node.op not in BRIDGE_OPS:
            raise ValueError(f"@{function.name}: unexpected assigned node {node.op}")
        _check_bridge(node)
    used = set()
    for operand in root.operands:
        _trace_to_argument(operand, producer, arguments)
        current = operand
        while current.name not in arguments:
            node = producer[current.name]
            used.add(node.line)
            current = node.operands[0]
    root_result_names = {value.name for value in root.results}
    returned = {}
    for value in function.results:
        root_name = _trace_to_root(value, producer, root_result_names)
        if root_name in returned:
            raise ValueError(f"@{function.name}: root result returned twice")
        returned[root_name] = value
        current = value
        while current.name not in root_result_names:
            node = producer[current.name]
            used.add(node.line)
            current = node.operands[0]
    if set(returned) != root_result_names:
        raise ValueError(f"@{function.name}: not every root result is returned")
    used.add(root.line)
    for node in function.nodes:
        if node.op != "func.return" and node.line not in used:
            raise ValueError(f"@{function.name}: dead assigned node {node.op}")
    return selected_rule


def validate_lowered_ops(function, schemas):
    """Reject residual logical or unknown operations without fixing a layout."""
    for node in function.nodes:
        if node.op == "func.return":
            continue
        if node.op.startswith("pto.vmi."):
            raise ValueError(f"@{function.name}: lowered function kept {node.op}")
        if node.op not in schemas:
            raise ValueError(f"@{function.name}: unknown lowered node {node.op}")
    return function


def validate_lowered(function, original_rule, schemas):
    """Validate the actual lowered function against the original signature."""
    expected_arguments = tuple(
        port for spec in original_rule.sources
        for port in _part_types(spec, original_rule.count))
    expected_results = tuple(
        port for spec in original_rule.results
        for port in _part_types(spec, original_rule.count))
    if tuple(value.type for value in function.arguments) != expected_arguments:
        raise ValueError(f"@{function.name}: lowered arguments differ from the logical signature")
    if tuple(value.type for value in function.results) != expected_results:
        raise ValueError(f"@{function.name}: lowered results differ from the logical signature")
    validate_lowered_ops(function, schemas)
    return function


def _node_graph(node, operands):
    return NS(inputs=operands, nodes=[node], outputs=node.results)


def _attribute_literal(value):
    return AttrLiteral(value)


def _unquote(value):
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        return value[1:-1]
    return value


def _evaluate_node(node, inputs):
    """Interpret one lowered node; unsupported nodes are a hard failure."""
    name = node.op.removeprefix("pto.")
    raw_attrs = node.attrs_dict()
    if node.op == "arith.constant":
        literal = raw_attrs["value"].split(" : ", 1)[0]
        typ = node.results[0].type
        if typ in ("f16", "bf16", "f32"):
            if literal.startswith("0x"):
                return [int(literal, 16)]
            if typ == "bf16":
                bits = int.from_bytes(struct.pack(">f", float(literal)), "big") >> 16
            else:
                bits = int.from_bytes(struct.pack(">e" if typ == "f16" else ">f",
                                                  float(literal)), "big")
            return [bits]
        return [int(literal)]
    if name == "constant":
        attrs = (("value", _attribute_literal(raw_attrs["value"])),)
    else:
        attrs = tuple((key, _unquote(value)) for key, value in node.attrs)
    typed = NS(op=node.op, operands=node.operands, results=node.results, attrs=attrs)
    parent_ops = {
        "constant", "maxi", "mini", "subi", "muli", "index_cast",
        "pand", "por", "pnot", "pbitcast", "vbitcast", "vdup", "vci",
        "vselr", "vsel", "vcmps", "vand", "vadd", "vusqz",
        "vmuls", "vsub", "vshrs", "vshls", "vadds",
    }
    if (name in parent_ops or name.startswith(("pset_", "plt_", "pintlv_"))):
        return _evaluate(_node_graph(typed, node.operands), inputs, [])
    if name.startswith("pdintlv_"):
        source_bits = _oracle_bits(node.operands[0].type)
        lanes = 2048 // source_bits
        low, high = _deinterleave_lanes(
            _mask_lanes(inputs[0], source_bits),
            _mask_lanes(inputs[1], source_bits), lanes)
        result_bits = _oracle_bits(node.results[0].type)
        return [_mask_bytes(low, result_bits), _mask_bytes(high, result_bits)]
    if name in ("punpack", "ppack"):
        source_bits = _oracle_bits(node.operands[0].type)
        result_bits = _oracle_bits(node.results[0].type)
        part = _unquote(raw_attrs.get("part", "LOWER"))
        source = _mask_lanes(inputs[0], source_bits)
        return [_mask_bytes(_pack_lanes(source, source_bits, result_bits, part),
                            result_bits)]
    if name == "vpack":
        source_bits = _oracle_bits(node.operands[0].type)
        result_bits = _oracle_bits(node.results[0].type)
        lanes = 2048 // result_bits
        part = _unquote(raw_attrs.get("part", "LOWER"))
        values = [value & ((1 << min(source_bits, result_bits)) - 1)
                  for value in inputs[0]]
        base = 0 if part == "LOWER" else lanes - len(values)
        if len(values) > lanes or base < 0:
            raise ValueError("vpack source does not fit its result carrier")
        result = [0] * lanes
        result[base:base + len(values)] = values
        return [result]
    if name == "vunpack":
        source_bits = _oracle_bits(node.operands[0].type)
        result_bits = _oracle_bits(node.results[0].type)
        lanes = 2048 // result_bits
        part = _unquote(raw_attrs.get("part", "LOWER"))
        source_lanes = 2048 // source_bits
        base = 0 if part == "LOWER" else source_lanes - lanes
        if base < 0 or base + lanes > len(inputs[0]):
            raise ValueError("vunpack source does not fit its operand carrier")
        return [[value & ((1 << source_bits) - 1)
                 for value in inputs[0][base:base + lanes]]]
    if name == "vintlv":
        bits = _oracle_bits(node.results[0].type)
        lanes = 2048 // bits
        half = lanes // 2
        left, right = inputs
        low = [value for pair in zip(left[:half], right[:half]) for value in pair]
        high = [value for pair in zip(left[half:], right[half:]) for value in pair]
        return [low, high]
    if name == "vdintlv":
        bits = _oracle_bits(node.results[0].type)
        lanes = 2048 // bits
        left, right = inputs
        low = left[0::2] + right[0::2]
        high = left[1::2] + right[1::2]
        return [low[:lanes], high[:lanes]]
    raise ValueError(f"unsupported lowered operation {node.op}")


def execute_lowered(function, inputs):
    values = dict(zip((value.name for value in function.arguments), inputs))
    for node in function.nodes:
        if node.op == "func.return":
            continue
        arguments = [values[value.name] for value in node.operands]
        results = _evaluate_node(node, arguments)
        if len(results) != len(node.results):
            raise ValueError(f"{node.op} produced the wrong number of results")
        values.update((value.name, result)
                      for value, result in zip(node.results, results))
    return [values[value.name] for value in function.results]


def _all_mask_positions(bits):
    return set(range(0, 2048 // 8, max(1, bits // 8)))


def _vreg_inputs(spec, count, poison):
    bits = STORAGE_BITS[spec.element]
    lanes = 2048 // bits
    mask = (1 << bits) - 1
    parts = _part_types(spec, count)
    return [[(lane * 131 + 7 + poison) & mask for lane in range(lanes)]
            for _ in parts]


def _set_vreg_lane(inputs, spec, count, logical, value, poison=None):
    bits = STORAGE_BITS[spec.element]
    part, lane = _location(logical, count, bits, spec.layout)
    if part >= len(inputs):
        raise ValueError(f"logical lane {logical} maps outside its physical parts")
    inputs[part][lane] = value


def _read_vreg(rule, values):
    result = rule.results[0]
    bits = STORAGE_BITS[result.element]
    outputs = []
    for logical in range(rule.count):
        part, lane = _location(logical, rule.count, bits, result.layout)
        if part >= len(values) or lane >= len(values[part]):
            raise ValueError(f"lowered result lane {logical} is outside its carrier")
        outputs.append(values[part][lane])
    return outputs


def _read_mask(rule, values):
    result = rule.results[0]
    bits = int(result.granularity[1:])
    outputs = []
    for logical in range(rule.count):
        part, lane = _mask_location(logical, rule.count, bits, result.layout)
        if part >= len(values):
            raise ValueError(f"lowered mask lane {logical} is outside its carrier")
        outputs.append(lane in values[part])
    return outputs


def _prefix_scenarios(count):
    if count <= 4:
        return tuple(tuple(bool(bits & (1 << lane)) for lane in range(count))
                     for bits in range(1 << count))
    return (
        tuple(False for _ in range(count)),
        tuple(True for _ in range(count)),
        tuple(lane % 2 == 0 for lane in range(count)),
        tuple(lane % 3 != 1 for lane in range(count)),
        tuple(lane % 7 in (0, 1, 4) for lane in range(count)),
        tuple((lane * 5 + 1) % 7 < 3 for lane in range(count)),
    )


def _active_prefix_cases(rule):
    source = rule.sources[0]
    bits = int(source.granularity[1:])
    parts = _part_types(source, rule.count)
    for flags in _prefix_scenarios(rule.count):
        for poison in (False, True):
            inputs = [(_all_mask_positions(bits) if poison else set())
                      for _ in parts]
            for logical, flag in enumerate(flags):
                part, lane = _mask_location(logical, rule.count, bits, source.layout)
                if flag:
                    inputs[part].add(lane)
                else:
                    inputs[part].discard(lane)
            expected = [sum(flags[:index]) for index in range(rule.count)]
            yield inputs, expected, f"prefix={flags} poison={poison}"


def _constant_case(rule, value_data):
    if value_data is None:
        raise ValueError(f"missing constant data for {rule.pattern}")
    return [([], tuple(value_data.values), "constant")]


def _constant_mask_case(rule, value_data):
    if value_data is None:
        raise ValueError(f"missing constant-mask data for {rule.pattern}")
    return [([], tuple(bool(value) for value in value_data.values), "constant_mask")]


def _group_mask_cases(rule):
    group_size = int(dict(rule.attributes)["group_size"].split()[0])
    for active in (-1, 0, 1, group_size // 2, group_size, 2 ** 40):
        expected = [(lane % group_size) < max(0, min(group_size, active))
                    for lane in range(rule.count)]
        yield [active], expected, f"active={active}"


def _group_broadcast_cases(rule):
    source = rule.sources[0]
    bits = STORAGE_BITS[source.element]
    mask = (1 << bits) - 1
    source_count = source.count if source.count is not N else rule.count
    groups = int(dict(rule.attributes)["num_groups"])
    group_size = rule.count // groups
    logical_values = [(logical * 7919 + 17) & mask for logical in range(source_count)]
    parts = _part_types(source, source_count)
    for fill in (0, 0x5A5A5A5A):
        inputs = [[fill & mask for _ in range(2048 // bits)] for _ in parts]
        for logical, value in enumerate(logical_values):
            _set_vreg_lane(inputs, source, source_count, logical, value)
        expected = [logical_values[logical // group_size]
                    for logical in range(rule.count)]
        yield inputs, expected, f"broadcast fill={fill:#x}"
        if fill == 0:
            continue


def check_lowered_semantics(rule, function, value_data):
    """Execute the actual lowered SSA and compare effective logical lanes."""
    if rule.op == "pto.vmi.constant":
        cases = _constant_case(rule, value_data)
        reader = _read_vreg
    elif rule.op == "pto.vmi.constant_mask":
        cases = _constant_mask_case(rule, value_data)
        reader = _read_mask
    elif rule.op == "pto.vmi.create_group_mask":
        cases = _group_mask_cases(rule)
        reader = _read_mask
    elif rule.op == "pto.vmi.active_prefix_index":
        cases = _active_prefix_cases(rule)
        reader = _read_vreg
    elif rule.op == "pto.vmi.group_broadcast":
        cases = _group_broadcast_cases(rule)
        reader = _read_vreg
    else:
        raise ValueError(f"unsupported producer root {rule.op}")
    checks = 0
    for inputs, expected, label in cases:
        actual = reader(rule, execute_lowered(function, inputs))
        if actual != list(expected):
            raise ValueError(
                f"actual assigned/lowered semantics failed: {rule.pattern} "
                f"case={label}")
        checks += 1
    return checks
