# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Prove read-safety claims against a concrete physical pattern graph.

The generator supplies expanded source groups; this module neither registers
patterns nor serializes catalogs. Keep graph proof helpers private here.
"""

import re

from arity_contract import mask_carrier, mask_windows
from vmipat_framework import (
    EXACT_MASKED_READ_OPS,
    READ_ENVELOPE_STRIDE_INTERPRETATIONS,
    AttrLiteral,
    MaskSpec,
    N,
)


def _mask_bits(type_name):
    match = re.fullmatch(r"!pto\.mask<b(8|16|32)>", type_name)
    if not match:
        raise ValueError(f"exact masked read needs a concrete physical mask type, got {type_name}")
    return int(match.group(1))


def _mask_type(granularity):
    return f"!pto.mask<b{granularity}>"


def _attr_text(value):
    return value.text if isinstance(value, AttrLiteral) else str(value)


def _constant_integer(node):
    """Return the integer value of a constant node, if it is a literal."""
    if node is None:
        return None
    for name, value in node.attrs:
        if name != "value":
            continue
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        match = re.fullmatch(r"\s*(-?\d+)\s*(?::\s*[A-Za-z_][A-Za-z_0-9]*\s*)?", _attr_text(value))
        return int(match.group(1)) if match else None
    return None


def _is_all_active_mask(node, mask_type=None):
    """Return whether ``node`` is a ``pto.pset_b* PAT_ALL`` of ``mask_type``.

    The op suffix must also match the result granularity.  A wire-typed
    ``pto.pset_b8`` result cannot stand in for a b16/b32 all-active seed: the
    physical instruction keeps its own byte spacing, so the claimed active lane
    set would be wrong.
    """
    return _is_mask_seed(node, mask_type, "PAT_ALL")


def _is_all_false_mask(node, mask_type=None):
    """Whether a predicate seed is empty at the requested granularity."""
    return _is_mask_seed(node, mask_type, "PAT_ALLF")


def _is_mask_seed(node, mask_type, pattern):
    if node is None or not node.op.startswith("pto.pset_b") or len(node.results) != 1:
        return False
    if mask_type is not None and node.results[0].type != mask_type:
        return False
    try:
        bits = _mask_bits(node.results[0].type)
    except ValueError:
        return False
    if node.op != f"pto.pset_b{bits}":
        return False
    return any(name == "pattern" and _attr_text(value) == pattern for name, value in node.attrs)


def _operand_named(node, schema, name):
    index = 0
    for field in schema.operands:
        if field.variadic:
            raise ValueError(f"exact masked read needs fixed physical ports: {node.op}")
        if field.name == name:
            return node.operands[index]
        index += 1
    raise ValueError(f"physical read {node.op} has no {name} operand")


_VECTOR_INTEGER_TYPE = re.compile(r"!pto\.vreg<(\d+)x(si|ui|i)(\d+)>")
_SCALAR_INTEGER_TYPE = re.compile(r"(si|ui|i)(\d+)")
_INTEGER_WIDTHS = frozenset((8, 16, 32, 64))
_POSITION_COMPARISONS = {
    "eq": lambda left, right: left == right,
    "ne": lambda left, right: left != right,
    "lt": lambda left, right: left < right,
    "le": lambda left, right: left <= right,
    "gt": lambda left, right: left > right,
    "ge": lambda left, right: left >= right,
}


def _vector_integer_type(type_name):
    """Return ``(lanes, signed, bits)`` for an integer vreg, or ``None``."""
    match = _VECTOR_INTEGER_TYPE.fullmatch(type_name)
    if match is None:
        return None
    lanes, prefix, width = match.groups()
    bits = int(width)
    if int(lanes) <= 0 or bits not in _INTEGER_WIDTHS:
        return None
    return int(lanes), prefix != "ui", bits


def _scalar_integer_type(type_name):
    """Return ``(signed, bits)`` for an integer scalar, or ``None``."""
    match = _SCALAR_INTEGER_TYPE.fullmatch(type_name)
    if match is None:
        return None
    prefix, width = match.groups()
    bits = int(width)
    if bits not in _INTEGER_WIDTHS:
        return None
    return prefix != "ui", bits


def _wrap_position(value, signed, bits):
    """Reduce a Python integer to the element type's finite-width value."""
    value &= (1 << bits) - 1
    if signed and value >= 1 << (bits - 1):
        value -= 1 << bits
    return value


def _constant_position(node, signed, bits):
    """Return a typed constant scalar in ``(signed, bits)``, or ``None``."""
    if node is None or len(node.results) != 1:
        return None
    if _scalar_integer_type(node.results[0].type) != (signed, bits):
        return None
    value = _constant_integer(node)
    return None if value is None else _wrap_position(value, signed, bits)


def _all_active_at_width(value, defining, bits):
    """Whether ``value`` is a PAT_ALL seed of the element width ``bits``."""
    node = defining.get(value)
    if node is None or not _is_all_active_mask(node, value.type):
        return False
    return _mask_bits(value.type) == bits


def _position_vector(value, defining, cache):
    """Evaluate a compile-time integer lane vector, or return ``None``.

    Sparse mask layouts name their active positions with ordinary pure vector
    arithmetic (iota, splat, bitwise/arithmetic combination).  The evaluator is
    deliberately closed over a small constant-expression vocabulary with exact
    finite-width element semantics: lane values wrap at the declared signedness
    and width, and the result length must be the destination lane count.  An
    unknown operation, an attribute that can reorder lanes (``vci order``,
    ``vdup position``), a width/signedness-changing view, or a runtime input is
    not a positional proof.  ``vbitcast`` is therefore never lane identity: a
    64xi32 to 128xi16 view still has 64 source lanes, not 128 destinations.
    """
    if value in cache:
        return cache[value]
    cache[value] = None
    node = defining.get(value)
    if node is None or len(node.results) != 1 or value != node.results[0]:
        return None
    vector = _vector_integer_type(value.type)
    if vector is None:
        return None
    lanes, signed, bits = vector

    def word(integer):
        return _wrap_position(integer, signed, bits)

    result = _evaluate_position_node(node, defining, cache, vector, word)
    if result is not None and len(result) == lanes:
        cache[value] = result
    return cache[value]


def _evaluate_position_node(node, defining, cache, vector, word):
    lanes, signed, bits = vector
    result = None
    if node.op == "pto.vci" and not node.attrs and len(node.operands) == 1:
        start = _constant_position(defining.get(node.operands[0]), signed, bits)
        if start is not None:
            result = tuple(word(start + lane) for lane in range(lanes))
    elif node.op == "pto.vdup" and not node.attrs and len(node.operands) == 2:
        if _all_active_at_width(node.operands[1], defining, bits):
            scalar = _constant_position(defining.get(node.operands[0]), signed, bits)
            if scalar is not None:
                result = (scalar,) * lanes
    elif node.op in ("pto.vand", "pto.vor", "pto.vadd", "pto.vmul") and not node.attrs and len(node.operands) == 3:
        if _all_active_at_width(node.operands[2], defining, bits):
            result = _position_binary(node, defining, cache, vector, word)
    return result


def _position_comparison(node, defining):
    """Evaluate a constant lane comparison to the exact lanes it may select.

    ``pto.vcmps`` is only positional when its execution predicate is PAT_ALL,
    its result granularity matches the compared element width, both sides are
    the same finite-width signedness, and both sides reduce to compile-time
    lane values.  Returning ``None`` for every other shape prevents a runtime
    index, an unrelated mask, or a mismatched view from being mistaken for a
    position restriction.
    """
    if (
        node.op != "pto.vcmps"
        or len(node.operands) != 3
        or len(node.results) != 1
    ):
        return None
    if any(name != "cmp_mode" for name, _ in node.attrs):
        return None
    try:
        mask_bits = _mask_bits(node.results[0].type)
    except ValueError:
        return None
    capacity = 2048 // mask_bits
    if not _is_all_active_mask(defining.get(node.operands[2]), node.results[0].type):
        return None
    compare = _POSITION_COMPARISONS.get(_attr_text(dict(node.attrs).get("cmp_mode", "")))
    if compare is None:
        return None
    values = _comparison_values(node.operands[:2], defining, mask_bits, capacity)
    if values is None:
        return None
    left_values, right_values = values
    return frozenset(lane for lane in range(capacity) if compare(left_values[lane], right_values[lane]))


def _comparison_values(operands, defining, mask_bits, capacity):
    values = []
    vector_type = None
    for operand in operands:
        lanes = _position_vector(operand, defining, {})
        values.append(lanes)
        if lanes is None:
            continue
        current = _vector_integer_type(operand.type)
        if current is None or current[2] != mask_bits or len(lanes) != capacity:
            return None
        if vector_type is not None and current[1:] != vector_type[1:]:
            return None
        vector_type = current
    if vector_type is None:
        return None
    for index, operand in enumerate(operands):
        if values[index] is None:
            scalar = _constant_position(defining.get(operand), vector_type[1], mask_bits)
            if scalar is None:
                return None
            values[index] = (scalar,) * capacity
    return values


def _prefix_count(node, defining):
    """Literal live-lane bound of a prefix leaf, or ``None``.

    Both a ``plt_b*`` result and a ``pset_b* PAT_VL<n>`` mask describe the same
    prefix; sparse layouts use either spelling.  An all-active seed is handled
    separately, and ``PAT_NONE`` is not a positive live bound.
    """
    if node is None:
        return None
    if node.op.startswith("pto.plt_b"):
        return _constant_integer(defining.get(node.operands[0]))
    if node.op.startswith("pto.pset_b"):
        token = _attr_text(dict(node.attrs).get("pattern", ""))
        if token.startswith("PAT_VL") and token.removeprefix("PAT_VL").isdigit():
            count = int(token.removeprefix("PAT_VL"))
            return count if count > 0 else None
    return None


def _is_position_mask(value, defining, granularity, seen=frozenset()):
    """Whether a mask is built only from positional prefix/complement leaves.

    Positional masks may restrict a read but never introduce a root or a live
    bound.  The accepted vocabulary is the ordinary predicate arithmetic used
    by generated intervals: ``plt_b*``/``pset_b* PAT_VL`` prefixes, ``pnot``,
    all-active seeds, ``pand`` conjunctions of those, and a constant lane
    comparison (``vcmps`` over compile-time lane vectors).  The comparison is
    what expresses a sparse lane lattice such as ``lane % stride == 0``; it is
    evaluated to an exact lane set, never trusted by operation name.  An
    unrelated user mask, ``PAT_NONE``, or a comparison over a runtime input is
    deliberately not positional; accepting one would let a read contract pass
    without a live bound even though the graph is not a rooted projection.
    """
    if value.type != _mask_type(granularity):
        return False
    node = defining.get(value)
    if node is None or value in seen:
        return False
    seen = seen | {value}
    mask_type = _mask_type(granularity)
    if _is_all_active_mask(node, mask_type):
        return True
    prefix = _prefix_count(node, defining)
    if prefix is not None:
        return (
            node.op in (f"pto.plt_b{granularity}", f"pto.pset_b{granularity}")
            and len(node.results) in (1, 2)
            and value == node.results[0]
            and _mask_bits(node.results[0].type) == granularity
        )
    if node.op == "pto.pbitcast":
        return (
            len(node.operands) == 1
            and len(node.results) == 1
            and value == node.results[0]
            and node.operands[0].type == node.results[0].type
            and _is_position_mask(node.operands[0], defining, granularity, seen)
        )
    return _is_position_expression(value, node, defining, granularity, seen)


def _is_position_expression(value, node, defining, granularity, seen):
    mask_type = _mask_type(granularity)
    if node.op == "pto.pnot":
        return (
            len(node.operands) == 2
            and len(node.results) == 1
            and value == node.results[0]
            and all(operand.type == mask_type for operand in node.operands)
            and _is_all_active_mask(defining.get(node.operands[1]), mask_type)
            and _is_position_mask(node.operands[0], defining, granularity, seen)
        )
    if node.op == "pto.pand":
        return (
            len(node.operands) == 3
            and len(node.results) == 1
            and value == node.results[0]
            and all(operand.type == mask_type for operand in node.operands)
            and _is_all_active_mask(defining.get(node.operands[2]), mask_type)
            and all(_is_position_mask(operand, defining, granularity, seen) for operand in node.operands[:2])
        )
    if node.op == "pto.vcmps":
        return value == node.results[0] and _position_comparison(node, defining) is not None
    return False


def _resolve_exact_mask(value, root_masks, defining, granularity, schemas, seen=frozenset()):
    """Resolve a read mask into its root conjunction.

    Returns ``(root_parts, prefix_counts, ordered_projections)`` or ``None``.
    A ``pto.pand`` is a conjunction only when its third operand is an
    all-active ``pset_b* PAT_ALL`` execution predicate, so both data operands
    compose the whole result on every lane.  ``pto.plt_b*`` leaves contribute
    a literal prefix count.  ``pto.punpack``/``pto.ppack`` project a root mask
    between adjacent physical granularities and ``pto.pbitcast`` may refine it
    to a finer granularity; each projection records its result capacity so the
    caller can evaluate the exact lane image.  The independent oracle owns the
    semantic address equivalence; this resolver proves the root-to-read lane
    identity.  Every other ODS-``Pure`` mask operation is a positional
    restriction and contributes no root and no prefix.

    The old single-prefix restriction is deliberately relaxed here: an exact
    block-strided read may intersect several positional interval masks, and
    each of them is only a restriction.  The caller still requires the root
    part and, for a partial part, a prefix equal to the logical live count.
    """
    if value.type != _mask_type(granularity):
        return None
    if value in root_masks:
        return ({root_masks[value]}, set(), ())
    node = defining.get(value)
    if node is None or value in seen:
        return None
    seen = seen | {value}
    if node.op == "pto.pand":
        return _resolve_mask_conjunction(value, node, root_masks, defining, granularity, schemas, seen)
    prefix = _prefix_count(node, defining)
    if prefix is not None:
        if (
            node.op not in (f"pto.plt_b{granularity}", f"pto.pset_b{granularity}")
            or len(node.results) not in (1, 2)
        ):
            return None
        if (
            value != node.results[0]
            or _mask_bits(node.results[0].type) != granularity
        ):
            return None
        return (set(), {prefix}, ())
    if node.op in ("pto.punpack", "pto.ppack", "pto.pbitcast"):
        return _resolve_mask_cast(value, node, root_masks, defining, granularity, schemas, seen)
    if node.op in ("pto.pdintlv_b8", "pto.pdintlv_b16", "pto.pdintlv_b32"):
        return _resolve_mask_deinterleave(value, node, root_masks, defining, granularity, schemas, seen)
    if node.op == "pto.pnot":
        return _resolve_position_not(value, node, defining, granularity)
    return _resolve_pure_position_mask(value, node, defining, granularity, schemas)


def _resolve_pure_position_mask(value, node, defining, granularity, schemas):
    node_schema = schemas.get(node.op)
    if node_schema is None or not node_schema.is_pure:
        return None
    if len(node.results) != 1 or value != node.results[0]:
        return None
    try:
        result_granularity = _mask_bits(node.results[0].type)
    except ValueError:
        return None
    if result_granularity != granularity:
        return None
    if not _is_position_mask(value, defining, granularity):
        return None
    return (set(), set(), ())


def _resolve_position_not(value, node, defining, granularity):
    if (
        len(node.operands) != 2
        or len(node.results) != 1
    ):
        return None
    if (
        value != node.results[0]
        or _mask_bits(node.results[0].type) != granularity
        or any(operand.type != node.results[0].type for operand in node.operands)
    ):
        return None
    if (
        not _is_all_active_mask(defining.get(node.operands[1]), node.results[0].type)
        or not _is_position_mask(node.operands[0], defining, granularity)
    ):
        return None
    return (set(), set(), ())


def _project_exact_lanes(lanes, capacity, operation, part, result_capacity=None):
    """Apply one rooted-mask projection to a physical lane set.

    ``capacity`` is the source mask capacity (2048 / source granularity) and
    ``result_capacity`` is the destination capacity when the projection
    changes granularity.  ``pto.pbitcast`` is the only operation that may
    refine to a larger capacity: it preserves the predicate image, so source
    lane ``l`` becomes destination lane ``l * result_capacity / capacity`` and
    the intermediate odd lanes are not root lanes.  A narrowing bitcast is not
    a lane identity and is rejected by ``_resolve_exact_mask``.
    """
    if operation.startswith("pto.pdintlv_b"):
        return _project_deinterleave(lanes, capacity, part, result_capacity)
    projections = {
        "pto.punpack": _project_unpack,
        "pto.ppack": _project_pack,
        "pto.pbitcast": _project_bitcast,
    }
    projection = projections.get(operation)
    if projection is None:
        raise ValueError("unsupported exact-mask projection")
    return projection(lanes, capacity, part, result_capacity)


def _project_deinterleave(lanes, capacity, part, result_capacity):
    if part not in ("LOWER", "HIGHER"):
        raise ValueError("unknown predicate projection half")
    # Deinterleave concatenates the even lanes for LOWER and the odd lanes
    # for HIGHER. An all-false partner leaves only the first half live;
    # the physical capacity and mask granularity remain unchanged.
    half = capacity // 2
    parity = 0 if part == "LOWER" else 1
    result = frozenset(lane // 2 for lane in lanes if lane % 2 == parity and lane // 2 < half)
    expected = capacity
    if result_capacity is not None and result_capacity != expected:
        raise ValueError("pdintlv exact-mask capacity changed")
    return result, expected


def _project_unpack(lanes, capacity, part, result_capacity):
    if part not in ("LOWER", "HIGHER"):
        raise ValueError("unknown predicate projection half")
    half = capacity // 2
    begin = half if part == "HIGHER" else 0
    result = frozenset(lane - begin for lane in lanes if begin <= lane < begin + half)
    if result_capacity is not None and result_capacity != half:
        raise ValueError("punpack exact-mask capacity changed")
    return result, half


def _project_pack(lanes, capacity, part, result_capacity):
    if part not in ("LOWER", "HIGHER"):
        raise ValueError("unknown predicate projection half")
    begin = capacity if part == "HIGHER" else 0
    result = frozenset(lane + begin for lane in lanes)
    expected = capacity * 2
    if result_capacity is not None and result_capacity != expected:
        raise ValueError("ppack exact-mask capacity changed")
    return result, expected


def _project_bitcast(lanes, capacity, part, result_capacity):
    expected = capacity if result_capacity is None else result_capacity
    if expected % capacity or expected < capacity:
        raise ValueError("pbitcast exact-mask capacity is not a refinement")
    scale = expected // capacity
    if scale not in (1, 2, 4):
        raise ValueError("pbitcast exact-mask refinement is not 1/2/4")
    return frozenset(lane * scale for lane in lanes), expected


def _possible_exact_lanes(value, root_masks, defining, cache):
    """Evaluate positional bounds while treating every root mask bit as true."""
    if value in cache:
        return cache[value]
    capacity = 2048 // _mask_bits(value.type)
    full = frozenset(range(capacity))
    if value in root_masks:
        result = full
    else:
        node = defining[value]
        if _is_all_active_mask(node, value.type):
            result = full
        elif _is_all_false_mask(node, value.type):
            result = frozenset()
        elif _prefix_count(node, defining) is not None:
            count = _prefix_count(node, defining)
            result = frozenset(range(max(0, min(capacity, count))))
        elif node.op == "pto.pand":
            result = full
            for operand in node.operands:
                result &= _possible_exact_lanes(operand, root_masks, defining, cache)
        elif node.op == "pto.pnot":
            result = _possible_exact_lanes(node.operands[1], root_masks, defining, cache) - _possible_exact_lanes(
                node.operands[0], root_masks, defining, cache
            )
        elif node.op in ("pto.punpack", "pto.ppack", "pto.pbitcast"):
            result = _possible_cast_lanes(node, capacity, root_masks, defining, cache)
        elif node.op in ("pto.pdintlv_b8", "pto.pdintlv_b16", "pto.pdintlv_b32"):
            source = _possible_exact_lanes(node.operands[0], root_masks, defining, cache)
            partner = _possible_exact_lanes(node.operands[1], root_masks, defining, cache)
            half = capacity // 2
            parity = 0 if value == node.results[0] else 1
            result = frozenset(lane // 2 for lane in source if lane % 2 == parity and lane // 2 < half)
            result |= frozenset(half + lane // 2 for lane in partner if lane % 2 == parity and lane // 2 < half)
        elif node.op == "pto.vcmps":
            result = _position_comparison(node, defining)
            if result is None:
                raise ValueError("unsupported exact-mask positional comparison")
        else:
            raise ValueError("unsupported exact-mask positional expression")
    cache[value] = result
    return result


def _has_live_prefix(prefixes, live):
    """Whether the conjunction carries the exact live-lane bound for a part."""
    return live in prefixes


def _read_contract_mask(rule, schema, declaration):
    """Resolve and validate the logical mask named by a read contract."""
    operand_index = {field.name: index for index, field in enumerate(schema.operands)}
    names = declaration.split(",")
    invalid_names = len(names) < 2 or len(set(names)) != len(names) or not set(names) <= set(operand_index)
    if invalid_names:
        raise ValueError(f"exact masked read needs distinct root operands ending in a mask: {rule.pattern}")
    mask_index = operand_index[names[-1]]
    mask_spec = rule.sources[mask_index]
    if not isinstance(mask_spec, MaskSpec):
        raise ValueError(f"exact masked read mask operand is not a mask: {rule.pattern}")
    # Data lane strides are represented by wider physical mask granularity.
    # Enumerate the actual live mask positions for every layout; a count alone
    # is not a proof that sparse positions form a prefix.
    mask_count = rule.count if mask_spec.count is N else mask_spec.count
    if mask_count <= 0:
        raise ValueError(f"exact masked read mask has no logical lanes: {rule.pattern}")

    return mask_index, mask_spec, mask_count


def validate_read_contract(rule, schema, graph, source_groups):
    """Validate ``ExactMaskedRead`` against the concrete physical graph.

    The contract is a claim about the absence of speculative/padding-lane
    reads, so it is checked here at generation time instead of being trusted by
    the C++ consumer.  It is not an address-equivalence proof: see
    :class:`vmipat_framework.ExactMaskedRead` for the supported domain.
    """
    declarations = [
        name
        for name, value in rule.operand_conditions
        if value in ("exact_masked_read", "root_masked_read")
    ]
    if not declarations:
        return
    root_masked = any(value == "root_masked_read" for _, value in rule.operand_conditions)
    if len(declarations) != 1:
        raise ValueError(f"multiple exact masked read contracts: {rule.pattern}")
    if any(isinstance(value, str) and value.startswith("read_envelope:") for _, value in rule.operand_conditions):
        raise ValueError(f"exact masked read cannot be mixed with a stale byte envelope: {rule.pattern}")
    if any(field.variadic for field in schema.operands):
        raise ValueError(f"exact masked read needs fixed root ports: {rule.pattern}")
    if len(source_groups) != len(schema.operands):
        raise ValueError(f"exact masked read port mapping is incomplete: {rule.pattern}")

    mask_index, mask_spec, mask_count = _read_contract_mask(rule, schema, declarations[0])

    mask_group, lanes, live_lanes, root_masks = _read_mask_layout(
        rule, graph, source_groups, mask_index, mask_spec, mask_count
    )

    defining = {
        value: node
        for node in graph.nodes
        for value in node.results
    }
    read_nodes = _read_nodes(rule, graph)

    used_parts = set()
    for node in read_nodes:
        physical_schema = graph.schemas[node.op]
        mask_value = _operand_named(node, physical_schema, "mask")
        if root_masked:
            if mask_value not in root_masks:
                raise ValueError(f"root masked read must use a direct root mask: {rule.pattern}")
            used_parts.add(root_masks[mask_value])
            continue
        used_parts.add(
            _validate_read_mask(rule, graph, node, mask_value, root_masks, defining, mask_group, live_lanes, lanes)
        )
    if used_parts != set(range(len(mask_group))):
        raise ValueError(f"exact masked read does not read every root mask part: {rule.pattern}")


def validate_read_envelope(value, pattern):
    """Validate one descriptor and return its expected root operand count.

    Four fields are non-affine.  Five fields are the legacy affine form whose
    stride is read as signed/index.  An optional sixth field must be an explicit
    ``signed`` or ``unsigned`` token; only ``unsigned`` selects zero-extension
    in the C++ proof. A seventh field adds an unsigned multiplier for the
    same raw stride independently of the first term.
    """
    fields = value.split(":")
    if len(fields) not in (4, 5, 6, 7):
        raise ValueError(f"invalid read envelope: {pattern}")
    try:
        read_bytes, logical_bytes, block_bytes = (int(field) for field in fields[1:4])
    except ValueError:
        raise ValueError(f"invalid read envelope: {pattern}") from None
    if not 0 < logical_bytes <= read_bytes < 2**63 or block_bytes not in (0, 32):
        raise ValueError(f"invalid read envelope: {pattern}")
    if len(fields) == 4:
        return 2
    try:
        multiplier = int(fields[4])
    except ValueError:
        raise ValueError(f"invalid read envelope stride: {pattern}") from None
    if not 0 <= multiplier < 2**63:
        raise ValueError(f"invalid read envelope stride: {pattern}")
    if len(fields) >= 6 and fields[5] not in READ_ENVELOPE_STRIDE_INTERPRETATIONS:
        raise ValueError(f"invalid read envelope stride interpretation: {pattern}")
    if len(fields) == 7:
        try:
            unsigned_multiplier = int(fields[6])
        except ValueError:
            raise ValueError(f"invalid unsigned stride term: {pattern}") from None
        if not 0 <= unsigned_multiplier < 2**63:
            raise ValueError(f"invalid unsigned stride term: {pattern}")
    return 3


def _resolve_mask_conjunction(value, node, root_masks, defining, granularity, schemas, seen):
    if len(node.operands) != 3 or len(node.results) != 1 or value != node.results[0]:
        return None
    result_type = node.results[0].type
    if _mask_bits(result_type) != granularity:
        return None
    if any(operand.type != result_type for operand in node.operands):
        return None
    if not _is_all_active_mask(defining.get(node.operands[2]), result_type):
        return None
    root_parts = set()
    prefixes = set()
    root_path = None
    for operand in node.operands[:2]:
        operand_node = defining.get(operand)
        if _is_all_active_mask(operand_node, result_type):
            continue
        resolved = _resolve_exact_mask(operand, root_masks, defining, granularity, schemas, seen)
        if resolved is None:
            return None
        root_parts |= resolved[0]
        prefixes |= resolved[1]
        if resolved[0]:
            # A conjunction may have several positional restrictions, but
            # every root-bearing operand must describe the same ordered
            # projection path.  Keeping the path as one tuple preserves
            # repeated stages (b8 -> b16 -> b32) and their order.
            if root_path is None:
                root_path = resolved[2]
            elif root_path != resolved[2]:
                return None
    return (root_parts, prefixes, root_path or ())


def _valid_mask_cast_granularity(node, granularity, source_granularity):
    if node.op == "pto.punpack" and granularity != 2 * source_granularity:
        return False
    if node.op == "pto.ppack" and source_granularity != 2 * granularity:
        return False
    if node.op == "pto.pbitcast":
        # A pbitcast to a finer granularity is an injective lane
        # refinement: source lane ``l`` is result lane
        # ``l * result_capacity / source_capacity``.  Only the adjacent
        # refinement factors 2 and 4 exist in the finite b8/b16/b32 mask
        # domain.  A narrowing pbitcast (coarser result) drops odd source
        # lanes and therefore cannot prove that every root lane is read;
        # keep it rejected.
        if granularity > source_granularity:
            return False
        if granularity < source_granularity and source_granularity // granularity not in (2, 4):
            return False
    return True


def _resolve_mask_cast(value, node, root_masks, defining, granularity, schemas, seen):
    if len(node.operands) != 1 or len(node.results) != 1 or value != node.results[0]:
        return None
    if _mask_bits(node.results[0].type) != granularity:
        return None
    source_value = node.operands[0]
    source = defining.get(source_value)
    if source is not None and len(source.results) != 1:
        return None
    source_granularity = _mask_bits(source_value.type)
    if not _valid_mask_cast_granularity(node, granularity, source_granularity):
        return None
    if source is not None and _is_all_active_mask(source, source.results[0].type):
        return (set(), set(), ())
    resolved = _resolve_exact_mask(source_value, root_masks, defining, source_granularity, schemas, seen)
    if resolved is None or resolved[1]:
        return None
    part = ""
    for name, value in node.attrs:
        if name == "part":
            part = _attr_text(value)
    result_capacity = 2048 // granularity
    return (resolved[0], set(), resolved[2] + ((node.op, part, result_capacity),))


def _resolve_mask_deinterleave(value, node, root_masks, defining, granularity, schemas, seen):
    # A low/high deinterleave of a rooted mask with an all-false partner is
    # a generic lane projection: the low image keeps the even lanes in its
    # first half and the high image the odd lanes, so the sparse carrier
    # positions become a dense prefix.  The partner must be empty; an
    # all-active partner would add unvalidated padding lanes to the image.
    mask_type = _mask_type(granularity)
    if (
        len(node.operands) != 2
        or len(node.results) != 2
        or value not in node.results
    ):
        return None
    if (
        _mask_bits(node.results[0].type) != granularity
        or any(operand.type != mask_type for operand in node.operands)
    ):
        return None
    if not _is_all_false_mask(defining.get(node.operands[1]), mask_type):
        return None
    resolved = _resolve_exact_mask(node.operands[0], root_masks, defining, granularity, schemas, seen)
    if resolved is None or resolved[1]:
        return None
    half = "LOWER" if value == node.results[0] else "HIGHER"
    return (resolved[0], set(), resolved[2] + ((node.op, half, 2048 // granularity),))


def _read_mask_layout(rule, graph, source_groups, mask_index, mask_spec, mask_count):
    mask_group = source_groups[mask_index]
    if not mask_group:
        raise ValueError(f"exact masked read has no physical mask part: {rule.pattern}")
    bits = {_mask_bits(type_name) for type_name in mask_group}
    if len(bits) != 1:
        raise ValueError(f"exact masked read mask parts disagree on granularity: {rule.pattern}")
    granularity = bits.pop()
    if granularity != mask_carrier(mask_spec.granularity, mask_spec.layout).bits:
        raise ValueError(f"exact masked read mask granularity disagrees with its layout: {rule.pattern}")
    lanes = 2048 // granularity
    windows = mask_windows(mask_count, mask_spec.granularity, mask_spec.layout)
    if len(mask_group) != len(windows):
        raise ValueError(f"exact masked read mask parts disagree with the logical lane mapping: {rule.pattern}")
    live_lanes = []
    logical_lanes = []
    for window in windows:
        positions = [lane for _, lane in window]
        if len(set(positions)) != len(positions) or any(lane < 0 or lane >= lanes for lane in positions):
            raise ValueError(f"exact masked read has invalid live lane positions: {rule.pattern}")
        live_lanes.append(frozenset(positions))
        logical_lanes.extend(logical for logical, _ in window)
    if sorted(logical_lanes) != list(range(mask_count)):
        raise ValueError(f"exact masked read layout loses or repeats logical lanes: {rule.pattern}")
    mask_offset = sum(len(group) for group in source_groups[:mask_index])
    root_masks = {graph.inputs[mask_offset + part]: part for part in range(len(mask_group))}

    return mask_group, lanes, live_lanes, root_masks


def _position_binary(node, defining, cache, vector, word):
    lanes = vector[0]
    left = _position_vector(node.operands[0], defining, cache)
    right = _position_vector(node.operands[1], defining, cache)
    left_type = _vector_integer_type(node.operands[0].type)
    right_type = _vector_integer_type(node.operands[1].type)
    if left is None or right is None:
        return None
    if left_type != vector or right_type != vector:
        return None
    if len(left) != lanes or len(right) != lanes:
        return None
    operation = {
        "pto.vand": lambda a, b: a & b,
        "pto.vor": lambda a, b: a | b,
        "pto.vadd": lambda a, b: a + b,
        "pto.vmul": lambda a, b: a * b,
    }[node.op]
    return tuple(word(operation(a, b)) for a, b in zip(left, right))


def _validate_read_mask(rule, graph, node, mask_value, root_masks, defining, mask_group, live_lanes, lanes):
    read_granularity = _mask_bits(mask_value.type)
    resolved = _resolve_exact_mask(mask_value, root_masks, defining, read_granularity, graph.schemas)
    if resolved is None or len(resolved[0]) != 1:
        raise ValueError(
            f"exact masked read is not rooted in the root mask for {rule.pattern}: "
            f"{node.op} mask is not a bounded live-lane conjunction"
        )
    part = next(iter(resolved[0]))
    prefixes = resolved[1]
    projections = resolved[2]
    if part >= len(mask_group):
        raise ValueError(f"exact masked read maps to an unknown mask part: {rule.pattern}")
    if not live_lanes[part]:
        raise ValueError(f"exact masked read reads a part past the logical count: {rule.pattern}")
    projected_live = live_lanes[part]
    projected_capacity = lanes
    for projection in projections:
        if len(projection) != 3:
            raise ValueError(f"exact masked read has an invalid mask projection: {rule.pattern}")
        projection_op, projection_part, projection_capacity = projection
        projected_live, projected_capacity = _project_exact_lanes(
            projected_live, projected_capacity, projection_op, projection_part, projection_capacity
        )
    read_lanes = projected_capacity
    read_live = len(projected_live)
    sparse = projected_live != frozenset(range(read_live))
    if read_lanes != 2048 // read_granularity:
        raise ValueError(f"exact masked read mask projection disagrees with its result granularity: {rule.pattern}")
    if sparse:
        possible = _possible_exact_lanes(mask_value, root_masks, defining, {})
        if not possible <= projected_live:
            raise ValueError(f"exact masked read may activate sparse padding lanes: {rule.pattern}")
        return part
    if read_live != read_lanes and not _has_live_prefix(prefixes, read_live):
        if prefixes:
            raise ValueError(
                f"exact masked read prefix {sorted(prefixes)} disagrees with "
                f"{read_live} read lanes: {rule.pattern} (part {part})"
            )
        raise ValueError(
            f"exact masked read reads an unbounded partial part: {rule.pattern} "
            f"(part {part}, {read_live}/{read_lanes} read lanes)"
        )
    return part


def _read_nodes(rule, graph):
    for node in graph.nodes:
        node_schema = graph.schemas.get(node.op)
        if node_schema is None:
            raise ValueError(f"exact masked read uses an unknown physical op: {node.op}")
        exact_op = node.op in EXACT_MASKED_READ_OPS
        if exact_op != (node.role == "memoryRead"):
            raise ValueError(
                f"exact masked read requires every gather read and only those "
                f"reads to use the memoryRead role: {rule.pattern} ({node.op})"
            )
        if not exact_op and not node_schema.is_pure:
            # ODS Pure/NoMemoryEffect is authoritative.  A non-pure node is a
            # physical memory access even when its role annotation says
            # semantic/view/predicateSetup, so it cannot hide in an exact-read
            # graph.
            raise ValueError(
                f"exact masked read graph contains a non-pure physical node "
                f"outside the supported gather reads: {rule.pattern} "
                f"({node.op}, role {node.role})"
            )
    read_nodes = [node for node in graph.nodes if node.role == "memoryRead"]
    if not read_nodes:
        raise ValueError(f"exact masked read declares no physical read: {rule.pattern}")

    return read_nodes


def _possible_cast_lanes(node, capacity, root_masks, defining, cache):
    source = _possible_exact_lanes(node.operands[0], root_masks, defining, cache)
    source_capacity = 2048 // _mask_bits(node.operands[0].type)
    if node.op == "pto.pbitcast" and capacity > source_capacity:
        # pbitcast does not materialize predicate lanes.  The lanes
        # outside the source image are not controlled by the root
        # mask, so treat them as possibly active until a positional
        # window excludes them.  ``projected_live`` still records the
        # exact root lane image; only this maximal-activation set is
        # widened.
        result, projected_capacity = frozenset(range(capacity)), capacity
    else:
        result, projected_capacity = _project_exact_lanes(
            source, source_capacity, node.op, _attr_text(dict(node.attrs).get("part", "")), capacity
        )
    if projected_capacity != capacity:
        raise ValueError("exact-mask positional projection changed capacity")
    return result
