# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared condition, witness, and selected-candidate signature checks.

This is the family-neutral half of the grouped-store composition boundary.  The
composition module uses these helpers; the exact and optimized checkers differ
only in their domain enumeration and in whether they bind witness constants.

``witnesses`` chooses constants that satisfy the declared matching conditions;
its address witness is evaluated on the ptr/memref first-element byte address
(``base + descriptor offset + element offset * storageBytes``) under the
function-argument ABI alignment assumption, not on the element offset alone.
``check_conditions`` fails closed on a condition it cannot model; and
``check_candidate_signature`` proves that a solver-selected candidate preserves
the root ABI contract except for the value layout the bridge is allowed to
change.  ``bind_scalars`` is the optional constant-binding helper used by the
optimized checker; the exact checker keeps the symbolic root ABI ports.
"""

import re

from type_expansion import STORAGE_BITS
from vmipat_framework import (
    ContiguousMemRefSpec, IdentityMemRefSpec, ScalarSpec,
)


# ``PTOAddressAnalysis`` assumes a function-argument pointer/memref base has
# zero remainder for every requested alignment.  The root ABI used by these
# checkers is a ``func.func`` argument, so the witness base must be aligned to
# the largest generated boundary (128).  The concrete value keeps the address
# non-null and is reported by the numeric model.
ABI_MAX_ALIGNMENT = 128
ABI_BASE_BYTES = 4096


# ---------------------------------------------------------------------------
# Conditional witnesses and candidate signature


def _destination_abi(rule):
    """Return (port kind, storage bytes, static descriptor offset).

    A pointer base is a function argument.  A memref base is the allocation
    named by that function argument; its first element adds the descriptor
    offset.  The generated root ABI spells an identity rank-1 memref, so the
    descriptor offset is zero.  A future non-zero static offset must be added
    here and to the numeric scenario generator together, never guessed.
    """
    spec = rule.sources[1]
    if isinstance(spec, (IdentityMemRefSpec, ContiguousMemRefSpec)):
        kind = "memref"
    elif isinstance(spec, ScalarSpec) and spec.type.startswith("!pto.ptr<"):
        kind = "ptr"
    else:
        raise ValueError(f"{rule.pattern}: unsupported destination ABI port {spec}")
    match = re.fullmatch(r"!pto\.ptr<(.+), ub>", spec.type)
    if match is None:
        raise ValueError(f"{rule.pattern}: unsupported destination type {spec.type}")
    bits = STORAGE_BITS.get(match.group(1))
    if bits is None or bits % 8:
        raise ValueError(
            f"{rule.pattern}: destination element has no byte storage width")
    return kind, bits // 8, 0


def _address_bytes(rule, offset):
    _, element_bytes, descriptor_offset = _destination_abi(rule)
    return ABI_BASE_BYTES + descriptor_offset * element_bytes + offset * element_bytes


def _address_accepts(condition, rule, offset):
    match = re.fullmatch(r"(not_)?aligned(2|4|8|16|32|64|128)", str(condition))
    if match is None:
        raise ValueError(f"{rule.pattern}: unsupported address condition {condition}")
    aligned = _address_bytes(rule, offset) % int(match.group(2)) == 0
    return not aligned if match.group(1) else aligned


def _witness_offset(rule):
    conditions = [condition for name, condition in rule.operand_conditions
                  if name in ("destination,offset", "offset", "destination")]
    if not conditions:
        return 0
    for offset in range(ABI_MAX_ALIGNMENT):
        if all(_address_accepts(condition, rule, offset)
               for condition in conditions):
            return offset
    raise ValueError(
        f"{rule.pattern}: no constant ABI offset witnesses {conditions} "
        f"(element_bytes={_destination_abi(rule)[1]})")


def _stride_condition(condition):
    """Return the acceptable stride set as (kind, low, high, step)."""
    if isinstance(condition, int):
        return "exact", condition, condition, None
    if not isinstance(condition, str):
        raise ValueError(f"unsupported stride condition: {condition!r}")
    fields = condition.split(":")
    if len(fields) != 4 or fields[0] not in ("range", "range_if_constant"):
        raise ValueError(f"unsupported stride condition: {condition}")
    try:
        low, high, step = (int(field) for field in fields[1:])
    except ValueError:
        raise ValueError(f"malformed stride condition: {condition}") from None
    if low > high or step <= 0:
        raise ValueError(f"empty stride condition: {condition}")
    return fields[0], low, high, step


def _condition_stride(rule):
    condition = dict(rule.operand_conditions).get("row_stride")
    if condition is None:
        return 3
    kind, low, high, step = _stride_condition(condition)
    if kind == "exact":
        return low
    start = max(low, 1)
    value = ((start + step - 1) // step) * step
    if not low <= value <= high:
        value = ((low + step - 1) // step) * step
    if not low <= value <= high:
        raise ValueError(f"{rule.pattern}: empty stride witness domain")
    return value


def witnesses(rule):
    """Choose constants that satisfy this rule's declared matching conditions.

    The offset is selected from the destination's ptr/memref ABI: the base is a
    function argument with zero remainder, and a memref first element adds its
    static descriptor offset.  The previous element-offset-only witness could
    accept ``aligned32`` while the real byte address (base + offset * width)
    was unaligned.
    """
    stride = _condition_stride(rule)
    offset = _witness_offset(rule)
    check_conditions(rule, offset, stride)
    return offset, stride


def check_conditions(rule, offset, stride):
    """Fail closed on conditions the witness does not satisfy or cannot model."""
    for name, condition in rule.operand_conditions:
        if name == "row_stride":
            kind, low, high, step = _stride_condition(condition)
            if kind == "range_if_constant" and not isinstance(stride, int):
                raise ValueError(f"{rule.pattern}: witness stride is not constant")
            if not low <= stride <= high or (step is not None and stride % step):
                raise ValueError(
                    f"{rule.pattern}: witness stride {stride} violates {condition}")
        elif name in ("destination,offset", "offset", "destination"):
            if not isinstance(condition, str):
                raise ValueError(f"{rule.pattern}: unsupported address condition")
            if not _address_accepts(condition, rule, offset):
                raise ValueError(
                    f"{rule.pattern}: witness offset {offset} gives address "
                    f"{_address_bytes(rule, offset)} which violates {condition}")
        else:
            raise ValueError(
                f"{rule.pattern}: unchecked operand condition {name}={condition}")


def _port_kind(spec):
    if isinstance(spec, (IdentityMemRefSpec, ContiguousMemRefSpec)):
        return "memref", spec.type, type(spec)
    return "scalar", spec.type, type(spec)


def check_candidate_signature(root, candidate):
    """The selected ID must preserve everything except the bridged value layout."""
    if candidate.op != root.op:
        raise ValueError(
            f"{root.pattern}: selected candidate op {candidate.op} != {root.op}")
    if candidate.count != root.count:
        raise ValueError(
            f"{root.pattern}: selected candidate count {candidate.count} != {root.count}")
    if tuple(candidate.attributes) != tuple(root.attributes):
        raise ValueError(f"{root.pattern}: selected candidate attributes differ")
    if tuple(candidate.results) != tuple(root.results):
        raise ValueError(f"{root.pattern}: selected candidate result signature differs")
    if candidate.attribute_conditions or candidate.state_conditions:
        raise ValueError(
            f"{root.pattern}: selected candidate has unchecked attribute/state conditions")
    roots, selected = tuple(root.sources), tuple(candidate.sources)
    if len(roots) != len(selected) or len(roots) < 4:
        raise ValueError(f"{root.pattern}: selected candidate operand arity differs")
    if (roots[0].element != selected[0].element or
            roots[0].count != selected[0].count):
        raise ValueError(f"{root.pattern}: selected candidate value element/count differs")
    for index in range(1, len(roots)):
        if _port_kind(roots[index]) != _port_kind(selected[index]):
            raise ValueError(
                f"{root.pattern}: selected candidate port {index} type differs")
    check_conditions(candidate, *witnesses(candidate))


def bind_scalars(text, names, values):
    """Bind the named scalar ABI ports to constants without changing the ABI."""
    header, body = text.split("{", 1)
    declarations = []
    for index, (name, value) in enumerate(zip(names, values)):
        replacement = f"%witness{index}"
        body = re.sub(re.escape(name) + r"(?![A-Za-z0-9_])", replacement, body)
        declarations.append(f'  {replacement} = arith.constant {value} : index')
    return header + "{\n" + "\n".join(declarations) + body
