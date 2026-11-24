# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent constant producer signature and executable-attribute contract.

The finite user domain is enumerated here rather than by importing
``patterns.constants.layouts``.  The signature set is exact, and every element
is classified as either executable or blocked with a concrete reason.  Blocked
signatures are constructed only as negative test fixtures; production excludes
them instead of reinterpreting them as another storage contract.
"""

from type_expansion import STORAGE_BITS

LEGAL_COUNTS = (1, 2, 4, 8, 64, 128, 256)

# Independently enumerate the native scalar-vdup element contract.
EXECUTABLE_ELEMENTS = frozenset((
    "f16", "bf16", "f32", "i8", "si8", "ui8",
    "i16", "si16", "ui16", "i32", "si32", "ui32",
))

BLOCKED_ELEMENT_REASONS = {
    **{element: "native vdup rejects FP8 result element mask granularity"
       for element in STORAGE_BITS if element.startswith("f8")},
    "tf32": ("APFloat semFloatTF32 bitcastToAPInt() is 19 bits while the "
             "physical storage carrier is 32 bits; there is no approved "
             "19-to-32-bit storage encoding"),
    **{
        element: ("nonbuiltin element parses as DenseStringElementsAttr "
                  "(string splat), not per-lane storage bits")
        for element in STORAGE_BITS if element.startswith("!pto.")
    },
}

EXPECTED_EXECUTABLE_SIGNATURES = 1356
EXPECTED_BLOCKED_SIGNATURES = 1469
EXPECTED_GENERIC_CANDIDATES = 0
EXPECTED_SPLAT_CANDIDATES = 1356
EXPECTED_EXECUTABLE_CANDIDATES = 1356
EXPECTED_CANDIDATES = 1356

GENERIC_CONDITIONS = (("value", "dense_non_splat"),)
SPLAT_CONDITIONS = (("value", "dense_splat"),)
ALLOWED_CONDITIONS = frozenset({SPLAT_CONDITIONS})


def physical_layouts(count):
    """Enumerate the finite layout domain without importing a pattern family."""
    candidates = [("contiguous", "c"),
                  ("contiguous, lane_stride = 2", "ls2"),
                  ("contiguous, lane_stride = 4", "ls4")]
    for factor in (2, 4):
        for stride in (1, 2, 4):
            suffix = f"d{factor}" if stride == 1 else f"d{factor}ls{stride}"
            layout = f"deinterleaved = {factor}"
            if stride != 1:
                layout += f", lane_stride = {stride}"
            candidates.append((layout, suffix))
        candidates.append((f"block_deinterleaved = {factor}", f"bd{factor}"))
    if count in (1, 2, 4, 8):
        for slots in (0, 1, 8):
            for stride in (1, 2, 4):
                if slots == 0:
                    layout = f"num_groups = {count}"
                    suffix = f"g{count}"
                else:
                    layout = f"num_groups = {count}, slots = {slots}"
                    suffix = f"g{count}s{slots}"
                if stride != 1:
                    layout += f", lane_stride = {stride}"
                    suffix += f"ls{stride}"
                candidates.append((layout, suffix))
    return tuple(candidates)


def expected_signatures():
    """Return (executable, blocked) sets of (count, element, layout)."""
    executable = set()
    blocked = set()
    for count in LEGAL_COUNTS:
        for layout, _ in physical_layouts(count):
            for element in STORAGE_BITS:
                signature = (count, element, layout)
                (executable if element in EXECUTABLE_ELEMENTS
                 else blocked).add(signature)
    if len(executable) != EXPECTED_EXECUTABLE_SIGNATURES:
        raise ValueError(f"executable constant domain changed: {len(executable)}")
    if len(blocked) != EXPECTED_BLOCKED_SIGNATURES:
        raise ValueError(f"blocked constant domain changed: {len(blocked)}")
    return executable, blocked


def expected_candidates():
    """Only executable splat signatures enter the production catalog."""
    executable, _ = expected_signatures()
    return {signature: frozenset({SPLAT_CONDITIONS}) for signature in executable}


def candidate_conditions(rule):
    """Normalize a rule's attribute conditions for identity comparison."""
    return tuple(tuple(pair) for pair in rule.attribute_conditions)


def check_constant_contract(rules):
    """Require exactly one splat candidate per native executable signature."""
    constant_rules = [rule for rule in rules if rule.op == "pto.vmi.constant"]
    actual = {}
    for rule in constant_rules:
        signature = (rule.count, rule.results[0].element,
                     rule.results[0].layout)
        conditions = candidate_conditions(rule)
        if conditions not in ALLOWED_CONDITIONS:
            raise ValueError(
                "unsupported constant candidate conditions: "
                f"{rule.pattern} {conditions}")
        actual.setdefault(signature, set()).add(conditions)
    if sum(len(conditions) for conditions in actual.values()) != len(constant_rules):
        raise ValueError(
            "duplicate constant producer candidate: signature and attribute "
            "conditions must jointly identify a candidate")

    expected = expected_candidates()
    missing = set(expected) - set(actual)
    extra = set(actual) - set(expected)
    if missing or extra:
        raise ValueError("constant producer domain mismatch: "
                         f"missing={sorted(missing)[:4]} "
                         f"extra={sorted(extra)[:4]}")
    for signature, wanted in expected.items():
        got = actual[signature]
        if got != wanted:
            raise ValueError(
                "constant candidate conditions mismatch: "
                f"{signature} missing={sorted(wanted - got)} "
                f"extra={sorted(got - wanted)}")

    executable, blocked = expected_signatures()
    if len(constant_rules) != EXPECTED_EXECUTABLE_CANDIDATES:
        raise ValueError("constant candidate count changed")
    if {element for _, element, _ in executable | blocked} != set(STORAGE_BITS):
        raise ValueError("constant producer element domain changed")
    if (set(BLOCKED_ELEMENT_REASONS) | EXECUTABLE_ELEMENTS) != set(STORAGE_BITS):
        raise ValueError("constant element classification is incomplete")
    return executable, blocked
