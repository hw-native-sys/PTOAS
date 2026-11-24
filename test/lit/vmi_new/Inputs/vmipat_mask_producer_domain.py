# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check mask-producer signatures independently of family registration loops.

The finite user domain is enumerated here; the shared arity contract filters
layouts that have no concrete physical mask carrier. This tests registry
coverage, not the correctness of the shared arity contract itself.
"""

from collections import defaultdict

from arity_contract import physical_parts_mask

LEGAL_COUNTS = (1, 2, 4, 8, 64, 128, 256)
BITS = (8, 16, 32)


def physical_layouts(count: int, bits: int):
    """Independent layout enumeration; do not import a pattern family's iterator."""
    candidates = ["contiguous", "contiguous, lane_stride = 2", "contiguous, lane_stride = 4"]
    for key in ("deinterleaved", "block_deinterleaved"):
        for factor in (2, 4):
            for stride in (1, 2, 4):
                layout = f"{key} = {factor}"
                if stride != 1:
                    layout += f", lane_stride = {stride}"
                candidates.append(layout)
    for groups in (1, 2, 4, 8):
        if count != groups:
            continue
        for slots in (1, 8):
            for stride in (1, 2, 4):
                layout = f"num_groups = {groups}, slots = {slots}"
                if stride != 1:
                    layout += f", lane_stride = {stride}"
                candidates.append(layout)
        for stride in (1, 2, 4):
            layout = f"num_groups = {groups}"
            if stride != 1:
                layout += f", lane_stride = {stride}"
            candidates.append(layout)
    for layout in candidates:
        try:
            physical_parts_mask(count, f"b{bits}", layout)
        except ValueError:
            continue
        yield layout, "independent"


def divisors(count: int):
    return tuple(value for value in (1, 2, 4, 8) if count % value == 0)


def expected_signatures():
    constant = set()
    group_mask = set()
    # Native vusqz requires one complete contiguous result/mask carrier.
    prefix = {(2048 // bits, bits, "contiguous") for bits in BITS}
    for count in LEGAL_COUNTS:
        for bits in BITS:
            for layout, _ in physical_layouts(count, bits):
                constant.add((count, bits, layout))
                for groups in divisors(count):
                    group_mask.add((count, bits, layout, groups, count // groups))
    return constant, group_mask, prefix



def check_mask_producer_domain(rules, roots=None):
    """Reject missing or extra signatures even when total counts stay unchanged."""
    constant, group_mask, prefix = expected_signatures()
    expected = {
        "pto.vmi.constant_mask": constant,
        "pto.vmi.create_group_mask": group_mask,
        "pto.vmi.active_prefix_index": prefix,
    }
    selected = set(expected) if roots is None else set(roots)
    expected = {root: signatures for root, signatures in expected.items()
                if root in selected}
    actual = defaultdict(set)
    mask_branches = defaultdict(set)
    group_branches = defaultdict(set)
    for rule in rules:
        if rule.op not in expected:
            continue
        result = rule.results[0]
        bits = (int(str(result.element).removeprefix("i"))
                if rule.op == "pto.vmi.active_prefix_index"
                else int(result.granularity[1:]))
        signature = (rule.count, bits, result.layout)
        if rule.op == "pto.vmi.create_group_mask":
            attrs = dict(rule.attributes)
            signature += (int(attrs["num_groups"]),
                          int(str(attrs["group_size"]).split()[0]))
        if rule.op == "pto.vmi.create_group_mask":
            condition = tuple(rule.operand_conditions)
            if condition in group_branches[signature]:
                raise ValueError(f"duplicate group-mask candidate: {signature} {condition}")
            group_branches[signature].add(condition)
        actual[rule.op].add(signature)
        if rule.op == "pto.vmi.constant_mask":
            condition = tuple(rule.attribute_conditions)
            if signature in mask_branches[condition]:
                raise ValueError(f"duplicate constant-mask branch: {signature}")
            mask_branches[condition].add(signature)
    for root, signatures in expected.items():
        missing = signatures - actual[root]
        extra = actual[root] - signatures
        if missing or extra:
            raise ValueError(f"{root} domain mismatch: missing={sorted(missing)[:4]} "
                             f"extra={sorted(extra)[:4]}")

    # Native group-prefix semantics clamp active to [0, group_size].
    # Require a disjoint constant partition plus the nonconstant fallback.
    for signature in group_mask if "pto.vmi.create_group_mask" in selected else ():
        size = signature[-1]
        count, bits, layout, _, _ = signature
        dynamic = bits == 32 and "lane_stride" not in layout
        if layout.startswith("deinterleaved"):
            factor = int(layout.split(" = ")[1].split(",")[0])
            dynamic = dynamic and count >= 64 * factor
        elif layout.startswith("block_deinterleaved"):
            dynamic = dynamic and count >= 64
        values = {"range:-9223372036854775808:0:1",
                  f"range:{size}:9223372036854775807:1", *range(1, size)}
        if dynamic:
            values.add("nonconstant")
        wanted = {(("active_elems_per_group", value),) for value in values}
        if group_branches[signature] != wanted:
            raise ValueError(f"group-mask condition partition mismatch: {signature}")

    branches = {
        (("value", "dense_non_splat"),): {item for item in constant if item[0] > 1},
        (("value", "dense_bool_splat:true"),): constant,
        (("value", "dense_bool_splat:false"),): constant,
    }
    if "pto.vmi.constant_mask" in selected and dict(mask_branches) != branches:
        raise ValueError("constant-mask attribute branch domain mismatch")
