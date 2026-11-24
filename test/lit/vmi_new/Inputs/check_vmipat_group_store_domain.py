# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent finite-domain oracle for the complete grouped-store catalog.

This is a cheap, source-level acceptance gate: it derives the expected exact,
packed and new optimized row-stream signatures from the public contract instead
of trusting the generator's current counts.  In particular, for every legal
logical count N the operation attribute ``num_groups`` is the full set of
positive divisors of N; the finite 1/2/4/8 ``num_groups`` spelling is only a
layout-label contract.  The expected exact and packed key sets are compared
element by element, so a dropped g16/32/64/128/256 row, layout or pointer/
memref port fails even when a total happens to match.

The default-catalog membership check is source-level only.  It does not replace
the runtime ``--default-roots`` gates in the exact, packed and optimized root
checkers.
"""

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/vmipat-gen"))

import vmipat_gen as g  # noqa: E402
from patterns import group_store  # noqa: E402
from vmipat_framework import ContiguousMemRefSpec, IdentityMemRefSpec  # noqa: E402
from registration_test_support import REGISTERED_IDS

LEGAL_COUNTS = (1, 2, 4, 8, 64, 128, 256)
GROUP_LABEL_COUNTS = (1, 2, 4, 8)
NEW_LARGE_COUNTS = (64, 128, 256)
STORAGE_ELEMENTS = (
    "f8E4M3", "f8E4M3FN", "f8E4M3FNUZ", "f8E4M3B11FNUZ",
    "f8E5M2", "f8E5M2FNUZ", "!pto.hif8", "!pto.f8E8M0",
    "!pto.f4E1M2x2", "!pto.f4E2M1x2", "i8", "si8", "ui8",
    "f16", "bf16", "!pto.hif8x2", "si16", "ui16", "i16",
    "f32", "tf32", "si32", "ui32", "i32", "!pto.bf16x2",
)
MEMREF_INCOMPATIBLE_ELEMENTS = ("!pto.hif8x2", "!pto.bf16x2")
PACKED_SOURCES = ("i32", "si32", "ui32")
PACKED_DESTINATIONS = ("i8", "si8", "ui8")

EXPECTED_EXACT = 22272
EXPECTED_EXACT_POINTERS = 11600
EXPECTED_PACKED = 8352
EXPECTED_OPTIMIZED = 3472
EXPECTED_LARGE_ROWS = 576


def operation_groups(count):
    """Every positive divisor accepted as the operation attribute."""
    return tuple(group for group in range(1, count + 1) if count % group == 0)


def layout_domain(count):
    """Dense layouts plus the finite group-label layouts for N=1/2/4/8."""
    layouts = ["contiguous", "contiguous, lane_stride = 2",
               "contiguous, lane_stride = 4"]
    for factor in (2, 4):
        for stride in (1, 2, 4):
            suffix = f", lane_stride = {stride}" if stride != 1 else ""
            layouts.append(f"deinterleaved = {factor}{suffix}")
        layouts.append(f"block_deinterleaved = {factor}")
    if count in GROUP_LABEL_COUNTS:
        for stride in (1, 2, 4):
            suffix = f", lane_stride = {stride}" if stride != 1 else ""
            layouts.append(f"num_groups = {count}{suffix}")
        for slots in (1, 8):
            for stride in (1, 2, 4):
                suffix = f", lane_stride = {stride}" if stride != 1 else ""
                layouts.append(f"num_groups = {count}, slots = {slots}{suffix}")
    return tuple(layouts)


def is_memref(spec):
    return isinstance(spec, (IdentityMemRefSpec, ContiguousMemRefSpec))


def destination_element(spec):
    return spec.type.split("<", 1)[1].split(",", 1)[0]


def exact_key(rule):
    return (rule.count, rule.sources[0].element, rule.sources[0].layout,
            dict(rule.attributes)["num_groups"], is_memref(rule.sources[1]))


def packed_key(rule):
    return (rule.count, rule.sources[0].element,
            destination_element(rule.sources[1]), rule.sources[0].layout,
            dict(rule.attributes)["num_groups"], is_memref(rule.sources[1]))


def exact_domain():
    return {(count, element, layout, groups, memref)
            for count in LEGAL_COUNTS
            for element in STORAGE_ELEMENTS
            for layout in layout_domain(count)
            for groups in operation_groups(count)
            for memref in (False, True)
            if not memref or element not in MEMREF_INCOMPATIBLE_ELEMENTS}


def packed_domain():
    return {(count, source, destination, layout, groups, memref)
            for count in LEGAL_COUNTS
            for layout in layout_domain(count)
            for groups in operation_groups(count)
            for source in PACKED_SOURCES
            for destination in PACKED_DESTINATIONS
            for memref in (False, True)}


def expected_large_rows():
    return {(count, groups, element, memref)
            for count in NEW_LARGE_COUNTS
            for groups in operation_groups(count) if groups > 8
            for element in STORAGE_ELEMENTS
            for memref in (False, True)
            if not memref or element not in MEMREF_INCOMPATIBLE_ELEMENTS}


def require_equal(label, actual, expected):
    if actual == expected:
        return
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    raise ValueError(f"{label} mismatch: missing={len(missing)} extra={len(extra)} "
                     f"first_missing={missing[:2]} first_extra={extra[:2]}")


def main():
    registry = g.Registry(g.LEGAL_ELEMENT_COUNTS)
    group_store.register(registry.pattern, g.VReg, g.Scalar, g.N, None,
                         g.physical_type)
    rules = registry.rules
    if len({rule.pattern for rule in rules}) != len(rules):
        raise ValueError("duplicate grouped-store pattern identifiers")

    exact = [rule for rule in rules if rule.pattern.startswith("gstore_exact_")]
    packed = [rule for rule in rules if rule.pattern.startswith("gstore_packed_exact_")]
    optimized = [rule for rule in rules
                 if not rule.pattern.startswith(("gstore_exact_", "gstore_packed_exact_"))]
    if len(rules) != EXPECTED_EXACT + EXPECTED_PACKED + EXPECTED_OPTIMIZED:
        raise ValueError(f"grouped-store total={len(rules)}")
    if (len(exact), len(packed), len(optimized)) != (
            EXPECTED_EXACT, EXPECTED_PACKED, EXPECTED_OPTIMIZED):
        raise ValueError(f"family sizes differ: exact={len(exact)} "
                         f"packed={len(packed)} optimized={len(optimized)}")
    require_equal("exact domain", {exact_key(rule) for rule in exact}, exact_domain())
    packed_actual = {packed_key(rule) for rule in packed}
    require_equal("packed domain", packed_actual, packed_domain())

    exact_pointers = sum(not is_memref(rule.sources[1]) for rule in exact)
    exact_memrefs = len(exact) - exact_pointers
    packed_pointers = sum(not is_memref(rule.sources[1]) for rule in packed)
    packed_memrefs = len(packed) - packed_pointers
    if exact_pointers != EXPECTED_EXACT_POINTERS:
        raise ValueError(f"exact pointer rows={exact_pointers}")
    if (packed_pointers, packed_memrefs) != (EXPECTED_PACKED // 2,) * 2:
        raise ValueError(f"packed pointer/memref rows={packed_pointers}/{packed_memrefs}")

    large_rows = [rule for rule in optimized
                  if dict(rule.attributes)["num_groups"] > 8]
    large_actual = {(rule.count, dict(rule.attributes)["num_groups"],
                     rule.sources[0].element, is_memref(rule.sources[1]))
                    for rule in large_rows}
    require_equal("optimized large-group rows", large_actual,
                  expected_large_rows())
    if len(large_rows) != EXPECTED_LARGE_ROWS:
        raise ValueError(f"optimized large-group rows={len(large_rows)}")
    for rule in large_rows:
        if "_rows_stream" not in rule.pattern or rule.sources[0].layout != "contiguous":
            raise ValueError(f"{rule.pattern}: large group is not a contiguous row stream")

    expected_ids = {rule.pattern for rule in rules}
    missing_default = expected_ids - REGISTERED_IDS
    missing_relation = expected_ids - REGISTERED_IDS
    if missing_default or missing_relation:
        raise ValueError("grouped-store default catalog is incomplete: "
                         f"lowering_missing={len(missing_default)} "
                         f"relation_missing={len(missing_relation)}")

    group_counts = Counter(dict(rule.attributes)["num_groups"] for rule in rules)
    groups = sorted(group_counts)
    expected_groups = sorted({group for count in LEGAL_COUNTS
                              for group in operation_groups(count)})
    if groups != expected_groups:
        raise ValueError(f"operation group domain differs: {groups}")
    layout_counts = [len(layout_domain(count)) for count in LEGAL_COUNTS]
    print("GROUP_STORE_DOMAIN "
          f"exact={len(exact)} exact_ptr={exact_pointers} exact_memref={exact_memrefs} "
          f"packed={len(packed)} packed_ptr={packed_pointers} packed_memref={packed_memrefs} "
          f"optimized={len(optimized)} optimized_base={len(optimized) - len(large_rows)} "
          f"large_group_rows={len(large_rows)} rules={len(rules)} "
          f"groups={','.join(map(str, groups))} "
          f"layouts={','.join(map(str, layout_counts))} "
          "domain=independent default_ids=complete", flush=True)


if __name__ == "__main__":
    main()
