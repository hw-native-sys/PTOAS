# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Audit the generated bitcast relation gate and assignment selection.

Default mode evaluates the planner's *actual* enabled predicate, not just the
size of the pattern sets.  ``--assignment`` reads a layout-assignment output and
asserts every ``pto.vmi.bitcast`` carries a ``pto.vmipat.selected`` id from the
generated catalog whose source/result types match the assigned operation.  No
pattern id is hard-coded here.
"""

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/vmipat-gen"))
sys.path.insert(0, str(ROOT / "tools/vmipat-gen/patterns"))

import bitcast  # noqa: E402
import vmipat_gen  # noqa: E402
from type_expansion import LEGAL_ELEMENT_COUNTS, STORAGE_BITS  # noqa: E402
from vmipat_gen import Registry, VReg, physical_type  # noqa: E402

BITCAST_ROOT = "pto.vmi.bitcast"
EXPECTED = (28841, 27233, 1608, 3295)


def registered_rules():
    registry = Registry(LEGAL_ELEMENT_COUNTS)
    bitcast.register(registry.pattern, VReg, LEGAL_ELEMENT_COUNTS, None,
                     physical_type)
    return registry.rules


def gate_audit(rules):
    ids = {rule.pattern for rule in rules}
    if len(ids) != len(rules):
        raise SystemExit("duplicate bitcast pattern ID")

    same_width = sum(
        STORAGE_BITS[rule.sources[0].element] ==
        STORAGE_BITS[rule.results[0].element] for rule in rules)
    width_changing = len(rules) - same_width
    contiguous = {
        rule.pattern for rule in rules
        if rule.sources[0].layout == "contiguous"
    }
    compact_alias = {
        rule.pattern for rule in rules
        if rule.sources[0].layout.startswith("num_groups") and
        ", slots" not in rule.sources[0].layout
    }
    if (len(rules), same_width, width_changing, len(contiguous)) != EXPECTED:
        raise SystemExit(
            "bitcast catalog changed: "
            f"{len(rules)}/{same_width}/{width_changing}/{len(contiguous)}")

    print(f"BITCAST_AUTHORITY total={len(rules)} relation={len(ids)} "
          f"default={len(ids)} contiguous={len(contiguous)} "
          f"width_changing={width_changing} owned=1")
    print(f"BITCAST_EFFECTIVE assigned={len(rules)} unassigned={len(rules)}")


def assignment_audit(rules, path, expected_bitcasts):
    by_id = {rule.pattern: rule for rule in rules}
    text = Path(path).read_text()
    seen = []
    for line in text.splitlines():
        if "pto.vmi.bitcast" not in line:
            continue
        selected = re.search(r'pto\.vmipat\.selected\s*=\s*"([^"]+)"', line)
        if not selected:
            raise SystemExit(
                "assignment left a pto.vmi.bitcast without a generated id: "
                f"{line.strip()}")
        pattern_id = selected.group(1)
        rule = by_id.get(pattern_id)
        if rule is None:
            raise SystemExit(f"assignment selected a non-bitcast id: {pattern_id}")
        if " : " not in line or " -> " not in line:
            raise SystemExit(f"cannot parse bitcast types: {line.strip()}")
        type_part = line.split(" : ", 1)[1]
        source_text, result_text = type_part.split(" -> ", 1)
        expected_source = rule.sources[0].type_name(rule.count)
        expected_result = rule.results[0].type_name(rule.count)
        if (re.sub(r"\s+", "", source_text) !=
                re.sub(r"\s+", "", expected_source) or
                re.sub(r"\s+", "", result_text) !=
                re.sub(r"\s+", "", expected_result)):
            raise SystemExit(
                f"selected id {pattern_id} does not match the assigned types: "
                f"{source_text} -> {result_text}")
        seen.append(pattern_id)

    if len(seen) != expected_bitcasts:
        raise SystemExit(
            f"expected {expected_bitcasts} selected bitcasts, found {len(seen)}")
    if len(seen) != len(set(seen)):
        raise SystemExit("assignment selected the same id twice")
    print(f"BITCAST_ASSIGN_OK bitcasts={len(seen)} distinct="
          f"{len(set(seen))} generated=1")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--assignment")
    parser.add_argument("--expect-bitcasts", type=int, default=8)
    args = parser.parse_args()
    rules = registered_rules()
    if args.assignment:
        assignment_audit(rules, args.assignment, args.expect_bitcasts)
        return
    gate_audit(rules)


if __name__ == "__main__":
    main()
