# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Sharding for the group-broadcast-load build and unassigned phases.

The build phase is keyed by the 17952 registered candidate IDs.  The unassigned
phase is keyed by the 1632 layout-free logical signatures: one ID owns every
concrete layout candidate that lowers to the same layout-free root, so a shard
must carry all of those candidates for assignment to stay legal.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matrix_shard

ROOTS_MATRIX = "group_broadcast_load"
UNASSIGNED_MATRIX = "group_broadcast_load_unassigned"
EXPECTED_ROOTS_RULES = 17952
EXPECTED_UNASSIGNED_SIGNATURES = 1632

BUILD_PHASE = {"build": ("forced-roots", "assigned-roots")}
UNASSIGNED_PHASE = {"unassigned": ("unassigned",)}


def unassigned_id(element: str, count: int, groups: int, memory: bool) -> str:
    return f"{element}|{int(count)}|{int(groups)}|{int(bool(memory))}"


def unassigned_groups(rules, key_fn, root_fn,
                      expected_signatures: int = EXPECTED_UNASSIGNED_SIGNATURES,
                      expected_rules: int = EXPECTED_ROOTS_RULES):
    """Validate the complete layout-free domain and keep every layout variant."""
    groups: dict[str, dict] = {}
    patterns: set[str] = set()
    for rule in rules:
        pattern = getattr(rule, "pattern", None)
        if not isinstance(pattern, str) or not pattern:
            raise matrix_shard.MatrixShardError(
                "every group broadcast rule must expose a nonempty stable 'pattern' ID")
        if pattern in patterns:
            raise matrix_shard.MatrixShardError(f"duplicate group broadcast candidate ID: {pattern}")
        patterns.add(pattern)
        element, count, groups_count, _layout, memory = key_fn(rule)
        signature = unassigned_id(element, count, groups_count, memory)
        text = root_fn(rule)
        entry = groups.setdefault(signature, {"text": text, "rules": []})
        if entry["text"] != text:
            raise matrix_shard.MatrixShardError(
                f"layout-free signature {signature} has inconsistent logical roots")
        entry["rules"].append(rule)
    if len(groups) != expected_signatures:
        raise matrix_shard.MatrixShardError(
            f"group broadcast unassigned domain has {len(groups)} signatures, "
            f"expected {expected_signatures}")
    if expected_rules is not None and len(patterns) != expected_rules:
        raise matrix_shard.MatrixShardError(
            f"group broadcast domain has {len(patterns)} rules, expected {expected_rules}")
    return groups


def resolve_roots(rules, args):
    """Select the build-phase shard after validating all 17952 candidates."""
    ids = [getattr(rule, "pattern", None) for rule in rules]
    if any(not isinstance(rule_id, str) or not rule_id for rule_id in ids):
        raise matrix_shard.MatrixShardError(
            "every group broadcast rule must expose a nonempty stable 'pattern' ID")
    matrix_shard.validate_domain(ids, EXPECTED_ROOTS_RULES)
    return matrix_shard.resolve_shard(ROOTS_MATRIX, rules, args,
                                      expected_count=EXPECTED_ROOTS_RULES)


def resolve_unassigned(groups, args):
    """Select one layout-free signature shard after validating all 1632 IDs."""
    index = getattr(args, "shard_index", None)
    count = getattr(args, "shard_count", None)
    canonical = matrix_shard.validate_domain(groups, EXPECTED_UNASSIGNED_SIGNATURES)
    if index is None and count is None:
        return None, canonical
    if index is None or count is None:
        raise matrix_shard.MatrixShardError(
            "--shard-index and --shard-count must be used together")
    plan = matrix_shard.plan_shard(UNASSIGNED_MATRIX, canonical, index, count,
                                   expected_count=EXPECTED_UNASSIGNED_SIGNATURES)
    return plan, plan.rule_ids


def add_shard_arguments(parser: argparse.ArgumentParser) -> None:
    matrix_shard.add_shard_arguments(parser)


def write_record(path, plan, *, phases, **extra) -> None:
    if plan is None or path is None:
        return
    matrix_shard.write_record(path, plan, phases=phases)
    if extra:
        record = json.loads(Path(path).read_text())
        record.update(extra)
        matrix_shard.write_json(path, record)
