# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Two-domain sharding for the exhaustive ensure_layout matrices.

The graph phase has one stable ID per registered candidate (53121).  The strict
phase is keyed by the logical signature (49075) because the generator registers
two candidates for 4046 signatures.  Natural coverage selects one
representative per signature; forced coverage expands *every* candidate of the
selected signatures.  The two domains therefore have different counts and must
never be forced into one ID domain.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matrix_shard

GRAPH_MATRIX = "ensure_layout_graphs"
EXPECTED_GRAPH_RULES = 53121
EXPECTED_SIGNATURES = 49075

# The manifest phase label -> ordered sub-phases each checker reports.
GRAPH_PHASE = {"graph": ("graph", "semantics", "physical")}
STRICT_NATURAL_PHASE = {"strict-natural": ("strict-natural",)}
STRICT_FORCED_PHASE = {"strict-forced": ("strict-forced",)}


def signature_key(rule):
    """Return the semantic root signature used by the native checker."""
    source, result = rule.sources[0], rule.results[0]
    return rule.count, source.element, source.layout, result.layout


def signature_id(rule) -> str:
    """Return a stable, printable ID for one logical ensure_layout signature."""
    count, element, source_layout, result_layout = signature_key(rule)
    return f"{count}|{element}|{source_layout}|{result_layout}"


def matrix_for_phase(mode: str, selection: str) -> str:
    return f"ensure_layout_{mode}_{selection}"


def signature_groups(rules, expected_signatures: int | None = EXPECTED_SIGNATURES,
                     expected_candidates: int | None = EXPECTED_GRAPH_RULES):
    """Validate the complete signature/candidate domain before any slicing."""
    groups: dict[str, list] = {}
    patterns: set[str] = set()
    for rule in rules:
        pattern = getattr(rule, "pattern", None)
        if not isinstance(pattern, str) or not pattern:
            raise matrix_shard.MatrixShardError(
                "every ensure_layout candidate must expose a nonempty stable 'pattern' ID")
        if pattern in patterns:
            raise matrix_shard.MatrixShardError(f"duplicate ensure_layout candidate ID: {pattern}")
        patterns.add(pattern)
        groups.setdefault(signature_id(rule), []).append(rule)
    if expected_signatures is not None and len(groups) != expected_signatures:
        raise matrix_shard.MatrixShardError(
            f"ensure_layout domain has {len(groups)} signatures, expected {expected_signatures}")
    candidates = sum(len(group) for group in groups.values())
    if expected_candidates is not None and candidates != expected_candidates:
        raise matrix_shard.MatrixShardError(
            f"ensure_layout domain has {candidates} candidates, expected {expected_candidates}")
    return groups


def validate_graph_domain(rules, expected_count: int = EXPECTED_GRAPH_RULES):
    """Validate every graph-phase candidate ID before selecting a shard."""
    ids = [getattr(rule, "pattern", None) for rule in rules]
    if any(not isinstance(rule_id, str) or not rule_id for rule_id in ids):
        raise matrix_shard.MatrixShardError(
            "every ensure_layout candidate must expose a nonempty stable 'pattern' ID")
    return matrix_shard.validate_domain(ids, expected_count)


def _shard_flags(args):
    return getattr(args, "shard_index", None), getattr(args, "shard_count", None)


def resolve_graph(rules, args):
    """Select the graph-phase shard after validating all 53121 candidates."""
    validate_graph_domain(rules)
    return matrix_shard.resolve_shard(GRAPH_MATRIX, rules, args,
                                      expected_count=EXPECTED_GRAPH_RULES)


def resolve_signatures(groups, args, mode: str, selection: str):
    """Select one signature shard after validating all 49075 signatures."""
    index, count = _shard_flags(args)
    matrix_shard.validate_domain(groups, EXPECTED_SIGNATURES)
    if index is None and count is None:
        return None, tuple(groups)
    if index is None or count is None:
        raise matrix_shard.MatrixShardError(
            "--shard-index and --shard-count must be used together")
    matrix = matrix_for_phase(mode, selection)
    plan = matrix_shard.plan_shard(matrix, tuple(groups), index, count,
                                   expected_count=EXPECTED_SIGNATURES)
    return plan, plan.rule_ids


def add_shard_arguments(parser: argparse.ArgumentParser) -> None:
    matrix_shard.add_shard_arguments(parser)


def write_record(path, plan, *, phases, **extra) -> None:
    """Write the shared record, then attach phase-specific counters."""
    if plan is None or path is None:
        return
    matrix_shard.write_record(path, plan, phases=phases)
    if extra:
        record = json.loads(Path(path).read_text())
        record.update(extra)
        matrix_shard.write_json(path, record)
