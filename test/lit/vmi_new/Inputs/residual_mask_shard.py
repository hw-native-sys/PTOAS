# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Stable matrix name and phase contract for the residual ensure-mask domain.

The complete domain is 23556 registered candidates and 47112 independent
semantic evaluations (two payload modes per candidate).  Every phase runs the
same complete-domain equality/uniqueness validation before it selects a shard,
so a shard can never hide a missing or duplicate candidate.

Phase sub-checks:

* ``domain``     -- complete registry/signature set equality and uniqueness;
* ``semantics``  -- both independent predicate payloads for the shard rules;
* ``physical``   -- direct lowering of the explicit physical graphs;
* ``direct-<mode>``   -- direct lowering of the logical roots and byte comparison;
* ``assigned-<mode>`` -- layout assignment followed by lowering and byte comparison.

The ``graph`` phase has no logical-root checks, exactly like the original
monolithic test.  The ``strict`` and ``default`` phases keep both the direct
lowering and the assignment-then-lowering original comparisons.  Their
sub-phase labels are mode-specific so a strict phase record cannot be passed
off as the default phase (and vice versa).
"""

from __future__ import annotations

import matrix_shard

MATRIX = "residual_mask_matrix"
EXPECTED_CANDIDATES = 23556
EXPECTED_SEMANTICS = 47112
SHARD_COUNT = 64

GRAPH = "graph"
STRICT = "strict"
DEFAULT = "default"

# Single source of truth: the fixed family contract is public in
# matrix_shard.FAMILY_PHASES.  Do not copy the phase/sub-phase tuples here: a
# manifest that drops or relabels a phase must be rejected by
# matrix_shard.manifest_phases against this family entry.
PHASES = matrix_shard.family_phases(MATRIX)
if PHASES is None:
    raise matrix_shard.MatrixShardError(
        f"{MATRIX!r} is missing from matrix_shard.FAMILY_PHASES")


def phase_label(root_mode: str | None) -> str:
    """Map the checker ``--root-mode`` value to the manifest phase label."""
    label = root_mode or GRAPH
    if label not in PHASES:
        raise matrix_shard.MatrixShardError(f"unknown residual-mask phase {label!r}")
    return label


def phase_subchecks(root_mode: str | None) -> tuple[str, ...]:
    """Return the ordered sub-checks performed by one phase invocation."""
    return PHASES[phase_label(root_mode)]
