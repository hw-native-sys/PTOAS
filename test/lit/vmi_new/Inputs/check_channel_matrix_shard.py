# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run one shard of the split/merge channel matrix without changing its checkers.

The existing checkers expose ``snapshot``/``check`` over the complete 400-cell
domain.  This adapter validates that full domain, selects the manifest shard by
stable cell ID, limits ``cells()`` for the snapshot phase, verifies the baseline
cell set for the check phase, and writes a phase record.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matrix_shard

MATRIX = "channel_split_matrix"
EXPECTED_CELLS = 400
PHASES = ("split-snapshot", "split-check", "merge-snapshot", "merge-check")


def cell_id(cell) -> str:
    return "|".join(str(part) for part in cell)


def modules():
    import check_vmipat_channel_merge as merge
    import check_vmipat_channel_split as split

    return {"split": split, "merge": merge}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=PHASES)
    parser.add_argument("tool")
    parser.add_argument("baseline", type=Path)
    matrix_shard.add_shard_arguments(parser)
    args = parser.parse_args()
    if args.shard_index is None or args.shard_count is None:
        parser.error("--shard-index and --shard-count are required for the sharded channel matrix")
    imported = modules()
    cells = imported["split"].cells()
    ids = [cell_id(cell) for cell in cells]
    plan = matrix_shard.plan_shard(MATRIX, ids, args.shard_index, args.shard_count,
                                   expected_count=EXPECTED_CELLS)
    by_id = {cell_id(cell): cell for cell in cells}
    selected = [by_id[rule_id] for rule_id in plan.rule_ids]
    target = imported["split" if args.phase.startswith("split-") else "merge"]
    if args.phase.endswith("-snapshot"):
        original = target.cells
        target.cells = lambda: selected
        try:
            target.snapshot(args.tool, args.baseline)
        finally:
            target.cells = original
    else:
        try:
            records = json.loads(args.baseline.read_text())
        except (OSError, json.JSONDecodeError) as error:
            raise SystemExit(f"invalid baseline {args.baseline}: {error}") from error
        actual = {cell_id(tuple(row["cell"])) for row in records}
        if actual != set(plan.rule_ids):
            raise SystemExit(
                f"{args.phase}: baseline covers {len(actual)} cells, expected "
                f"{plan.rule_count} shard cells")
        target.check(args.tool, args.baseline)
    if args.shard_record:
        matrix_shard.write_record(args.shard_record, plan, phases=(args.phase,))
    print(plan.marker(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
