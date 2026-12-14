# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check safe coalescing beside a proven shifted Mat prefetch protocol.

Compilation lives in lit RUN lines. This checker reads the exact compiler
outputs and replays both roots, including the external prefill's static event.
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re

from check_multi_tile_nested_and_mixed_slot import blocks, dynamic_ids, events, function_lines, require
from check_multi_tile_rotation_protocol import check_prefetch
from check_slot_sync_protocol import phase_groups


def check_groups(text, enabled):
    before = phase_groups(text, "After Remove Redundant Sync")
    after = phase_groups(text, "After Slot Event Deduplication")
    pairs = defaultdict(Counter)
    for (_, _, kind, index, lanes), count in after.items():
        require(lanes == 2, "prefetch: a retained FREE family lost a lane")
        pairs[index][kind] += count
    require(len(pairs) == (2 if enabled else 5), "prefetch: unexpected FREE family count after dedup")
    require(all(pair == Counter({"set_flag": 1, "wait_flag": 1}) for pair in pairs.values()),
            "prefetch: dedup left an unpaired family")
    if enabled:
        require(all(before[row] == count for row, count in after.items()),
                "prefetch: a surviving endpoint changed placement or demand")
    else:
        require(before == after, "prefetch: disabled dedup changed endpoint lifetime")


def compute_sequence(cpp):
    return re.findall(r"\b(TLOAD|TEXTRACT|TMOV|TMATMUL_ACC|TMATMUL|TSTORE)\(", cpp)


def collect_distinct_ids(id_maps):
    distinct = set()
    for ids in id_maps:
        distinct.update(ids)
    return distinct


def check_ready_pairs(text):
    """Loop-wide leases must not preserve a duplicate same-root READY family."""
    lines = function_lines(text, "shifted_prefetch")
    begin, end = blocks(lines, "scf.for ")[0]
    sets = events(lines, "set_flag_dyn", "MTE2", "MTE1")
    waits = events(lines, "wait_flag_dyn", "MTE2", "MTE1")
    sets = [index for index in sets if begin < index < end]
    waits = [index for index in waits if begin < index < end]
    require(len(sets) == len(waits) == 2,
            "prefetch: expected one same-root and one rotating-ahead dynamic READY pair")
    set_maps = Counter(dynamic_ids(lines, index) for index in sets)
    wait_maps = Counter(dynamic_ids(lines, index) for index in waits)
    distinct_ids = collect_distinct_ids(set_maps)
    require(set_maps == wait_maps and len(set_maps) == 2 and all(len(ids) == 2 for ids in set_maps) and
            len(distinct_ids) == 4,
            "prefetch: READY families lost distinct matching two-lane ID maps")


def check_free_pairs(text):
    """Emitted loop body must retain both surviving two-lane dynamic FREE pairs."""
    lines = function_lines(text, "shifted_prefetch")
    begin, end = blocks(lines, "scf.for ")[0]
    sets = [index for index in events(lines, "set_flag_dyn", "MTE1", "MTE2") if begin < index < end]
    waits = [index for index in events(lines, "wait_flag_dyn", "MTE1", "MTE2") if begin < index < end]
    require(len(sets) == len(waits) == 2,
            "prefetch: expected one same-root and one rotating-ahead dynamic FREE pair")
    set_maps = Counter(dynamic_ids(lines, index) for index in sets)
    wait_maps = Counter(dynamic_ids(lines, index) for index in waits)
    distinct_ids = collect_distinct_ids(set_maps)
    require(set_maps == wait_maps and len(set_maps) == 2 and all(len(ids) == 2 for ids in set_maps) and
            len(distinct_ids) == 4,
            "prefetch: FREE families lost distinct matching two-lane ID maps")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-prefix", required=True, type=Path)
    args = parser.parse_args()
    prefix = args.work_prefix.resolve()
    for trips in (2, 3, 8):
        sequences = []
        cpps = []
        for mode in ("off", "on", "default"):
            stem = f"{prefix}.n{trips}-{mode}"
            text = Path(stem + ".log").resolve(strict=True).read_text(encoding="utf-8")
            cpp = Path(stem + ".cpp").resolve(strict=True).read_text(encoding="utf-8")
            enabled = mode != "off"
            check_groups(text, enabled)
            if enabled:
                check_ready_pairs(text)
                check_free_pairs(text)
            check_prefetch(text, trips, allow_barrier=not enabled)
            sequences.append(compute_sequence(cpp))
            cpps.append(cpp)
        require(cpps[1] == cpps[2], "prefetch: default dedup output diverged from explicit enabled mode")
        require(sequences[0] == sequences[1] == sequences[2], "prefetch: synchronization changed compute order")
    print("PASS: shifted prefetch; three trip counts, exact dedup, prefill/rotation ownership and pipe ordering")


if __name__ == "__main__":
    main()
