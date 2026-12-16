# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Replay static flags across loop backedges independently of UB row aliasing."""

import argparse
from itertools import product
from pathlib import Path

from check_issue1857_paths import region, replay
from check_multi_tile_nested_and_mixed_slot import blocks, function_lines
from check_sync_event_reuse import LOAD, ordered


def replay_events(lines, description):
    flags = [
        line
        for line in lines
        if line.lstrip().startswith(("pto.set_flag", "pto.wait_flag", "pto.barrier"))
    ]
    try:
        replay(flags, readers=[], slots=0)
    except ValueError as error:
        raise SystemExit(f"{description}: {error}") from error


def check(text, name, trip_counts):
    head, body, tail = region(function_lines(text, name), "scf.for ")
    if any("pto.barrier <PIPE_ALL>" in line for line in body):
        raise ValueError(f"{name}: unnecessary full barrier in loop")
    for trips in trip_counts:
        # Include the prime and drain even for the empty prefix.
        replay_events(head + body * trips + tail, f"{name}: trips={trips}")


def nested_traces(text, name, trip_counts):
    lines = [line.strip() for line in function_lines(text, name)]
    (outer, outer_end), (inner, inner_end) = blocks(lines, "scf.for ")
    if not outer < inner < inner_end < outer_end:
        raise ValueError(f"{name}: expected two nested loops")
    before = lines[outer + 1 : inner]
    body = lines[inner + 1 : inner_end]
    after = lines[inner_end + 1 : outer_end]
    for counts in trip_counts:
        # Keep each invocation's boundary operations, even across adjacent
        # empty loops. Carry the replay state across all invocations.
        trace = lines[:outer]
        for trips in counts:
            trace.extend(before + body * trips + after)
        trace.extend(lines[outer_end + 1 :])
        replay_events(trace, f"{name}: trips={counts}")
        yield counts, trace


def check_nested(text):
    for counts, trace in nested_traces(text, "nested", product((0, 1, 3), repeat=3)):
        # One tile is shared across all invocations, so every adjacent
        # load/add or add/load pair also needs a data dependency.
        accesses = [
            (i, line.partition(" ")[0])
            for i, line in enumerate(trace)
            if line.startswith(LOAD)
        ]
        if tuple(op for _, op in accesses) != LOAD * sum(counts):
            raise ValueError(f"nested: trips={counts}: unexpected accesses {accesses}")
        for (start, src), (end, dst) in zip(accesses, accesses[1:]):
            if not ordered(trace[start + 1 : end], src, dst):
                raise ValueError(
                    f"nested: trips={counts}: missing order {src} -> {dst}"
                )


def check_nested_pressure(text):
    # The same dynamic bound applies to all four outer iterations.
    trip_counts = ((n,) * 4 for n in range(4))
    for counts, trace in nested_traces(text, "nested_pressure", trip_counts):
        # Keep the eight outer pairs and the ninth load that acknowledges
        # the last add. The inner write creates a return path on re-entry.
        inner = ("pto.texpands",) + LOAD
        expected = (LOAD * 8 + ("pto.tload",) + inner * counts[0]) * 4
        accesses = tuple(
            line.partition(" ")[0] for line in trace if line.startswith(inner)
        )
        if accesses != expected:
            raise ValueError(f"nested_pressure: trips={counts}: unexpected accesses")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ir", type=Path)
    module = parser.parse_args().ir.read_text(encoding="utf-8")
    check(module, "load_rows", range(5))
    check(module, "load_once", [1])
    check_nested(module)
    check_nested_pressure(module)
