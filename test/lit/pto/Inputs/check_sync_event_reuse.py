# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check static flag reuse and producer-to-consumer order in straight-line PTO IR."""

import argparse
from pathlib import Path

from check_issue1857_paths import FLAG, replay
from check_multi_tile_nested_and_mixed_slot import function_lines

PIPES = {
    "pto.tload": "PIPE_MTE2",
    "pto.tpop": "PIPE_MTE2",
    "pto.tadd": "PIPE_V",
    "pto.texpands": "PIPE_V",
    "pto.tstore": "PIPE_MTE3",
}
LOAD = ("pto.tload", "pto.tadd")
CASES = {
    "three_loads": LOAD * 3,
    "mixed_loads": LOAD * 2 + ("pto.tpop", "pto.tadd"),
    "three_stores": ("pto.texpands", "pto.tstore") * 3,
    "nine_loads": LOAD * 9,
    "same_tile": LOAD * 9,
}
BARRIER = "pto.barrier <PIPE_ALL>"


def ordered(lines, producer, consumer):
    """Trace just this producer through flags issued before its consumer."""
    ready = {PIPES[producer]}
    signals = set()
    for line in lines:
        if line.startswith(BARRIER):
            return True
        flag = FLAG.fullmatch(line)
        if not flag:
            continue
        kind, src, dst, event = flag.groups()
        key = src, dst, event
        if kind == "set" and src in ready:
            signals.add(key)
        elif kind == "wait" and key in signals:
            ready.add(dst)
    return PIPES[consumer] in ready


def check(lines, name):
    """Check every balanced event and reject deleted or misplaced RAW pairs."""
    # Use the same one-bit replay as the ring tests, with no ring accesses.
    # A wait reaches the next set only through a return path or PIPE_ALL.
    trace = [
        line
        for line in lines
        if line.startswith(("pto.set_flag", "pto.wait_flag", "pto.barrier"))
    ]
    replay(trace, readers=[], slots=0)

    anchors = []
    for index, line in enumerate(lines):
        op = line.partition(" ")[0].partition("(")[0]
        if op in PIPES:
            anchors.append((index, op))
    if tuple(op for _, op in anchors) != CASES[name]:
        raise ValueError(f"unexpected producer/consumer sequence: {anchors}")

    # Only the ninth independent transfer may need a full barrier.
    # The automatic tail drain occurs after all consumers.
    barriers = sum(line.startswith(BARRIER) for line in lines[: anchors[-1][0]])
    budget = 1 if name == "nine_loads" else 0
    if barriers > budget:
        raise ValueError(f"unnecessary PIPE_ALL barriers: {barriers}")

    # For the shared tile also check the return path from each add to the next load.
    for index, ((start, src), (end, dst)) in enumerate(zip(anchors, anchors[1:])):
        if index % 2 and name != "same_tile":
            continue
        if not ordered(lines[start + 1 : end], src, dst):
            raise ValueError(f"missing order at site {index // 2}: {src} -> {dst}")


def check_module(text):
    """Report failures in all functions, including the pressure case."""
    failures = []
    for name in CASES:
        try:
            check([line.strip() for line in function_lines(text, name)], name)
        except ValueError as error:
            failures.append(f"{name}: {error}")
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ir", type=Path)
    check_module(parser.parse_args().ir.read_text(encoding="utf-8"))
