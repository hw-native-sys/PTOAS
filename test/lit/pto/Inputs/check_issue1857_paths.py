# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Replay the static events of the small #1857 consumer fixtures."""

import argparse
import re
from collections import defaultdict
from itertools import product
from pathlib import Path

FLAG = re.compile(
    r"pto\.(set|wait)_flag\[<(PIPE_\w+)>, <(PIPE_\w+)>, <EVENT_ID(\d+)>\]"
)
READERS = {"pto.tadd": "PIPE_V", "pto.tstore": "PIPE_MTE3"}
SLOTS = {
    "linear": 3,
    "optional": 2,
    "loop": 3,
    "mixed": 3,
    "alternate": 1,
    "variable": 4,
    "bounded": 4,
}


def region(lines, op):
    # These fixtures have a single if, optionally enclosed in a single for.
    (start,) = (i for i, line in enumerate(lines) if line.lstrip().startswith(op))
    indent = lines[start].split(op)[0]
    end = lines.index(indent + "}", start + 1)
    return lines[:start], lines[start + 1 : end], lines[end + 1 :]


def arm(lines, take):
    before, body, after = region(lines, "scf.if ")
    split = next((i for i, s in enumerate(body) if s.strip() == "} else {"), len(body))
    return before + (body[:split] if take else body[split + 1 :]) + after


def paths(lines, mode):
    if mode == "linear":
        yield "three slots", lines, ["PIPE_V"] * 3
        return
    if mode == "optional":
        for take in (False, True):
            yield f"take={take}", arm(lines, take), ["PIPE_V"] * (2 + take)
        return
    head, body, tail = region(lines, "scf.for ")
    if mode == "bounded":
        yield "trips=4", head + body * 4 + tail, ["PIPE_V"] * 4
        return
    if mode == "variable":
        # Stress every sequence of two- and four-pop trips, even when the
        # fixture's predicate only selects the longer arm once. Only the
        # first pop in each trip has a reader. The exit pops once more.
        for trips in range(8):
            for choices in product((False, True), repeat=trips):
                trace = []
                readers = []
                for take in choices:
                    trace.extend(arm(body, take))
                    readers.extend(["PIPE_V", None])
                    if take:
                        readers.extend([None, None])
                yield f"arms={choices}", head + trace + tail, readers + [None]
        return
    for trips in range(6 if mode in ("loop", "mixed") else 4):
        if mode in ("loop", "mixed"):
            # Two transactions per trip, three local slots. Include all
            # three starting phases plus two more trips for the longer WAR.
            second = "PIPE_MTE3" if mode == "mixed" else "PIPE_V"
            yield (
                f"trips={trips}",
                head + body * trips + tail,
                ["PIPE_V", second] * trips,
            )
            continue
        for first in (False, True):
            choices = [first ^ bool(i % 2) for i in range(trips)]
            trace = [line for take in choices for line in arm(body, take)]
            readers = ["PIPE_V" if take else "PIPE_MTE3" for take in choices]
            yield f"first={first} trips={trips}", head + trace + tail, readers


def replay(lines, readers, slots):
    # A flag carries everything known complete on its source pipeline at set.
    # A prime carries no previous read, even when its id matches a later set.
    flags = {}
    last_wait = {}
    unacknowledged = None
    done = defaultdict(set)
    reads = []
    pops = 0
    for sequence, raw in enumerate(lines):
        op = raw.strip()
        if op.startswith(("scf.", "} else")):
            raise ValueError(f"unexpected control flow: {op}")
        if op.startswith("pto.barrier <PIPE_ALL>"):
            # Every pipe sees all earlier work. A barrier leaves pending
            # flags intact, so it cannot stand in for a matching wait.
            completed = set().union(*done.values())
            for pipe in {"PIPE_MTE2", *READERS.values()}:
                done[pipe].update(completed)
        elif op.startswith(("pto.set_flag", "pto.wait_flag")):
            match = FLAG.fullmatch(op)
            if not match:
                raise ValueError(f"unsupported flag: {op}")
            kind, src, dst, event = match.groups()
            key = src, dst, event
            if kind == "set":
                if key in flags:
                    raise ValueError(f"second set before wait: {key}")
                # On independent pipes a textual wait can lag the next set.
                # Reusing a one-bit event requires the previous wait to
                # reach the source via a return handshake or full barrier.
                if key in last_wait and last_wait[key] not in done[src]:
                    # Keep walking so an omitted release can also expose
                    # the specific overwritten read in a later trip.
                    unacknowledged = unacknowledged or key
                flags[key] = done[src].copy()
            else:
                if key not in flags:
                    raise ValueError(f"wait without set: {key}")
                done[dst].update(flags.pop(key))
                last_wait[key] = ("wait", sequence)
                done[dst].add(last_wait[key])
        elif op.startswith("pto.tpop("):
            if pops >= slots:
                prev = pops - slots
                if reads[prev] is not None and ("read", prev) not in done["PIPE_MTE2"]:
                    raise ValueError(
                        f"missing WAR from {reads[prev]} read {prev} to pop {pops}"
                    )
            done["PIPE_MTE2"].add(("pop", pops))
            reads.append(None)
            pops += 1
        elif op.partition(" ")[0] in READERS:
            pipe = READERS[op.partition(" ")[0]]
            if not pops or reads[-1] is not None:
                raise ValueError(f"unexpected reader after {pops} pops")
            if ("pop", pops - 1) not in done[pipe]:
                raise ValueError(f"missing RAW from pop {pops - 1} to {pipe}")
            done[pipe].add(("read", pops - 1))
            reads[-1] = pipe
    if flags:
        raise ValueError(f"undrained events: {list(flags)}")
    if unacknowledged:
        raise ValueError(f"unacknowledged event reuse: {unacknowledged}")
    if reads != readers or pops != len(readers):
        raise ValueError(f"unexpected trace: {pops} pops and readers {reads}")


def check(path, mode):
    func = {"bounded": "bounded_wrap", "variable": "variable"}.get(mode, "consumer")
    consumer = path.read_text().split(f"func.func @{func}(", 1)[1].splitlines()[1:]
    lines = consumer[: next(i for i, s in enumerate(consumer) if s.strip() == "return")]
    failures = []
    for name, trace, readers in paths(lines, mode):
        try:
            replay(trace, readers, SLOTS[mode])
        except ValueError as error:
            failures.append(f"{name}: {error}")
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ir", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    for name in SLOTS:
        group.add_argument("--" + name, dest="mode", action="store_const", const=name)
    options = parser.parse_args()
    check(options.ir, options.mode)
