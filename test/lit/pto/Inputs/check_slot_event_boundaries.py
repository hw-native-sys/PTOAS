# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check emitted event-lane balance for the three-slot transitive-sync fixture.

This checks compiler output, without executing a kernel: enumerate each lane's
set/wait order and compare the necessary boundary flags with actual emitted IR.
Unlike the compiler's residue formula, the oracle uses first-use enumeration.
"""

import argparse
from collections import Counter
from pathlib import Path
import re

from check_multi_tile_nested_and_mixed_slot import (
    blocks,
    events,
    function_lines,
    require,
    same_static_id,
    strip_comment,
)


def static_event_id(line):
    match = re.search(r"<EVENT_ID(\d+)>", strip_comment(line))
    return int(match.group(1)) if match else None


def read_events(path):
    """Extract the one steady-state loop and its allocated event operations."""
    text = path.read_text(encoding="utf-8").split("After EventId Allocation", 1)[1]
    nodes = list(re.finditer(r"^\s*\[\s*(\d+)\]\s+(COMPOUND|LOOP) (.*)$", text, re.MULTILINE))
    begin = next(int(node[1]) for node in nodes if "LOOP_BEGIN" in node[3])
    end = next(int(node[1]) for node in nodes if "LOOP_END" in node[3])
    events = []
    pattern = re.compile(
        r"(set_flag|wait_flag) <(PIPE_\w+) -> (PIPE_\w+)> idx=(\d+)"
        r".*eventIdNum=3 eventIds=\[([\d,]+)\]"
    )
    for index, node in enumerate(nodes):
        stop = nodes[index + 1].start() if index + 1 < len(nodes) else len(text)
        offset = 2 if "pto.tload " in node[3] else 0
        for event in pattern.finditer(text[node.end():stop]):
            events.append((int(node[1]), event[1], (event[2], event[3]), int(event[4]),
                           tuple(map(int, event[5].split(","))), offset))
    return begin, end, events


def emitted_boundaries(path, owners):
    """Boundary owner tags identify the family, not the lanes expected by it."""
    text = path.read_text(encoding="utf-8")
    lines = function_lines(text, "vec_add_binary_incore_0")
    begin, end = blocks(lines, "scf.for ")[0]
    pattern = re.compile(r"pto\.(set_flag|wait_flag)\[<(PIPE_\w+)>, <(PIPE_\w+)>, <EVENT_ID(\d+)>\]")
    actual = Counter()
    for index, line in enumerate(lines):
        code = strip_comment(line)
        if "pto.slot_boundary_owner" not in code:
            continue
        event = pattern.search(code)
        owner = re.search(r"pto\.slot_boundary_owner = (\d+) : i64", code)
        if not event or not owner or int(owner[1]) not in owners:
            raise ValueError(f"unexpected or non-static slot boundary op: {code.strip()}")
        kind, source, target, event_id = event.groups()
        before = kind == "set_flag" and index < begin
        after = kind == "wait_flag" and index > end
        if not (before or after):
            raise ValueError("planned boundary escaped its loop-local prime/drain position")
        actual[(int(owner[1]), kind, (source, target), int(event_id))] += 1
    return actual


def expected_boundary(actions, lower, upper):
    """Enumerate first visits and token consumption for one event family."""
    count = 3
    first = {}
    for iv in range(lower, lower + count):
        for _, kind, offset in actions:
            first.setdefault((iv + offset) % count, kind)
    initial = {lane for lane, kind in first.items() if kind == "wait_flag"}
    pending = set(initial)
    for iv in range(lower, upper):
        for _, kind, offset in actions:
            lane = (iv + offset) % count
            if kind == "wait_flag":
                if lane not in pending:
                    raise ValueError(f"missing token at iteration {iv}, lane {lane}")
                pending.remove(lane)
            else:
                if lane in pending:
                    raise ValueError(f"unconsumed token overwritten at iteration {iv}, lane {lane}")
                pending.add(lane)
    return initial, pending


def check_boundaries(path, lower, upper):
    """Match emitted primes/drains to independently enumerated physical lanes."""
    begin, end, events = read_events(path)
    groups = {}
    for node, kind, pipes, group, ids, offset in events:
        if begin < node < end and len(ids) == 3:
            groups.setdefault(group, []).append((node, kind, pipes, ids, offset))
    if len(groups) != 5:
        raise ValueError(f"expected four carried and one forward slot family, found {len(groups)}")
    expected = Counter()
    compensated = 0
    forward = 0
    for owner, pair in groups.items():
        if len(pair) != 2 or {event[1] for event in pair} != {"set_flag", "wait_flag"}:
            raise ValueError(f"unpaired rotating event: {pair}")
        pipes, ids = pair[0][2:4]
        if pair[1][2:4] != (pipes, ids):
            raise ValueError("set and wait use different event arrays")
        actions = sorted(
            ((node, kind, offset) for node, kind, _, _, offset in pair),
            key=lambda action: (action[0], action[1] == "set_flag"),
        )
        prime, drain = expected_boundary(actions, lower, upper)
        if prime or drain:
            compensated += 1
        else:
            if pipes != ("PIPE_V", "PIPE_MTE3"):
                raise ValueError("unexpected empty-boundary family instead of ADDS-to-STORE READY")
            forward += 1
        for kind, lanes in (("set_flag", prime), ("wait_flag", drain)):
            expected.update((owner, kind, pipes, ids[lane]) for lane in lanes)
    if compensated != 4 or forward != 1:
        raise ValueError("expected exactly four carried boundaries and one empty ADDS-to-STORE boundary")
    actual = emitted_boundaries(path, groups)
    if actual != expected:
        raise ValueError(f"boundary mismatch: missing={expected - actual}, extra={actual - expected}")
    print(f"slot event boundaries verified for [{lower}, {upper})")


def check_static_fallback(path):
    """Unsupported rotations retain a complete static handshake, not lane flags."""
    lines = function_lines(path.read_text(encoding="utf-8"), "vec_add_binary_incore_0")
    require(not any("_flag_dyn" in line for line in lines), "unsupported rotation retained dynamic flags")
    begin, end = blocks(lines, "scf.for ")[0]
    sets = events(lines, "set_flag", "MTE3", "MTE2")
    waits = events(lines, "wait_flag", "MTE3", "MTE2")
    require(len(sets) == len(waits) == 2, "static FREE family lost its body or boundary endpoint")
    same_static_id(lines, sets + waits, "unsupported rotation FREE")
    all_load_sets = events(lines, "set_flag", "MTE2", "V")
    all_load_waits = events(lines, "wait_flag", "MTE2", "V")
    body_sets = [index for index in all_load_sets if begin < index < end]
    body_waits = [index for index in all_load_waits if begin < index < end]
    require(len(body_sets) == len(body_waits) == 1, "static fallback lost its forward load-ready pair")
    same_static_id(lines, body_sets + body_waits, "unsupported rotation READY")
    body_id = static_event_id(lines[body_sets[0]])
    require(not (any(index < begin and static_event_id(lines[index]) == body_id for index in all_load_sets) and
                 any(index > end and static_event_id(lines[index]) == body_id for index in all_load_waits)),
            "static fallback wrapped forward MTE2->V pair with matching boundary prime/drain")
    all_store_sets = events(lines, "set_flag", "V", "MTE3")
    all_store_waits = events(lines, "wait_flag", "V", "MTE3")
    store_sets = [index for index in all_store_sets if begin < index < end]
    store_waits = [index for index in all_store_waits if begin < index < end]
    require(len(store_sets) == len(store_waits) == 1, "static fallback lost its forward store-ready pair")
    same_static_id(lines, store_sets + store_waits, "unsupported rotation STORE READY")
    store_id = static_event_id(lines[store_sets[0]])
    require(not (any(index < begin and static_event_id(lines[index]) == store_id for index in all_store_sets) and
                 any(index > end and static_event_id(lines[index]) == store_id for index in all_store_waits)),
            "static fallback wrapped forward V->MTE3 pair with matching boundary prime/drain")
    v_free_sets = Counter(static_event_id(lines[index]) for index in events(lines, "set_flag", "V", "MTE2"))
    v_free_waits = Counter(static_event_id(lines[index]) for index in events(lines, "wait_flag", "V", "MTE2"))
    require(v_free_sets == v_free_waits, "static fallback left unbalanced V->MTE2 flags")
    loads = [i for i in range(begin + 1, end) if "pto.tload " in strip_comment(lines[i])]
    adds = [
        i
        for i in range(begin + 1, end)
        if "pto.tadd " in strip_comment(lines[i]) or "pto.tadds " in strip_comment(lines[i])
    ]
    stores = [i for i in range(begin + 1, end) if "pto.tstore " in strip_comment(lines[i])]
    require(bool(loads) and bool(adds) and bool(stores), "static fallback lost loop memory/vector ops")
    ordered = (sets[0] < begin < waits[0] < loads[0] <= loads[-1] < body_sets[0] < body_waits[0] <
               adds[0] <= adds[-1] < store_sets[0] < store_waits[0] < stores[0] <= stores[-1] <
               sets[1] < end < waits[1])
    require(ordered, "static fallback lost closed MTE3->MTE2->V->MTE3->MTE2 ordering around loop ops")
    print("unsupported rotation verified: closed static cycle anchored around loop ops, no dynamic flags")


def main():
    """Validate one compiler dump generated by the neighboring lit fixture."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--lower", type=int, default=0)
    parser.add_argument("--upper", type=int, default=62)
    parser.add_argument("--static-fallback", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.lower < args.upper <= 4096:
        parser.error("expected 0 <= lower < upper <= 4096")
    path = args.log.resolve(strict=True)
    if args.static_fallback:
        check_static_fallback(path)
    else:
        check_boundaries(path, args.lower, args.upper)


if __name__ == "__main__":
    main()
