# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check slot admission, cross-scope motion, and static one-bit alternation."""

import argparse
from collections import Counter
from pathlib import Path
import re


EVENT = re.compile(r"pto\.(set_flag(?:_dyn)?|wait_flag(?:_dyn)?)\[<PIPE_(\w+)>, <PIPE_(\w+)>,")
NESTED = tuple(f"nested_preload_n{count}_{place}" for count in (2, 4) for place in ("inside", "outside"))
STATIC = NESTED + ("nested_hoist_wait", "if_set_motion", "if_wait_motion", "if_forward_phase_motion",
                   "variant6_vec", "single_mixed_vec", "variant6_mat", "single_mixed_mat")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def strip_comment(line):
    """Return MLIR line code stripped of // comments outside string literals."""
    in_string = False
    escaped = False
    out = []
    index = 0
    length = len(line)
    while index < length:
        ch = line[index]
        if in_string:
            out.append(" ")
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
            out.append(" ")
        elif ch == "/" and index + 1 < length and line[index + 1] == "/":
            break
        else:
            out.append(ch)
        index += 1
    return "".join(out)


def function_lines(text, name):
    pattern = re.compile(r"func\.func @" + re.escape(name) + r"\(")
    all_lines = text.splitlines()
    start_idx = None
    start_col = 0
    for index, line in enumerate(all_lines):
        match = pattern.search(strip_comment(line))
        if match:
            start_idx = index
            start_col = match.start()
            break
    require(start_idx is not None, f"missing function {name}")
    lines = all_lines[start_idx:]
    depth = 0
    started = False
    for index, line in enumerate(lines):
        code = strip_comment(line)
        if index == 0:
            code = code[start_col:]
        started = started or "{" in code
        depth += code.count("{") - code.count("}")
        if depth < 0:
            raise ValueError(f"unbalanced braces in function {name}")
        if started and depth == 0:
            return lines[:index + 1]
    raise ValueError(f"unterminated function {name}")


def blocks(lines, operation):
    result = []
    for start, line in enumerate(lines):
        code = strip_comment(line)
        pos = code.find(operation)
        if pos < 0:
            continue
        depth = 0
        started = False
        closed = False
        for end in range(start, len(lines)):
            end_code = code[pos:] if end == start else strip_comment(lines[end])
            started = started or "{" in end_code
            depth += end_code.count("{") - end_code.count("}")
            if depth < 0:
                raise ValueError(f"unbalanced braces for {operation!r} at line {start}")
            if started and depth == 0:
                result.append((start, end))
                closed = True
                break
        if not closed:
            raise ValueError(f"unterminated block for {operation!r} at line {start}")
    return result


def events(lines, kind, source, destination):
    result = []
    for index, line in enumerate(lines):
        match = EVENT.search(strip_comment(line))
        if match and match.groups() == (kind, source, destination):
            result.append(index)
    return result


def same_static_id(lines, indices, name):
    ids = []
    for index in indices:
        match = re.search(r"<EVENT_ID(\d+)>", strip_comment(lines[index]))
        require(match is not None, f"{name}: static event has no ID")
        ids.append(int(match[1]))
    require(len(set(ids)) == 1, f"{name}: mismatched static set/wait IDs {ids}")


def dynamic_ids(lines, index):
    definitions = {}
    for line in lines[:index]:
        match = re.match(r"\s*(%[\w]+) = arith\.(constant|select) (.*)", line)
        if match:
            definitions[match[1]] = (match[2], match[3])
    operand = re.search(r", (%[\w]+)\]", lines[index])
    require(operand is not None, "dynamic event has no SSA operand")
    pending = [operand[1]]
    result = set()
    visited = set()
    while pending:
        value = pending.pop()
        require(value not in visited, f"cyclic/duplicated dynamic select {value}")
        visited.add(value)
        require(value in definitions, f"missing dynamic event definition {value}")
        operation, body = definitions[value]
        if operation == "constant":
            result.add(int(body.split()[0]))
        else:
            pending.extend(re.findall(r"%[\w]+", body)[1:3])
    return tuple(sorted(result))


def no_loop_barrier(lines, name):
    for begin, end in blocks(lines, "scf.for "):
        require(not any("PIPE_ALL" in line for line in lines[begin:end]), f"{name}: in-loop PIPE_ALL")


def check_static(text):
    for name in STATIC:
        lines = function_lines(text, name)
        require(not any("_flag_dyn" in line for line in lines), f"{name}: dynamic mixed/scope sync")
        no_loop_barrier(lines, name)
        source = "MTE1" if name.endswith("_mat") else "MTE3"
        sets = events(lines, "set_flag", source, "MTE2")
        waits = events(lines, "wait_flag", source, "MTE2")
        require(len(sets) == len(waits) == 2,
                f"{name}: expected one primed static FREE pair: {sets}, {waits}")
        same_static_id(lines, sets + waits, name)
        outer = blocks(lines, "scf.for ")[0]
        require(sets[0] < outer[0] < waits[0] < sets[1] < outer[1] < waits[1],
                f"{name}: broken static prologue/body/epilogue alternation")


def check_nested(text):
    for name in NESTED + ("variant6_vec", "variant6_mat"):
        lines = function_lines(text, name)
        outer, inner = blocks(lines, "scf.for ")
        source = "MTE1" if name.endswith("_mat") else "MTE3"
        sets = events(lines, "set_flag", source, "MTE2")
        waits = events(lines, "wait_flag", source, "MTE2")
        require(waits[0] < inner[0] < inner[1] < sets[1] < outer[1],
                f"{name}: FREE not moved out of inner loop")
        ready_sets = events(lines, "set_flag", "MTE2", source)
        ready_waits = events(lines, "wait_flag", "MTE2", source)
        require(len(ready_sets) == len(ready_waits) == 1, f"{name}: expected one static ready pair")
        same_static_id(lines, ready_sets + ready_waits, name + " ready")
        require(ready_sets[0] < ready_waits[0] < inner[0], f"{name}: ready wait must precede zero-trip inner loop")
    lines = function_lines(text, "nested_hoist_wait")
    inner = blocks(lines, "scf.for ")[1]
    require(events(lines, "wait_flag", "MTE3", "MTE2")[0] < inner[0], "reversed: wait was not hoisted")
    require(events(lines, "set_flag", "MTE2", "MTE3")[0] > inner[1], "reversed: ready set was not sunk")


def check_if_motion(text):
    lines = function_lines(text, "if_set_motion")
    branch = blocks(lines, "scf.if ")[0]
    require(events(lines, "set_flag", "MTE3", "MTE2")[1] > branch[1],
            "if-set: FREE set stayed conditional")
    lines = function_lines(text, "if_wait_motion")
    branch = blocks(lines, "scf.if ")[0]
    require(events(lines, "wait_flag", "MTE3", "MTE2")[0] < branch[0],
            "if-wait: FREE wait stayed conditional")
    lines = function_lines(text, "if_forward_phase_motion")
    loop = blocks(lines, "scf.for ")[0]
    branch = blocks(lines, "scf.if ")[0]
    sets = events(lines, "set_flag", "MTE2", "MTE3")
    waits = events(lines, "wait_flag", "MTE2", "MTE3")
    require(len(sets) == len(waits) == 1, "phase: duplicate prime/drain would double-set a one-bit event")
    same_static_id(lines, sets + waits, "phase")
    require(loop[0] < branch[1] < sets[0] < waits[0] < loop[1], "phase: set/wait must be unconditional and forward")


def check_pressure(text, unified):
    lines = function_lines(text, "slot_widen_pressure")
    loop = blocks(lines, "scf.for ")[0]
    sets = events(lines, "set_flag_dyn", "MTE3", "MTE2")
    waits = events(lines, "wait_flag_dyn", "MTE3", "MTE2")
    if unified:
        # UnifiedSync owns a separate allocator and may route whole rings to
        # A5 buffer tokens. The legacy widening contract is exercised below.
        require(not sets and not waits, "unified pressure: expected complete buffer-token routing")
        tokens = []
        pattern = re.compile(r"pto\.(get_buf|rls_buf)\[#pto\.pipe_event_type<(\w+)>, (\d+), 0\]")
        for index, line in enumerate(lines):
            match = pattern.search(line)
            if match:
                tokens.append((index, match[1], match[2], int(match[3])))
        gets = Counter((pipe, event) for _, kind, pipe, event in tokens if kind == "get_buf")
        releases = Counter((pipe, event) for _, kind, pipe, event in tokens if kind == "rls_buf")
        ids = {event for _, _, _, event in tokens}
        expected = {
            (pipe, event)
            for pipe in ("TLOAD", "TSTORE_VEC")
            for event in ids
        }
        require(len(ids) == 5 and set(gets) == expected and gets == releases,
                "unified pressure: five rings lost matching load/store acquire/release brackets")
        require(all(count == 1 for count in gets.values()), "unified pressure: duplicate token bracket")
        require(all(loop[0] < index < loop[1] for index, _, _, _ in tokens),
                "unified pressure: token bracket moved across its loop")
        no_loop_barrier(lines, "unified pressure")
        return
    require(len(sets) == len(waits) == 4,
            f"pressure: expected four retained two-slot FREE families: {sets}, {waits}")
    require(all(loop[0] < index < loop[1] for index in sets + waits),
            "pressure: widening moved slot events out of scope")
    set_ids = sorted(dynamic_ids(lines, index) for index in sets)
    wait_ids = sorted(dynamic_ids(lines, index) for index in waits)
    require(set_ids == wait_ids, f"pressure: mismatched dynamic set/wait families {set_ids}, {wait_ids}")
    require(all(len(ids) == 2 for ids in set_ids), "pressure: two-slot family lost an event lane")
    require(len({event for ids in set_ids for event in ids}) == 8, "pressure: expected eight distinct IDs")
    require(any("PIPE_ALL" in line for line in lines[loop[0]:loop[1]]),
            "pressure: fixture did not exhaust event IDs")


def check_while(text):
    lines = function_lines(text, "while_dynamic_slots")
    require(not any("_flag_dyn" in line for line in lines), "while: admitted unsupported dynamic slot carrier")
    sets = events(lines, "set_flag", "MTE3", "MTE2")
    waits = events(lines, "wait_flag", "MTE3", "MTE2")
    require(len(sets) == len(waits) == 2, "while: expected one primed static FREE pair")
    same_static_id(lines, sets + waits, "while")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--insert-log", type=Path, required=True)
    parser.add_argument("--unified-log", type=Path, required=True)
    parser.add_argument("--bufid-log", type=Path, required=True)
    args = parser.parse_args()
    for path, unified in ((args.insert_log, False), (args.unified_log, True)):
        text = path.resolve(strict=True).read_text(encoding="utf-8")
        check_static(text)
        check_nested(text)
        check_if_motion(text)
        check_pressure(text, unified)
        check_while(text)
    text = args.bufid_log.resolve(strict=True).read_text(encoding="utf-8")
    for name in STATIC + ("slot_widen_pressure", "while_dynamic_slots"):
        lines = function_lines(text, name)
        require(any("pto.get_buf" in line for line in lines), f"{name}: bufid emitted no acquire")
        require(any("pto.rls_buf" in line for line in lines), f"{name}: bufid emitted no release")
    print("PASS: 14 slot-sync fixtures; static pairing, motion, no double-set, widening, and bufid compilation")


if __name__ == "__main__":
    main()
