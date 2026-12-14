# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Replay final slot-event IR, independently of the compiler's boundary formulas.

Reuse the existing structured IR parser and pipe-command graph. Interpret raw
64-bit index arithmetic, match tokens, and prove memory and wait-to-next-set
ordering using only per-pipe order and the matched signals. No global source
order is added to the command graph. The fixtures assume earlier initialization
for phase reads with no in-function producer; this is not a numerical/device
execution test. Physical aliases are covered by proof-rejection fixtures.
"""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path
import re

from check_multi_tile_nested_and_mixed_slot import (
    blocks,
    dynamic_ids,
    events,
    function_lines,
    require,
    same_static_id,
    strip_comment,
)
from check_slot_sync_protocol import Replay, VALUE, extract_function


WIDTH = 64
MODULUS = 1 << WIDTH
POSITIVE = ("rotation_vec_n2", "rotation_vec_n4", "rotation_mat_n4", "rotation_vec_backward", "rotation_nested_upper",
            "rotation_nonzero_lower", "same_equivalent_remainders", "same_invariant_key")
REJECTED = ("different_symbol_slots", "unsupported_step", "unsupported_period",
            "unsupported_signed_negative", "unsupported_truncation", "nested_static_reentry")
PIPES = ("PIPE_MTE1", "PIPE_MTE2", "PIPE_MTE3", "PIPE_M", "PIPE_FIX", "PIPE_V")


def signed(value):
    value %= MODULUS
    return value - MODULUS if value >= MODULUS // 2 else value


class RotationReplay(Replay):
    """Check lane pairing and the partial order of actual emitted commands."""

    def __init__(self, allow_barrier=False, decisions=None):
        super().__init__(decisions, allow_loop_barrier=allow_barrier)
        self.counts = {}
        self.spaces = {}
        self.depth = 0
        self.last_consumption = {}
        self.reuses = []
        self.dynamic_body = Counter()
        self.scope_events = []
        self.loop_trips = []

    def scalar(self, line):
        # Vector scalar operands are not evaluated by this dependency oracle.
        if re.match(VALUE + r" = arith\.constant .+ : (?:bf16|f16|f32|f64)\b", line):
            return True
        match = re.match(r"(" + VALUE + r") = arith\.constant (-?\d+)\b", line)
        if match:
            self.env[match[1]] = signed(int(match[2]))
            return True
        cmp_match = re.match(
            r"(" + VALUE + r") = arith\.cmpi (eq|ne|slt|sle|sgt|sge|ult|ule|ugt|uge), "
            r"(" + VALUE + r"), (" + VALUE + r")\s*:\s*(index|i(\d+))\b", line
        )
        if cmp_match:
            name, pred, lhs, rhs, raw_type, bits = cmp_match.groups()
            width = WIDTH if raw_type == "index" else int(bits)
            require(width >= 1, f"invalid integer width in arith.cmpi: {line}")
            mask = (1 << width) - 1
            sign = 1 << (width - 1)
            ua = int(self.value(lhs)) & mask
            ub = int(self.value(rhs)) & mask
            sa = ua - (1 << width) if (ua & sign) else ua
            sb = ub - (1 << width) if (ub & sign) else ub
            comparisons = {
                "eq": ua == ub,
                "ne": ua != ub,
                "slt": sa < sb,
                "sle": sa <= sb,
                "sgt": sa > sb,
                "sge": sa >= sb,
                "ult": ua < ub,
                "ule": ua <= ub,
                "ugt": ua > ub,
                "uge": ua >= ub,
            }
            self.env[name] = comparisons[pred]
            return True
        require(" = arith.cmpi " not in strip_comment(line), f"unsupported arith.cmpi form: {line}")
        match = re.match(
            r"(" + VALUE + r") = arith\.(addi|subi|muli|maxsi|andi|ori|remsi|remui) "
            r"(" + VALUE + r"), (" + VALUE + r")", line
        )
        if not match:
            return super().scalar(line)
        name, operation, lhs, rhs = match.groups()
        a, b = self.value(lhs), self.value(rhs)
        if operation in ("remsi", "remui"):
            require(b != 0, "zero divisor in emitted selector")
        unsigned_a, unsigned_b = a % MODULUS, b % MODULUS
        if operation == "remui":
            value = unsigned_a % unsigned_b
        elif operation == "remsi":
            require(not (a == -MODULUS // 2 and b == -1), "poison signed remainder")
            value = abs(a) % abs(b)
            value = -value if a < 0 else value
        else:
            value = {
                "addi": lambda: a + b, "subi": lambda: a - b,
                "muli": lambda: a * b, "maxsi": lambda: max(a, b),
                "andi": lambda: unsigned_a & unsigned_b,
                "ori": lambda: unsigned_a | unsigned_b,
            }[operation]()
        self.env[name] = signed(value)
        return True

    def flag(self, line):
        match = re.search(
            r"pto\.(set_flag|wait_flag)(_dyn)?\[<(PIPE_\w+)>, <(PIPE_\w+)>, "
            r"(" + VALUE + r"|<EVENT_ID(\d+)>)\]", line
        )
        if not match:
            return False
        kind, dynamic, source, target, operand, static_id = match.groups()
        event_id = self.value(operand) if dynamic else int(static_id)
        require(0 <= event_id < 8, f"out-of-pool event ID {event_id}")
        key = source, target, event_id
        node = self.command(source if kind == "set_flag" else target, f"{kind} {key}")
        self.scope_events.append((self.depth, kind, key))
        if dynamic and self.depth:
            self.dynamic_body[(source, target, kind)] += 1
        if kind == "set_flag":
            require(key not in self.pending, f"double-set of occupied lane {key}")
            self.pending[key] = node
            if key in self.last_consumption:
                self.reuses.append((self.last_consumption[key], node, key))
        else:
            require(key in self.pending, f"wait of empty lane {key}")
            self.graph[self.pending.pop(key)].add(node)
            self.last_consumption[key] = node
        return True

    def barrier(self, line):
        if "pto.barrier <PIPE_ALL>" not in line:
            return False
        require(not self.depth or self.allow_loop_barrier, "unexpected PIPE_ALL inside a rotating loop")
        node = len(self.labels)
        self.labels.append("PIPE_ALL")
        for previous in set(self.last_pipe.values()):
            self.graph[previous].add(node)
        self.last_pipe.update((pipe, node) for pipe in PIPES)
        self.loop_barriers += bool(self.depth)
        return True

    def memory(self, line):
        match = re.match(r"(" + VALUE + r") = pto\.alloc_multi_tile\b.*count=(\d+)>", line)
        if match:
            root, count = match.groups()
            space = re.search(r"tile_buf<(?:loc=)?(vec|mat)\b", line)
            require(space is not None, "unsupported fixture allocation space")
            self.roots.add(root)
            self.counts[root] = int(count)
            self.spaces[root] = space[1]
            self.env[root] = (root, None)
            return True
        match = re.match(r"(" + VALUE + r") = pto\.alloc_tile\b", line)
        if match:
            space = re.search(r"tile_buf<(?:loc=)?(\w+)\b", line)
            require(space is not None, "unrecognized fixture tile space")
            self.env[match[1]] = (match[1], None)
            self.spaces[match[1]] = space[1]
            if space[1] == "vec":
                self.roots.add(match[1])
                self.counts[match[1]] = 1
            return True
        match = re.match(
            r"(" + VALUE + r") = pto\.multi_tile_get (" + VALUE + r")\[(" + VALUE + r")\]", line
        )
        if match:
            name, root, operand = match.groups()
            slot = self.value(operand)
            require(root in self.roots and 0 <= slot < self.counts[root], f"invalid memory slot {root}[{slot}]")
            self.env[name] = root, slot
            return True
        match = re.match(r"(" + VALUE + r") = pto\.(?:subview|treshape) (" + VALUE + r")", line)
        if match:
            self.env[match[1]] = self.env[match[2]]
            return True
        if "pto.tload " in line:
            operand = re.search(r"outs\((" + VALUE + r")\s*:", line)
            require(operand is not None, "unrecognized fixture load")
            tile = self.env[operand[1]]
            node = self.command("PIPE_MTE2", line)
            if tile[0] in self.roots:
                self.accesses[tile].append((node, "write"))
            return True
        if "pto.tadds " in line:
            source = re.search(r"ins\((" + VALUE + r")(?:,|\s*:)", line)
            target = re.search(r"outs\((" + VALUE + r")\s*:", line)
            require(source is not None and target is not None, "unrecognized fixture vector add")
            node = self.command("PIPE_V", line)
            for operand, mode in ((source[1], "read"), (target[1], "write")):
                tile = self.env[operand]
                if tile[0] in self.roots:
                    self.accesses[tile].append((node, mode))
            return True
        if "pto.tstore " in line or "pto.tmov " in line or "pto.textract " in line:
            operand = re.search(r"ins\((" + VALUE + r")(?:,|\s*:)", line)
            require(operand is not None, "unrecognized fixture read")
            tile = self.env[operand[1]]
            space = self.spaces[tile[0]]
            pipe = "PIPE_MTE3" if space == "vec" else ("PIPE_FIX" if space == "acc" else "PIPE_MTE1")
            node = self.command(pipe, line)
            if tile[0] in self.roots:
                self.accesses[tile].append((node, "read"))
            return True
        return False

    def operation(self, line):
        if self.flag(line) or self.scalar(line) or self.barrier(line) or self.memory(line):
            return
        match = re.search(r"pto\.barrier <(PIPE_\w+)>", line)
        if match:
            self.command(match[1], line)
            return
        if re.search(r"= pto\.(alloc_tile|make_tensor_view|partition_view)\b", line):
            return
        if "pto.tmatmul" in line:
            self.command("PIPE_M", line)
            return
        if line in ("return", "func.return", "scf.yield"):
            return
        raise ValueError(f"unmodeled operation in rotation fixture: {line}")

    def block(self, statements):
        for item in statements:
            kind, line = item[:2]
            if kind == "op":
                self.operation(line)
                continue
            if kind == "if":
                match = re.match(r"scf\.if (" + VALUE + r")", line)
                require(match is not None, "unrecognized fixture branch")
                decision = self.value(match[1]) if self.decisions is None else next(self.decisions)
                self.block(item[2] if decision else item[3])
                continue
            require(kind == "for", "unsupported structured fixture operation")
            match = re.match(
                r"scf\.for (" + VALUE + r") = (" + VALUE + r") to "
                r"(" + VALUE + r") step (" + VALUE + r")", line
            )
            require(match is not None, "unrecognized counted loop")
            iv, lower, upper, step = match.groups()
            require(self.value(step) > 0, "invalid positive-step fixture")
            values = range(self.value(lower), self.value(upper), self.value(step))
            require(len(values) <= 32, "fixture replay exceeds the bounded test domain")
            self.loop_trips.append((self.depth, len(values)))
            self.depth += 1
            for value in values:
                self.env[iv] = value
                self.block(item[2])
            self.depth -= 1

    def check_graph(self):
        require(not self.pending, f"undrained event lanes {sorted(self.pending)}")
        incoming = Counter()
        for children in self.graph.values():
            incoming.update(children)
        ready = [node for node in range(len(self.labels)) if not incoming[node]]
        visited = 0
        while ready:
            node = ready.pop()
            visited += 1
            for child in self.graph[node]:
                incoming[child] -= 1
                if not incoming[child]:
                    ready.append(child)
        require(visited == len(self.labels), "cyclic pipe/event wait graph")
        for previous_wait, next_set, key in self.reuses:
            require(self.reachable(previous_wait, next_set), f"lane reuse lacks WAIT->next SET ordering: {key}")
        for tile, accesses in self.accesses.items():
            writer, readers = None, []
            for node, mode in accesses:
                if mode == "read":
                    if writer is not None:
                        require(self.reachable(writer, node), f"missing load-to-read ordering for {tile}")
                    readers.append(node)
                else:
                    if writer is not None:
                        require(self.reachable(writer, node), f"unordered writes to {tile}")
                    for reader in readers:
                        require(self.reachable(reader, node), f"overwrite before last read of {tile}")
                    writer, readers = node, []


def replay_function(lines, upper, key, allow_barrier=False, decisions=None):
    replay = RotationReplay(allow_barrier, decisions)
    signature = " ".join(lines[:next(i for i, line in enumerate(lines) if "{" in line) + 1])
    arguments = re.findall(r"(" + VALUE + r")\s*:\s*index", signature)
    require(len(arguments) <= 2, "expected at most runtime upper and key arguments")
    replay.env.update(zip(arguments, (upper, key)))
    # The shared parser expects the opening brace on its first line.
    start = next(i for i, line in enumerate(lines) if "{" in line)
    statements = extract_function("func.func @replay() {\n" + "\n".join(lines[start + 1:]))
    replay.block(statements)
    replay.check_graph()
    return replay


def check_positive(text, name):
    lines = function_lines(text, name)
    loop_ranges = blocks(lines, "scf.for ")
    begin, end = loop_ranges[-1]
    body = lines[begin + 1:end]
    require(any("set_flag_dyn" in line for line in body) and any("wait_flag_dyn" in line for line in body),
            f"{name}: legal dynamic body regressed to static/barrier")
    require(not any("PIPE_ALL" in line for line in body), f"{name}: legal dynamic body gained PIPE_ALL")
    nested = name == "rotation_nested_upper"
    if nested:
        outer_end = loop_ranges[0][1]
        fences = sum("PIPE_ALL" in line for line in lines[end + 1:outer_end])
        require(fences == 1, "nested rotation needs one parent-scope drain-to-next-prime fence")
    four_lanes = ("rotation_vec_n4", "rotation_mat_n4", "rotation_vec_backward",
                  "rotation_nested_upper", "rotation_nonzero_lower")
    count = 4 if name in four_lanes else 2
    for index in range(begin + 1, end):
        if "_flag_dyn" in lines[index]:
            require(len(dynamic_ids(lines, index)) == count, f"{name}: a live rotating family lost lanes")
    bounds = tuple(range(-1, count + 2))
    if name == "rotation_nonzero_lower":
        bounds = tuple(range(2, 9))
    for upper in bounds:
        for key in (0, 1):
            try:
                replay_function(lines, upper, key, allow_barrier=nested)
            except ValueError as error:
                raise ValueError(f"{name}, ub={upper}, k={key}: {error}") from error


def check(text):
    for name in POSITIVE:
        check_positive(text, name)
    for name in REJECTED:
        check_rejected(text, name)
    # This input has valid slots for these values but the two keys do not have
    # the same visit sequence. The old compiler hangs on lane 1 at n=4,k=0.
    lines = function_lines(text, "different_symbol_slots")
    for upper in (0, 1, 2, 4):
        for key in (0, 1):
            replay_function(lines, upper, key, allow_barrier=True)
    lines = function_lines(text, "nested_static_reentry")
    outer, inner = blocks(lines, "scf.for ")
    require(sum("PIPE_ALL" in line for line in lines[inner[1] + 1:outer[1]]) == 1,
            "nested static compensation needs one drain-to-next-prime fence")
    require(not any("PIPE_ALL" in line for line in lines[inner[0]:inner[1]]),
            "nested static re-entry fence moved into the inner body")
    for upper in (-1, 0, 1, 2, 4):
        for key in (0, 1):
            replay_function(lines, upper, key, allow_barrier=True)


def has_matching_static_id(lines, indices):
    try:
        same_static_id(lines, indices, "rejected static pair")
    except ValueError:
        return False
    return True


def has_closed_two_pipe_handshake(lines, begin, end, first_ops, second_ops, first_pipe, second_pipe):
    carried_sets = events(lines, "set_flag", second_pipe, first_pipe)
    carried_waits = events(lines, "wait_flag", second_pipe, first_pipe)
    if len(carried_sets) != 2 or len(carried_waits) != 2:
        return False
    if not has_matching_static_id(lines, carried_sets + carried_waits):
        return False
    fwd_sets = events(lines, "set_flag", first_pipe, second_pipe)
    fwd_waits = events(lines, "wait_flag", first_pipe, second_pipe)
    if len(fwd_sets) != 1 or len(fwd_waits) != 1 or not has_matching_static_id(lines, fwd_sets + fwd_waits):
        return False
    return (carried_sets[0] < begin < carried_waits[0] < first_ops[0] <= first_ops[-1] <
            fwd_sets[0] < fwd_waits[0] < second_ops[0] <= second_ops[-1] <
            carried_sets[1] < end < carried_waits[1])


def has_loop_static_pair(lines, begin, end):
    """Require a closed, ID-matched static handshake anchored around loop memory ops."""
    loads = [i for i in range(begin + 1, end) if "pto.tload " in strip_comment(lines[i])]
    stores = [i for i in range(begin + 1, end) if "pto.tstore " in strip_comment(lines[i])]
    if loads and stores:
        if loads[-1] < stores[0]:
            return has_closed_two_pipe_handshake(lines, begin, end, loads, stores, "MTE2", "MTE3")
        if stores[-1] < loads[0]:
            return has_closed_two_pipe_handshake(lines, begin, end, stores, loads, "MTE3", "MTE2")
    return False


def top_level_loop_barriers(lines, begin, end):
    depth = 0
    barriers = []
    for index in range(begin + 1, end):
        code = strip_comment(lines[index])
        if depth == 0 and "pto.barrier <PIPE_ALL>" in code and "auto_sync_tail_barrier" not in code:
            barriers.append(index)
        depth += code.count("{") - code.count("}")
    return barriers


def has_covering_loop_barriers(lines, begin, end):
    for line in lines:
        code = strip_comment(line)
        if "pto.set_flag[" in code or "pto.wait_flag[" in code:
            return False
    loads = [i for i in range(begin + 1, end) if "pto.tload " in strip_comment(lines[i])]
    stores = [i for i in range(begin + 1, end) if "pto.tstore " in strip_comment(lines[i])]
    if not (loads and stores):
        return False
    first_ops, second_ops = (loads, stores) if loads[-1] < stores[0] else (stores, loads)
    if first_ops[-1] >= second_ops[0]:
        return False
    barriers = top_level_loop_barriers(lines, begin, end)
    has_fwd = any(first_ops[-1] < idx < second_ops[0] for idx in barriers)
    has_bwd = any(idx < first_ops[0] or idx > second_ops[-1] for idx in barriers)
    return has_fwd and has_bwd


def check_rejected(text, name):
    lines = function_lines(text, name)
    require(not any("_flag_dyn" in strip_comment(line) for line in lines),
            f"{name}: unproved dynamic selector admitted")
    loop_spans = blocks(lines, "scf.for ")
    require(bool(loop_spans), f"{name}: missing carrying scf.for")
    begin, end = loop_spans[-1]
    require(has_loop_static_pair(lines, begin, end) or has_covering_loop_barriers(lines, begin, end),
            f"{name}: rejected dependency lost full non-tail loop synchronization")


def check_bufid(text):
    pattern = re.compile(r"pto\.(get_buf|rls_buf)\[#pto\.pipe_event_type<(\w+)>, (\d+), (\d+)\]")
    for name in POSITIVE + REJECTED:
        lines = function_lines(text, name)
        require(not any("_flag_dyn" in line for line in lines), f"{name}: BufID left dynamic event siblings")
        active, acquired, released = {}, Counter(), Counter()
        for index, line in enumerate(lines):
            match = pattern.search(line)
            if not match:
                continue
            kind, pipe, event, mode = match.groups()
            require(mode == "0", f"{name}: unexpected token mode")
            key = pipe, int(event), int(mode)
            if kind == "get_buf":
                require(key not in active, f"{name}: duplicate buffer acquire {key}")
                active[key] = index
                acquired[key] += 1
            else:
                require(key in active, f"{name}: release without matching ID/pipe acquire {key}")
                begin = active.pop(key)
                memory = any(re.search(r"pto\.(tload|tstore|tmov) ", item) for item in lines[begin:index])
                require(memory, f"{name}: token bracket protects no memory operation")
                released[key] += 1
        require(acquired and acquired == released and not active,
                f"{name}: missing/mismatched per-ID BufID brackets")


def check_pressure(text):
    lines = function_lines(text, "rotation_pressure")
    begin, end = blocks(lines, "scf.for ")[0]
    body = lines[begin + 1:end]
    require(any("PIPE_ALL" in line for line in body), "phase pressure did not exhaust the event pool")
    require(any("_flag_dyn" in line for line in body), "phase pressure lost all live rotating families")
    for index in range(begin + 1, end):
        if "_flag_dyn" in lines[index]:
            require(len(dynamic_ids(lines, index)) == 4, "phase pressure shrank a live four-lane family")
    for upper in range(-1, 6):
        replay_function(lines, upper, 0, allow_barrier=True)


def check_ownership(text):
    """No lane may change owners before its preceding consumption completes."""
    for name in ("dynamic_and_static_ready", "sibling_slot_loops"):
        lines = function_lines(text, name)
        loops = blocks(lines, "scf.for ")
        ready_ids = set()
        for begin, end in loops:
            body = lines[begin + 1:end]
            require(not any("PIPE_ALL" in line for line in body), f"{name}: lost pipelined loop body")
            sets = events(lines, "set_flag_dyn", "MTE2", "V")
            waits = events(lines, "wait_flag_dyn", "MTE2", "V")
            sets = [index for index in sets if begin < index < end]
            waits = [index for index in waits if begin < index < end]
            require(len(sets) == len(waits) == 1, f"{name}: lost full-width dynamic READY pair")
            ids = dynamic_ids(lines, sets[0])
            require(len(ids) == 2 and ids == dynamic_ids(lines, waits[0]), f"{name}: mismatched READY lane map")
            ready_ids.update(ids)
        if name == "dynamic_and_static_ready":
            static_sets = events(lines, "set_flag", "MTE2", "V")
            static_waits = events(lines, "wait_flag", "MTE2", "V")
            require(len(static_sets) == len(static_waits) == 1, "ownership: unrelated static READY disappeared")
            same_static_id(lines, static_sets + static_waits, "unrelated static READY")
            event = re.search(r"EVENT_ID(\d+)", lines[static_sets[0]])
            require(event is not None and int(event[1]) not in ready_ids,
                    "ownership: unrelated static READY steals a live rotating lane")
            for upper in (-1, 0, 1, 2, 3, 4):
                replay_function(lines, upper, 0, True)
        else:
            require(len(loops) == 2, "ownership: missing sibling carrying loop")
            for first in (-1, 0, 1, 2, 3):
                for second in (-1, 0, 1, 2, 3):
                    replay_function(lines, first, second, True)
    check_nested_backedge(text)


def check_nested_backedge(text):
    """A later unscoped wait must complete before the next outer-loop prime."""
    lines = function_lines(text, "nested_then_static")
    outer, inner = blocks(lines, "scf.for ")
    require(not any("PIPE_ALL" in line for line in lines[inner[0]:inner[1]]),
            "nested handoff fence entered the pipelined inner body")
    for source, target in (("MTE2", "V"), ("V", "MTE2")):
        sets = events(lines, "set_flag_dyn", source, target)
        waits = events(lines, "wait_flag_dyn", source, target)
        sets = [index for index in sets if inner[0] < index < inner[1]]
        waits = [index for index in waits if inner[0] < index < inner[1]]
        require(len(sets) == len(waits) == 1, "nested backedge lost a dynamic inner handshake")
        ids = dynamic_ids(lines, sets[0])
        require(len(ids) == 2 and ids == dynamic_ids(lines, waits[0]), "nested backedge lost a slot lane")
    static_sets = events(lines, "set_flag", "V", "MTE2")
    static_waits = events(lines, "wait_flag", "V", "MTE2")
    static_sets = [index for index in static_sets if inner[1] < index < outer[1]]
    static_waits = [
        index
        for index in static_waits
        if inner[1] < index < outer[1] and "pto.slot_boundary_owner" not in lines[index]
    ]
    require(len(static_sets) == len(static_waits) == 1, "nested backedge lost the later unscoped handshake")
    same_static_id(lines, static_sets + static_waits, "later static FREE")
    require(static_sets[0] < static_waits[0], "later static FREE changed execution order")
    for upper in (-1, 0, 1, 2, 3, 4):
        replay_function(lines, upper, 0, True)


def check_prefetch(text, trips, allow_barrier=False):
    """Include the external static prefill in the same channel-ownership graph."""
    lines = function_lines(text, "shifted_prefetch")
    paths = [None]
    if trips <= 3:
        paths.extend(product((False, True), repeat=trips))
    else:
        paths.extend([[False] * trips, [True] * trips,
                      [bool(i % 2) for i in range(trips)], [not bool(i % 2) for i in range(trips)]])
    for path in paths:
        replay = replay_function(lines, trips, 0, allow_barrier, path)
        require(replay.loop_trips == [(0, trips)], f"prefetch: expected exactly {trips} loop trips")
        if allow_barrier:
            require(replay.loop_barriers > 0, "disabled dedup did not exercise safe resource fallback")


def self_test():
    """Reject balanced-but-unordered reuse and both old boundary mistakes."""
    prefix = """func.func @test() {
%c0 = arith.constant 0 : index
%c1 = arith.constant 1 : index
"""
    pair = "pto.set_flag[<PIPE_MTE2>, <PIPE_MTE3>, <EVENT_ID0>]\n"
    pair += "pto.wait_flag[<PIPE_MTE2>, <PIPE_MTE3>, <EVENT_ID0>]\n"
    valid = prefix + pair + "}\n"
    replay = RotationReplay()
    replay.block(extract_function(valid))
    replay.check_graph()
    mutations = {
        "double prime": prefix + pair.splitlines()[0] + "\n" + pair + "}\n",
        "empty drain": prefix + pair.splitlines()[1] + "\n}\n",
        "unordered reuse": prefix + pair + pair + "}\n",
    }
    for label, source in mutations.items():
        try:
            replay = RotationReplay()
            replay.block(extract_function(source))
            replay.check_graph()
        except ValueError:
            continue
        raise ValueError(f"oracle accepted malformed protocol: {label}")
    arithmetic = RotationReplay()
    arithmetic.env.update({"%negative": -1, "%three": 3, "%three$": 9, "%i32min": 2147483648, "%one": 1, "%t": True})
    arithmetic.scalar("%unsigned = arith.remui %negative, %three : index")
    arithmetic.scalar("%signed = arith.remsi %negative, %three : index")
    arithmetic.scalar("%end = arith.maxsi %negative, %three : index")
    arithmetic.scalar("%ult = arith.cmpi ult, %negative, %three : index")
    arithmetic.scalar("%ule = arith.cmpi ule, %negative, %three : index")
    arithmetic.scalar("%ugt = arith.cmpi ugt, %negative, %three : index")
    arithmetic.scalar("%uge = arith.cmpi uge, %negative, %three : index")
    arithmetic.scalar("%slt = arith.cmpi slt, %negative, %three : index")
    arithmetic.scalar("%eq_dollar = arith.cmpi eq, %three, %three$ : index")
    arithmetic.scalar("%slt_i32 = arith.cmpi slt, %i32min, %one : i32")
    arithmetic.scalar("%eq_i1 = arith.cmpi eq, %t, %negative : i1")
    require(arithmetic.env["%unsigned"] == 0 and arithmetic.env["%signed"] == -1,
            "raw remainder semantics lost the operation's actual index width")
    require(arithmetic.env["%end"] == 3, "negative upper bound did not clamp to the lower bound")
    require(arithmetic.env["%ult"] is False and arithmetic.env["%ule"] is False and
            arithmetic.env["%ugt"] is True and arithmetic.env["%uge"] is True and arithmetic.env["%slt"] is True,
            "unsigned arith.cmpi predicate was evaluated with signed comparison")
    require(arithmetic.env["%eq_dollar"] is False, "arith.cmpi truncated trailing non-word SSA character")
    require(arithmetic.env["%slt_i32"] is True and arithmetic.env["%eq_i1"] is True,
            "arith.cmpi ignored operand integer bitwidth")
    self_test_rejected_checks()
    print("PASS: rotation oracle rejects duplicate/missing boundaries and unordered one-bit reuse")


def self_test_rejected_checks():
    """Pin M7 (no stray outside forward pair), M8 (forward + back-edge barriers), and comment stripping."""
    stray_fwd = """func.func @stray_fwd() {
  pto.set_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
  pto.set_flag[<PIPE_MTE2>, <PIPE_MTE3>, <EVENT_ID1>]
  scf.for %i = %c0 to %n step %c1 {
    pto.wait_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
    pto.tload ins(%a) outs(%t)
    pto.set_flag[<PIPE_MTE2>, <PIPE_MTE3>, <EVENT_ID1>]
    pto.wait_flag[<PIPE_MTE2>, <PIPE_MTE3>, <EVENT_ID1>]
    pto.tstore ins(%t) outs(%z)
    pto.set_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
  }
  pto.wait_flag[<PIPE_MTE2>, <PIPE_MTE3>, <EVENT_ID1>]
  pto.wait_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
  return
}
"""
    single_barrier = """func.func @single_barrier() {
  scf.for %i = %c0 to %n step %c1 {
    pto.tload ins(%a) outs(%t)
    pto.barrier <PIPE_ALL>
    pto.tstore ins(%t) outs(%z)
  }
  return
}
"""
    both_barriers = """func.func @both_barriers() {
  scf.for %i = %c0 to %n step %c1 {
    pto.tload ins(%a) outs(%t)
    pto.barrier <PIPE_ALL>
    pto.tstore ins(%t) outs(%z)
    pto.barrier <PIPE_ALL>
  }
  return
}
"""
    for label, source in (("stray_fwd", stray_fwd), ("single_barrier", single_barrier)):
        try:
            check_rejected(source, label)
        except ValueError:
            continue
        raise ValueError(f"rejected checker accepted malformed sync: {label}")
    check_rejected(both_barriers, "both_barriers")
    try:
        same_static_id(["pto.set_flag[<PIPE_MTE2>, <PIPE_MTE3>, %x] // <EVENT_ID0>"], [0], "comment_id")
    except ValueError:
        return
    raise ValueError("same_static_id matched EVENT_ID inside trailing comment")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="*", type=Path)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--bufid", action="store_true")
    parser.add_argument("--function", help="check one existing two-slot rotation fixture")
    parser.add_argument("--pressure", action="store_true")
    parser.add_argument("--ownership", action="store_true")
    parser.add_argument("--rejected-function")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    for path in args.logs:
        text = path.resolve(strict=True).read_text(encoding="utf-8")
        if args.bufid:
            check_bufid(text)
        elif args.rejected_function:
            check_rejected(text, args.rejected_function)
        elif args.pressure:
            check_pressure(text)
        elif args.ownership:
            check_ownership(text)
        elif args.function:
            check_positive(text, args.function)
        else:
            check(text)
    require(args.self_test or args.logs, "provide compiler output or --self-test")
    if args.logs:
        if args.bufid:
            print("PASS: fourteen BufID fixtures; paired per-ID memory brackets, no event siblings")
        elif args.function:
            print(f"PASS: {args.function}; emitted-IR lane and memory ordering")
        elif args.rejected_function:
            print(f"PASS: {args.rejected_function}; conservative static synchronization")
        elif args.pressure:
            print("PASS: four-lane pressure; intact live families, safe spill, no orphan boundaries")
        elif args.ownership:
            print("PASS: rotating/static event ownership and sibling-loop handoff; full-width dynamic bodies")
        else:
            print("PASS: eight legal dynamic protocols and six proof rejections; emitted-IR lane and memory ordering")


if __name__ == "__main__":
    main()
