#!/usr/bin/env python3
# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent Layer-1 event and BufID protocol checker for EmitC C++ output.

This module shares zero implementation code with PTOAS's internal SyncOracle.
It parses generated EmitC C++ directly and verifies static event pairing,
1-bit hardware event return-path reuse safety, hardware ID legality, and
BufID lifecycle pairing across straight-line code and structured control flow.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any


CONCRETE_PIPES = frozenset({
    "PIPE_S",
    "PIPE_V",
    "PIPE_M",
    "PIPE_MTE1",
    "PIPE_MTE2",
    "PIPE_MTE3",
    "PIPE_FIX",
    "PIPE_MTE4",
    "PIPE_MTE5",
    "PIPE_V2",
    "VIRTUAL_PIPE_MTE2_L1A",
    "VIRTUAL_PIPE_MTE2_L1B",
})

ALL_TRACKED_PIPES = tuple(sorted(CONCRETE_PIPES))

PREAMBLE_HELPER_PREFIXES = ("ptoas_", "PTOAS__")

EVENT_ID_RE = re.compile(r"^EVENT_ID(\d+)$")
INT_LIT_RE = re.compile(r"^(?:0x[0-9a-fA-F]+|\d+)[uUlL]*$")
FUNC_HEADER_RE = re.compile(
    r'(?:^|\n)\s*(?:[\w:<>,*&\[\]"\s]+?\s+)?([A-Za-z_]\w*)\s*\([^;{}]*\)\s*(?:const\s*)?$'
)
SYNC_CALL_RE = re.compile(
    r"\b(set_flag|wait_flag|pipe_barrier|get_buf|rls_buf|ptoas_auto_sync_tail)\s*\(([^;{}]*)\)\s*;"
)
UNMODELED_CF_RE = re.compile(r"\b(goto|switch|break|continue)\b")
RETURN_RE = re.compile(r"\breturn\b[^;]*;")
NON_FUNC_KEYWORDS = frozenset({
    "if", "else", "for", "while", "switch", "catch", "struct", "class",
    "enum", "namespace", "union", "do",
})


@dataclass(frozen=True)
class Violation:
    function: str
    view: str
    line: int
    kind: str
    detail: str


@dataclass(frozen=True)
class SyncCallNode:
    line: int
    callee: str
    args: tuple[str, ...]


@dataclass(frozen=True)
class UnmodeledCFNode:
    line: int
    kind: str


@dataclass
class IfNode:
    line: int
    then_body: list[Any]
    else_body: list[Any]


@dataclass
class LoopNode:
    line: int
    kind: str
    body: list[Any]
    header: str = ""


@dataclass
class SyncCounts:
    pipe_all_barriers: int = 0
    pipe_v_barriers: int = 0
    other_barriers: int = 0
    static_set_flags: int = 0
    static_wait_flags: int = 0
    dynamic_set_flags: int = 0
    dynamic_wait_flags: int = 0
    static_get_bufs: int = 0
    static_rls_bufs: int = 0
    dynamic_get_bufs: int = 0
    dynamic_rls_bufs: int = 0
    auto_sync_tails: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "pipe_all_barriers": self.pipe_all_barriers,
            "pipe_v_barriers": self.pipe_v_barriers,
            "other_barriers": self.other_barriers,
            "static_set_flags": self.static_set_flags,
            "static_wait_flags": self.static_wait_flags,
            "dynamic_set_flags": self.dynamic_set_flags,
            "dynamic_wait_flags": self.dynamic_wait_flags,
            "static_get_bufs": self.static_get_bufs,
            "static_rls_bufs": self.static_rls_bufs,
            "dynamic_get_bufs": self.dynamic_get_bufs,
            "dynamic_rls_bufs": self.dynamic_rls_bufs,
            "auto_sync_tails": self.auto_sync_tails,
        }


@dataclass
class AnalysisResult:
    functions_analyzed: int = 0
    total_loops: int = 0
    modeled_loops: int = 0
    unmodeled_loops: int = 0
    has_dynamic_sync: bool = False
    unmodeled_reasons: list[str] = field(default_factory=list)
    violations: list[Violation] = field(default_factory=list)
    counts: SyncCounts = field(default_factory=SyncCounts)

    @property
    def is_fully_modeled(self) -> bool:
        return (
            not self.has_dynamic_sync
            and self.unmodeled_loops == 0
            and not self.unmodeled_reasons
        )


@dataclass
class ProtocolState:
    clocks: dict[str, dict[str, int]]
    pending_events: dict[tuple[str, str, int], dict[str, int]]
    last_wait_time: dict[tuple[str, str, int], int]
    held_bufids: dict[int, tuple[str, int]]

    @classmethod
    def initial(cls) -> ProtocolState:
        clocks = {
            pipe: {other: (1 if other == pipe else 0) for other in ALL_TRACKED_PIPES}
            for pipe in ALL_TRACKED_PIPES
        }
        return cls(clocks=clocks, pending_events={}, last_wait_time={}, held_bufids={})

    def clone(self) -> ProtocolState:
        return ProtocolState(
            clocks={p: dict(vec) for p, vec in self.clocks.items()},
            pending_events={k: dict(v) for k, v in self.pending_events.items()},
            last_wait_time=dict(self.last_wait_time),
            held_bufids=dict(self.held_bufids),
        )


def strip_comments_and_strings(source: str) -> str:
    """Replace C++ comments and string contents with spaces, preserving newlines."""
    out: list[str] = []
    idx = 0
    length = len(source)
    while idx < length:
        ch = source[idx]
        nxt = source[idx + 1] if idx + 1 < length else ""
        if ch == "/" and nxt == "/":
            out.append("  ")
            idx += 2
            while idx < length and source[idx] != "\n":
                out.append(" ")
                idx += 1
            continue
        if ch == "/" and nxt == "*":
            out.append("  ")
            idx += 2
            while idx < length:
                if source[idx] == "*" and idx + 1 < length and source[idx + 1] == "/":
                    out.append("  ")
                    idx += 2
                    break
                out.append("\n" if source[idx] == "\n" else " ")
                idx += 1
            continue
        if ch in ('"', "'"):
            quote = ch
            out.append(quote)
            idx += 1
            while idx < length:
                cur = source[idx]
                if cur == "\\" and idx + 1 < length:
                    out.append("  ")
                    idx += 2
                    continue
                if cur == quote:
                    out.append(quote)
                    idx += 1
                    break
                out.append("\n" if cur == "\n" else " ")
                idx += 1
            continue
        out.append(ch)
        idx += 1
    return "".join(out)


def find_matching_delim(text: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    """Return index of matching closing delimiter, or -1 if unbalanced."""
    depth = 0
    idx = open_idx
    length = len(text)
    while idx < length:
        ch = text[idx]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return idx
        idx += 1
    return -1


def _header_declares_non_function(prefix: str) -> bool:
    trimmed = prefix.strip()
    if not trimmed:
        return True
    if trimmed.endswith("="):
        return True
    for kw in ("struct ", "class ", "enum ", "namespace ", "union ", "extern "):
        if re.search(r"\b" + kw.strip() + r"\b", trimmed):
            if "(" not in trimmed or trimmed.rfind(kw.strip()) > trimmed.rfind(")"):
                return True
    return False


def _is_container_block(prefix: str) -> bool:
    trimmed = prefix.strip()
    if "(" in trimmed:
        return False
    return bool(re.search(r"\b(extern|namespace)\b", trimmed))


def extract_functions(clean_cpp: str, base_line_offset: int = 0) -> list[tuple[str, int, str]]:
    """Extract top-level C++ user/kernel function definitions (name, start_line, body)."""
    functions: list[tuple[str, int, str]] = []
    idx = 0
    length = len(clean_cpp)
    stmt_start = 0

    while idx < length:
        ch = clean_cpp[idx]
        if ch == ";":
            stmt_start = idx + 1
            idx += 1
            continue
        if ch == "#":
            nl = clean_cpp.find("\n", idx)
            if nl == -1:
                break
            stmt_start = nl + 1
            idx = nl + 1
            continue
        if ch == "{":
            close_idx = find_matching_delim(clean_cpp, idx, "{", "}")
            if close_idx == -1:
                break
            header = clean_cpp[stmt_start:idx]
            inner_start_line = base_line_offset + clean_cpp.count("\n", 0, idx)
            if _is_container_block(header):
                functions.extend(
                    extract_functions(clean_cpp[idx + 1 : close_idx], inner_start_line)
                )
            elif not _header_declares_non_function(header):
                match = FUNC_HEADER_RE.search(header)
                if match is not None:
                    name = match.group(1)
                    if name not in NON_FUNC_KEYWORDS and not name.startswith(PREAMBLE_HELPER_PREFIXES):
                        functions.append((name, inner_start_line + 1, clean_cpp[idx + 1 : close_idx]))
            stmt_start = close_idx + 1
            idx = close_idx + 1
            continue
        idx += 1
    return functions


def split_core_section_views(body: str) -> list[tuple[str, str]]:
    """Split a function body into Cube/Vector preprocessor views if guarded by __DAV_*__."""
    has_cube = "__DAV_CUBE__" in body
    has_vec = "__DAV_VEC__" in body
    if not has_cube and not has_vec:
        return [("default", body)]
    views: list[tuple[str, str]] = []
    if has_cube:
        views.append(("cube", _filter_core_macro(body, active_macro="__DAV_CUBE__")))
    if has_vec:
        views.append(("vec", _filter_core_macro(body, active_macro="__DAV_VEC__")))
    return views


def _filter_core_macro(body: str, active_macro: str) -> str:
    """Keep lines active under `active_macro` while preserving line counts."""
    stack: list[tuple[bool, bool]] = []
    out_lines: list[str] = []
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("#if"):
            if "__DAV_CUBE__" in stripped or "__DAV_VEC__" in stripped:
                is_active = active_macro in stripped
                stack.append((True, is_active))
                out_lines.append("")
                continue
            stack.append((False, True))
            out_lines.append("")
            continue
        if stripped.startswith("#else"):
            if stack:
                is_core, was_active = stack[-1]
                if is_core:
                    stack[-1] = (True, not was_active)
            out_lines.append("")
            continue
        if stripped.startswith("#endif"):
            if stack:
                stack.pop()
            out_lines.append("")
            continue
        if stripped.startswith("#"):
            out_lines.append("")
            continue
        visible = all(flag for _, flag in stack)
        out_lines.append(line if visible else "")
    return "\n".join(out_lines)


def _split_args(arg_text: str) -> tuple[str, ...]:
    if not arg_text.strip():
        return ()
    parts: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(arg_text):
        if ch in "([<":
            depth += 1
        elif ch in ")]>":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            parts.append(arg_text[start:idx].strip())
            start = idx + 1
    parts.append(arg_text[start:].strip())
    return tuple(parts)


def _parse_plain_segment(segment: str, base_line: int, allow_return: bool) -> list[Any]:
    events: list[tuple[int, Any]] = []
    for match in SYNC_CALL_RE.finditer(segment):
        line = base_line + segment.count("\n", 0, match.start())
        events.append((match.start(), SyncCallNode(line, match.group(1), _split_args(match.group(2)))))
    for match in UNMODELED_CF_RE.finditer(segment):
        line = base_line + segment.count("\n", 0, match.start())
        events.append((match.start(), UnmodeledCFNode(line, match.group(1))))
    if not allow_return:
        for match in RETURN_RE.finditer(segment):
            line = base_line + segment.count("\n", 0, match.start())
            events.append((match.start(), UnmodeledCFNode(line, "early_return")))
    events.sort(key=lambda item: item[0])
    return [node for _, node in events]


def _skip_ws(text: str, idx: int) -> int:
    length = len(text)
    while idx < length and text[idx].isspace():
        idx += 1
    return idx


def _parse_single_or_block_stmt(
    text: str, idx: int, base_line: int, allow_return: bool
) -> tuple[list[Any], int]:
    idx = _skip_ws(text, idx)
    if idx >= len(text):
        return [], idx
    if text[idx] == "{":
        close_idx = find_matching_delim(text, idx, "{", "}")
        if close_idx == -1:
            line = base_line + text.count("\n", 0, idx)
            return [UnmodeledCFNode(line, "unbalanced_brace")], len(text)
        inner_base = base_line + text.count("\n", 0, idx)
        nodes = parse_block(text[idx + 1 : close_idx], inner_base, allow_return=allow_return)
        return nodes, close_idx + 1
    semi = text.find(";", idx)
    if semi == -1:
        return _parse_plain_segment(text[idx:], base_line + text.count("\n", 0, idx), allow_return), len(text)
    seg_base = base_line + text.count("\n", 0, idx)
    return _parse_plain_segment(text[idx : semi + 1], seg_base, allow_return), semi + 1


CF_HEAD_RE = re.compile(r"\b(if|for|while|do)\b")


def parse_block(text: str, base_line: int, allow_return: bool = True) -> list[Any]:
    """Parse a C++ statement sequence into structured control-flow & sync nodes."""
    nodes: list[Any] = []
    pos = 0
    length = len(text)

    while pos < length:
        match = CF_HEAD_RE.search(text, pos)
        if match is None:
            nodes.extend(_parse_plain_segment(text[pos:], base_line + text.count("\n", 0, pos), allow_return))
            break
        kw = match.group(1)
        kw_pos = match.start()
        if kw_pos > pos:
            nodes.extend(
                _parse_plain_segment(text[pos:kw_pos], base_line + text.count("\n", 0, pos), allow_return)
            )
        line = base_line + text.count("\n", 0, kw_pos)
        after_kw = _skip_ws(text, match.end())

        if kw == "do":
            if after_kw < length and text[after_kw] == "{":
                body_nodes, next_pos = _parse_single_or_block_stmt(text, after_kw, base_line, allow_return=False)
                tail = _skip_ws(text, next_pos)
                if text[tail:].startswith("while"):
                    paren = _skip_ws(text, tail + 5)
                    if paren < length and text[paren] == "(":
                        close_p = find_matching_delim(text, paren, "(", ")")
                        if close_p != -1:
                            semi = text.find(";", close_p)
                            next_pos = semi + 1 if semi != -1 else close_p + 1
                nodes.append(LoopNode(line, "do_while", body_nodes))
                pos = next_pos
                continue
            pos = match.end()
            continue

        if after_kw >= length or text[after_kw] != "(":
            pos = match.end()
            continue
        close_paren = find_matching_delim(text, after_kw, "(", ")")
        if close_paren == -1:
            nodes.append(UnmodeledCFNode(line, "unbalanced_paren"))
            break

        if kw == "if":
            then_nodes, next_pos = _parse_single_or_block_stmt(text, close_paren + 1, base_line, allow_return=False)
            else_nodes: list[Any] = []
            peek = _skip_ws(text, next_pos)
            if text[peek:].startswith("else") and (
                peek + 4 >= length or not (text[peek + 4].isalnum() or text[peek + 4] == "_")
            ):
                else_start = _skip_ws(text, peek + 4)
                if text[else_start:].startswith("if") and (
                    else_start + 2 >= length or not (text[else_start + 2].isalnum() or text[else_start + 2] == "_")
                ):
                    else_nodes, next_pos = _parse_else_if_chain(text, else_start, base_line)
                else:
                    else_nodes, next_pos = _parse_single_or_block_stmt(text, else_start, base_line, allow_return=False)
            nodes.append(IfNode(line, then_nodes, else_nodes))
            pos = next_pos
            continue

        header_text = text[after_kw + 1 : close_paren].strip()
        body_nodes, next_pos = _parse_single_or_block_stmt(text, close_paren + 1, base_line, allow_return=False)
        nodes.append(LoopNode(line, kw, body_nodes, header=header_text))
        pos = next_pos

    return nodes


def _parse_else_if_chain(text: str, if_pos: int, base_line: int) -> tuple[list[Any], int]:
    line = base_line + text.count("\n", 0, if_pos)
    paren = _skip_ws(text, if_pos + 2)
    if paren >= len(text) or text[paren] != "(":
        return [UnmodeledCFNode(line, "malformed_else_if")], if_pos + 2
    close_p = find_matching_delim(text, paren, "(", ")")
    if close_p == -1:
        return [UnmodeledCFNode(line, "unbalanced_paren")], len(text)
    then_nodes, next_pos = _parse_single_or_block_stmt(text, close_p + 1, base_line, allow_return=False)
    else_nodes: list[Any] = []
    peek = _skip_ws(text, next_pos)
    if text[peek:].startswith("else") and (
        peek + 4 >= len(text) or not (text[peek + 4].isalnum() or text[peek + 4] == "_")
    ):
        else_start = _skip_ws(text, peek + 4)
        if text[else_start:].startswith("if") and (
            else_start + 2 >= len(text) or not (text[else_start + 2].isalnum() or text[else_start + 2] == "_")
        ):
            else_nodes, next_pos = _parse_else_if_chain(text, else_start, base_line)
        else:
            else_nodes, next_pos = _parse_single_or_block_stmt(text, else_start, base_line, allow_return=False)
    return [IfNode(line, then_nodes, else_nodes)], next_pos


def _parse_static_event_id(token: str) -> int | None:
    tok = token.strip()
    match = EVENT_ID_RE.match(tok)
    if match is not None:
        return int(match.group(1))
    if INT_LIT_RE.match(tok):
        cleaned = tok.rstrip("uUlL")
        return int(cleaned, 0)
    return None


def _parse_static_int(token: str) -> int | None:
    tok = token.strip()
    if INT_LIT_RE.match(tok):
        return int(tok.rstrip("uUlL"), 0)
    return None


def _tree_contains_unmodeled_or_dynamic(nodes: list[Any]) -> tuple[bool, bool]:
    """Return (has_unmodeled_cf, has_dynamic_sync) anywhere inside `nodes`."""
    unmodeled = False
    dynamic = False
    for node in nodes:
        if isinstance(node, UnmodeledCFNode):
            unmodeled = True
        elif isinstance(node, SyncCallNode):
            if node.callee in ("set_flag", "wait_flag") and len(node.args) >= 3:
                if _parse_static_event_id(node.args[2]) is None:
                    dynamic = True
            elif node.callee in ("get_buf", "rls_buf") and len(node.args) >= 2:
                if _parse_static_int(node.args[1]) is None:
                    dynamic = True
        elif isinstance(node, IfNode):
            u1, d1 = _tree_contains_unmodeled_or_dynamic(node.then_body)
            u2, d2 = _tree_contains_unmodeled_or_dynamic(node.else_body)
            unmodeled = unmodeled or u1 or u2
            dynamic = dynamic or d1 or d2
        elif isinstance(node, LoopNode):
            u1, d1 = _tree_contains_unmodeled_or_dynamic(node.body)
            unmodeled = unmodeled or u1
            dynamic = dynamic or d1
    return unmodeled, dynamic


def _prune_acked_waits(state: ProtocolState) -> dict[tuple[str, str, int], int]:
    """Return only wait obligations not yet acknowledged on `state`."""
    unacked: dict[tuple[str, str, int], int] = {}
    for key, wait_ts in state.last_wait_time.items():
        src, dst, _ = key
        if state.clocks[src][dst] < wait_ts:
            unacked[key] = wait_ts
    return unacked


def _merge_states(states: list[ProtocolState]) -> ProtocolState:
    """Conservatively join states from multiple feasible control-flow paths."""
    if len(states) == 1:
        return states[0].clone()

    unacked_per_state = [_prune_acked_waits(s) for s in states]
    own_max = {
        pipe: max(s.clocks[pipe][pipe] for s in states) + 1
        for pipe in ALL_TRACKED_PIPES
    }

    merged_clocks: dict[str, dict[str, int]] = {}
    for pipe in ALL_TRACKED_PIPES:
        row: dict[str, int] = {}
        for src in ALL_TRACKED_PIPES:
            if pipe == src:
                row[src] = own_max[pipe]
            else:
                row[src] = min(s.clocks[pipe][src] for s in states)
        merged_clocks[pipe] = row

    merged_unacked: dict[tuple[str, str, int], int] = {}
    for unacked in unacked_per_state:
        for key in unacked:
            _, dst, _ = key
            merged_unacked[key] = own_max[dst]

    merged_pending: dict[tuple[str, str, int], dict[str, int]] = {}
    all_pending_keys: set[tuple[str, str, int]] = set()
    for s in states:
        all_pending_keys.update(s.pending_events.keys())

    for pkey in all_pending_keys:
        snaps = [s.pending_events[pkey] for s in states if pkey in s.pending_events]
        snap = {
            src: min(item[src] for item in snaps)
            for src in ALL_TRACKED_PIPES
        }
        # Preserve causal ack carried by a pending event across the merge.
        for ukey in merged_unacked:
            _, dst, _ = ukey
            relevant = [
                (s, umap[ukey])
                for s, umap in zip(states, unacked_per_state)
                if ukey in umap
            ]
            if relevant and all(
                pkey in s.pending_events and s.pending_events[pkey][dst] >= req_ts
                for s, req_ts in relevant
            ):
                snap[dst] = max(snap[dst], own_max[dst])
        merged_pending[pkey] = snap

    merged_bufids: dict[int, tuple[str, int]] = {}
    for s in states:
        for bid, info in s.held_bufids.items():
            merged_bufids.setdefault(bid, info)

    return ProtocolState(
        clocks=merged_clocks,
        pending_events=merged_pending,
        last_wait_time=merged_unacked,
        held_bufids=merged_bufids,
    )


CONST_INT_DECL_RE = re.compile(
    r"\bconst\s+(?:int64_t|int32_t|int|uint64_t|uint32_t|size_t)\s+"
    r"([A-Za-z_]\w*)\s*=\s*(-?(?:0x[0-9a-fA-F]+|\d+)[uUlL]*)\s*;"
)
SIGNED_INT_LIT_RE = re.compile(r"^-?(?:0x[0-9a-fA-F]+|\d+)[uUlL]*$")
FOR_INIT_RE = re.compile(
    r"^(?:(?:const\s+)?(?:int64_t|int32_t|int|uint64_t|uint32_t|size_t)\s+)?"
    r"([A-Za-z_]\w*)\s*=\s*(-?[A-Za-z0-9_]+)$"
)
FOR_COND_RE = re.compile(r"^([A-Za-z_]\w*)\s*(<|<=|>|>=)\s*(-?[A-Za-z0-9_]+)$")
FOR_STEP_AUG_RE = re.compile(r"^([A-Za-z_]\w*)\s*(\+=|-=)\s*(-?[A-Za-z0-9_]+)$")
FOR_STEP_INC_RE = re.compile(r"^(?:(\+\+|--)([A-Za-z_]\w*)|([A-Za-z_]\w*)(\+\+|--))$")


def _extract_const_ints(body: str) -> dict[str, int]:
    """Extract single-assignment integer constants declared in a function body."""
    raw: dict[str, list[int]] = {}
    for match in CONST_INT_DECL_RE.finditer(body):
        name = match.group(1)
        val = int(match.group(2).rstrip("uUlL"), 0)
        raw.setdefault(name, []).append(val)
    result: dict[str, int] = {}
    for name, vals in raw.items():
        if len(vals) == 1:
            result[name] = vals[0]
    return result


def _resolve_int_token(token: str, const_ints: dict[str, int]) -> int | None:
    tok = token.strip()
    if SIGNED_INT_LIT_RE.match(tok):
        return int(tok.rstrip("uUlL"), 0)
    if tok in const_ints:
        return const_ints[tok]
    return None


def _compute_static_for_trips(header: str, const_ints: dict[str, int]) -> int | None:
    """Compute exact trip count for canonical `for (iv = lo; iv < hi; iv += step)`."""
    parts = [part.strip() for part in header.split(";")]
    if len(parts) != 3:
        return None
    m_init = FOR_INIT_RE.match(parts[0])
    m_cond = FOR_COND_RE.match(parts[1])
    if m_init is None or m_cond is None:
        return None
    iv_init, init_tok = m_init.group(1), m_init.group(2)
    iv_cond, op, bound_tok = m_cond.group(1), m_cond.group(2), m_cond.group(3)
    if iv_init != iv_cond:
        return None

    step_val: int | None = None
    m_aug = FOR_STEP_AUG_RE.match(parts[2])
    if m_aug is not None:
        if m_aug.group(1) != iv_init:
            return None
        step_mag = _resolve_int_token(m_aug.group(3), const_ints)
        if step_mag is None:
            return None
        step_val = step_mag if m_aug.group(2) == "+=" else -step_mag
    else:
        m_inc = FOR_STEP_INC_RE.match(parts[2])
        if m_inc is None:
            return None
        iv_step = m_inc.group(2) or m_inc.group(3)
        inc_op = m_inc.group(1) or m_inc.group(4)
        if iv_step != iv_init:
            return None
        step_val = 1 if inc_op == "++" else -1

    init_val = _resolve_int_token(init_tok, const_ints)
    bound_val = _resolve_int_token(bound_tok, const_ints)
    if init_val is None or bound_val is None or step_val == 0:
        return None

    if op == "<" and step_val > 0:
        return 0 if init_val >= bound_val else (bound_val - init_val + step_val - 1) // step_val
    if op == "<=" and step_val > 0:
        return 0 if init_val > bound_val else (bound_val - init_val) // step_val + 1
    if op == ">" and step_val < 0:
        mag = -step_val
        return 0 if init_val <= bound_val else (init_val - bound_val + mag - 1) // mag
    if op == ">=" and step_val < 0:
        mag = -step_val
        return 0 if init_val < bound_val else (init_val - bound_val) // mag + 1
    return None


class _FunctionVerifier:
    def __init__(
        self,
        func_name: str,
        view: str,
        arch: str,
        result: AnalysisResult,
        const_ints: dict[str, int] | None = None,
    ) -> None:
        self.func_name = func_name
        self.view = view
        self.arch = arch.lower()
        self.result = result
        self.const_ints = const_ints or {}
        self._recorded_violations: set[tuple[int, str, str]] = set()
        self._counted_loops: set[int] = set()

    def _add_violation(self, line: int, kind: str, detail: str) -> None:
        sig = (line, kind, detail)
        if sig in self._recorded_violations:
            return
        self._recorded_violations.add(sig)
        self.result.violations.append(Violation(self.func_name, self.view, line, kind, detail))

    def _record_counts(self, nodes: list[Any]) -> None:
        for node in nodes:
            if isinstance(node, SyncCallNode):
                self._count_sync_call(node)
            elif isinstance(node, IfNode):
                self._record_counts(node.then_body)
                self._record_counts(node.else_body)
            elif isinstance(node, LoopNode):
                self.result.total_loops += 1
                self._record_counts(node.body)

    def _count_sync_call(self, node: SyncCallNode) -> None:
        counts = self.result.counts
        if node.callee == "pipe_barrier" and node.args:
            pipe = node.args[0]
            if pipe == "PIPE_ALL":
                counts.pipe_all_barriers += 1
            elif pipe == "PIPE_V":
                counts.pipe_v_barriers += 1
            else:
                counts.other_barriers += 1
        elif node.callee == "ptoas_auto_sync_tail":
            counts.auto_sync_tails += 1
        elif node.callee == "set_flag" and len(node.args) >= 3:
            if _parse_static_event_id(node.args[2]) is not None:
                counts.static_set_flags += 1
            else:
                counts.dynamic_set_flags += 1
                self.result.has_dynamic_sync = True
        elif node.callee == "wait_flag" and len(node.args) >= 3:
            if _parse_static_event_id(node.args[2]) is not None:
                counts.static_wait_flags += 1
            else:
                counts.dynamic_wait_flags += 1
                self.result.has_dynamic_sync = True
        elif node.callee == "get_buf" and len(node.args) >= 2:
            if _parse_static_int(node.args[1]) is not None:
                counts.static_get_bufs += 1
            else:
                counts.dynamic_get_bufs += 1
                self.result.has_dynamic_sync = True
        elif node.callee == "rls_buf" and len(node.args) >= 2:
            if _parse_static_int(node.args[1]) is not None:
                counts.static_rls_bufs += 1
            else:
                counts.dynamic_rls_bufs += 1
                self.result.has_dynamic_sync = True

    def verify(self, nodes: list[Any]) -> None:
        self._record_counts(nodes)
        state = ProtocolState.initial()
        final_state, fully_tracked = self._exec_nodes(nodes, state)
        if not fully_tracked:
            return
        for (src, dst, eid) in sorted(final_state.pending_events):
            self._add_violation(
                0,
                "leaked_set",
                f"unconsumed set_flag({src}, {dst}, EVENT_ID{eid}) at function exit",
            )
        for bid, (pipe, line) in sorted(final_state.held_bufids.items()):
            self._add_violation(
                line,
                "bufid_leaked_hold",
                f"unreleased get_buf({pipe}, {bid}) at function exit",
            )

    def _exec_nodes(self, nodes: list[Any], state: ProtocolState) -> tuple[ProtocolState, bool]:
        cur = state
        tracked = True
        for node in nodes:
            if isinstance(node, UnmodeledCFNode):
                reason = f"{self.func_name}:{node.kind}@L{node.line}"
                if reason not in self.result.unmodeled_reasons:
                    self.result.unmodeled_reasons.append(reason)
                tracked = False
                continue
            if isinstance(node, SyncCallNode):
                ok = self._exec_sync_call(node, cur, tracked)
                if not ok:
                    tracked = False
                continue
            if isinstance(node, IfNode):
                cur, branch_ok = self._exec_if(node, cur, tracked)
                tracked = tracked and branch_ok
                continue
            if isinstance(node, LoopNode):
                cur, loop_ok = self._exec_loop(node, cur, tracked)
                tracked = tracked and loop_ok
                continue
        return cur, tracked

    def _exec_if(self, node: IfNode, state: ProtocolState, tracked: bool) -> tuple[ProtocolState, bool]:
        then_state, then_ok = self._exec_nodes(node.then_body, state.clone())
        else_state, else_ok = self._exec_nodes(node.else_body, state.clone())
        if tracked and then_ok and else_ok:
            if set(then_state.pending_events) != set(else_state.pending_events):
                self._add_violation(
                    node.line,
                    "branch_event_imbalance",
                    f"if/else pending event mismatch: then={sorted(then_state.pending_events)} "
                    f"else={sorted(else_state.pending_events)}",
                )
            if set(then_state.held_bufids) != set(else_state.held_bufids):
                self._add_violation(
                    node.line,
                    "branch_bufid_imbalance",
                    f"if/else held buf_id mismatch: then={sorted(then_state.held_bufids)} "
                    f"else={sorted(else_state.held_bufids)}",
                )
        return _merge_states([then_state, else_state]), (then_ok and else_ok)

    def _exec_loop(self, node: LoopNode, state: ProtocolState, tracked: bool) -> tuple[ProtocolState, bool]:
        has_unmodeled, has_dynamic = _tree_contains_unmodeled_or_dynamic(node.body)
        node_key = id(node)
        if has_unmodeled or has_dynamic:
            if node_key not in self._counted_loops:
                self._counted_loops.add(node_key)
                self.result.unmodeled_loops += 1
            # Still validate static hardware ID bounds inside unmodeled loops.
            self._validate_ids_only(node.body)
            return state, False

        if node_key not in self._counted_loops:
            self._counted_loops.add(node_key)
            self.result.modeled_loops += 1
        if not tracked:
            self._validate_ids_only(node.body)
            return state, False

        static_trips = (
            _compute_static_for_trips(node.header, self.const_ints)
            if node.kind == "for" and node.header
            else None
        )
        s0 = state.clone()
        if static_trips == 0:
            return s0, True

        s1, ok1 = self._exec_nodes(node.body, state.clone())
        if not ok1:
            states = [s1] if (node.kind == "do_while" or (static_trips is not None and static_trips >= 1)) else [s0, s1]
            return _merge_states(states), False
        if static_trips == 1:
            return s1, True

        if set(s1.pending_events) != set(s0.pending_events):
            self._add_violation(
                node.line,
                "loop_event_imbalance",
                f"{node.kind} body changes pending events: before={sorted(s0.pending_events)} "
                f"after={sorted(s1.pending_events)}",
            )
        if set(s1.held_bufids) != set(s0.held_bufids):
            self._add_violation(
                node.line,
                "loop_bufid_imbalance",
                f"{node.kind} body changes held buf_ids: before={sorted(s0.held_bufids)} "
                f"after={sorted(s1.held_bufids)}",
            )
        s2, ok2 = self._exec_nodes(node.body, s1.clone())
        if node.kind == "do_while" or (static_trips is not None and static_trips >= 2):
            states = [s1, s2]
        else:
            states = [s0, s1, s2]
        return _merge_states(states), ok2

    def _validate_ids_only(self, nodes: list[Any]) -> None:
        for node in nodes:
            if isinstance(node, SyncCallNode):
                self._check_call_id_legality(node)
            elif isinstance(node, IfNode):
                self._validate_ids_only(node.then_body)
                self._validate_ids_only(node.else_body)
            elif isinstance(node, LoopNode):
                self._validate_ids_only(node.body)

    def _check_call_id_legality(self, node: SyncCallNode) -> bool:
        if node.callee in ("set_flag", "wait_flag"):
            if len(node.args) < 3:
                self._add_violation(node.line, "malformed_sync_call", f"{node.callee} expects 3 args")
                return False
            src, dst, eid_tok = node.args[0], node.args[1], node.args[2]
            if src not in CONCRETE_PIPES or dst not in CONCRETE_PIPES:
                self._add_violation(node.line, "illegal_pipe", f"{node.callee}({src}, {dst}, {eid_tok})")
                return False
            eid = _parse_static_event_id(eid_tok)
            if eid is None:
                return False
            max_id = 6 if {src, dst} == {"PIPE_V", "PIPE_S"} else 7
            if eid < 0 or eid > max_id:
                self._add_violation(
                    node.line,
                    "illegal_event_id",
                    f"{node.callee}({src}, {dst}, EVENT_ID{eid}) exceeds legal range [0, {max_id}]",
                )
            return True
        if node.callee in ("get_buf", "rls_buf"):
            if len(node.args) < 2:
                self._add_violation(node.line, "malformed_sync_call", f"{node.callee} expects >=2 args")
                return False
            pipe, bid_tok = node.args[0], node.args[1]
            if pipe not in CONCRETE_PIPES:
                self._add_violation(node.line, "illegal_pipe", f"{node.callee}({pipe}, {bid_tok})")
                return False
            if self.arch == "a3":
                self._add_violation(node.line, "bufid_unsupported_on_arch", f"{node.callee} emitted on a3")
            bid = _parse_static_int(bid_tok)
            if bid is None:
                return False
            if bid < 0 or bid > 31:
                self._add_violation(
                    node.line,
                    "illegal_buf_id",
                    f"{node.callee}({pipe}, {bid}) exceeds hardware range [0, 31]",
                )
            return True
        return True

    def _exec_sync_call(self, node: SyncCallNode, state: ProtocolState, tracked: bool) -> bool:
        static_ok = self._check_call_id_legality(node)
        if not tracked or not static_ok:
            return static_ok

        if node.callee == "pipe_barrier":
            if node.args and node.args[0] == "PIPE_ALL":
                self._apply_pipe_all(state)
            return True

        if node.callee == "ptoas_auto_sync_tail":
            mode = node.args[0] if node.args else "PTOAutoSyncTailMode::kBarrierAll"
            if "kSetWaitMte3ToSEvent0" in mode:
                self._apply_set_flag(node.line, "PIPE_MTE3", "PIPE_S", 0, state)
                self._apply_wait_flag(node.line, "PIPE_MTE3", "PIPE_S", 0, state)
            else:
                self._apply_pipe_all(state)
            return True

        if node.callee == "set_flag":
            eid = _parse_static_event_id(node.args[2])
            if eid is not None:
                self._apply_set_flag(node.line, node.args[0], node.args[1], eid, state)
            return True

        if node.callee == "wait_flag":
            eid = _parse_static_event_id(node.args[2])
            if eid is not None:
                self._apply_wait_flag(node.line, node.args[0], node.args[1], eid, state)
            return True

        if node.callee == "get_buf":
            bid = _parse_static_int(node.args[1])
            if bid is not None:
                self._apply_get_buf(node.line, node.args[0], bid, state)
            return True

        if node.callee == "rls_buf":
            bid = _parse_static_int(node.args[1])
            if bid is not None:
                self._apply_rls_buf(node.line, node.args[0], bid, state)
            return True

        return True

    def _apply_pipe_all(self, state: ProtocolState) -> None:
        merged = {
            src: max(state.clocks[p][src] for p in ALL_TRACKED_PIPES)
            for src in ALL_TRACKED_PIPES
        }
        for pipe in ALL_TRACKED_PIPES:
            state.clocks[pipe] = dict(merged)
            state.clocks[pipe][pipe] += 1

    def _apply_set_flag(self, line: int, src: str, dst: str, eid: int, state: ProtocolState) -> None:
        key = (src, dst, eid)
        if key in state.pending_events:
            self._add_violation(
                line,
                "double_set_while_pending",
                f"set_flag({src}, {dst}, EVENT_ID{eid}) emitted while previous set is unconsumed",
            )
        elif key in state.last_wait_time:
            required_ts = state.last_wait_time[key]
            if state.clocks[src][dst] < required_ts:
                self._add_violation(
                    line,
                    "unacknowledged_event_reuse",
                    f"set_flag({src}, {dst}, EVENT_ID{eid}) reused without return path from {dst} to {src}",
                )
        state.clocks[src][src] += 1
        state.pending_events[key] = dict(state.clocks[src])

    def _apply_wait_flag(self, line: int, src: str, dst: str, eid: int, state: ProtocolState) -> None:
        key = (src, dst, eid)
        if key not in state.pending_events:
            self._add_violation(
                line,
                "unmatched_wait",
                f"wait_flag({src}, {dst}, EVENT_ID{eid}) has no preceding pending set_flag",
            )
            return
        snap = state.pending_events.pop(key)
        for pipe in ALL_TRACKED_PIPES:
            state.clocks[dst][pipe] = max(state.clocks[dst][pipe], snap[pipe])
        state.clocks[dst][dst] += 1
        state.last_wait_time[key] = state.clocks[dst][dst]

    def _apply_get_buf(self, line: int, pipe: str, bid: int, state: ProtocolState) -> None:
        if bid in state.held_bufids:
            prev_pipe, prev_line = state.held_bufids[bid]
            self._add_violation(
                line,
                "bufid_nested_acquire",
                f"get_buf({pipe}, {bid}) while buf_id {bid} is already held by {prev_pipe} (line {prev_line})",
            )
            return
        state.held_bufids[bid] = (pipe, line)

    def _apply_rls_buf(self, line: int, pipe: str, bid: int, state: ProtocolState) -> None:
        if bid not in state.held_bufids:
            self._add_violation(
                line,
                "bufid_unmatched_release",
                f"rls_buf({pipe}, {bid}) without matching active get_buf",
            )
            return
        held_pipe, _ = state.held_bufids[bid]
        if held_pipe != pipe:
            self._add_violation(
                line,
                "bufid_pipe_mismatch",
                f"rls_buf({pipe}, {bid}) does not match acquiring pipe {held_pipe}",
            )
            return
        del state.held_bufids[bid]


def analyze_emitc_cpp(cpp_source: str, arch: str) -> AnalysisResult:
    """Analyze generated EmitC C++ text with Layer-1 event and BufID protocol checks."""
    clean = strip_comments_and_strings(cpp_source)
    result = AnalysisResult()
    functions = extract_functions(clean)
    for name, start_line, body in functions:
        result.functions_analyzed += 1
        for view_name, view_body in split_core_section_views(body):
            const_ints = _extract_const_ints(view_body)
            nodes = parse_block(view_body, start_line, allow_return=True)
            verifier = _FunctionVerifier(name, view_name, arch, result, const_ints=const_ints)
            verifier.verify(nodes)
    return result
