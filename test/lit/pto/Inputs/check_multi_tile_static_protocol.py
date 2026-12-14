# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check conservative PIPE_ALL fallback for unacknowledged mixed and equal-slot branch sync."""

import argparse
from itertools import product
from pathlib import Path

from check_multi_tile_nested_and_mixed_slot import blocks, events, function_lines, require, strip_comment
from check_multi_tile_rotation_protocol import replay_function


NESTED_NAMES = ("mixed_nested_then_else", "mixed_nested_else_then")
NAMES = (
    "mixed_then_else",
    "mixed_else_then",
    "mixed_nested_then_else",
    "mixed_nested_else_then",
    "equal_slot_then_else",
    "equal_slot_else_then",
    "equal_invariant_slot_then_else",
)

VEC_TY = "!pto.tile_buf<vec, 16x16xf16>"
MB_TY = f"!pto.multi_tile_buf<{VEC_TY}, count=2>"
DOUBLE_PRIME_NEGATIVE = f"""func.func @double_prime(%n: index, %s: index) {{
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %mb = pto.alloc_multi_tile : {MB_TY}
  pto.set_flag[<PIPE_MTE2>, <PIPE_MTE3>, <EVENT_ID0>]
  pto.set_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
  scf.for %i = %c0 to %n step %c1 {{
    pto.wait_flag[<PIPE_MTE2>, <PIPE_MTE3>, <EVENT_ID0>]
    pto.wait_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
    scf.if %cond {{
      %t0 = pto.multi_tile_get %mb[%c0] : {MB_TY} -> {VEC_TY}
      pto.tload ins(%a) outs(%t0 : {VEC_TY})
    }} else {{
      %slot = arith.remui %s, %c2 : index
      %td = pto.multi_tile_get %mb[%slot] : {MB_TY} -> {VEC_TY}
      pto.tstore ins(%td : {VEC_TY}) outs(%z)
    }}
    pto.set_flag[<PIPE_MTE2>, <PIPE_MTE3>, <EVENT_ID0>]
    pto.set_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
  }}
  pto.wait_flag[<PIPE_MTE2>, <PIPE_MTE3>, <EVENT_ID0>]
  pto.wait_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
  return
}}
"""


def self_test_rejects_double_prime():
    """Ensure the partial-order replay oracle rejects asynchronous bidirectional double-priming."""
    lines = DOUBLE_PRIME_NEGATIVE.splitlines()
    for decision in (False, True):
        try:
            replay_function(lines, 1, 0, allow_barrier=True, decisions=[decision])
        except ValueError as error:
            require("lane reuse lacks WAIT->next SET ordering" in str(error),
                    f"unexpected rejection reason for decision={decision}: {error}")
            continue
        raise ValueError(f"partial-order replay oracle accepted double-primed static flags (decision={decision})")


def check(text):
    """Verify mutually exclusive branch families degrade to an unconditional in-loop PIPE_ALL."""
    for name in NAMES:
        lines = function_lines(text, name)
        require(not any("_flag_dyn" in strip_comment(line) for line in lines), f"{name}: branch pair stayed dynamic")
        loop, = blocks(lines, "scf.for ")
        branch = blocks(lines, "scf.if ")[0]
        for source, target in (("MTE2", "MTE3"), ("MTE3", "MTE2")):
            require(not events(lines, "set_flag", source, target) and not events(lines, "wait_flag", source, target),
                    f"{name}: unacknowledged bidirectional static flag remained for {source}->{target}")
        has_hoisted_barrier = False
        for idx in range(loop[0] + 1, branch[0]):
            code = strip_comment(lines[idx])
            if "pto.barrier <PIPE_ALL>" in code and "auto_sync_tail_barrier" not in code:
                has_hoisted_barrier = True
                break
        require(has_hoisted_barrier, f"{name}: missing unconditional non-tail PIPE_ALL before scf.if")
        per_trip_branches = 2 if name in NESTED_NAMES else 1
        for trips in (0, 1, 2, 3):
            for key in (0, 1):
                for choices in product((False, True), repeat=trips * per_trip_branches):
                    replay_function(lines, trips, key, allow_barrier=True, decisions=choices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    args = parser.parse_args()
    self_test_rejects_double_prime()
    for path in args.logs:
        check(path.resolve(strict=True).read_text(encoding="utf-8"))
    print("PASS: seven mixed/equal-slot branch fallbacks; PIPE_ALL before scf.if and partial-order replay (n=0..3)")


if __name__ == "__main__":
    main()
