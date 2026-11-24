# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check generated bitcast IR with and without layout assignment."""

import concurrent.futures
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools/vmipat-gen"))
from arity_contract import physical_parts_vreg
from type_expansion import LEGAL_ELEMENT_COUNTS, STORAGE_BITS


LAYOUTS = {"ls2": "contiguous, lane_stride = 2",
           "d2": "deinterleaved = 2",
           "d2ls2": "deinterleaved = 2, lane_stride = 2",
           "d2ls4": "deinterleaved = 2, lane_stride = 4",
           "ls4": "contiguous, lane_stride = 4",
           "d4": "deinterleaved = 4",
           "d4ls2": "deinterleaved = 4, lane_stride = 2",
           "d4ls4": "deinterleaved = 4, lane_stride = 4",
           "bd2": "block_deinterleaved = 2",
           "bd4": "block_deinterleaved = 4"}
COUNTS = tuple(sorted(LEGAL_ELEMENT_COUNTS))


def program(source, result, cases):
    functions = []
    for count, suffix, layout in cases:
        src = f"!pto.vmi.vreg<{count}x{source}, #pto.vmi.layout<{layout}>>"
        dst = f"!pto.vmi.vreg<{count}x{result}, #pto.vmi.layout<{layout}>>"
        functions.append(
            f"  func.func @n{count}_{suffix}(%x: {src}) -> {dst} {{\n"
            f'    %r = "pto.vmi.bitcast"(%x) : ({src}) -> {dst}\n'
            f"    return %r : {dst}\n  }}\n")
    return "module {\n" + "".join(functions) + "}\n"


def run(tool, source, passes):
    result = subprocess.run((tool, "-", *passes, "-verify-each"),
                            input=source, text=True, capture_output=True,
                            timeout=90, check=False)
    if result.returncode:
        raise RuntimeError(f"pto-test-opt failed: {result.stderr[:1200]}")
    return result.stdout


def check_pair(tool, source, result, cases):
    input_ir = program(source, result, cases)
    assigned = run(tool, input_ir, ("-vmi-layout-assignment",))
    suffixes = "|".join(re.escape(suffix) for _, suffix, _ in cases)
    expected_layouts = {suffix: layout for _, suffix, layout in cases}
    functions = re.split(rf"  func.func @n(\d+)_({suffixes})\b", assigned)
    if len(functions) != 1 + len(cases) * 3:
        raise AssertionError(f"assignment function count differs: {source} -> {result}")
    for position in range(1, len(functions), 3):
        count, layout, body = functions[position:position + 3]
        expected_layout = expected_layouts[layout]
        if "pto.vmi.bitcast" not in body or expected_layout not in body or "pto.ptodsl_pattern" in body:
            raise AssertionError(f"bitcast {source} -> {result} {layout} {count}: assignment differs")
    # Layout assignment and direct conversion share the generated fragment.
    direct = run(tool, input_ir, ("-vmi-to-vpto",))
    migrated = run(tool, input_ir, ("-vmi-layout-assignment", "-vmi-to-vpto"))
    if direct != migrated:
        raise AssertionError(f"physical IR differs: {source} -> {result}")
    expected_views = 0 if source == result else sum(
        len(physical_parts_vreg(count, source, layout, STORAGE_BITS))
        for count, _, layout in cases)
    if direct.count("pto.vbitcast ") != expected_views:
        raise AssertionError(f"view count differs: {source} -> {result}")
    return len(cases)


def main():
    tool = sys.argv[1]
    selected = sys.argv[2:]
    if selected in (["group_slots"], ["group_slots_stride"]):
        strides = (1,) if selected == ["group_slots"] else (2, 4)
        cases = tuple((groups, f"g{groups}s{slots}ls{stride}",
                       f"num_groups = {groups}, slots = {slots}"
                       + (f", lane_stride = {stride}" if stride != 1 else ""))
                      for groups in (1, 2, 4, 8) for slots in (1, 8)
                      for stride in strides)
    else:
        if len(selected) != 2 or len(set(selected)) != 2 or any(suffix not in LAYOUTS for suffix in selected):
            raise ValueError("provide group_slots, group_slots_stride, or two distinct layout names")
        cases = tuple((count, suffix, LAYOUTS[suffix])
                      for suffix in selected for count in COUNTS)
    pairs = [(source, result)
             for source, source_bits in STORAGE_BITS.items()
             for result, result_bits in STORAGE_BITS.items()
             if source_bits == result_bits]
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        checked = list(pool.map(lambda pair: check_pair(tool, *pair, cases), pairs))
    label = "_".join(suffix.upper() for suffix in selected)
    print(f"BITCAST_{label} pairs={len(pairs)} cells={sum(checked)} "
          "selected=all physical_ir=equal")


if __name__ == "__main__":
    main()
