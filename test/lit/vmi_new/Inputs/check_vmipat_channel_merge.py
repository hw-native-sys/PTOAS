# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check channel merge graphs against the existing physical lowering."""

import concurrent.futures
import json
from pathlib import Path
import subprocess
import sys


COUNTS = (1, 2, 4, 8, 64, 128, 256)
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools/vmipat-gen"))
from type_expansion import STORAGE_BITS as ELEMENTS



def program_for(element, channels, count, layout):
    source = f"!pto.vmi.vreg<{count // channels}x{element}, #pto.vmi.layout<contiguous>>"
    result = f"!pto.vmi.vreg<{count}x{element}, #pto.vmi.layout<{layout}>>"
    args = ", ".join(f"%x{i}: {source}" for i in range(channels))
    inputs = ", ".join(f"%x{i}" for i in range(channels))
    types = ", ".join([source] * channels)
    return (f"module {{ func.func @merge({args}) -> {result} {{ "
            f'%r = "pto.vmi.channel_merge"({inputs}) : ({types}) -> {result} '
            f"return %r : {result} }} }}")


def lower(tool, program, passes):
    return subprocess.run((tool, "-", *passes, "-verify-each"),
                          input=program, text=True, capture_output=True,
                          timeout=30, check=False)


def cells():
    return [(element, channels, count, layout)
            for element in ELEMENTS for channels in (2, 4) for count in COUNTS
            if count % channels == 0 and count // channels in COUNTS
            for layout in ("contiguous", f"deinterleaved = {channels}")]


def snapshot(tool, output):
    def collect(cell):
        result = lower(tool, program_for(*cell), ("-vmi-to-vpto",))
        return {"cell": cell, "returncode": result.returncode,
                "stdout": result.stdout, "stderr": result.stderr}

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        records = list(pool.map(collect, cells()))
    output.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    accepted = [row for row in records if row["returncode"] == 0]
    print(f"MERGE_BASELINE cells={len(records)} accepted={len(accepted)} "
          f"rejected={len(records) - len(accepted)}")


def check(tool, baseline):
    records = json.loads(baseline.read_text(encoding="utf-8"))
    accepted = 0
    rejected = []
    for row in records:
        cell = tuple(row["cell"])
        program = program_for(*cell)
        direct = lower(tool, program, ("-vmi-to-vpto",))
        if direct.returncode != row["returncode"] or direct.stdout != row["stdout"]:
            raise AssertionError(f"legacy behavior changed: {cell}\n{direct.stderr}")
        element, channels, count, layout = cell
        supported = layout != "contiguous" or count * ELEMENTS[element] % (channels * 2048) == 0
        if (direct.returncode == 0) != supported:
            raise AssertionError(f"channel support domain differs: {cell}\n{direct.stderr}")
        if direct.returncode:
            rejected.append(cell)
            continue
        accepted += 1
        assigned = lower(tool, program, ("-vmi-layout-assignment",))
        if assigned.returncode:
            raise AssertionError(f"assignment failed: {cell}\n{assigned.stderr}")
        migrated = lower(tool, program, ("-vmi-layout-assignment", "-vmi-to-vpto"))
        if migrated.returncode or migrated.stdout != direct.stdout:
            raise AssertionError(f"physical IR differs: {cell}\n{migrated.stderr}")
        unified = lower(tool, program, ("-vmi-lower-unified-to-legacy",
                                        "-vmi-layout-assignment", "-vmi-to-vpto"))
        if unified.returncode or unified.stdout != direct.stdout:
            raise AssertionError(f"unified physical IR differs: {cell}\n{unified.stderr}")
    print(f"MERGE_CHECK cells={len(records)} matched={accepted} "
          f"rejected={len(rejected)} domain=pass exact=pass")


if __name__ == "__main__":
    if sys.argv[1] == "snapshot":
        snapshot(sys.argv[2], Path(sys.argv[3]))
    else:
        check(sys.argv[2], Path(sys.argv[3]))
