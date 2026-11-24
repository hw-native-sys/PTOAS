# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compare the complete finite vselr domain before and after migration."""

import concurrent.futures
import json
from pathlib import Path
import subprocess
import sys


ELEMENTS = {
    8: ("f8E4M3", "f8E4M3FN", "f8E4M3FNUZ", "f8E4M3B11FNUZ",
        "f8E5M2", "f8E5M2FNUZ", "!pto.hif8", "!pto.f4E1M2x2",
        "!pto.f4E2M1x2", "i8", "si8", "ui8"),
    16: ("f16", "bf16", "!pto.hif8x2", "i16", "si16", "ui16"),
    32: ("f32", "tf32", "i32", "si32", "ui32"),
}


def program(element, index, count, assigned=True):
    layout = ", #pto.vmi.layout<contiguous>" if assigned else ""
    value = f"!pto.vmi.vreg<{count}x{element}{layout}>"
    indices = f"!pto.vmi.vreg<{count}x{index}{layout}>"
    return (f"func.func @test(%src: {value}, %idx: {indices}) -> {value} {{ "
            f"%r = pto.vmi.vselr %src, %idx : {value}, {indices} -> {value} "
            f"return %r : {value} }}")


def run(tool, cell, assigned=True):
    result = subprocess.run(
        [tool, "-", "-vmi-lower-unified-to-legacy", "-vmi-layout-assignment",
         "-vmi-to-vpto", "-verify-each"],
        input=program(*cell, assigned), text=True, capture_output=True,
        timeout=30, check=False)
    return {"cell": cell, "status": result.returncode, "ir": result.stdout,
            "diagnostic": result.stderr}


def cells():
    return [(element, f"{sign}{bits}", count)
            for bits, elements in ELEMENTS.items() for element in elements
            for sign in ("i", "si", "ui") for count in (1, 2, 4, 8, 64, 128, 256)]


def main():
    mode, tool, path = sys.argv[1:]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(lambda cell: run(tool, cell), cells()))
    accepted = sum(row["status"] == 0 for row in records)
    if mode == "snapshot":
        Path(path).write_text(json.dumps(records) + "\n", encoding="utf-8")
    else:
        baseline = json.loads(Path(path).read_text(encoding="utf-8"))
        for before, after in zip(baseline, records):
            if before["cell"] != list(after["cell"]) or before["status"] != after["status"]:
                raise AssertionError(f"domain changed: {after}")
            if before["ir"] != after["ir"]:
                raise AssertionError(f"physical IR changed: {after}")
            if after["status"] == 0:
                inferred = run(tool, after["cell"], assigned=False)
                if inferred["status"] or inferred["ir"] != after["ir"]:
                    raise AssertionError(f"inferred layout differs: {inferred}")
        if len(baseline) != len(records):
            raise AssertionError("matrix size changed")
    print(f"VSELR_{mode.upper()} cells={len(records)} accepted={accepted} "
          f"rejected={len(records) - accepted}")


if __name__ == "__main__":
    main()
