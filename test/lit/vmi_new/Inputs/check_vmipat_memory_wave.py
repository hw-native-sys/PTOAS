#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Verify generated selection and LLVM emission through the default CLI.

Each of the nine memory roots must receive a generated candidate and lower
without residual VMI. This integration case complements full-family tests.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys

ROOTS = (
    "pto.vmi.load",
    "pto.vmi.store",
    "pto.vmi.masked_load",
    "pto.vmi.masked_store",
    "pto.vmi.stride_load",
    "pto.vmi.stride_store",
    "pto.vmi.deinterleave_load",
    "pto.vmi.interleave_store",
    "pto.vmi.group_load",
)
SELECTED = re.compile(
    r"pto\.vmi\.(load|store|masked_load|masked_store|stride_load|stride_store|"
    r"deinterleave_load|interleave_store|group_load)\b"
    r"(?:(?!pto\.vmi\.).)*?pto\.vmipat\.selected = \"([^\"]+)\""
)


def run(tool, test, emit_ir=False):
    command = [
        tool,
        "--pto-arch=a5",
        "--pto-backend=vpto",
        "--emit-vpto-llvm-ir" if emit_ir else "--emit-vpto",
        "--mlir-print-ir-after=vmi-layout-assignment",
        str(test),
        "-o",
        "/dev/null",
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=180)
    return result


def selected_counts(stderr):
    counts = {root: 0 for root in ROOTS}
    for match in SELECTED.finditer(stderr):
        root = f"pto.vmi.{match.group(1)}"
        if root in counts:
            counts[root] += 1
    return counts


def fail(message):
    print(f"ERROR {message}")
    raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool")
    parser.add_argument("test")
    parser.add_argument("--emit-llvm", action="store_true",
                        help="also require default LLVM emission to succeed")
    args = parser.parse_args()

    default = run(args.tool, args.test)
    if default.returncode != 0:
        fail("default ptoas failed: " + default.stderr.strip().splitlines()[-1])
    default_counts = selected_counts(default.stderr)
    residual = default.stderr.count("VMI-RESIDUAL-OP")
    if residual:
        fail(f"default lowering left {residual} residual VMI diagnostic(s)")
    missing = [root for root in ROOTS if default_counts[root] == 0]
    if missing:
        fail("default pipeline selected no generated graph for: " + ", ".join(missing))

    if args.emit_llvm:
        llvm = run(args.tool, args.test, emit_ir=True)
        if llvm.returncode != 0:
            fail("default LLVM emission failed: " + llvm.stderr.strip())
        print(f"DEFAULT_LLVM_RC {llvm.returncode}")

    print(f"WAVE_ROOTS {len(ROOTS)}")
    for root in ROOTS:
        print(f"DEFAULT_SELECTED root={root} count={default_counts[root]}")
    print(f"DEFAULT_RC {default.returncode}")
    print(f"RESIDUAL {residual}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
