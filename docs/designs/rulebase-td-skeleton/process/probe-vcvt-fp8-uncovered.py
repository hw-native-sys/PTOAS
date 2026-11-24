# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Probe uncovered FP8 cast layout/type cells through distinct compiler gates."""

import argparse
import concurrent.futures
import itertools
import json
import pathlib
import re
import subprocess


COUNTS = (1, 2, 4, 8, 64, 128, 256)
FP8 = ("f8E4M3", "f8E4M3FN", "f8E4M3FNUZ", "f8E4M3B11FNUZ",
       "f8E5M2", "f8E5M2FNUZ", "!pto.hif8")
NARROW = {
    "f32": (("d2_ls2", "deinterleaved = 2", "contiguous, lane_stride = 2"),
            ("d4_c", "deinterleaved = 4", "contiguous"),
            ("c_c", "contiguous", "contiguous")),
    "f16": (("d2_c", "deinterleaved = 2", "contiguous"),
            ("c_c", "contiguous", "contiguous")),
    "bf16": (("d2_c", "deinterleaved = 2", "contiguous"),
             ("c_c", "contiguous", "contiguous")),
}
WIDEN = (
    ("c_d4", "contiguous", "deinterleaved = 4"),
    ("ls4_c", "contiguous, lane_stride = 4", "contiguous"),
    ("c_c", "contiguous", "contiguous"),
    ("c_d2", "contiguous", "deinterleaved = 2"),
    ("ls2_c", "contiguous, lane_stride = 2", "contiguous"),
)
PASSES = {
    "verifier": (),
    "layout": ("-pto-validate-vmi-layout-ir",),
    "legacy": ("-vmi-lower-unified-to-legacy",
               "-vmi-mask-granularity-assignment",
               "-vmi-layout-assignment", "-vmi-to-vpto"),
    "direct": ("-vmi-to-vpto",),
    "trial": ("-vmi-to-vpto=vmi-parts-trial=true",),
}
PHYSICAL = re.compile(r"\bpto\.(pset_b\d+|vcvt|vor|vdintlv|vintlv|vbitcast|vpack|vunpack)\b")


def module_for(cell):
    _, source, result, count, _, source_layout, result_layout = cell
    source_type = f"!pto.vmi.vreg<{count}x{source}, #pto.vmi.layout<{source_layout}>>"
    result_type = f"!pto.vmi.vreg<{count}x{result}, #pto.vmi.layout<{result_layout}>>"
    attrs = ' {saturate = "SAT"}' if cell[0] == "narrow" else ""
    return (f"module {{ func.func @probe(%x: {source_type}) -> {result_type} {{ "
            f"%y = pto.vmi.vcvt %x{attrs} : {source_type} -> {result_type} "
            f"return %y : {result_type} }} }}")


def run_stage(binary, program, stage):
    result = subprocess.run(
        (str(binary), "-", *PASSES[stage], "-verify-each"), input=program,
        text=True, capture_output=True, timeout=30, check=False,
    )
    errors = [line.strip() for line in result.stderr.splitlines() if "error:" in line]
    return result.returncode == 0, result.stdout, errors[0] if errors else ""


def run_cell(binary, cell):
    record = dict(zip(("direction", "source", "result", "count", "layout",
                       "source_layout", "result_layout"), cell))
    program = module_for(cell)
    record["stages"] = {}
    for stage in PASSES:
        ok, output, error = run_stage(binary, program, stage)
        record["stages"][stage] = {"ok": ok, "error": error}
        if ok and stage in ("legacy", "direct", "trial"):
            record["stages"][stage]["graph"] = PHYSICAL.findall(output)
            record["stages"][stage]["vcvt"] = [
                line.strip() for line in output.splitlines() if "pto.vcvt " in line
            ]
    return record


def cells():
    for source, relations in NARROW.items():
        for result, count, relation in itertools.product(
                ("f8E4M3FN", "f8E5M2", "!pto.hif8"), COUNTS, relations):
            yield ("narrow", source, result, count, *relation)
    for source, result, count, relation in itertools.product(
            FP8, ("f16", "bf16", "f32"), COUNTS, WIDEN):
        yield ("widen", source, result, count, *relation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not args.binary.is_file() or args.workers < 1:
        parser.error("binary must exist and workers must be positive")
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(lambda cell: run_cell(args.binary, cell), cells()))
    args.output.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )
    print(f"cells={len(records)} output={args.output}")
    for direction in ("narrow", "widen"):
        subset = [record for record in records if record["direction"] == direction]
        print(direction, len(subset), {
            stage: sum(record["stages"][stage]["ok"] for record in subset)
            for stage in PASSES
        })


if __name__ == "__main__":
    main()
