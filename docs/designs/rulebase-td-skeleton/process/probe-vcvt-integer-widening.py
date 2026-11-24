# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Measure physical-contract-supported integer-source vcvt widening cells."""

import argparse
import concurrent.futures
import itertools
import json
import os
from pathlib import Path
import re
import subprocess


COUNTS = (1, 2, 4, 8, 64, 128, 256)
PAIRS = (
    ("ui8", "ui16", "w2"),
    ("si8", "si16", "w2"),
    ("ui8", "ui32", "w4"),
    ("si8", "si32", "w4"),
    ("ui16", "ui32", "w2"),
    ("si16", "ui32", "w2"),
    ("si16", "si32", "w2"),
    ("si16", "f16", "same"),
    ("si16", "f32", "w2"),
)
WIDTHS = {
    "ui8": 8,
    "si8": 8,
    "ui16": 16,
    "si16": 16,
    "ui32": 32,
    "si32": 32,
    "f16": 16,
    "f32": 32,
}
LAYOUTS = {
    "cc": ("contiguous", "contiguous"),
    "cd2": ("contiguous", "deinterleaved = 2"),
    "cd4": ("contiguous", "deinterleaved = 4"),
    "ls2c": ("contiguous, lane_stride = 2", "contiguous"),
    "ls4c": ("contiguous, lane_stride = 4", "contiguous"),
    "d2c": ("deinterleaved = 2", "contiguous"),
    "d2d2": ("deinterleaved = 2", "deinterleaved = 2"),
    "d2d4": ("deinterleaved = 2", "deinterleaved = 4"),
    "d4d4": ("deinterleaved = 4", "deinterleaved = 4"),
    "ls2d2": ("contiguous, lane_stride = 2", "deinterleaved = 2"),
    "ls4d2": ("contiguous, lane_stride = 4", "deinterleaved = 2"),
}
LAYOUT_SETS = {
    "w2": ("cc", "cd2", "ls2c", "d2d4", "ls2d2", "d2d2", "cd4", "ls4c", "d2c"),
    "w4": ("cc", "cd4", "ls4c", "d2d4", "ls2d2", "cd2", "ls2c", "d4d4", "ls4d2", "d2c"),
    "same": ("cc", "d2d2", "d4d4", "cd2", "ls2c"),
}
PASSES = {
    "verify": (),
    "layout": ("-vmi-lower-unified-to-legacy", "-pto-validate-vmi-layout-ir"),
    "direct": ("-vmi-to-vpto",),
    "legacy": ("-vmi-lower-unified-to-legacy", "-vmi-to-vpto"),
}
VREG = re.compile(r"!pto\.vreg<[^>]+>")
VCVT = re.compile(r"^\s*%\S+ = pto\.vcvt .*", re.MULTILINE)
OP = re.compile(
    r"\bpto\.(pset_b\d+|vcvt|vor|vbitcast|vdintlv|vintlv|vzunpack|vsunpack|vpack|vunpack)\b"
)
PART = re.compile(r'part = "([^"]+)"')
MASK = re.compile(r"!pto\.mask<[^>]+>")


def make_vmi_ir(source, destination, count, layout):
    source_layout, result_layout = LAYOUTS[layout]
    source_type = f"!pto.vmi.vreg<{count}x{source}, #pto.vmi.layout<{source_layout}>>"
    result_type = (
        f"!pto.vmi.vreg<{count}x{destination}, #pto.vmi.layout<{result_layout}>>"
    )
    return (
        f"module {{ func.func @probe(%x: {source_type}) -> {result_type} {{ "
        f"%y = pto.vmi.vcvt %x : {source_type} -> {result_type} "
        f"return %y : {result_type} }} }}"
    )


def make_physical_ir(source, destination):
    source_type = f"!pto.vreg<{2048 // WIDTHS[source]}x{source}>"
    result_type = f"!pto.vreg<{2048 // WIDTHS[destination]}x{destination}>"
    mask_type = f"!pto.mask<b{WIDTHS[source]}>"
    if destination == "f16":
        attrs = 'rnd = "R"'
    elif WIDTHS[destination] == 4 * WIDTHS[source]:
        attrs = 'part = "P0"'
    else:
        attrs = 'part = "EVEN"'
    return (
        f"module {{ func.func @probe(%x: {source_type}, %m: {mask_type}) -> {result_type} {{ "
        f"%y = pto.vcvt %x, %m {{{attrs}}} : {source_type}, {mask_type} -> {result_type} "
        f"return %y : {result_type} }} }}"
    )


def physical_graph(output):
    signature = re.search(
        r"func\.func @probe\((.*?)\)\s*->\s*(.*?)\s*\{", output, re.DOTALL
    )
    source_chunks = VREG.findall(signature.group(1)) if signature else []
    result_chunks = VREG.findall(signature.group(2)) if signature else []
    leaves = []
    for line in VCVT.findall(output):
        types = VREG.findall(line)
        masks = MASK.findall(line)
        parts = PART.findall(line)
        leaves.append(
            {
                "part": parts[0] if parts else None,
                "mask": masks[0] if masks else None,
                "source": types[0] if types else None,
                "result": types[-1] if types else None,
                "line": line.strip(),
            }
        )
    return {
        "source_chunks": source_chunks,
        "result_chunks": result_chunks,
        "ops": OP.findall(output),
        "vcvt": leaves,
    }


def run(binary, ir, flags, capture_graph=False):
    result = subprocess.run(
        (str(binary), "-", *flags),
        input=ir,
        text=True,
        capture_output=True,
        timeout=20,
        check=False,
    )
    errors = [line.strip() for line in result.stderr.splitlines() if "error:" in line]
    if result.returncode and not errors:
        errors = [result.stderr.strip() or f"exit {result.returncode} without stderr"]
    return {
        "ok": result.returncode == 0,
        "errors": errors,
        "graph": physical_graph(result.stdout)
        if result.returncode == 0 and capture_graph
        else None,
    }


def probe(binary, cell):
    source, destination, family, count, layout = cell
    ir = make_vmi_ir(source, destination, count, layout)
    stages = {
        name: run(binary, ir, flags, name in ("direct", "legacy"))
        for name, flags in PASSES.items()
    }
    return {
        "source": source,
        "destination": destination,
        "family": family,
        "count": count,
        "layout": layout,
        "stages": stages,
    }


def summarize(rows, physical):
    passes = {
        stage: sum(row["stages"][stage]["ok"] for row in rows) for stage in PASSES
    }
    both = [
        row
        for row in rows
        if row["stages"]["direct"]["ok"] and row["stages"]["legacy"]["ok"]
    ]
    return {
        "type_pairs": len(PAIRS),
        "cells": len(rows),
        "passes": passes,
        "both_graphs_equal": sum(
            row["stages"]["direct"]["graph"] == row["stages"]["legacy"]["graph"]
            for row in both
        ),
        "both_passed": len(both),
        "physical_contract_passed": sum(result["ok"] for result in physical.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="pto-test-opt binary")
    parser.add_argument(
        "output_dir", type=Path, help="directory for JSONL and contract outputs"
    )
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    try:
        binary = args.binary.resolve(strict=True)
    except OSError as error:
        parser.error(f"cannot resolve binary: {error}")
    if not binary.is_file() or not os.access(binary, os.X_OK):
        parser.error(f"not an executable file: {binary}")
    output_dir = args.output_dir.resolve()
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        parser.error(f"cannot create output directory: {error}")
    cells = [
        (source, destination, family, count, layout)
        for source, destination, family in PAIRS
        for count, layout in itertools.product(COUNTS, LAYOUT_SETS[family])
    ]
    physical = {
        f"{source}->{destination}": run(
            binary, make_physical_ir(source, destination), ("-o", "/dev/null")
        )
        for source, destination, _ in PAIRS
    }
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(lambda cell: probe(binary, cell), cells))
    with (output_dir / "vcvt-integer-widening.jsonl").open(
        "w", encoding="utf-8"
    ) as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    with (output_dir / "vcvt-integer-widening-physical.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(physical, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(summarize(rows, physical), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
