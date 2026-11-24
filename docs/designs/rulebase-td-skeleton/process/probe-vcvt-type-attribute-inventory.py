# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Probe unified vcvt type, attribute, and selected dense-layout boundaries."""

import argparse
import concurrent.futures
import itertools
import json
import os
from pathlib import Path
import subprocess


TYPES = (
    "si8",
    "ui8",
    "i8",
    "si16",
    "ui16",
    "i16",
    "si32",
    "ui32",
    "i32",
    "f16",
    "bf16",
    "f32",
    "tf32",
    "f8E4M3",
    "f8E4M3FN",
    "f8E4M3FNUZ",
    "f8E4M3B11FNUZ",
    "f8E5M2",
    "f8E5M2FNUZ",
    "!pto.hif8",
    "!pto.f8E8M0",
    "!pto.hif8x2",
    "!pto.f4E1M2x2",
    "!pto.f4E2M1x2",
    "!pto.bf16x2",
)
SATURATIONS = ("", 'saturate = "SAT"', 'saturate = "NOSAT"')
ROUNDINGS = ("R", "A", "F", "C", "Z", "H")
LAYOUTS = {
    "cc": ("contiguous", "contiguous"),
    "cd2": ("contiguous", "deinterleaved = 2"),
    "ls2c": ("contiguous, lane_stride = 2", "contiguous"),
    "d2c": ("deinterleaved = 2", "contiguous"),
    "cls2": ("contiguous", "contiguous, lane_stride = 2"),
    "cd4": ("contiguous", "deinterleaved = 4"),
    "ls4c": ("contiguous, lane_stride = 4", "contiguous"),
    "d4c": ("deinterleaved = 4", "contiguous"),
    "cls4": ("contiguous", "contiguous, lane_stride = 4"),
}


def make_ir(source, destination, attributes, layout):
    def vreg(element, layout_text):
        suffix = f", #pto.vmi.layout<{layout_text}>" if layout_text else ""
        return f"!pto.vmi.vreg<64x{element}{suffix}>"

    source_layout, result_layout = LAYOUTS[layout] if layout else (None, None)
    source_type = vreg(source, source_layout)
    result_type = vreg(destination, result_layout)
    attr_text = f" {{{attributes}}}" if attributes else ""
    return (
        f"module {{ func.func @probe(%x: {source_type}) -> {result_type} {{ "
        f"%y = pto.vmi.vcvt %x{attr_text} : {source_type} -> {result_type} "
        f"return %y : {result_type} }} }}"
    )


def run(binary, source, destination, attributes="", layout=None, passes=()):
    result = subprocess.run(
        (str(binary), "-", *passes),
        input=make_ir(source, destination, attributes, layout),
        text=True,
        capture_output=True,
        timeout=20,
        check=False,
    )
    errors = [line.strip() for line in result.stderr.splitlines() if "error:" in line]
    error = errors[0] if errors else ""
    if result.returncode and not error:
        diagnostics = result.stderr.strip().splitlines()
        error = (
            diagnostics[0]
            if diagnostics
            else f"exit {result.returncode} without stderr"
        )
    return {
        "ok": result.returncode == 0,
        "error": error,
        "vcvt": result.stdout.count("= pto.vcvt ") if result.returncode == 0 else None,
    }


def probe_pair(binary, pair):
    source, destination = pair
    variants = [(sat, run(binary, source, destination, sat)) for sat in SATURATIONS]
    first_accepted = next((sat for sat, result in variants if result["ok"]), None)
    return {
        "src": source,
        "dst": destination,
        "sat_variants": variants,
        "accepted_sat": first_accepted,
    }


def probe_layout(binary, case):
    source, destination, saturation, layout = case
    return {
        "src": source,
        "dst": destination,
        "sat": saturation,
        "layout": layout,
        "direct": run(
            binary, source, destination, saturation, layout, ("-vmi-to-vpto",)
        ),
        "legacy": run(
            binary,
            source,
            destination,
            saturation,
            layout,
            ("-vmi-lower-unified-to-legacy", "-vmi-to-vpto"),
        ),
    }


def probe_rounding(binary, pair):
    saturation = pair["accepted_sat"]
    modes = {}
    for rounding in ROUNDINGS:
        attributes = f'rounding = "{rounding}"'
        if saturation:
            attributes += ", " + saturation
        modes[rounding] = run(binary, pair["src"], pair["dst"], attributes)
    return {
        "src": pair["src"],
        "dst": pair["dst"],
        "sat": saturation,
        "rounding": modes,
    }


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


def summarize(pairs, layouts, rounding):
    accepted = [pair for pair in pairs if pair["accepted_sat"] is not None]
    sat_shapes = {}
    for pair in accepted:
        shape = "/".join(
            name
            for name, (_, result) in zip(
                ("absent", "SAT", "NOSAT"), pair["sat_variants"]
            )
            if result["ok"]
        )
        sat_shapes[shape] = sat_shapes.get(shape, 0) + 1
    rounding_shapes = {}
    for row in rounding:
        shape = (
            "/".join(mode for mode, result in row["rounding"].items() if result["ok"])
            or "none"
        )
        rounding_shapes[shape] = rounding_shapes.get(shape, 0) + 1
    direct = [row for row in layouts if row["direct"]["ok"]]
    legacy = [row for row in layouts if row["legacy"]["ok"]]
    return {
        "types": len(TYPES),
        "ordered_pairs": len(pairs),
        "verifier_accepted_pairs": len(accepted),
        "saturation": sat_shapes,
        "rounding": rounding_shapes,
        "layout_cells": len(layouts),
        "direct_cells": len(direct),
        "direct_type_pairs": len({(row["src"], row["dst"]) for row in direct}),
        "legacy_cells": len(legacy),
        "legacy_type_pairs": len({(row["src"], row["dst"]) for row in legacy}),
        "both_cells": sum(
            row["direct"]["ok"] and row["legacy"]["ok"] for row in layouts
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="pto-test-opt binary")
    parser.add_argument(
        "output_dir", type=Path, help="directory for the three JSONL outputs"
    )
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    try:
        binary = args.binary.resolve(strict=True)
    except OSError as error:
        parser.error(f"cannot resolve binary: {error}")
    if not binary.is_file() or not os.access(binary, os.X_OK):
        parser.error(f"not an executable file: {binary}")
    if args.workers < 1:
        parser.error("--workers must be positive")
    output_dir = args.output_dir.resolve()
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        parser.error(f"cannot create output directory: {error}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        pairs = list(
            pool.map(
                lambda pair: probe_pair(binary, pair),
                itertools.product(TYPES, repeat=2),
            )
        )
        accepted = [pair for pair in pairs if pair["accepted_sat"] is not None]
        cases = [
            (pair["src"], pair["dst"], pair["accepted_sat"], layout)
            for pair in accepted
            for layout in LAYOUTS
        ]
        layouts = list(pool.map(lambda case: probe_layout(binary, case), cases))
        rounding = list(pool.map(lambda pair: probe_rounding(binary, pair), accepted))

    write_jsonl(output_dir / "vcvt-type-pairs.jsonl", pairs)
    write_jsonl(output_dir / "vcvt-type-layouts.jsonl", layouts)
    write_jsonl(output_dir / "vcvt-type-rounding.jsonl", rounding)
    print(json.dumps(summarize(pairs, layouts, rounding), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
