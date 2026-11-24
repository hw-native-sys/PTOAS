# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Audit exact FP8/HiF8 narrowing cells through the registered legacy pipeline."""

import argparse
import concurrent.futures
import hashlib
import itertools
import json
import pathlib
import re
import subprocess


COUNTS = (1, 2, 4, 8, 64, 128, 256)
DESTINATIONS = ("f8E4M3FN", "f8E5M2", "!pto.hif8")
SATURATIONS = ("SAT", "NOSAT")
LAYOUTS = {
    "f32": (
        ("c_ls4", "contiguous", "contiguous, lane_stride = 4"),
        ("d2_ls2", "deinterleaved = 2", "contiguous, lane_stride = 2"),
        ("d4_c", "deinterleaved = 4", "contiguous"),
        ("c_c", "contiguous", "contiguous"),
    ),
    "f16": (
        ("c_ls2", "contiguous", "contiguous, lane_stride = 2"),
        ("d2_c", "deinterleaved = 2", "contiguous"),
        ("c_c", "contiguous", "contiguous"),
    ),
    "bf16": (
        ("c_ls2", "contiguous", "contiguous, lane_stride = 2"),
        ("d2_c", "deinterleaved = 2", "contiguous"),
        ("c_c", "contiguous", "contiguous"),
    ),
}
PASSES = (
    "-vmi-lower-unified-to-legacy",
    "-vmi-mask-granularity-assignment",
    "-vmi-layout-assignment",
    "-vmi-to-vpto",
    "-verify-each",
)
OP_PATTERN = re.compile(r"\bpto\.(pset_b\d+|vcvt|vor|vdintlv|vintlv|vbitcast)\b")
ERROR_PATTERN = re.compile(r"^.*(?:error:|VMI-[A-Z-]+:).*$", re.MULTILINE)


def legal_rounds(source, destination):
    if destination == "!pto.hif8":
        return () if source == "bf16" else (None, "A", "H")
    return (None, "R", "A", "H", "Z") if source == "f32" else (None, "R", "A", "Z")


def make_ir(source, destination, count, source_layout, result_layout, rounding, saturation):
    source_type = f"!pto.vmi.vreg<{count}x{source}, #pto.vmi.layout<{source_layout}>>"
    result_type = f"!pto.vmi.vreg<{count}x{destination}, #pto.vmi.layout<{result_layout}>>"
    attrs = f'saturate = "{saturation}"'
    if rounding is not None:
        attrs = f'rounding = "{rounding}", ' + attrs
    return (
        f"module {{ func.func @probe(%s: {source_type}) -> {result_type} {{ "
        f"%d = pto.vmi.vcvt %s {{{attrs}}} : {source_type} -> {result_type} "
        f"return %d : {result_type} }} }}"
    )


def run_cell(binary, cell):
    source, destination, count, layout_name, source_layout, result_layout, rounding, saturation = cell
    ir = make_ir(source, destination, count, source_layout, result_layout, rounding, saturation)
    result = subprocess.run(
        (str(binary), *PASSES),
        input=ir,
        text=True,
        capture_output=True,
        timeout=20,
        check=False,
    )
    record = {
        "source": source,
        "destination": destination,
        "count": count,
        "layout": layout_name,
        "rounding": rounding,
        "saturate": saturation,
        "ok": result.returncode == 0,
    }
    if result.returncode:
        errors = ERROR_PATTERN.findall(result.stderr)
        diagnostics = result.stderr.strip().splitlines()
        record["error"] = (
            errors[0].strip() if errors else
            diagnostics[0] if diagnostics else
            f"exit {result.returncode} without stderr"
        )
        return record
    output = result.stdout
    record["sha256"] = hashlib.sha256(output.encode("utf-8")).hexdigest()
    record["graph"] = [match.group(1) for match in OP_PATTERN.finditer(output)]
    record["vcvt"] = [line.strip() for line in output.splitlines() if "pto.vcvt " in line]
    return record


def compare_default_rounding(records):
    by_key = {
        (record["source"], record["destination"], record["count"],
         record["layout"], record["saturate"], record["rounding"]): record
        for record in records
    }
    default_pairs = 0
    identical_pairs = 0
    differences = []
    for record in records:
        if record["rounding"] is not None:
            continue
        key = (record["source"], record["destination"], record["count"],
               record["layout"], record["saturate"])
        explicit_round = "A" if record["destination"] == "!pto.hif8" else "R"
        explicit = by_key.get((*key, explicit_round))
        if explicit is None or record["ok"] != explicit["ok"]:
            differences.append(f"{key}: default/explicit success differs")
            continue
        if not record["ok"]:
            continue
        default_pairs += 1
        if record["sha256"] == explicit["sha256"]:
            identical_pairs += 1
        else:
            differences.append(
                f"{key}: default={record['sha256']} explicit={explicit['sha256']}"
            )
    return default_pairs, identical_pairs, differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not args.binary.is_file() or args.workers < 1:
        parser.error("binary must exist and workers must be positive")
    cells = [
        (source, destination, count, name, source_layout, result_layout, rounding, saturation)
        for source, destination in itertools.product(LAYOUTS, DESTINATIONS)
        for name, source_layout, result_layout in LAYOUTS[source]
        for count, rounding, saturation in itertools.product(
            COUNTS, legal_rounds(source, destination), SATURATIONS
        )
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        records = list(executor.map(lambda cell: run_cell(args.binary, cell), cells))
    args.output.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )
    default_pairs, identical_pairs, differences = compare_default_rounding(records)
    print(f"cells={len(records)} ok={sum(record['ok'] for record in records)} "
          f"failed={sum(not record['ok'] for record in records)} "
          f"default_pairs={default_pairs} identical_pairs={identical_pairs} "
          f"output={args.output}")
    if differences:
        raise RuntimeError("default rounding differences:\n" + "\n".join(differences))


if __name__ == "__main__":
    main()
