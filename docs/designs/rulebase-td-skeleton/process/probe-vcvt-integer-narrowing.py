# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Audit all unified integer-narrowing vcvt pairs on four dense layout relations."""

import argparse
from collections import Counter, defaultdict
import concurrent.futures
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import subprocess


COUNTS = (1, 2, 4, 8, 64, 128, 256)
WIDTHS = ((32, 16), (32, 8), (16, 8))
SIGNS = ("si", "ui", "i")
SATURATIONS = ("SAT", "NOSAT")
LAYOUTS = {
    "c_ls2": ("contiguous", "contiguous, lane_stride = 2"),
    "c_ls4": ("contiguous", "contiguous, lane_stride = 4"),
    "d2_c": ("deinterleaved = 2", "contiguous"),
    "d4_c": ("deinterleaved = 4", "contiguous"),
}
STAGES = {
    "verify": (),
    "layout": ("-vmi-lower-unified-to-legacy", "-pto-validate-vmi-layout-ir"),
    "direct": ("-vmi-to-vpto", "-verify-each"),
    "legacy": ("-vmi-lower-unified-to-legacy", "-vmi-to-vpto", "-verify-each"),
}
VECTOR_OP = re.compile(r"\bpto\.(pset_b\d+|vcvt|vor|vbitcast|vdintlv|vintlv|vzunpack|vsunpack)\b")
PART = re.compile(r'part = "([^"]+)"')
VREG = re.compile(r"!pto\.vreg<[^>]+>")
VCVT_LINE = re.compile(r"^\s*%\S+ = pto\.vcvt .*", re.MULTILINE)


def cells():
    for (source_width, result_width), source_sign, result_sign, saturation, count, layout in itertools.product(
            WIDTHS, SIGNS, SIGNS, SATURATIONS, COUNTS, LAYOUTS):
        yield {
            "source": f"{source_sign}{source_width}",
            "result": f"{result_sign}{result_width}",
            "widths": f"{source_width}_to_{result_width}",
            "saturation": saturation,
            "count": count,
            "layout": layout,
        }


def make_ir(cell):
    source_layout, result_layout = LAYOUTS[cell["layout"]]
    source_type = (f'!pto.vmi.vreg<{cell["count"]}x{cell["source"]}, '
                   f'#pto.vmi.layout<{source_layout}>>')
    result_type = (f'!pto.vmi.vreg<{cell["count"]}x{cell["result"]}, '
                   f'#pto.vmi.layout<{result_layout}>>')
    return (f'module {{ func.func @probe(%x: {source_type}) -> {result_type} {{ '
            f'%y = pto.vmi.vcvt %x {{saturate = "{cell["saturation"]}"}} '
            f': {source_type} -> {result_type} '
            f'return %y : {result_type} }} }}')


def graph(output):
    signature = re.search(r"func\.func @probe\((.*?)\)\s*->\s*(.*?)\s*\{",
                          output, re.DOTALL)
    source_chunks = VREG.findall(signature.group(1)) if signature else []
    result_chunks = VREG.findall(signature.group(2)) if signature else []
    leaves = VCVT_LINE.findall(output)
    ops = VECTOR_OP.findall(output)
    return {
        "source_chunks": source_chunks,
        "result_chunks": result_chunks,
        "ops": ops,
        "parts": [PART.search(line).group(1) if PART.search(line) else None
                  for line in leaves],
        "vcvt_lines": [line.strip() for line in leaves],
    }


def run_stage(binary, ir, flags, capture_graph):
    completed = subprocess.run((str(binary), "-", *flags), input=ir,
                               text=True, capture_output=True, timeout=20,
                               check=False)
    errors = [line.strip() for line in completed.stderr.splitlines()
              if "error:" in line]
    return {
        "ok": completed.returncode == 0,
        "errors": errors[:2],
        "graph": graph(completed.stdout) if completed.returncode == 0 and capture_graph else None,
    }


def probe(binary, cell):
    ir = make_ir(cell)
    stages = {name: run_stage(binary, ir, flags, name in ("direct", "legacy"))
              for name, flags in STAGES.items()}
    return {**cell, "stages": stages}


def status(record):
    return "".join("1" if record["stages"][name]["ok"] else "0"
                   for name in STAGES)


def graph_class(value):
    if value is None:
        return "none"
    op_counts = Counter(value["ops"])
    selected = ("vcvt", "vor", "vbitcast", "vdintlv", "vintlv", "vzunpack", "vsunpack")
    return "+".join(f"{name}{op_counts[name]}" for name in selected if op_counts[name]) or "other"


def summarize(records, digest):
    print(f"binary_sha256={digest}")
    pairs = {(record["source"], record["result"]) for record in records}
    attribute_pairs = {(record["source"], record["result"], record["saturation"])
                       for record in records}
    print(f"cells={len(records)} type_pairs={len(pairs)} attribute_pairs={len(attribute_pairs)}")
    overall = Counter(status(record) for record in records)
    print("statuses=" + " ".join(f"{key}:{overall[key]}" for key in sorted(overall)))
    print("stage_passes=" + " ".join(
        f'{name}:{sum(record["stages"][name]["ok"] for record in records)}'
        for name in STAGES))

    by_pair = defaultdict(list)
    for record in records:
        by_pair[(record["source"], record["result"], record["saturation"])].append(record)
    for key in sorted(by_pair):
        entries = by_pair[key]
        counts = Counter(status(record) for record in entries)
        strict = [record for record in entries if status(record) == "1111"]
        layouts = Counter(record["layout"] for record in strict)
        print(f"pair={key[0]}->{key[1]} {key[2]} total={len(entries)} "
              f"intersection={len(strict)} statuses=" +
              ",".join(f"{code}:{counts[code]}" for code in sorted(counts)) +
              " layouts=" + ",".join(f"{name}:{layouts[name]}" for name in LAYOUTS if layouts[name]))

    strict = [record for record in records if status(record) == "1111"]
    graph_counts = Counter(graph_class(record["stages"]["direct"]["graph"])
                           for record in strict)
    print("intersection_graphs=" + " ".join(
        f"{name}:{graph_counts[name]}" for name in sorted(graph_counts)))
    identical = sum(record["stages"]["direct"]["graph"] ==
                    record["stages"]["legacy"]["graph"] for record in strict)
    print(f"intersection_equal_graphs={identical}/{len(strict)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pto_test_opt", type=Path)
    parser.add_argument("--jsonl", type=Path,
                        help="write all per-cell outcomes and physical graphs")
    args = parser.parse_args()
    binary = args.pto_test_opt.resolve(strict=True)
    if not binary.is_file() or not os.access(binary, os.X_OK):
        parser.error(f"not an executable file: {binary}")
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()

    candidates = list(cells())
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        records = list(pool.map(lambda cell: probe(binary, cell), candidates))
    if args.jsonl:
        output = args.jsonl.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
    summarize(records, digest)


if __name__ == "__main__":
    main()
