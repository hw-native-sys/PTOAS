# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Capture full old-path VPTO and ordered SSA for remaining FP8 narrowing shapes."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import subprocess


DESTINATIONS = ("f8E4M3FN", "f8E5M2", "!pto.hif8")
SATURATIONS = ("SAT", "NOSAT")
SHAPES = (
    ("f32", "d4_c", "deinterleaved = 4", (4, 8, 64, 128, 256)),
    ("f32", "c_c", "contiguous", (256,)),
    ("f16", "c_c", "contiguous", (128, 256)),
    ("bf16", "c_c", "contiguous", (128, 256)),
)
PASSES = ("-vmi-lower-unified-to-legacy", "-vmi-mask-granularity-assignment",
          "-vmi-layout-assignment", "-vmi-to-vpto", "-verify-each")
OP = re.compile(r"^\s*((?:%[A-Za-z0-9_.]+(?::\d+)?(?:,\s*)?)+)\s*=\s*"
                r"([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+)\b(.*)$")
SSA = re.compile(r"%[A-Za-z0-9_.]+(?:#\d+)?")
ATTRIBUTE = re.compile(r'(\w+) = "([^"]*)"')
TYPE = re.compile(r"!pto\.(?:vreg|mask)<[^>]+>")


def rounds(source, destination):
    if destination == "!pto.hif8":
        return () if source == "bf16" else (None, "A", "H")
    return (None, "R", "A", "H", "Z") if source == "f32" else (
        None, "R", "A", "Z"
    )


def cells():
    for source, relation, source_layout, counts in SHAPES:
        for destination in DESTINATIONS:
            for count, rounding, saturation in itertools.product(
                    counts, rounds(source, destination), SATURATIONS):
                yield (source, destination, relation, source_layout, count,
                       rounding, saturation)


def module_for(cell):
    source, destination, _, source_layout, count, rounding, saturation = cell
    src = (f"!pto.vmi.vreg<{count}x{source}, "
           f"#pto.vmi.layout<{source_layout}>>")
    dst = f"!pto.vmi.vreg<{count}x{destination}, #pto.vmi.layout<contiguous>>"
    attrs = f'saturate = "{saturation}"'
    if rounding is not None:
        attrs = f'rounding = "{rounding}", ' + attrs
    return (f"module {{ func.func @probe(%x: {src}) -> {dst} {{ "
            f"%y = pto.vmi.vcvt %x {{{attrs}}} : {src} -> {dst} "
            f"return %y : {dst} }} }}")


def ordered_graph(output):
    definitions = {}
    operations = []
    returns = []

    def wire(name):
        if name.startswith("%arg"):
            return name[1:]
        base, separator, port = name.partition("#")
        if base not in definitions:
            raise ValueError(f"unresolved SSA value {name}")
        index, named_port = definitions[base]
        result_port = port if separator else named_port
        return f"op{index}" + (f"#{result_port}" if result_port is not None else "")

    for line in output.splitlines():
        match = OP.match(line)
        if match:
            definitions_text, name, rest = match.groups()
            head = rest.split(" : ", 1)[0].split("{", 1)[0]
            attrs = dict(ATTRIBUTE.findall(rest.split(" : ", 1)[0]))
            if name.startswith("pto.pset_") and '"PAT_ALL"' in rest:
                attrs["pattern"] = "PAT_ALL"
            operations.append({"op": name,
                               "inputs": [wire(value) for value in SSA.findall(head)],
                               "attrs": attrs, "types": TYPE.findall(rest)})
            names = [definition.strip().split(":", 1)[0]
                     for definition in definitions_text.split(",")]
            for port, definition in enumerate(names):
                definitions[definition] = (len(operations) - 1,
                                           str(port) if len(names) > 1 else None)
        elif line.lstrip().startswith(("return ", "func.return ")):
            returns = [wire(value) for value in SSA.findall(line.split(" : ", 1)[0])]
    if not operations or not returns:
        raise ValueError("missing physical graph or return")
    if any(operation["op"].startswith("pto.vmi.") for operation in operations):
        raise ValueError("residual VMI operation in physical graph")
    return {"ops": operations, "returns": returns}


def structural_graph(graph):
    return {"ops": [{"op": operation["op"], "inputs": operation["inputs"],
                     "attrs": {key: value for key, value in operation["attrs"].items()
                               if key not in ("rnd", "sat", "pattern")}}
                    for operation in graph["ops"]], "returns": graph["returns"]}


def probe(binary, cell):
    result = subprocess.run((str(binary), "-", *PASSES), input=module_for(cell),
                            text=True, capture_output=True, timeout=30, check=False)
    label = f"{cell}"
    if result.returncode:
        raise RuntimeError(f"{label}: old-path lowering failed: {result.stderr[:1200]}")
    if "unrealized_conversion_cast" in result.stdout or "pto.vmi." in result.stdout:
        raise RuntimeError(f"{label}: incomplete VPTO output")
    graph = ordered_graph(result.stdout)
    return {"source": cell[0], "destination": cell[1], "relation": cell[2],
            "source_layout": cell[3], "count": cell[4], "rounding": cell[5],
            "saturation": cell[6], "sha256": hashlib.sha256(
                result.stdout.encode("utf-8")).hexdigest(),
            "graph": graph, "vpto": result.stdout}


def summarize(records):
    families = defaultdict(list)
    for record in records:
        shape = structural_graph(record["graph"])
        key = json.dumps(shape, sort_keys=True)
        families[key].append(record)
    output = []
    for shape, members in families.items():
        example = members[0]
        output.append({"cells": len(members),
                       "relations": sorted({(member["source"], member["relation"],
                                              member["count"])
                                             for member in members}),
                       "destinations": sorted({member["destination"] for member in members}),
                       "shape": json.loads(shape),
                       "example": {key: example[key] for key in (
                           "source", "destination", "relation", "count",
                           "rounding", "saturation", "sha256")}})
    return {"cells": len(records), "families": sorted(output, key=lambda item: (
        item["relations"], item["destinations"])),
        "default_equal_explicit": compare_defaults(records)}


def compare_defaults(records):
    by_key = {(record["source"], record["destination"], record["relation"],
               record["count"], record["saturation"], record["rounding"]): record
              for record in records}
    pairs = 0
    for record in records:
        if record["rounding"] is not None:
            continue
        default = "A" if record["destination"] == "!pto.hif8" else "R"
        key = (record["source"], record["destination"], record["relation"],
               record["count"], record["saturation"], default)
        if record["vpto"] != by_key[key]["vpto"]:
            raise RuntimeError(f"omitted and explicit default differ: {key}")
        pairs += 1
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--reparse", type=Path,
                        help="rebuild graph summaries from saved full VPTO JSONL")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.reparse:
        with args.reparse.open(encoding="utf-8") as stream:
            records = [json.loads(line) for line in stream]
        for record in records:
            record["graph"] = ordered_graph(record["vpto"])
    else:
        binary = args.binary.resolve(strict=True)
        if not binary.is_file() or not os.access(binary, os.X_OK):
            parser.error(f"not an executable file: {binary}")
        selected = list(cells())
        if len(selected) != 232:
            raise RuntimeError(f"unexpected legal cell count: {len(selected)}")
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            records = list(pool.map(lambda cell: probe(binary, cell), selected))
    if len(records) != 232:
        raise RuntimeError(f"unexpected record count: {len(records)}")
    summary = summarize(records)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "vcvt-fp8-narrow-next-graphs.jsonl").open(
            "w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
    (output / "vcvt-fp8-narrow-next-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"cells": summary["cells"],
                      "families": len(summary["families"]),
                      "default_equal_explicit": summary["default_equal_explicit"]},
                     sort_keys=True))


if __name__ == "__main__":
    main()
