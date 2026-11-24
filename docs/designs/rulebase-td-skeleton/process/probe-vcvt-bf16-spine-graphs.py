# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Capture ordered physical graphs for the 84+56 BF16/spine intersection cells."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys


VREG = re.compile(r"!pto\.vreg<[^>]+>")
TYPE = re.compile(r"!pto\.(?:vreg|mask)<[^>]+>")
SSA = re.compile(r"%[A-Za-z0-9_.]+(?:#\d+)?")
OP = re.compile(r"^\s*((?:%[A-Za-z0-9_.]+(?::\d+)?(?:,\s*)?)+)\s*=\s*"
                r"([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+)\b(.*)$")
ATTRIBUTE = re.compile(r'(\w+) = "([^"]*)"')
PASSES = {
    "direct": ("-vmi-to-vpto",),
    "legacy": ("-vmi-lower-unified-to-legacy", "-vmi-to-vpto"),
}


def load_matrix():
    path = Path(__file__).with_name("probe-vcvt-gs-spine-bf16.py")
    spec = importlib.util.spec_from_file_location("vcvt_gs_spine_matrix", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def selected_cells(matrix):
    same = [cell for cell in matrix.bf16_cells()
            if cell.group == "bf16_same_layout" and
            matrix.documented_status(cell) == "1111"]
    spine = [cell for cell in matrix.spine_cells()
             if cell.group == "spine_16_32" and
             matrix.documented_status(cell) == "1111"]
    if len(same) != 84 or len(spine) != 56:
        raise RuntimeError(f"unexpected selected counts: {len(same)}+{len(spine)}")
    return same + spine


def make_ir(cell):
    source = (f"!pto.vmi.vreg<{cell.count}x{cell.source}, "
              f"#pto.vmi.layout<{cell.source_layout}>>")
    result = (f"!pto.vmi.vreg<{cell.count}x{cell.result}, "
              f"#pto.vmi.layout<{cell.result_layout}>>")
    attributes = f" {{{cell.attributes}}}" if cell.attributes else ""
    return (f"module {{ func.func @probe(%x: {source}) -> {result} {{ "
            f"%y = pto.vmi.vcvt %x{attributes} : {source} -> {result} "
            f"return %y : {result} }} }}")


def physical_graph(output):
    signature = re.search(r"func\.func @probe\((.*?)\)\s*->\s*(.*?)\s*\{",
                          output, re.DOTALL)
    if signature is None:
        raise RuntimeError("missing physical function signature")
    definitions = {}
    ops = []

    def wire(name):
        if name.startswith("%arg"):
            return name[1:]
        base, _, result_index = name.partition("#")
        if base not in definitions:
            raise RuntimeError(f"unresolved SSA value {name}")
        operation, named_index = definitions[base]
        port = result_index or named_index
        return f"op{operation}" + (f"#{port}" if port is not None else "")

    returns = []
    for line in output.splitlines():
        match = OP.match(line)
        if match:
            definitions_text, name, rest = match.groups()
            operands = SSA.findall(rest.split(" : ", 1)[0].split("{", 1)[0])
            attrs = dict(ATTRIBUTE.findall(rest.split(" : ", 1)[0]))
            if name.startswith("pto.pset_") and '"PAT_ALL"' in rest:
                attrs["pattern"] = "PAT_ALL"
            if name == "arith.constant":
                attrs["literal"] = rest.strip()
            ops.append({
                "op": name,
                "inputs": [wire(operand) for operand in operands],
                "attrs": attrs,
                "types": TYPE.findall(rest),
            })
            names = [definition.strip().split(":", 1)[0]
                     for definition in definitions_text.split(",")]
            for index, definition in enumerate(names):
                definitions[definition] = (len(ops) - 1,
                                           str(index) if len(names) > 1 else None)
        elif line.lstrip().startswith(("return ", "func.return ")):
            returns = [wire(value) for value in SSA.findall(line.split(" : ", 1)[0])]
    if not ops or not returns:
        raise RuntimeError("missing physical operations or return wiring")
    if any(op["op"].startswith("pto.vmi.") for op in ops):
        raise RuntimeError("physical graph contains residual VMI operation")
    return {
        "source_chunks": VREG.findall(signature.group(1)),
        "result_chunks": VREG.findall(signature.group(2)),
        "ops": ops,
        "returns": returns,
    }


def probe(binary, cell):
    ir = make_ir(cell)
    graphs = {}
    texts = {}
    for name, flags in PASSES.items():
        result = subprocess.run((str(binary), "-", *flags, "-verify-each"),
                                input=ir, text=True, capture_output=True,
                                timeout=30, check=False)
        if result.returncode != 0:
            raise RuntimeError(f"{cell} {name}: {result.stderr[:1200]}")
        texts[name] = result.stdout
        graphs[name] = physical_graph(result.stdout)
    return {"cell": asdict(cell), "graphs": graphs,
            "equal_graphs": graphs["direct"] == graphs["legacy"],
            "equal_text": texts["direct"] == texts["legacy"]}


def summarize(rows):
    groups = defaultdict(list)
    non_vcvt = Counter()
    exact_shapes = set()
    structural_shapes = set()
    for row in rows:
        cell = row["cell"]
        graph = row["graphs"]["direct"]
        shape = {"source": len(graph["source_chunks"]),
                 "result": len(graph["result_chunks"]),
                 "ops": [{"op": op["op"], "inputs": op["inputs"],
                          "attrs": op["attrs"]} for op in graph["ops"]],
                 "returns": graph["returns"]}
        exact_shapes.add(json.dumps(shape, sort_keys=True))
        structure = {"source": shape["source"], "result": shape["result"],
                     "ops": [{"op": ("pset" if op["op"].startswith("pto.pset")
                                      else op["op"]),
                              "inputs": op["inputs"],
                              "attrs": {name: value for name, value in op["attrs"].items()
                                        if name not in ("rnd", "sat", "pattern", "literal")}}
                             for op in graph["ops"]],
                     "returns": graph["returns"]}
        structural_shapes.add(json.dumps(structure, sort_keys=True))
        signature = tuple((op["op"], tuple(op["attrs"].items()),
                           tuple(op["inputs"])) for op in graph["ops"])
        key = (cell["group"], cell["source"], cell["result"],
               cell["attributes"], cell["source_layout"],
               cell["result_layout"], len(graph["source_chunks"]),
               len(graph["result_chunks"]), signature,
               tuple(graph["returns"]))
        groups[key].append(cell["count"])
        for op in graph["ops"]:
            if op["op"] not in ("pto.vcvt", "pto.pset_b8", "pto.pset_b16",
                                "pto.pset_b32"):
                non_vcvt[op["op"]] += 1
    return {
        "cells": len(rows),
        "same_layout": sum(row["cell"]["group"] == "bf16_same_layout"
                           for row in rows),
        "spine": sum(row["cell"]["group"] == "spine_16_32" for row in rows),
        "equal_graphs": sum(row["equal_graphs"] for row in rows),
        "equal_text": sum(row["equal_text"] for row in rows),
        "graph_families": len(groups),
        "exact_ordered_ssa_shapes": len(exact_shapes),
        "normalized_structure_shapes": len(structural_shapes),
        "non_vcvt_ops": dict(non_vcvt),
        "families": [
            {"group": key[0], "source": key[1], "result": key[2],
             "attributes": key[3], "source_layout": key[4],
             "result_layout": key[5], "counts": sorted(counts),
             "source_chunks": key[6], "result_chunks": key[7],
             "ops": [op[0] for op in key[8]], "returns": key[9]}
            for key, counts in groups.items()
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pto_test_opt", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    binary = args.pto_test_opt.resolve(strict=True)
    if not binary.is_file() or not os.access(binary, os.X_OK):
        parser.error(f"not an executable file: {binary}")
    cells = selected_cells(load_matrix())
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(lambda cell: probe(binary, cell), cells))
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "vcvt-bf16-spine-graphs.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    summary = summarize(rows)
    with (output / "vcvt-bf16-spine-summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({key: value for key, value in summary.items()
                      if key != "families"}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
