# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Capture group-slot vcvt intersection graphs and preserve failed boundaries."""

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


def load_neighbor(filename, module_name):
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def form(cell):
    if "slots = 1" in cell.source_layout:
        return "slots1"
    if cell.source_layout == cell.result_layout:
        return "slots8_same"
    return "slots8_natural"


def cost(graph):
    return dict(sorted(Counter(op["op"] for op in graph["ops"]).items()))


def capture(binary, cell, graph_probe):
    ir = graph_probe.make_ir(cell)
    texts = {}
    graphs = {}
    for name, flags in graph_probe.PASSES.items():
        result = subprocess.run((str(binary), "-", *flags, "-verify-each"),
                                input=ir, text=True, capture_output=True,
                                timeout=30, check=False)
        if result.returncode != 0:
            raise RuntimeError(f"{cell} {name}: {result.stderr[:1200]}")
        texts[name] = result.stdout
        graph = graph_probe.physical_graph(result.stdout)
        patterns = re.findall(r'pto\.pset_b\d+ "([^"]+)"', result.stdout)
        masks = [op for op in graph["ops"] if op["op"].startswith("pto.pset_b")]
        if len(patterns) != len(masks):
            raise RuntimeError(f"{cell} {name}: mask literal parsing failed")
        for op, pattern in zip(masks, patterns):
            op["attrs"]["pattern"] = pattern
        graphs[name] = graph
    return {"cell": asdict(cell), "vpto": texts, "graphs": graphs,
            "equal_text": texts["direct"] == texts["legacy"],
            "equal_graphs": graphs["direct"] == graphs["legacy"]}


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

    matrix = load_neighbor("probe-vcvt-gs-spine-bf16.py", "vcvt_group_slot_matrix")
    graph_probe = load_neighbor("probe-vcvt-bf16-spine-graphs.py",
                                "vcvt_group_slot_graph_parser")
    cells = list(matrix.group_slot_cells())
    valid = [cell for cell in cells if cell.group == "group_slots"]
    shape_reject = [cell for cell in cells if cell.group == "group_shape_reject"]
    if len(valid) != 224 or len(shape_reject) != 12:
        raise RuntimeError("group-slot matrix size changed")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        statuses = list(pool.map(lambda cell: matrix.run_cell(binary, cell), cells))

    distribution = Counter(status for cell, status in statuses
                           if cell.group == "group_slots")
    shape_distribution = Counter(status for cell, status in statuses
                                 if cell.group == "group_shape_reject")
    if distribution != matrix.EXPECTED["group_slots"] or shape_distribution != {
            "0000": 12}:
        raise RuntimeError(f"group-slot boundary changed: {distribution}, "
                           f"shape: {shape_distribution}")
    selected = [cell for cell, status in statuses if status == "1111"]
    if len(selected) != 146:
        raise RuntimeError(f"expected 146 intersection cells, got {len(selected)}")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        graphs = list(pool.map(lambda cell: capture(binary, cell, graph_probe),
                               selected))

    groups = defaultdict(list)
    op_totals = Counter()
    mask_patterns = Counter()
    exact_shapes = set()
    structural_shapes = set()
    for row in graphs:
        cell = row["cell"]
        graph = row["graphs"]["direct"]
        shape = {"source_chunks": len(graph["source_chunks"]),
                 "result_chunks": len(graph["result_chunks"]),
                 "ops": [{"op": op["op"], "inputs": op["inputs"],
                          "attrs": op["attrs"]} for op in graph["ops"]],
                 "returns": graph["returns"]}
        exact_shapes.add(json.dumps(shape, sort_keys=True))
        structure = {"source_chunks": shape["source_chunks"],
                     "result_chunks": shape["result_chunks"],
                     "ops": [{"op": ("pset" if op["op"].startswith("pto.pset_b")
                                      else op["op"]),
                              "inputs": op["inputs"],
                              "attrs": {name: value for name, value in op["attrs"].items()
                                        if name not in ("pattern", "rnd", "sat", "literal")}}
                             for op in graph["ops"]],
                     "returns": graph["returns"]}
        structural_shapes.add(json.dumps(structure, sort_keys=True))
        layout_form = form(matrix.Cell(**cell))
        key = (layout_form, cell["source"], cell["result"], cell["attributes"])
        groups[key].append({"G": cell["count"], "cost": cost(graph),
                            "source_chunks": len(graph["source_chunks"]),
                            "result_chunks": len(graph["result_chunks"]),
                            "source_layout": cell["source_layout"],
                            "result_layout": cell["result_layout"]})
        op_totals.update(op["op"] for op in graph["ops"])
        mask_patterns.update(op["attrs"]["pattern"] for op in graph["ops"]
                             if op["op"].startswith("pto.pset_b"))
    summary = {
        "valid_cells": len(valid),
        "shape_reject_cells": len(shape_reject),
        "intersection_cells": len(graphs),
        "status_distribution": dict(sorted(distribution.items())),
        "shape_status_distribution": dict(shape_distribution),
        "equal_text": sum(row["equal_text"] for row in graphs),
        "equal_graphs": sum(row["equal_graphs"] for row in graphs),
        "without_vcvt": sum("pto.vcvt" not in cost(row["graphs"]["direct"])
                             for row in graphs),
        "form_counts": dict(Counter(form(matrix.Cell(**row["cell"]))
                                    for row in graphs)),
        "op_totals": dict(sorted(op_totals.items())),
        "mask_patterns": dict(sorted(mask_patterns.items())),
        "exact_ordered_ssa_shapes": len(exact_shapes),
        "normalized_structure_shapes": len(structural_shapes),
        "groups": [{"form": key[0], "source": key[1], "result": key[2],
                    "attributes": key[3], "cells": sorted(rows, key=lambda row: row["G"])}
                   for key, rows in sorted(groups.items())],
    }
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "vcvt-group-slot-graphs.jsonl").open("w", encoding="utf-8") as stream:
        for row in graphs:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    with (output / "vcvt-group-slot-status.jsonl").open("w", encoding="utf-8") as stream:
        for cell, status in statuses:
            stream.write(json.dumps({"cell": asdict(cell), "status": status},
                                    sort_keys=True) + "\n")
    with (output / "vcvt-group-slot-summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({key: value for key, value in summary.items()
                      if key != "groups"}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
