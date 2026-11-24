# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check packed masked stores against exact logical write coordinates.

For each physical carrier, logical lane i uses data lane i * lane_stride.
Padding mask bits remain active so a missing live prefix writes padding and
fails. Unaligned scatter fallbacks were outside the native lowering contract.
"""

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools/vmipat-gen"))
import vmipat_gen as g
from patterns import memory_basic

ALIGNED_PREFIX = "memory_lane_stride_masked_store_"
SCATTER_PREFIX = "memory_lane_stride_masked_store_scatter_"
OFFSET = 32


def _check_aligned_graph(graph, inputs, capacity, stride, expected):
    values = dict(zip(graph.inputs, inputs))
    writes = {}
    for node in graph.nodes:
        args = [values[value] for value in node.operands]
        attrs = dict(node.attrs)
        if node.op in ("pto.constant", "arith.constant"):
            outputs = [int(attrs["value"].text.split()[0])]
        elif node.op in ("pto.addi", "arith.addi"):
            outputs = [args[0] + args[1]]
        elif node.op.startswith("pto.pset_"):
            token = attrs["pattern"]
            count = capacity if token == "PAT_ALL" else int(token[6:])
            outputs = [[lane < count for lane in range(capacity)]]
        elif node.op == "pto.pand":
            outputs = [[a and b and mask for a, b, mask in zip(*args)]]
        elif node.op == "pto.vsts":
            assert attrs["dist"] in ("PK_B16", "PK_B32", "PK4_B32")
            data, base, offset, mask = args
            for lane, active in enumerate(mask):
                if active:
                    address = base + offset + lane
                    assert address not in writes, "overlapping writes"
                    writes[address] = data[lane * stride]
            outputs = []
        else:
            raise AssertionError(f"unmodeled node {node.op}")
        values.update(zip(node.results, outputs))
    assert writes == expected, "wrong payload, masked-off write, or invalid tail write"


def _build_graph(rule, schemas, groups):
    flat = tuple(typ for group in groups for typ in group)
    graph = g.Graph(schemas, flat)
    token = g.active_graph.set(graph)
    try:
        outputs = rule.emit(graph.inputs, groups)
    finally:
        g.active_graph.reset(token)
    graph.finish(outputs, ())
    return graph


def main():
    tool = shutil.which(sys.argv[1])
    if not tool:
        raise RuntimeError("pto-test-opt is required to locate real ODS metadata")
    schemas = g.load_schemas(Path(tool).resolve().parents[2] / "vmipat/PTOOps.json")
    registry = g.Registry(g.LEGAL_ELEMENT_COUNTS)
    ops = g.ODSOps(lambda: g.active_graph.get(), schemas)
    memory_basic.register(registry.pattern, g.VReg, g.Mask, g.Scalar, g.N,
                          ops, g.physical_type)
    # Native masked_store requires aligned destinations. Retired scatter
    # candidates must not return to this family.
    aligned_rules = []
    scatter_rules = []
    for rule in registry.rules:
        if rule.pattern.startswith(SCATTER_PREFIX):
            scatter_rules.append(rule)
        elif rule.pattern.startswith(ALIGNED_PREFIX):
            aligned_rules.append(rule)
    if len(aligned_rules) != 1323 or scatter_rules:
        raise ValueError(
            f"masked lane domain disagrees: {len(aligned_rules)} aligned + "
            f"{len(scatter_rules)} scatter")
    offset_types = {rule.sources[2].type for rule in aligned_rules}
    if offset_types != {"index", "i32", "i64"}:
        raise ValueError(f"incomplete offset domain: {offset_types}")
    aligned_cases = 0
    for rule in aligned_rules:
        spec = rule.sources[0]
        stride = int(spec.layout.split("lane_stride = ")[1])
        bits = g.STORAGE_BITS[spec.element]
        capacity = 2048 // (bits * stride)
        groups = g.physical_source_groups(rule)
        graph = _build_graph(rule, schemas, groups)
        data = []
        for part in range(len(groups[0])):
            data.append([part * capacity + lane // stride
                         if lane % stride == 0 else -999
                         for lane in range(2048 // bits)])
        selections = [set(), set(range(rule.count)),
                      set(range(0, rule.count, 2))]
        selections.extend({lane} for lane in range(rule.count))
        for selected in selections:
            # Invalid tail bits stay active to test the live prefix.
            masks = [[part * capacity + lane in selected
                      or part * capacity + lane >= rule.count
                      for lane in range(capacity)]
                     for part in range(len(groups[3]))]
            inputs = data + [0, OFFSET] + masks
            _check_aligned_graph(graph, inputs, capacity, stride,
                                 {OFFSET + lane: lane for lane in selected})
            aligned_cases += 1

    print(f"MASKED_LANE_STORE_COORDINATES rules={len(aligned_rules)} "
          f"cases={aligned_cases} writes=exact")


if __name__ == "__main__":
    main()
