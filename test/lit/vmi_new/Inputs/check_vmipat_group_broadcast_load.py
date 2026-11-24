# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Replay BRC addresses and valid destination lanes from generated graphs."""

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools/vmipat-gen"))
import vmipat_gen as g
from patterns import group_broadcast_load
from group_store_exact_oracle import physical_inputs, raw_payload


def evaluate(graph, outputs, bits, count, groups, layout, offset, stride):
    lanes = 2048 // bits
    values = dict(zip(graph.inputs, (0, offset, stride)))
    reads = []
    for node in graph.nodes:
        args = [values[value] for value in node.operands]
        attrs = dict(node.attrs)
        if node.op == "pto.constant":
            out = [int(attrs["value"].text.split()[0])]
        elif node.op == "pto.addi":
            out = [sum(args)]
        elif node.op == "pto.muli":
            out = [args[0] * args[1]]
        elif node.op == "pto.vlds":
            assert attrs["dist"] == f"BRC_B{bits}"
            reads.append(args[1])
            out = [[args[1]] * lanes]
        elif node.op == "pto.vbitcast":
            out = args
        elif node.op.startswith("pto.pset_"):
            width = int(node.op.split("_b")[1])
            size = 2048 // width
            token = attrs["pattern"]
            active = size if token == "PAT_ALL" else 0 if token == "PAT_ALLF" else int(token[6:])
            out = [[i < active for i in range(size)]]
        elif node.op.startswith("pto.plt_"):
            out = [[i < args[0] for i in range(lanes)], max(0, args[0] - lanes)]
        elif node.op == "pto.pbitcast":
            source = args[0]
            ratio = lanes // len(source)
            out = [[source[i // ratio] and i % ratio == 0 for i in range(lanes)]]
        elif node.op == "pto.pnot":
            out = [[not x and m for x, m in zip(*args)]]
        elif node.op == "pto.pand":
            out = [[x and y and m for x, y, m in zip(*args)]]
        elif node.op == "pto.vsel":
            out = [[x if m else y for x, y, m in zip(*args)]]
        elif node.op == "pto.vci":
            out = [[args[0] + i for i in range(lanes)]]
        elif node.op == "pto.vdup":
            out = [[args[0] if m else -999 for m in args[1]]]
        elif node.op == "pto.vand":
            out = [[x & y if m else -999 for x, y, m in zip(*args)]]
        elif node.op == "pto.vcmps":
            assert attrs["cmp_mode"] == "eq"
            out = [[x == args[1] and m for x, m in zip(args[0], args[2])]]
        else:
            raise AssertionError(node.op)
        values.update(zip(node.results, out))
    if sorted(reads) != sorted(offset + group * stride for group in range(groups)):
        raise ValueError("group broadcast load read events differ")
    inverse = {raw_payload(logical, 0, bits): logical for logical in range(count)}
    windows = physical_inputs(count, f"i{bits}", layout, 0)
    if len(outputs) != len(windows):
        raise ValueError("physical output arity differs from independent inverse layout")
    for output, window in zip(outputs, windows):
        for lane, raw in enumerate(window.lanes):
            if raw is not None:
                logical = inverse[raw]
                if values[output][lane] != offset + (logical // (count // groups)) * stride:
                    raise ValueError("broadcast output differs from independent logical lane oracle")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tool")
    args = parser.parse_args()
    tool = shutil.which(args.tool)
    if tool is None:
        raise RuntimeError(f"missing tool {args.tool}")
    schemas = g.load_schemas(Path(tool).resolve().parents[2] / "vmipat/PTOOps.json")
    registry = g.Registry(g.LEGAL_ELEMENT_COUNTS)
    ops = g.ODSOps(lambda: g.active_graph.get(), schemas)
    group_broadcast_load.register(registry.pattern, g.VReg, g.Scalar, g.N, ops, g.physical_type)
    checks = 0
    for rule in registry.rules:
        spec = rule.results[0]
        graph = g.Graph(schemas, tuple(x.type for x in rule.sources))
        token = g.active_graph.set(graph)
        try:
            outputs = rule.emit(graph.inputs, tuple((x.type,) for x in rule.sources))
        finally:
            g.active_graph.reset(token)
        groups = dict(rule.attributes)["num_groups"]
        for offset, stride in ((1, 3), (31, 0), (4096, -17)):
            evaluate(graph, outputs, g.STORAGE_BITS[spec.element], rule.count,
                     groups, spec.layout, offset, stride)
            checks += 1
    print(f"GROUP_BRC_LOAD rules={len(registry.rules)} cases={checks} reads=exact valid_lanes=correct")


if __name__ == "__main__":
    main()
