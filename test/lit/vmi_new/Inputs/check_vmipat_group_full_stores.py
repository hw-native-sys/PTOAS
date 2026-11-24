# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Replay full group store graphs, checking exact row writes and stream boundaries."""

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools/vmipat-gen"))
import vmipat_gen as g
from patterns import group_store


def evaluate(graph, parts, lanes, count, groups, offset, stride):
    values = dict(zip(graph.inputs, parts + [0, offset, stride]))
    writes = []
    row = 0
    active = False
    direct = False
    for node in graph.nodes:
        args = [values[value] for value in node.operands]
        if node.op in ("pto.constant", "arith.constant"):
            outputs = [int(dict(node.attrs)["value"].text.split()[0])]
        elif node.op in ("pto.addi", "arith.addi", "pto.addptr"):
            outputs = [sum(args)]
        elif node.op in ("pto.muli", "arith.muli"):
            outputs = [args[0] * args[1]]
        elif node.op == "pto.vbitcast":
            outputs = args
        elif node.op == "pto.vintlv":
            joined = [v for pair in zip(*args) for v in pair]
            outputs = [joined[:lanes], joined[lanes:]]
        elif node.op == "pto.vci":
            outputs = [[(args[0] + lane) % lanes for lane in range(lanes)]]
        elif node.op == "pto.vselr":
            outputs = [[args[0][lane % lanes] for lane in args[1]]]
        elif node.op == "pto.init_align":
            assert not active
            active = True
            outputs = [offset + row * stride]
        elif node.op == "pto.vstus":
            state, size, data, address = args
            assert active and state == address and 0 < size <= lanes
            writes.extend((address + i, v) for i, v in enumerate(data[:size]))
            outputs = [address + size, address + size]
        elif node.op.startswith("pto.pset_"):
            assert dict(node.attrs)["pattern"] == "PAT_ALL"
            outputs = [[True] * lanes]
        elif node.op in ("pto.vsts", "pto.vstsx2"):
            direct = True
            if node.op == "pto.vstsx2":
                lhs, rhs, base, address, mask = args
                data = [v for pair in zip(lhs, rhs) for v in pair]
            else:
                data, base, address, mask = args
            assert base == 0 and all(mask)
            writes.extend((address + i, v) for i, v in enumerate(data))
            outputs = []
        elif node.op == "pto.vstas":
            state, address, remaining = args
            assert active and state == address == offset + row * stride + count // groups
            assert remaining == 0
            row += 1
            active = False
            outputs = []
        else:
            raise AssertionError(node.op)
        values.update(zip(node.results, outputs))
    assert (direct or row == groups) and not active
    expected = [(offset + row * stride + lane, row * (count // groups) + lane)
                for row in range(groups) for lane in range(count // groups)]
    assert writes == expected, "ordered writes or extent mismatch"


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
    group_store.register(registry.pattern, g.VReg, g.Scalar, g.N, ops, g.physical_type)
    rules = checks = 0
    for rule in registry.rules:
        if "_full" not in rule.pattern and "_rows_stream" not in rule.pattern:
            continue
        spec = rule.sources[0]
        groups = dict(rule.attributes)["num_groups"]
        lanes = 2048 // g.STORAGE_BITS[spec.element]
        types = g.physical_parts_vreg(rule.count, spec.element, spec.layout, g.STORAGE_BITS)
        ports = (types, (rule.sources[1].type,), ("index",), ("index",))
        graph = g.Graph(schemas, tuple(t for port in ports for t in port))
        token = g.active_graph.set(graph)
        try:
            outputs = rule.emit(graph.inputs, ports)
        finally:
            g.active_graph.reset(token)
        graph.finish(outputs, ())
        factor = 2 if "deinterleaved" in spec.layout else 1
        parts = []
        for channel in range(factor):
            sequence = list(range(channel, rule.count, factor))
            parts.extend(sequence[i:i + lanes] + [-999] * max(0, lanes - len(sequence[i:i + lanes]))
                         for i in range(0, len(sequence), lanes))
        cases = ((0, rule.count // groups), (1, 129), (31, 0), (4096, -129), (31, 1))
        assert not rule.operand_conditions, "full chunks must not gate addresses"
        assert not any(node.op in ("pto.vstus", "pto.vstas") for node in graph.nodes)
        for offset, stride in cases:
            evaluate(graph, parts, lanes, rule.count, groups, offset, stride)
            checks += 1
        rules += 1
    assert rules > 0
    print(f"GROUP_FULL_STORES rules={rules} cases={checks} ordered_writes=exact row_flush=checked")


if __name__ == "__main__":
    main()
