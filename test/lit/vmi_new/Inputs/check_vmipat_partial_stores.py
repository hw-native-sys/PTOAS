# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check generated store graph coordinates, not hardware stream timing."""

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools/vmipat-gen"))
import vmipat_gen as g
from patterns import memory_deinterleaved


def evaluate(graph, inputs, lanes, offset, count, aligned):
    values = dict(zip(graph.inputs, inputs + [0, offset]))
    memory = {}
    pending = []
    flushes = 0
    for node in graph.nodes:
        args = [values[value] for value in node.operands]
        attrs = dict(node.attrs)
        if node.op in ("pto.constant", "arith.constant"):
            outputs = [int(attrs["value"].text.split()[0])]
        elif node.op in ("pto.addi", "arith.addi"):
            outputs = [args[0] + args[1]]
        elif node.op.startswith("pto.plt_b"):
            active = min(max(args[0], 0), lanes)
            outputs = [[i < active for i in range(lanes)], args[0] - active]
        elif node.op.startswith("pto.pset_b"):
            token = attrs["pattern"]
            active = lanes if token == "PAT_ALL" else int(token.removeprefix("PAT_VL"))
            outputs = [[i < active for i in range(lanes)]]
        elif node.op == "pto.vsts":
            data, base, displacement, mask = args
            for i, active in enumerate(mask):
                if active:
                    address = base + displacement + i
                    assert address not in memory, "overlapping writes"
                    memory[address] = data[i]
            outputs = []
        elif node.op == "pto.addptr":
            outputs = [args[0] + args[1]]
        elif node.op == "pto.vbitcast":
            outputs = args
        elif node.op == "pto.vintlv":
            joined = [value for pair in zip(args[0], args[1]) for value in pair]
            outputs = [joined[:lanes], joined[lanes:]]
        elif node.op == "pto.init_align":
            outputs = [offset]
        elif node.op == "pto.vstus":
            state, active, data, address = args
            assert state == address and 0 < active <= lanes
            pending.extend((address + i, value) for i, value in enumerate(data[:active]))
            outputs = [address + active, address + active]
        elif node.op == "pto.vstas":
            state, address, remaining = args
            assert state == address == offset + count and remaining == 0
            assert flushes == 0
            for address, value in pending:
                assert address not in memory, "overlapping writes"
                memory[address] = value
            pending.clear()
            flushes += 1
            outputs = []
        else:
            raise AssertionError(f"unmodeled operation {node.op}")
        values.update(zip(node.results, outputs))
    assert flushes == (0 if aligned else 1) and not pending
    assert memory == {offset + i: i for i in range(count)}, "payload or write extent mismatch"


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
    memory_deinterleaved.register(registry.pattern, g.VReg, g.Scalar, g.N, ops, g.physical_type)
    rules = checks = 0
    for rule in registry.rules:
        if "_store_" not in rule.pattern or not ("partial" in rule.pattern or "full_stream" in rule.pattern):
            continue
        g.validate_root(rule, schemas)
        spec = rule.sources[0]
        factor = int(spec.layout.split("=")[1])
        lanes = 2048 // g.STORAGE_BITS[spec.element]
        parts = g.physical_parts_vreg(rule.count, spec.element, spec.layout, g.STORAGE_BITS)
        groups = (parts, (rule.sources[1].type,), (rule.sources[2].type,))
        graph = g.Graph(schemas, tuple(typ for group in groups for typ in group))
        token = g.active_graph.set(graph)
        try:
            outputs = rule.emit(graph.inputs, groups)
        finally:
            g.active_graph.reset(token)
        graph.finish(outputs, ())
        inputs = []
        for channel in range(min(factor, rule.count)):
            valid = list(range(channel, rule.count, factor))
            inputs.extend(valid[i:i + lanes] + [-999] * max(0, lanes - len(valid[i:i + lanes]))
                          for i in range(0, len(valid), lanes))
        for offset in (0, 1, 31):
            evaluate(graph, inputs, lanes, offset, rule.count, "_aligned_" in rule.pattern)
            checks += 1
        rules += 1
    assert rules == 1794, f"unexpected finite domain {rules}"
    print(f"PARTIAL_STORE_COORDINATES rules={rules} cases={checks} writes=exact flush=checked")


if __name__ == "__main__":
    main()
