# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Replay channel stream graph addresses and valid output coordinates."""

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools/vmipat-gen"))
import vmipat_gen as g
from patterns import memory_deinterleaved
from patterns.reductions import source_windows


def evaluate(graph, outputs, count, bits, layout, offset):
    lanes = 2048 // bits
    values = dict(zip(graph.inputs, (0, offset)))
    reads = []
    for node in graph.nodes:
        args = [values[v] for v in node.operands]
        if node.op in ("pto.constant", "arith.constant"):
            literal = dict(node.attrs)["value"].text.split()[0]
            out = [float(literal) if "." in literal else int(literal)]
        elif node.op == "builtin.unrealized_conversion_cast":
            out = args
        elif node.op in ("pto.pset_b8", "pto.pset_b16", "pto.pset_b32"):
            assert dict(node.attrs)["pattern"] == "PAT_ALL"
            out = [[True] * lanes]
        elif node.op == "pto.vdup":
            scalar, mask = args
            out = [[scalar if active else None for active in mask]]
        elif node.op == "pto.addptr":
            out = [sum(args)]
        elif node.op == "pto.vldas":
            out = args
        elif node.op == "pto.vldus":
            address, state, advance = args
            assert address == state and advance == lanes
            reads.extend(range(address, address + lanes))
            out = [list(range(address, address + lanes)), address + lanes, address + lanes]
        elif node.op == "pto.vbitcast":
            out = args
        elif node.op == "pto.vdintlv":
            combined = args[0] + args[1]
            out = [combined[::2], combined[1::2]]
        else:
            raise AssertionError(node.op)
        values.update(zip(node.results, out))
    assert reads == list(range(offset, offset + len(reads)))
    windows = source_windows(count, bits, layout)
    assert len(windows) == len(outputs)
    for output, window in zip(outputs, windows):
        for logical, physical in window:
            assert values[output][physical] == offset + logical
    return len(reads) * bits // 8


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
    offset_coverage = {}
    for rule in registry.rules:
        if "channel_stream" not in rule.pattern:
            continue
        graph = g.Graph(schemas, tuple(x.type for x in rule.sources))
        token = g.active_graph.set(graph)
        try:
            outputs = rule.emit(graph.inputs, tuple((x.type,) for x in rule.sources))
        finally:
            g.active_graph.reset(token)
        spec = rule.results[0]
        signature = (rule.sources[0], rule.count, spec.element, spec.layout)
        offsets = offset_coverage.setdefault(signature, set())
        offset_type = rule.sources[1].type
        assert offset_type not in offsets, (signature, offset_type)
        offsets.add(offset_type)
        bits = g.STORAGE_BITS[spec.element]
        for offset in (1, 7, 31):
            footprint = evaluate(graph, outputs, rule.count, bits, spec.layout, offset)
            descriptors = [v for k, v in rule.operand_conditions if v.startswith("read_envelope:")]
            assert descriptors == [f"read_envelope:{footprint}:{rule.count * bits // 8}:32"]
            checks += 1
        rules += 1
    assert len(offset_coverage) == 317
    assert all(offsets == {"index", "i32", "i64"}
               for offsets in offset_coverage.values())
    assert rules == 3 * len(offset_coverage)
    print(f"CHANNEL_STREAM_LOADS rules={rules} cases={checks} dataflow=correct read_envelope=checked")


if __name__ == "__main__":
    main()
