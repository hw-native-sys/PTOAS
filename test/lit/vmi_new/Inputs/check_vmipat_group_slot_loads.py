# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Replay group-slot reads and exact scalar envelopes from generated graphs."""

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools/vmipat-gen"))
import check_vmipat_group_broadcast_load_full as native
import vmipat_gen as g
from patterns import group_slot_load
from patterns.lane_mapping import _logical_to_physical


def evaluate(graph, outputs, bits, count, groups, layout, offset, stride, element):
    lanes = 2048 // bits
    values = dict(zip(graph.inputs, (0, offset, stride)))
    reads = []
    for node in graph.nodes:
        args = [values[value] for value in node.operands]
        attrs = dict(node.attrs)
        if node.op in ("pto.constant", "arith.constant"):
            out = [int(attrs["value"].text.split()[0])]
        elif node.op in ("pto.addi", "arith.addi"):
            out = [sum(args)]
        elif node.op in ("pto.muli", "arith.muli"):
            out = [args[0] * args[1]]
        elif node.op == "pto.vlds":
            if attrs["dist"] != f"BRC_B{bits}":
                raise ValueError("group-slot load has incorrect broadcast width")
            reads.append(args[1])
            out = [[args[1]] * lanes]
        elif node.op in ("pto.index_cast", "arith.index_cast"):
            out = args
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
        elif node.op == "pto.pnot":
            out = [[not x and m for x, m in zip(*args)]]
        elif node.op == "pto.pand":
            out = [[x and y and m for x, y, m in zip(*args)]]
        elif node.op == "pto.vsel":
            out = [[x if m else y for x, y, m in zip(*args)]]
        else:
            raise AssertionError(node.op)
        values.update(zip(node.results, out))
    expected_reads = sorted(offset + group * stride + within
                            for group in range(groups) for within in range(count // groups))
    if sorted(reads) != expected_reads:
        raise ValueError("group-slot read footprint differs from logical addresses")
    for logical in range(count):
        part, chunk, lane = _logical_to_physical(count, element, layout, logical)
        if part != 0:
            raise ValueError("group-slot mapping unexpectedly has multiple parts")
        group, within = divmod(logical, count // groups)
        if values[outputs[chunk]][lane] != offset + group * stride + within:
            raise ValueError("group-slot result lane reads the wrong address")



def stride_value(rule):
    constraint = dict(rule.operand_conditions).get("source_group_stride")
    return 1 if constraint == 1 else 3 if isinstance(constraint, str) else None


def specialize_stride(text, value):
    if value is None:
        return text
    header, body = text.split("{", 1)
    return (header + "{\n  %stride = arith.constant " + str(value) +
            " : index\n" + body.replace("%arg2", "%stride"))


def verify_compiled(tool, schemas, rules):
    """Compare real default assignment/lowering with each registered graph."""
    for start in range(0, len(rules), 32):
        batch = rules[start:start + 32]
        graphs = [native.indexed.make_graph(rule, schemas, g.active_graph)
                  for rule in batch]
        physical = native.module(specialize_stride(graph.mlir_function(rule.pattern), stride_value(rule))
                                 for rule, graph in zip(batch, graphs))
        fragments = native.indexed.parse_functions(native.indexed.run(
            tool, physical, ("-canonicalize", "-cse", "-verify-each", "-mlir-print-op-generic")))
        functions = []
        for index, rule in enumerate(batch):
            types = [native.indexed.logical_port_type(spec, rule.count)
                     for spec in rule.sources]
            result = rule.results[0].type_name(rule.count)
            arguments = ", ".join(f"%arg{i}: {typ}" for i, typ in enumerate(types))
            groups = dict(rule.attributes)["num_groups"]
            functions.append(specialize_stride(
                f"func.func @f{index}({arguments}) -> {result} {{"
                f' %r = "pto.vmi.group_slot_load"(%arg0, %arg1, %arg2) '
                f'{{num_groups = {groups} : i64}} : ({", ".join(types)}) -> {result}'
                f" return %r : {result} }}", stride_value(rule)))
        assigned = native.indexed.run(tool, native.module(functions),
            ("-vmi-layout-assignment", "-verify-each", "-mlir-print-op-generic"))
        lowered = native.indexed.run(tool, assigned,
            ("-vmi-to-vpto", "-canonicalize", "-cse", "-verify-each", "-mlir-print-op-generic"))
        native.indexed.check_lowering_residual(lowered, "group slot load")
        native.indexed.compare_with_native(
            fragments, native.indexed.parse_functions(lowered), batch)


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
    group_slot_load.register(registry.pattern, g.VReg, g.Scalar, g.N, ops, g.physical_type)
    checks = 0
    block_rules = [rule for rule in registry.rules
                   if rule.count > 1 and "slots = 8" in rule.results[0].layout]
    selected = [rule for rule in registry.rules
                if rule.count == 1 or "slots = 8" not in rule.results[0].layout]
    if len(block_rules) != 513 or len(selected) != 2025:
        raise ValueError("group-slot domain changed; reconcile coverage")
    for rule in block_rules:
        size = g.STORAGE_BITS[rule.results[0].element] // 8
        expected = {("source_group_stride", 1),
                    ("source,offset", f"read_envelope:32:{rule.count * size}:0")}
        if set(rule.operand_conditions) != expected:
            raise ValueError("incorrect group-slot block read contract")
    offset_domains = {}
    for rule in selected:
        key = (rule.count, rule.results[0].element, rule.results[0].layout,
               rule.operand_conditions)
        offset_domains.setdefault(key, set()).add(rule.sources[1].type)
    if any(types != {"index", "i32", "i64"}
           for types in offset_domains.values()):
        raise ValueError("incomplete scalar-read offset domain")
    for rule in selected:
        spec = rule.results[0]
        graph = g.Graph(schemas, tuple(x.type for x in rule.sources))
        token = g.active_graph.set(graph)
        try:
            outputs = rule.emit(graph.inputs, tuple((x.type,) for x in rule.sources))
        finally:
            g.active_graph.reset(token)
        groups = dict(rule.attributes)["num_groups"]
        for group in range(groups):
            size = g.STORAGE_BITS[spec.element] // 8
            descriptor = f"read_envelope:{size}:{size}:0:{group}"
            if ("source,offset,source_group_stride", descriptor) not in rule.operand_conditions:
                raise ValueError("group-slot graph lacks its read envelope")
        for offset, stride in ((1, 1), (31, 3), (4097, 64), (31, 0), (4097, -17)):
            constraint = dict(rule.operand_conditions).get("source_group_stride")
            if constraint == 1 and stride != 1:
                continue
            if isinstance(constraint, str) and stride <= 0:
                continue
            evaluate(graph, outputs, g.STORAGE_BITS[spec.element], rule.count,
                     groups, spec.layout, offset, stride, spec.element)
            checks += 1
    verify_compiled(tool, schemas, sorted(selected, key=lambda rule: rule.pattern))
    print(f"GROUP_SLOT_LOAD rules={len(selected)} cases={checks} reads=exact valid_lanes=correct compiled=pass")


if __name__ == "__main__":
    main()
