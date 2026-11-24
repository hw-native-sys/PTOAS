# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Evaluate emitted prefix-mask SSA against independent logical lane mapping."""

from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/vmipat-gen"))



def evaluate(graph, active):
    values = {graph.inputs[0]: active}
    for node in graph.nodes:
        args = [values[value] for value in node.operands]
        attrs = dict(node.attrs)
        if node.op in ("pto.constant", "arith.constant"):
            result = (int(attrs["value"].text.split(":")[0]),)
        elif node.op in ("pto.index_cast", "arith.index_cast"):
            narrowed = args[0] & 0xffffffff
            result = (narrowed if narrowed < 2**31 else narrowed - 2**32,)
        elif node.op.startswith("pto.pset_b"):
            capacity = 2048 // int(node.op.removeprefix("pto.pset_b"))
            token = attrs["pattern"]
            live = capacity if token == "PAT_ALL" else (0 if token == "PAT_ALLF" else int(token[6:]))
            result = (tuple(lane < live for lane in range(capacity)),)
        elif node.op.startswith("pto.pdintlv_b"):
            joined = args[0] + args[1]
            result = (joined[::2], joined[1::2])
        elif node.op.startswith("pto.pintlv_b"):
            joined = tuple(bit for pair in zip(args[0], args[1]) for bit in pair)
            size = len(args[0])
            result = (joined[:size], joined[size:])
        elif node.op == "pto.por":
            result = (tuple((left or right) and gate
                            for left, right, gate in zip(*args)),)
        elif node.op.startswith("pto.plt_b"):
            capacity = 2048 // int(node.op.removeprefix("pto.plt_b"))
            live = min(capacity, max(0, args[0]))
            result = (tuple(lane < live for lane in range(capacity)), max(0, args[0] - capacity))
        else:
            operations = {"pto.maxi": max, "pto.mini": min,
                          "arith.maxsi": max,
                          "arith.minui": lambda a, b: min(a & 0xffffffff, b & 0xffffffff),
                          "pto.addi": lambda a, b: a + b,
                          "pto.subi": lambda a, b: a - b,
                          "pto.muli": lambda a, b: a * b,
                          "pto.divi": lambda a, b: a // b,
                          "pto.remi": lambda a, b: a % b}
            result = (operations[node.op](*args),)
        if len(result) != len(node.results):
            raise ValueError(f"result arity mismatch: {node.op}")
        values.update(zip(node.results, result))
    return tuple(values[value] for value in graph.outputs)


def expected_masks(spec, active):
    from arity_contract import parse_layout

    kind, factor, stride, slots = parse_layout(spec.layout)
    bits = int(spec.granularity[1:]) * stride
    physical_bits = min(bits, 32)
    residual = bits // physical_bits
    capacity = 2048 // bits
    physical_capacity = 2048 // physical_bits
    active = min(spec.count, max(0, active))
    # Without slots, num_groups keeps compact logical lane order.
    if kind == "num_groups" and slots:
        return tuple(tuple(lane % residual == 0 and lane // residual < slots
                           and begin + lane // residual < active
                           for lane in range(physical_capacity))
                     for begin in range(0, spec.count, slots))
    factor = factor if kind in ("deinterleaved", "block_deinterleaved") else 1
    block = capacity // 8 if kind == "block_deinterleaved" else 1
    output = []
    for part in range(factor):
        logical = [lane for lane in range(spec.count) if lane // block % factor == part]
        for begin in range(0, len(logical), capacity):
            lanes = logical[begin:begin + capacity]
            output.append(tuple(lane % residual == 0 and lane // residual < len(lanes)
                                and lanes[lane // residual] < active
                                for lane in range(physical_capacity)))
    return tuple(output)


def main():
    from arity_contract import parse_layout, physical_parts_mask
    from patterns import create_mask
    from type_expansion import LEGAL_ELEMENT_COUNTS
    from vmipat_framework import Graph, Mask, N, ODSOps, Registry, Scalar, load_schemas

    tool = shutil.which(sys.argv[1])
    if tool is None:
        raise ValueError("pto-test-opt is missing")
    schemas = load_schemas(Path(tool).resolve().parents[2] / "vmipat/PTOOps.json")
    registry = Registry(LEGAL_ELEMENT_COUNTS)
    graphs = []
    pto = ODSOps(lambda: graphs[-1], schemas)
    create_mask.register(registry.pattern, Mask, Scalar, N, pto)
    checks = 0
    for rule in registry.rules:
        graph = Graph(schemas, ("index",))
        graphs.append(graph)
        outputs = rule.emit(graph.inputs, (("index",),))
        spec = rule.results[0]
        graph.finish(outputs, physical_parts_mask(spec.count, spec.granularity, spec.layout))
        kind, _, _, _ = parse_layout(spec.layout)
        condition = dict(rule.operand_conditions)["active_lanes"]
        scalar_ops = {node.op for node in graph.nodes if node.role == "scalar"}
        if condition == "nonconstant" and kind == "contiguous":
            if scalar_ops & {"pto.divi", "pto.remi", "pto.muli", "pto.addi"}:
                raise ValueError("contiguous prefix has unnecessary partition arithmetic")
        if condition == "nonconstant" and kind == "deinterleaved":
            if "pto.remi" in scalar_ops or "pto.muli" in scalar_ops:
                raise ValueError("element-interleaved prefix should use biased division")
        if condition == "nonconstant":
            inputs = tuple(range(-2, spec.count + 3)) + (2**32, 2**63 - 1, -(2**63))
        elif isinstance(condition, int):
            inputs = (condition,)
        else:
            _, low, high, _ = condition.split(":")
            inputs = (int(low), int(high))
        for active in inputs:
            actual = evaluate(graph, active)
            # Native dynamic lowering casts index to signed i32 before clamp.
            # Compile-time constant masks retain their full index value.
            expected_active = active
            if condition == "nonconstant":
                expected_active = (active + 2**31) % 2**32 - 2**31
            expected = expected_masks(spec, expected_active)
            if actual != expected:
                raise ValueError(f"{rule.pattern}, active={active}: emitted mask disagrees with lane oracle")
            checks += 1
    print(f"prefix semantics: {len(registry.rules)} graphs, {checks} cases PASS")


if __name__ == "__main__":
    main()
