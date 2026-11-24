# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check every mask-splat signature against independent physical coordinates."""

import argparse
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools/vmipat-gen"))
import vmipat_gen as g
from patterns import constants
from vmipat_framework import AttrElement
from check_vmipat_residual_masks import check_output, oracle


def evaluate(graph, payload):
    values = {}
    for node in graph.nodes:
        args = [values[value] for value in node.operands]
        attrs = dict(node.attrs)
        op = node.op
        if op == "pto.constant":
            attr = attrs["value"]
            result = [payload if isinstance(attr, AttrElement)
                      else int(attr.text.split(":")[0])]
        elif op.startswith("pto.pset_b"):
            size = 2048 // int(op.removeprefix("pto.pset_b"))
            token = attrs["pattern"]
            count = size if token == "PAT_ALL" else 0 if token == "PAT_ALLF" else int(token[6:])
            result = [[int(lane < count) for lane in range(size)]]
        elif op.startswith("pto.plt_b"):
            size = 2048 // int(op.removeprefix("pto.plt_b"))
            result = [[int(lane < args[0]) for lane in range(size)], max(0, args[0] - size)]
        elif op == "pto.vdup":
            result = [[args[0] if active else None for active in args[1]]]
        elif op == "pto.vcmps":
            if attrs["cmp_mode"] != "ne":
                raise ValueError("unexpected comparison")
            result = [[int(value != args[1]) if active else 0
                       for value, active in zip(args[0], args[2])]]
        elif op.startswith("pto.pintlv_b"):
            merged = [bit for pair in zip(args[0], args[1]) for bit in pair]
            size = len(args[0])
            result = [merged[:size], merged[size:]]
        elif op == "pto.pnot":
            result = [[int(not a) if active else 0 for a, active in zip(*args)]]
        elif op == "pto.pand":
            result = [[int(a and b) if active else 0
                       for a, b, active in zip(*args)]]
        elif op == "pto.por":
            result = [[int(a or b) if active else 0
                       for a, b, active in zip(*args)]]
        else:
            raise ValueError(f"unmodelled instruction {op}")
        values.update(zip(node.results, result))
    return [values[value] for value in graph.outputs]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool")
    args = parser.parse_args()
    executable = shutil.which(args.tool)
    if executable is None:
        raise ValueError(f"missing tool {args.tool}")
    schemas = g.load_schemas(Path(executable).resolve().parents[2] / "vmipat/PTOOps.json")
    registry = g.Registry(g.LEGAL_ELEMENT_COUNTS)
    ops = g.ODSOps(lambda: g.active_graph.get(), schemas)
    constants.register(registry.pattern, g.VReg, g.Mask, g.N, ops)
    masks = [rule for rule in registry.rules if rule.op == "pto.vmi.constant_mask"]
    generic = {(rule.count, rule.results[0]) for rule in masks if rule.attribute_conditions == (("value", "dense_non_splat"),)}
    splats = [rule for rule in masks if dict(rule.attribute_conditions).get("value", "").startswith("dense_bool_splat:")]
    splat_domain = {(rule.count, rule.results[0]) for rule in splats}
    if len(splats) != 2 * len(splat_domain) or {key for key in splat_domain if key[0] > 1} != generic:
        raise ValueError("mask splat/generic domains differ")
    for rule in splats:
        graph = g.Graph(schemas, ())
        token = g.active_graph.set(graph)
        try:
            outputs = rule.emit((), ())
        finally:
            g.active_graph.reset(token)
        result = rule.results[0]
        graph.finish(outputs, g.physical_part_types(result, rule.count))
        bound = [dict(node.attrs)["value"] for node in graph.nodes
                 if node.op == "pto.constant" and isinstance(dict(node.attrs)["value"], AttrElement)]
        if bound or any(node.op in ("pto.vdup", "pto.vsel", "pto.vcmps") for node in graph.nodes):
            raise ValueError("boolean splat must directly construct predicates")
        expected = oracle(rule.count, int(result.granularity[1:]), result.layout)
        payload = int(dict(rule.attribute_conditions)["value"] == "dense_bool_splat:true")
        check_output(evaluate(graph, payload), expected, [payload] * rule.count)
    print(f"MASK_SPLAT signatures={len(splat_domain)} cases={len(splats)} holes=false")


if __name__ == "__main__":
    main()
