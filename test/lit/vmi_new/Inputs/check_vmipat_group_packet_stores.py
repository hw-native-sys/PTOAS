# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check scalarized packet stores against declared physical lane coordinates."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools/vmipat-gen"))
import vmipat_gen as g
from patterns import group_store
from patterns.reductions import source_windows
from check_vmipat_stride_store_domain import logical_port_type


def evaluate(graph, payload, lanes, count, offset, stride):
    values = dict(zip(graph.inputs, (*payload, 0, offset, stride)))
    writes = []
    for node in graph.nodes:
        args = [values[v] for v in node.operands]
        attrs = dict(node.attrs)
        if node.op in ("pto.constant", "arith.constant"):
            out = [int(attrs["value"].text.split()[0])]
        elif node.op in ("pto.addi", "arith.addi"):
            out = [sum(args)]
        elif node.op in ("pto.muli", "arith.muli"):
            out = [args[0] * args[1]]
        elif node.op in ("pto.index_cast", "arith.index_cast"):
            out = args
        elif node.op == "pto.vbitcast":
            out = args
        elif node.op.startswith("pto.pset_"):
            n = lanes if attrs["pattern"] == "PAT_ALL" else 1
            out = [[i < n for i in range(lanes)]]
        elif node.op == "pto.vdup":
            out = [[args[0] if m else -999 for m in args[1]]]
        elif node.op == "pto.vselr":
            out = [[args[0][i] for i in args[1]]]
        elif node.op == "pto.vsts":
            assert attrs["dist"].startswith("1PT_") and args[3][0]
            writes.append((args[2], args[0][0]))
            out = []
        else:
            raise AssertionError(node.op)
        values.update(zip(node.results, out))
    assert writes == [(offset + i * stride, i) for i in range(count)]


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
    functions = []
    for rule in registry.rules:
        if "_points_" in rule.pattern:
            raise ValueError("retired arbitrary-stride packet family returned")
        if "slots = 1" not in rule.sources[0].layout:
            continue
        if rule.operand_conditions != (("row_stride", "positive_if_constant"),):
            raise ValueError(f"{rule.pattern}: missing native stride condition")
        spec = rule.sources[0]
        bits = g.STORAGE_BITS[spec.element]
        lanes = 2048 // bits
        types = g.physical_parts_vreg(rule.count, spec.element, spec.layout, g.STORAGE_BITS)
        ports = (types, (rule.sources[1].type,),
                 (rule.sources[2].type,), ("index",))
        graph = g.Graph(schemas, tuple(t for port in ports for t in port))
        token = g.active_graph.set(graph)
        try:
            outputs = rule.emit(graph.inputs, ports)
        finally:
            g.active_graph.reset(token)
        graph.finish(outputs, ())
        windows = source_windows(rule.count, bits, spec.layout)
        payload = []
        for window in windows:
            part = [-999] * lanes
            for logical, lane in window:
                part[lane] = logical
            payload.append(part)
        vector = spec.type_name(rule.count)
        destination = logical_port_type(rule.sources[1])
        offset_type = rule.sources[2].type
        functions.append(f"""func.func @{rule.pattern}(%value: {vector}, %dst: {destination}, %off: {offset_type}, %stride: index) {{
  pto.vmi.group_store %value, %dst[%off], %stride {{num_groups = {rule.count} : i64}} : {vector}, {destination}, {offset_type}
  return
}}""")
        # Dynamic strides may have any runtime value. Known nonpositive
        # constants are rejected by the pattern condition checked above.
        # Positive, negative, zero, and large strides must all write exactly
        # offset + group * stride; no padding lane may be written.
        strides = ((0, 1), (1, 3), (4096, -17), (31, 0), (7, -5))
        for offset, stride in strides:
            evaluate(graph, payload, lanes, rule.count, offset, stride)
            checks += 1
        rules += 1
    if rules != 576:
        raise ValueError(f"unexpected slots1 domain: {rules}")
    module = "module {\n" + "\n".join(functions) + "\n}\n"
    lowered = subprocess.run(
        [tool, "-vmi-layout-assignment", "-vmi-to-vpto", "-verify-each"],
        input=module, text=True, capture_output=True, timeout=60)
    if lowered.returncode:
        raise ValueError(lowered.stderr)
    if "pto.vmi." in lowered.stdout or "unrealized_conversion_cast" in lowered.stdout:
        raise ValueError("slots1 default lowering left residual operations")
    print(f"GROUP_PACKET_STORES rules={rules} cases={checks} "
          "writes=exact invalid_lanes=ignored default=PASS")



if __name__ == "__main__":
    main()
