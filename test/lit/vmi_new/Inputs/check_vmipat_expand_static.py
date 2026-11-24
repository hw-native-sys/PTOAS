# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Validate every cheap all-active expand graph and its full-carrier footprint."""

import argparse
import shutil
from pathlib import Path

import check_vmipat_indexed_memory as indexed

from patterns import expand_load_static
from type_expansion import MEMREF_INCOMPATIBLE_ELEMENTS, STORAGE_BITS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool", help="pto-test-opt executable")
    args = parser.parse_args()
    tool = shutil.which(args.tool) or args.tool
    schemas = indexed.load_schemas(Path(tool).resolve().parents[2] / "vmipat/PTOOps.json")
    r = indexed.Registry(indexed.LEGAL_ELEMENT_COUNTS)
    active = indexed.ContextVar("static")
    expand_load_static.register(
        r.pattern,
        indexed.VReg,
        indexed.Mask,
        indexed.Scalar,
        indexed.N,
        indexed.ODSOps(lambda: active.get(), schemas),
        indexed.physical_type,
    )
    expected = {
        (count, element, memref, offset, aligned)
        for count in indexed.LEGAL_ELEMENT_COUNTS for element, bits in STORAGE_BITS.items()
        for memref in (False, True) if not memref or element not in MEMREF_INCOMPATIBLE_ELEMENTS
        for offset in ("index", "i32", "i64") for aligned in (True, False)
        if aligned or count * bits % 2048 == 0
    }
    actual = {
        (rule.count, rule.results[0].element, isinstance(rule.sources[0], indexed.IdentityMemRefSpec),
         rule.sources[1].type, ("source,offset", "aligned32") in rule.operand_conditions)
        for rule in r.rules
    }
    if actual != expected or len(r.rules) != len(expected):
        raise ValueError("incomplete or overlapping static expand domain")
    for rule in r.rules:
        g = indexed.make_graph(rule, schemas, active)
        bits = STORAGE_BITS[rule.results[0].element]
        width = bits // 8
        lanes = 256 // width
        for off in (-64, 0, 64):
            values = {g.inputs[0]: (1024, width), g.inputs[1]: off}
            reads = []
            for node in g.nodes:
                args = [values[v] for v in node.operands]
                if node.op == "pto.castptr":
                    value = args[0]
                elif node.op == "pto.constant":
                    value = int(dict(node.attrs)["value"].text.split(":")[0])
                elif node.op == "pto.addi":
                    value = args[0] + args[1]
                elif node.op == "pto.vbitcast":
                    value = args[0]
                elif node.op == "pto.vlds":
                    address = args[0][0] + args[1] * width
                    reads.append((address, 256))
                    value = [
                        bytes(
                            ((address + i * width + j) * 37 + 11) & 255
                            for j in range(width)
                        )
                        for i in range(lanes)
                    ]
                else:
                    raise ValueError(node.op)
                values[node.results[0]] = value
            got = [v for output in g.outputs for v in values[output]][: rule.count]
            want = [
                bytes(
                    ((1024 + (off + i) * width + j) * 37 + 11) & 255
                    for j in range(width)
                )
                for i in range(rule.count)
            ]
            if got != want:
                raise ValueError(f"{rule.pattern}: incorrect payload at offset {off}")
            expected_reads = [
                (1024 + off * width + p * 256, 256)
                for p in range((rule.count + lanes - 1) // lanes)
            ]
            if reads != expected_reads:
                raise ValueError(
                    f"{rule.pattern}: incorrect physical read footprint at offset {off}"
                )
        indexed.run(
            tool, "module {\n" + g.mlir_function(rule.pattern) + "\n}\n", ("-verify-each",)
        )
    print(
        f"STATIC_EXPAND rules={len(r.rules)} scenarios={3 * len(r.rules)} physical=PASS payload=PASS footprint=PASS root_native=NOT_RUN"
    )


if __name__ == "__main__":
    main()
