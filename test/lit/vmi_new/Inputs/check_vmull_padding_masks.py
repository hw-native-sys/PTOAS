# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Evaluate actual lowered all-true VMULL predicates, including padding lanes."""

import re
import sys
from pathlib import Path


def evaluate(lines, factor):
    values = {}
    masks = []
    for line in lines:
        line = line.strip()
        if line.startswith("return "):
            break
        if " = " not in line:
            continue
        lhs, body = line.split(" = ", 1)
        names = lhs.split(", ")
        operands = re.findall(r"%[A-Za-z0-9_]+", body.split(" : ")[0])
        op = body.split()[0]
        if op == "pto.vmull":
            masks.append(values[operands[2]])
            continue
        args = [values[name] for name in operands]
        if op in ("pto.constant", "arith.constant"):
            outputs = [int(body.split()[1])]
        elif op == "pto.pset_b32":
            token = re.search(r'"(PAT_[A-Z0-9]+)"', body).group(1)
            count = 64 if token == "PAT_ALL" else 0 if token == "PAT_ALLF" else int(token[6:])
            outputs = [set(range(count))]
        elif op == "pto.plt_b32":
            outputs = [set(range(max(0, min(64, args[0])))), max(0, args[0] - 64)]
        elif op == "pto.pnot":
            outputs = [args[1] - args[0]]
        elif op == "pto.pand":
            outputs = [set.intersection(*args)]
        elif op == "pto.vdup":
            outputs = [[args[0] if lane in args[1] else None for lane in range(64)]]
        elif op == "pto.vsel":
            outputs = [[args[0][lane] if lane in args[2] else args[1][lane] for lane in range(64)]]
        elif op == "pto.vcmps" and ', "ne"' in body:
            if any(args[0][lane] is None for lane in args[2]):
                raise ValueError("comparison reads undefined valid lane")
            outputs = [{lane for lane in args[2] if args[0][lane] != args[1]}]
        else:
            raise ValueError(f"unsupported native mask operation: {body}")
        if len(names) != len(outputs):
            raise ValueError(f"result arity mismatch: {line}")
        values.update(zip(names, outputs))
    expected = set(range(64 // factor))
    if len(masks) != factor or any(mask != expected for mask in masks):
        raise ValueError(f"D{factor} predicate mismatch: {masks}")
    print(f"VMULL D{factor}: {factor} native masks, valid lanes and false padding PASS")


def main():
    text = Path(sys.argv[1]).read_text()
    for factor in (2, 4):
        name = f"vmull_deint{factor}_64_padding_mask"
        match = re.search(r"func.func @" + name + r"\(.*?\n(.*?)\n  }", text, re.S)
        if not match:
            raise ValueError(f"missing native function {name}")
        evaluate(match.group(1).splitlines(), factor)


if __name__ == "__main__":
    main()
