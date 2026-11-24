# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Replay the reverse-row regression's actual physical SSA and memory accesses."""

import argparse
from pathlib import Path
import re


def replay(text):
    values = {}
    reads = []
    writes = {}
    for line in text.splitlines():
        line = line.strip()
        match = re.match(r"(?:(.*?) = )?((?:pto|arith)\.\w+) (.*)", line)
        if match is None:
            continue
        lhs, op, body = match.groups()
        operands = re.findall(r"%[\w-]+", body)
        args = [values.get(value) for value in operands]
        if op in ("pto.constant", "arith.constant"):
            result = [int(body.split()[0])]
        elif op in ("pto.addi", "pto.muli", "arith.muli"):
            result = [args[0] + args[1] if op == "pto.addi" else args[0] * args[1]]
        elif op == "pto.vlds":
            if operands[0] != "%arg0" or 'dist = "BRC_B32"' not in body:
                raise ValueError("unexpected load pointer or distribution")
            reads.append(args[1])
            result = [[args[1]] * 64]
        elif op == "pto.vbitcast":
            result = args
        elif op == "pto.pset_b32":
            token = re.search(r'"(PAT_[A-Z0-9]+)"', body)[1]
            count = 64 if token == "PAT_ALL" else int(token[6:])
            result = [[lane < count for lane in range(64)]]
        elif op == "pto.plt_b32":
            result = [[lane < args[0] for lane in range(64)], max(0, args[0] - 64)]
        elif op == "pto.pnot":
            result = [[not value and active for value, active in zip(*args)]]
        elif op == "pto.pand":
            result = [[a and b and active for a, b, active in zip(*args)]]
        elif op == "pto.vsel":
            result = [[a if active else b for a, b, active in zip(*args)]]
        elif op == "pto.vdintlv":
            combined = args[0] + args[1]
            result = [combined[::2], combined[1::2]]
        elif op == "pto.vintlv":
            combined = [value for pair in zip(*args) for value in pair]
            result = [combined[:64], combined[64:]]
        elif op == "pto.vsts":
            if operands[1] != "%arg1" or "dist =" in body:
                raise ValueError("unexpected store destination or distribution")
            for lane, active in enumerate(args[3]):
                if active:
                    address = args[2] + lane
                    if address in writes:
                        raise ValueError("duplicate output write")
                    writes[address] = args[0][lane]
            continue
        else:
            raise ValueError(f"unmodelled instruction {op}")
        outputs = re.findall(r"%[\w-]+", lhs)
        if len(outputs) != len(result):
            raise ValueError("result arity mismatch")
        values.update(zip(outputs, result))
    expected = [96 - group * 32 + lane for group in range(4) for lane in range(32)]
    if sorted(reads) != list(range(128)):
        raise ValueError("reads must cover [0,128) exactly once")
    if writes != dict(enumerate(expected)):
        raise ValueError("reverse-row values or output footprint differ")
    print("REVERSE_ROWS reads=128 writes=128 order=correct")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    replay(args.input.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
