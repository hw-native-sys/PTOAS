# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise predicate-run lowering through layout assignment over the native domain.

The independent domain enumerator supplies layouts, while the existing physical
SSA evaluator checks every logical result bit. No mainline checkout is required.
"""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

GENERATOR = Path(__file__).resolve().parents[4] / "tools" / "vmipat-gen"
sys.path.insert(0, str(GENERATOR))

from arity_contract import parse_layout
import producer_assignment as assignment
from test_r_semantics import _mask_location
from vmipat_mask_producer_domain import BITS, LEGAL_COUNTS, physical_layouts


def cases():
    for count in LEGAL_COUNTS:
        payloads = (
            (False,) * count, (True,) * count,
            tuple(lane < count // 2 for lane in range(count)),
            tuple(lane % 2 == 0 for lane in range(count)),
            tuple(lane % 7 < 3 for lane in range(count)),
            tuple(lane in (0, count - 1) for lane in range(count)),
        )
        for bits in BITS:
            for layout, _ in physical_layouts(count, bits):
                if bits * parse_layout(layout)[2] > 32:
                    continue
                for values in dict.fromkeys(payloads):
                    yield count, bits, layout, values


def function(name, case):
    count, bits, layout, values = case
    typ = f"!pto.vmi.mask<{count}xb{bits}, #pto.vmi.layout<{layout}>>"
    payload = ", ".join(str(value).lower() for value in values)
    return (f"func.func @{name}() -> {typ} {{\n"
            f'  %mask = "pto.vmi.constant_mask"() {{value = dense<[{payload}]> : '
            f'tensor<{count}xi1>}} : () -> {typ}\n'
            f"  return %mask : {typ}\n}}")


def check(function, case):
    count, bits, layout, values = case
    actual = assignment.execute_lowered(function, [])
    expected = [set() for _ in actual]
    for logical, active in enumerate(values):
        if active:
            part, byte = _mask_location(logical, count, bits, layout)
            expected[part].add(byte)
    if actual != expected:
        raise ValueError(f"incorrect predicate bits: {count}, b{bits}, {layout}, {values}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool")
    args = parser.parse_args()
    tool = shutil.which(args.tool)
    if tool is None:
        raise ValueError(f"tool not found: {args.tool}")
    domain = list(cases())
    for start in range(0, len(domain), 128):
        batch = domain[start:start + 128]
        source = "module {\n" + "\n".join(
            function(f"case{index}", case) for index, case in enumerate(batch)) + "\n}"
        result = subprocess.run(
            [tool, "-vmi-layout-assignment", "-vmi-to-vpto", "-verify-each",
             "-mlir-print-op-generic"], input=source, capture_output=True,
            text=True, timeout=120, check=True)
        # Constants must stay entirely within the predicate construction path.
        if any(op in result.stdout for op in ('"pto.vdup"', '"pto.vsel"', '"pto.vcmps"')):
            raise ValueError("constant mask took the integer-vector detour")
        lowered = assignment.parse_module(result.stdout)
        if len(lowered) != len(batch):
            raise ValueError("lowering dropped a test function")
        for native, case in zip(lowered, batch):
            check(native, case)
    print(f"CONSTANT_MASK_RUNS_OK cases={len(domain)}")


if __name__ == "__main__":
    main()
