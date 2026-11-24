# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check every selected-family candidate through pinned and default assignment/lowering.

Exact graph agreement proves generator/consumer consistency, not independent
arithmetic semantics. Division numerical tests and lane tests remain separate.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/vmipat-gen"))

import vmipat_gen as gen
from patterns import binary, bitwise, carry, compare_select, fused_elementwise, unary, vector_scalar_ops
from patterns import exp_difference, histogram, masks, multiply_wide, shift
from vmipat_framework import AttrLiteral, Mask, N, ODSOps, Registry, Scalar, VReg
from vdiv_selector_test_support import primary_selector
import check_vmipat_interleave as common

BINARY_EXPECTED = {"pto.vmi.vadd": 2712, "pto.vmi.vsub": 2712,
            "pto.vmi.vmin": 2712, "pto.vmi.vmax": 2712,
            "pto.vmi.vmul": 2034, "pto.vmi.vdiv": 2034}



FAMILIES = {
    "shift": (shift, {"pto.vmi.vshl": 2034, "pto.vmi.vshr": 2034}),
    "masks": (masks, {"pto.vmi.mask_not": 339, "pto.vmi.mask_and": 339,
                      "pto.vmi.mask_or": 339, "pto.vmi.mask_xor": 339}),
    "multiply_wide": (multiply_wide, {"pto.vmi.vmull": 18}),
    "exp_difference": (exp_difference, {"pto.vmi.vexpdif": 41}),
    "histogram": (histogram, {"pto.vmi.vdhist": 112, "pto.vmi.vchist": 112}),
    "binary": (binary, BINARY_EXPECTED),
    "carry": (carry, {"pto.vmi.vaddc": 339, "pto.vmi.vsubc": 339,
                      "pto.vmi.vaddcs": 339, "pto.vmi.vsubcs": 339}),
    "compare": (compare_select, {"pto.vmi.cmpf": 4068, "pto.vmi.cmpi": 10170,
                                "pto.vmi.select": 1356}),
    "scalar": (vector_scalar_ops, {"pto.vmi.vadds": 1356, "pto.vmi.vmuls": 904,
                                   "pto.vmi.vmaxs": 1356, "pto.vmi.vmins": 1356,
                                   "pto.vmi.vshls": 1017, "pto.vmi.vshrs": 1017}),
    "fused": (fused_elementwise, {"pto.vmi.vmula": 2034, "pto.vmi.vaxpy": 226,
                                  "pto.vmi.vlrelu": 226, "pto.vmi.vprelu": 226}),
    "unary": (unary, {"pto.vmi.vabs": 1356, "pto.vmi.vneg": 2486,
                      "pto.vmi.vrelu": 678, "pto.vmi.vsqrt": 452,
                      "pto.vmi.vexp": 452, "pto.vmi.vln": 452,
                      "pto.vmi.not": 2034}),
    "bitwise": (bitwise, {"pto.vmi.andi": 2034, "pto.vmi.ori": 2034,
                          "pto.vmi.xori": 2034}),
}


def logical_function(rule, selected):
    sources = [spec.type_name(rule.count) for spec in rule.sources]
    results = [spec.type_name(rule.count) for spec in rule.results]
    result_types = ", ".join(results)
    returned = ", ".join(f"%r{i}" for i in range(len(results)))
    arguments = ", ".join(f"%arg{i}: {typ}" for i, typ in enumerate(sources))
    operands = ", ".join(f"%arg{i}" for i in range(len(sources)))
    attrs = [f'pto.vmipat.selected = "{rule.pattern}"'] if selected else []
    for name, value in rule.attributes:
        if isinstance(value, AttrLiteral):
            rendered = value.text
        elif isinstance(value, int):
            rendered = f"{value} : i64"
        else:
            rendered = json.dumps(value)
        attrs.append(f"{name} = {rendered}")
    if rule.op == "pto.vmi.vdiv":
        attrs.append(f"precisionType = #pto<div_precision {primary_selector(rule)}>")
    attributes = " {" + ", ".join(attrs) + "}" if attrs else ""
    return (f"func.func @fragment_{rule.pattern}({arguments}) -> ({result_types}) {{"
            f' {returned} = "{rule.op}"({operands}){attributes} : ('
            + ", ".join(sources) + f") -> ({result_types}) return {returned} : {result_types} }}")


def verify_batch(tool, schemas, batch):
    fragments = [gen.build_rule_graph(rule, schemas)[0].mlir_function(rule.pattern)
                 for rule in batch]
    expected = common.run(tool, common.module(fragments), ())
    # Assignment may replace an input implementation ID. Check each registered
    # implementation directly before checking the solver-selected pipeline.
    direct_source = common.module([logical_function(rule, True) for rule in batch])
    direct = common.run(tool, direct_source, ("-vmi-to-vpto",))
    common.compare(expected, direct, f"direct candidate first={batch[0].pattern}")
    for selected in (True, False):
        source = common.module([logical_function(rule, selected) for rule in batch])
        assigned = common.run(tool, source, ("-vmi-layout-assignment",))
        lowered = common.run(tool, assigned, ("-vmi-to-vpto",))
        common.compare(expected, lowered,
                       f"elementwise selected={selected} first={batch[0].pattern}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool")
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, default=4)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards <= 64:
        parser.error("require 0 <= shard < shards <= 64")
    resolved = shutil.which(args.tool)
    if resolved is None:
        parser.error("pto-test-opt executable not found")
    tool = Path(resolved).resolve()
    schemas = gen.load_schemas(tool.parents[2] / "vmipat/PTOOps.json")
    family, expected = FAMILIES[args.family]
    registry = Registry(binary.LEGAL_COUNTS)
    arguments = (VReg, Mask, Scalar, N) if args.family in ("scalar", "fused") else (VReg, Mask, N)
    if args.family == "masks":
        arguments = (Mask, N)
    family.register(registry.pattern, *arguments, ODSOps(gen.active_graph.get, schemas))
    rules = sorted(registry.rules, key=lambda rule: rule.pattern)
    if Counter(rule.op for rule in rules) != expected:
        raise ValueError(f"{args.family} candidate domain changed; audit the expected domain")
    if len({rule.pattern for rule in rules}) != len(rules):
        raise ValueError("duplicate candidate ID")
    selected = rules[args.shard::args.shards]
    for offset in range(0, len(selected), 32):
        verify_batch(str(tool), schemas, selected[offset:offset + 32])
    print(f"{args.family.upper()}_E2E shard={args.shard}/{args.shards} rules={len(selected)} "
          f"total={len(rules)} direct=pass annotated=pass default=pass")


if __name__ == "__main__":
    main()
