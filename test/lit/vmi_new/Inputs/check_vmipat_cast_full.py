# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check every cast implementation and its actual solver-selected pipeline.

Direct emission compares the complete physical graph. Assignment independently
checks the selected registered rule, exact logical ports and bridge dataflow.
This is IR acceptance; arithmetic numerical coverage has separate oracles.
"""
import argparse
from collections import Counter
from pathlib import Path
import shutil

import check_vmipat_elementwise_full as shared
import producer_assignment as assignment
from patterns import cast, fp_to_int, int_to_fp, integer_extension, integer_narrowing
from type_expansion import physical_type

EXPECTED = {"pto.vmi.extf": 462, "pto.vmi.extsi": 112, "pto.vmi.extui": 448,
            "pto.vmi.fptosi": 3516, "pto.vmi.fptoui": 624, "pto.vmi.sitofp": 142,
            "pto.vmi.truncf": 8418, "pto.vmi.trunci": 1124}


def state_module(functions):
    return shared.common.module(functions).replace(
        "module {", "module attributes {pto.vmi_fastmath = true} {", 1)


def verify_batch(tool, schemas, batch, by_pattern):
    for rule in batch:
        if rule.operand_conditions or rule.attribute_conditions:
            raise ValueError(f"{rule.pattern}: fixture must bind new conditions")
        if any(state != "vmi_fastmath=true" for state in rule.state_conditions):
            raise ValueError(f"{rule.pattern}: fixture must bind new module state")
    expected = shared.common.run(tool, state_module([
        shared.gen.build_rule_graph(rule, schemas)[0].mlir_function(rule.pattern)
        for rule in batch]), ())
    direct = shared.common.run(tool, state_module([
        shared.logical_function(rule, True) for rule in batch]), ("-vmi-to-vpto",))
    shared.common.compare(expected, direct, f"cast direct {batch[0].pattern}")
    source = state_module([shared.logical_function(rule, False) for rule in batch])
    assigned = shared.common.run(tool, source,
                                 ("-vmi-layout-assignment", "-mlir-print-op-generic"))
    # The function parser accepts an attribute-free module envelope. Validate
    # the explicit state first, then remove only that envelope for parsing.
    suffix = "}) {pto.vmi_fastmath = true} : () -> ()"
    if not assigned.rstrip().endswith(suffix):
        raise ValueError("assignment lost the explicit fastmath module state")
    function_text = assigned.rstrip()[:-len(suffix)] + "}) : () -> ()"
    functions = {fn.name: fn for fn in assignment.parse_module(function_text)}
    if len(functions) != len(batch):
        raise ValueError("assignment changed function count")
    for rule in batch:
        selected = assignment.validate_assignment(
            functions[f"fragment_{rule.pattern}"], rule, by_pattern)
        if any(state != "vmi_fastmath=true" for state in selected.state_conditions):
            raise ValueError("selected candidate does not match explicit module state")
    lowered = shared.common.run(tool, assigned, ("-vmi-to-vpto",))
    if "pto.vmi." in lowered or "unrealized_conversion_cast" in lowered:
        raise ValueError("cast pipeline left VMI or conversion bridge residuals")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool")
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, default=4)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards <= 64:
        parser.error("require 0 <= shard < shards <= 64")
    tool = shutil.which(args.tool)
    if tool is None:
        parser.error("pto-test-opt executable not found")
    schemas = shared.gen.load_schemas(Path(tool).resolve().parents[2] / "vmipat/PTOOps.json")
    registry = shared.Registry(shared.binary.LEGAL_COUNTS)
    pto = shared.ODSOps(shared.gen.active_graph.get, schemas)
    for family in (cast, fp_to_int, int_to_fp, integer_extension, integer_narrowing):
        family.register(registry.pattern, shared.VReg, shared.N, pto, physical_type)
    rules = sorted(registry.rules, key=lambda rule: rule.pattern)
    by_pattern = {rule.pattern: rule for rule in rules}
    if Counter(rule.op for rule in rules) != EXPECTED or len(by_pattern) != len(rules):
        raise ValueError("cast registration domain changed; audit counts and unique IDs")
    selected = rules[args.shard::args.shards]
    for offset in range(0, len(selected), 32):
        verify_batch(tool, schemas, selected[offset:offset + 32], by_pattern)
    print(f"CAST_E2E shard={args.shard}/{args.shards} rules={len(selected)} "
          f"total={len(rules)} direct=pass assignment=pass lowering=pass")


if __name__ == "__main__":
    main()
