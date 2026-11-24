# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Validate every basic memory candidate and its selected bridge composition."""
import argparse
from pathlib import Path
import shutil

import check_vmipat_combined_full as pipeline
from patterns import (create_mask, ensure_layout, ensure_masks, ensure_masks_residual,
                      memory_basic, memory_combined_layouts, memory_deinterleaved)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool")
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, default=8)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards <= 64:
        parser.error("require 0 <= shard < shards <= 64")
    tool = shutil.which(args.tool)
    if tool is None:
        parser.error("missing pto-test-opt")
    g = pipeline.g
    schemas = g.load_schemas(Path(tool).resolve().parents[2] / "vmipat/PTOOps.json")
    registry = g.Registry(g.LEGAL_ELEMENT_COUNTS)
    pto = g.ODSOps(g.active_graph.get, schemas)
    expected = 10185
    memory_basic.register(registry.pattern, g.VReg, g.Mask, g.Scalar, g.N, pto, g.physical_type)
    rules = sorted(registry.rules, key=lambda rule: rule.pattern)
    if len(rules) != expected or len({rule.pattern for rule in rules}) != len(rules):
        raise ValueError("basic memory domain changed; audit coverage")
    extra = g.Registry(g.LEGAL_ELEMENT_COUNTS)
    memory_deinterleaved.register(extra.pattern, g.VReg, g.Scalar, g.N, pto, g.physical_type)
    memory_combined_layouts.register(extra.pattern, g.VReg, g.Mask, g.Scalar, g.N, pto, g.STORAGE_BITS)
    ensure_layout.register(extra.pattern, g.VReg, g.N, pto)
    ensure_masks.register(extra.pattern, g.Mask, g.N, pto)
    ensure_masks_residual.register(extra.pattern, g.Mask, g.N, pto)
    masks = g.Registry(g.LEGAL_ELEMENT_COUNTS)
    create_mask.register(masks.pattern, g.Mask, g.Scalar, g.N, pto)
    witnesses = {}
    for rule in rules:
        for name, condition in rule.operand_conditions:
            if condition != "all_active_mask":
                continue
            position = next(i for i, operand in enumerate(schemas[rule.op].operands)
                            if operand.name == name)
            target = rule.sources[position].type_name(rule.count)
            expected_condition = f"range:{rule.count}:9223372036854775807:1"
            matches = [mask for mask in masks.rules
                       if mask.results[0].type_name(mask.count) == target and
                       ("active_lanes", expected_condition) in mask.operand_conditions]
            if len(matches) != 1:
                raise ValueError("full mask witness must have exactly one matching candidate")
            witnesses.setdefault(rule.pattern, {})[position] = matches[0]
    by_id = {rule.pattern: rule for rule in rules + extra.rules}
    bridge_index = {}
    for rule in extra.rules:
        if rule.op in pipeline.BRIDGE_OPS:
            key = (rule.op, rule.sources[0].type_name(rule.count), rule.results[0].type_name(rule.count))
            bridge_index.setdefault(key, []).append(rule)
    selected = rules[args.shard::args.shards]
    for offset in range(0, len(selected), 32):
        pipeline.verify_batch(tool, schemas, selected[offset:offset + 32], by_id, bridge_index, witnesses)
    print(f"BASIC_MEMORY_E2E shard={args.shard}/{args.shards} rules={len(selected)} "
          f"total={expected} direct=pass assigned_composition=pass")


if __name__ == "__main__":
    main()
