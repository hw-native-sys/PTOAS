# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Validate every deinterleaved memory candidate and its selected bridge composition."""
import argparse
from pathlib import Path
import shutil

import check_vmipat_combined_full as pipeline
from patterns import (ensure_layout, ensure_masks, ensure_masks_residual,
                      memory_basic, memory_deinterleaved)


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
        parser.error("missing pto-test-opt")
    g = pipeline.g
    schemas = g.load_schemas(Path(tool).resolve().parents[2] / "vmipat/PTOOps.json")
    registry = g.Registry(g.LEGAL_ELEMENT_COUNTS)
    pto = g.ODSOps(g.active_graph.get, schemas)
    expected = 1199
    memory_deinterleaved.register(registry.pattern, g.VReg, g.Scalar, g.N, pto, g.physical_type)
    rules = sorted(registry.rules, key=lambda rule: rule.pattern)
    if len(rules) != expected or len({rule.pattern for rule in rules}) != len(rules):
        raise ValueError("deinterleaved domain changed; audit coverage")
    extra = g.Registry(g.LEGAL_ELEMENT_COUNTS)
    memory_basic.register(extra.pattern, g.VReg, g.Mask, g.Scalar, g.N, pto, g.physical_type)
    ensure_layout.register(extra.pattern, g.VReg, g.N, pto)
    ensure_masks.register(extra.pattern, g.Mask, g.N, pto)
    ensure_masks_residual.register(extra.pattern, g.Mask, g.N, pto)
    by_id = {rule.pattern: rule for rule in rules + extra.rules}
    bridge_index = {}
    for rule in extra.rules:
        if rule.op in pipeline.BRIDGE_OPS:
            key = (rule.op, rule.sources[0].type_name(rule.count), rule.results[0].type_name(rule.count))
            bridge_index.setdefault(key, []).append(rule)
    selected = rules[args.shard::args.shards]
    for offset in range(0, len(selected), 32):
        pipeline.verify_batch(tool, schemas, selected[offset:offset + 32], by_id, bridge_index)
    print(f"DEINTERLEAVED_E2E shard={args.shard}/{args.shards} rules={len(selected)} "
          f"total={expected} direct=pass assigned_composition=pass")


if __name__ == "__main__":
    main()
