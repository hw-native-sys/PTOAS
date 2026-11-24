# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise every bitcast candidate through direct and assigned lowering."""
import argparse
from pathlib import Path
import shutil

import check_vmipat_cast_full as pipeline
from patterns import bitcast
from type_expansion import STORAGE_BITS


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
        parser.error("pto-test-opt executable not found")
    shared = pipeline.shared
    schemas = shared.gen.load_schemas(Path(tool).resolve().parents[2] / "vmipat/PTOOps.json")
    registry = shared.Registry(shared.binary.LEGAL_COUNTS)
    pto = shared.ODSOps(shared.gen.active_graph.get, schemas)
    bitcast.register(registry.pattern, shared.VReg, shared.N, pto, pipeline.physical_type)
    rules = sorted(registry.rules, key=lambda rule: rule.pattern)
    by_pattern = {rule.pattern: rule for rule in rules}
    same_width = sum(STORAGE_BITS[rule.sources[0].element] ==
                     STORAGE_BITS[rule.results[0].element] for rule in rules)
    if (len(rules), len(by_pattern), same_width) != (28841, 28841, 27233):
        raise ValueError("bitcast domain changed; audit equal/unequal width coverage")
    selected = rules[args.shard::args.shards]
    for offset in range(0, len(selected), 32):
        pipeline.verify_batch(tool, schemas, selected[offset:offset + 32], by_pattern)
    print(f"BITCAST_E2E shard={args.shard}/{args.shards} rules={len(selected)} "
          f"total={len(rules)} direct=pass assignment=pass lowering=pass")


if __name__ == "__main__":
    main()
