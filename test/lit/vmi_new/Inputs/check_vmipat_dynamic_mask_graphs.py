# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise every dynamic create-mask branch, including old dense branches."""

import argparse
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools/vmipat-gen"))
import vmipat_gen as g  # noqa: E402
from patterns import create_mask  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool")
    args = parser.parse_args()
    executable = shutil.which(args.tool)
    if executable is None:
        raise ValueError("native tool path is needed to locate the ODS schema")
    schemas = g.load_schemas(Path(executable).resolve().parents[2] / "vmipat/PTOOps.json")
    registry = g.Registry(g.LEGAL_ELEMENT_COUNTS)
    ops = g.ODSOps(lambda: g.active_graph.get(), schemas)
    create_mask.register(registry.pattern, g.Mask, g.Scalar, g.N, ops)
    checked = 0
    compact = set()
    for rule in registry.rules:
        if not any(condition == "nonconstant" for _, condition in rule.operand_conditions):
            continue
        spec = rule.results[0]
        fields = dict(field.strip().split(" = ") for field in spec.layout.split(",")
                      if " = " in field)
        if "num_groups" in fields and "slots" not in fields:
            signature = (rule.count, spec.granularity,
                         int(fields.get("lane_stride", "1")))
            if signature in compact:
                raise ValueError(f"duplicate compact mask signature: {signature}")
            compact.add(signature)
        groups = g.physical_source_groups(rule)
        graph = g.Graph(schemas, tuple(typ for group in groups for typ in group))
        token = g.active_graph.set(graph)
        try:
            outputs = rule.emit(graph.inputs, groups)
        finally:
            g.active_graph.reset(token)
        types = tuple(typ for spec in rule.results
                      for typ in g.physical_part_types(spec, rule.count))
        graph.finish(outputs, types)
        g.validate_root(rule, schemas, graph)
        checked += 1
    expected_compact = {(count, f"b{bits}", stride)
                        for count in (1, 2, 4, 8)
                        for bits in (8, 16, 32) for stride in (1, 2, 4)}
    if compact != expected_compact:
        raise ValueError(f"compact mask domain mismatch: missing={expected_compact - compact}, "
                         f"extra={compact - expected_compact}")
    if checked - len(compact) != 303:
        raise ValueError(f"dynamic mask domain changed: {checked}; review coverage")
    print(f"DYNAMIC_MASK_BRANCHES graphs={checked} schema=pass")


if __name__ == "__main__":
    main()
