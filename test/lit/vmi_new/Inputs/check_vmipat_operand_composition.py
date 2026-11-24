# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Validate value/mask operand composition and reject broken wiring."""
from itertools import product
from pathlib import Path
import shutil
import sys

import check_vmipat_elementwise_full as shared
from check_vmipat_store_composition import compose_operand_graphs
from patterns import (ensure_layout, ensure_masks, ensure_masks_residual,
                      memory_basic)


def require_rejected(root, candidate, graph, bridges, schemas):
    try:
        compose_operand_graphs(root, candidate, graph, bridges, schemas, {2: 0})
    except ValueError:
        return
    raise ValueError("broken operand bridges accepted")


def main():
    if len(sys.argv) != 2:
        raise ValueError("expected pto-test-opt executable argument")
    tool = shutil.which(sys.argv[1])
    if tool is None:
        raise ValueError("missing pto-test-opt")
    g = shared.gen
    schemas = g.load_schemas(Path(tool).resolve().parents[2] / "vmipat/PTOOps.json")
    registry = g.Registry(g.LEGAL_ELEMENT_COUNTS)
    pto = g.ODSOps(g.active_graph.get, schemas)
    memory_basic.register(registry.pattern, g.VReg, g.Mask, g.Scalar,
                          g.N, pto, g.physical_type)
    ensure_layout.register(registry.pattern, g.VReg, g.N, pto)
    ensure_masks.register(registry.pattern, g.Mask, g.N, pto)
    ensure_masks_residual.register(registry.pattern, g.Mask, g.N, pto)
    by_id = {rule.pattern: rule for rule in registry.rules}
    root = by_id["memory_masked_d2_store_f32_memref_128"]
    candidate = by_id["memory_masked_store_f32_memref_128"]
    bridge_options = {}
    for index, (source, target) in enumerate(zip(root.sources, candidate.sources)):
        source_type = source.type_name(root.count)
        target_type = target.type_name(candidate.count)
        if source_type == target_type:
            continue
        matches = [rule for rule in registry.rules
                   if rule.op in ("pto.vmi.ensure_layout", "pto.vmi.ensure_mask_layout")
                   and len(rule.sources) == 1 and len(rule.results) == 1
                   and rule.sources[0].type_name(rule.count) == source_type
                   and rule.results[0].type_name(rule.count) == target_type]
        if not matches:
            raise ValueError(f"operand {index}: no legal bridge")
        bridge_options[index] = [(rule, g.build_rule_graph(rule, schemas)[0])
                                 for rule in matches]
    candidate_graph = g.build_rule_graph(candidate, schemas)[0]
    # Exercise every available data/mask implementation for this legal relation.
    # Multiple recipes for one signature are valid; none may bypass port checks.
    for choices in product(*bridge_options.values()):
        bridges = dict(zip(bridge_options, choices))
        graph = compose_operand_graphs(root, candidate, candidate_graph,
                                       bridges, schemas, {2: 0})
        shared.common.run(tool, shared.common.module([graph.mlir_function("composed")]), ())
        for missing in bridges:
            incomplete = dict(bridges)
            del incomplete[missing]
            require_rejected(root, candidate, candidate_graph, incomplete, schemas)
        require_rejected(root, candidate, candidate_graph,
                         {0: bridges[3], 3: bridges[0]}, schemas)
    print("OPERAND_COMPOSITION_PASS bridges=2 omitted=rejected swapped=rejected")


if __name__ == "__main__":
    main()
