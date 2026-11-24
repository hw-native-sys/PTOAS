# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Strict histogram catalog integration over every finite signature."""

import argparse
from contextvars import ContextVar
from pathlib import Path
import shutil
import re

import check_vmipat_zip_unzip as common
from arity_contract import physical_parts_mask, physical_parts_vreg
from patterns import histogram
from type_expansion import STORAGE_BITS
from vmipat_framework import Graph, Mask, MaskSpec, N, ODSOps, Registry, VReg, load_schemas
from vmipat_gen import validate_root, validate_unique_signatures


def make_graph(rule, schemas, active):
    def parts(spec):
        count = rule.count if spec.count is N else spec.count
        if isinstance(spec, MaskSpec):
            return physical_parts_mask(count, spec.granularity, spec.layout)
        return physical_parts_vreg(count, spec.element, spec.layout, STORAGE_BITS)
    sources = tuple(parts(spec) for spec in rule.sources)
    outputs = tuple(parts(spec) for spec in rule.results)
    graph = Graph(schemas, tuple(part for group in sources for part in group))
    token = active.set(graph)
    try:
        result = rule.emit(graph.inputs, sources)
    finally:
        active.reset(token)
    graph.finish(result, tuple(part for group in outputs for part in group))
    validate_root(rule, schemas, graph)
    return graph, outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool")
    parser.add_argument("--default", action="store_true")
    args = parser.parse_args()
    tool = shutil.which(args.tool)
    if tool is None:
        raise ValueError("pto-test-opt is missing")
    schemas = load_schemas(Path(tool).resolve().parents[2] / "vmipat/PTOOps.json")
    registry = Registry(histogram.BINS)
    active = ContextVar("histogram_integration")
    histogram.register(registry.pattern, VReg, Mask, N, ODSOps(lambda: active.get(), schemas))
    validate_unique_signatures(registry.rules)
    fragments, logical = [], []
    for rule in registry.rules:
        graph, outputs = make_graph(rule, schemas, active)
        fragments.append(graph.mlir_function(rule.pattern))
        logical.append(common.logical_function(rule, outputs))
    expected = common.run(tool, common.module(fragments), ())
    source = common.module(logical)
    direct = common.run(tool, source, ("-vmi-to-vpto",))
    common.compare(expected, direct, "histogram direct graph differs")
    assigned = common.run(tool, source,
                          ("-vmi-layout-assignment",))
    lowered = common.run(tool, assigned, ("-vmi-to-vpto",))
    common.compare(expected, lowered, "histogram assigned graph differs")
    unassigned = [re.sub(r", #pto\.vmi\.layout<[^>]*>", "", item)
                  for item in logical]
    bound = common.run(tool, common.module(unassigned),
                       ("-vmi-layout-assignment",))
    lowered = common.run(tool, bound, ("-vmi-to-vpto",))
    if "pto.vmi." in lowered or "unrealized_conversion_cast" in lowered:
        raise ValueError("histogram unassigned lowering left logical operations")
    print(f"HISTOGRAM_UNASSIGNED rules={len(registry.rules)} assigned=pass lowering=pass")
    if args.default:
        concrete = common.run(tool, common.module(logical), ("-vmi-layout-assignment",))
        concrete_lowered = common.run(tool, concrete, ("-vmi-to-vpto",))
        expected = common.run(tool, common.module(fragments), ())
        common.compare(expected, concrete_lowered,
                       "default concrete histogram differs from generated graph")
        bound = common.run(tool, common.module(unassigned), ("-vmi-layout-assignment",))
        default = common.run(tool, bound, ("-vmi-to-vpto",))
        common.compare(lowered, default, "default histogram differs from generated strict path")
        print(f"HISTOGRAM_DEFAULT rules={len(registry.rules)} assigned=pass lowering=pass")
    print(f"HISTOGRAM_CHECK rules={len(registry.rules)} physical=pass direct=pass assigned=pass")


if __name__ == "__main__":
    main()
