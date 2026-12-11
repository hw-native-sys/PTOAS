# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Schema and physical graph fixtures for VMIPAT tests."""

from itertools import chain

from definitions.patterns.ensure_masks import _block_mask_parts as block_mask_parts
from definitions.patterns.reductions import _native_group_windows as native_group_windows
from definitions.patterns.reductions import _register_group as register_group
from vmipat_framework import Field, Graph, OpSchema
from framework.model.representation import physical_part_types, physical_source_groups


def schema(name, operands, attrs=(), results=("result",)):
    """Create a minimal operation schema for a graph fixture."""
    return OpSchema(
        name,
        tuple(Field(x, "value", False, False) for x in operands),
        tuple(Field(x, "attr", True, False) for x in attrs),
        tuple(Field(x, "value", False, False) for x in results),
        0,
    )


def build_graph(rule, schemas, active):
    """Build the graph under the context used by its ODS operations."""
    sources = physical_source_groups(rule)
    graph = Graph(schemas, tuple(chain.from_iterable(sources)))
    token = active.set(graph)
    try:
        outputs = rule.emit(graph.inputs, sources)
    finally:
        active.reset(token)
    results = (physical_part_types(spec, rule.count) for spec in rule.results)
    graph.finish(outputs, tuple(chain.from_iterable(results)))
    return graph
