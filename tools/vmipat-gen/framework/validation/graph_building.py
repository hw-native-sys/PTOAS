# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Build and validate SSA graphs with an explicitly scoped active builder."""

from contextvars import ContextVar
from framework.model.graph_model import Graph
from framework.model.representation import physical_part_types, physical_source_groups
from framework.validation.pattern_validation import validate_root

active_graph = ContextVar("vmipat_active_graph")


def build_rule_graph(rule, schemas, *, root_attributes=None):
    source_groups = physical_source_groups(rule)
    source_parts = tuple(part for group in source_groups for part in group)
    result_parts = tuple(part for spec in rule.results for part in physical_part_types(spec, rule.count))
    graph = Graph(schemas, source_parts, root_attributes=root_attributes)
    token = active_graph.set(graph)
    try:
        outputs = rule.emit(graph.inputs, source_groups)
    finally:
        active_graph.reset(token)
    try:
        graph.finish(outputs, result_parts)
    except ValueError as error:
        raise ValueError(
            f"{rule.pattern}: {error}; got={tuple(value.type for value in outputs)} expected={result_parts}"
        ) from error
    validate_root(rule, schemas, graph)
    return graph, source_groups, source_parts, result_parts

