# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Project a validated pattern and graph into the catalog consumer model."""

from framework.model.catalog_schema import CatalogRecord
from framework.codegen.port_metadata import candidate_key, fields as port_fields
from framework.validation.pattern_validation import exact_root_attributes


def build_record(rule, graph):
    """Extract candidate semantics, independent of serialization and pooling."""
    cost = graph.cost()
    attributes = dict(rule.attributes)
    operand_indices = {field.name: index for index, field in enumerate(graph.schemas[rule.op].operands)}
    conditions = []
    for name, value in rule.operand_conditions:
        indices = tuple(operand_indices[part] for part in ((name,) if isinstance(name, str) else name))
        conditions.append((indices, value))
    return CatalogRecord(
        opName=rule.op,
        id=rule.pattern,
        sourceTypes=tuple(port_fields(spec, rule.count) for spec in rule.sources),
        resultTypes=tuple(port_fields(spec, rule.count) for spec in rule.results),
        resultCount=len(rule.results),
        instructionTotal=cost["instructionTotal"],
        semantic=cost["semantic"] + cost["compute"] + cost["rearrange"],
        predicateSetup=cost["predicateSetup"],
        interleave=cost["interleave"],
        deinterleave=cost["deinterleave"],
        unpack=cost["unpack"],
        pack=cost["pack"],
        merge=cost["merge"],
        operandConditions=tuple(conditions),
        memoryReads=cost["memoryRead"],
        memoryWrites=cost["memoryWrite"],
        memorySetups=cost["memorySetup"],
        attributeConstraints=exact_root_attributes(rule, graph.schemas[rule.op]),
        attributeConditions=rule.attribute_conditions,
        stateConditions=rule.state_conditions,
        assignmentEligible=int(rule.assignment),
        candidateKey=candidate_key(rule),
    )
