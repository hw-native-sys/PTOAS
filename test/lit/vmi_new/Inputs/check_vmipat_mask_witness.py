# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Construct and validate explicit all-active mask producers for native tests."""
from dataclasses import replace

import check_vmipat_store_composition as compose


def bind_masks(rule, source, witnesses, schemas, graph_for):
    if not witnesses:
        return source
    graph = compose.g.Graph(schemas, tuple(value.type for value in source.inputs))
    mapping = {id(old): new for old, new in zip(source.inputs, graph.inputs)}
    groups = compose.g.physical_source_groups(rule)
    for position, witness in witnesses.items():
        producer = graph_for(witness)
        producer_inputs = {}
        if any(producer.inputs[0] in node.operands for node in producer.nodes):
            active = compose._constant(graph, f"{rule.count} : index")
            producer_inputs[id(producer.inputs[0])] = active
        outputs = compose._clone_nodes(producer, graph, producer_inputs)
        offset = sum(len(group) for group in groups[:position])
        inputs = source.inputs[offset:offset + len(groups[position])]
        if tuple(value.type for value in outputs) != tuple(value.type for value in inputs):
            raise ValueError("mask witness physical signature differs")
        mapping.update({id(old): new for old, new in zip(inputs, outputs)})
    outputs = compose._clone_nodes(source, graph, mapping)
    graph.finish(outputs, tuple(value.type for value in source.outputs))
    return graph


def strip_mask_witnesses(function, rule, witnesses):
    """Validate witness SSA then expose original ABI for bridge composition."""
    if not witnesses:
        return function
    definitions = {value.name: node for node in function.nodes for value in node.results}
    replacements = {}
    removed = set()
    for position, witness in witnesses.items():
        matches = [node for node in function.nodes
                   if node.op == "pto.vmi.create_mask" and
                   node.attrs_dict().get("pto.vmipat.selected") == f'"{witness.pattern}"']
        if len(matches) != 1:
            raise ValueError("mask witness selection changed")
        node = matches[0]
        if len(node.operands) != 1 or len(node.results) != 1:
            raise ValueError("mask witness arity changed")
        active = definitions[node.operands[0].name]
        if (active.op != "arith.constant" or active.operands or
                active.attrs_dict().get("value") != f"{rule.count} : index"):
            raise ValueError("mask witness is not full logical count")
        if node.results[0].type != function.arguments[position].type:
            raise ValueError("mask witness layout changed")
        replacements[node.results[0].name] = function.arguments[position]
        removed.update((node.line, active.line))
    nodes = tuple(replace(node, operands=tuple(replacements.get(value.name, value)
                                             for value in node.operands))
                  for node in function.nodes if node.line not in removed)
    return replace(function, nodes=nodes)
