# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Order-insensitive SSA isomorphism on (op, operands, types, result slot).

The canonical form of a graph is the sorted multiset of canonical node terms
plus the canonical terms of the result slots and the typed input list.  Because
a node term is built recursively from its operands, two graphs are isomorphic
exactly when the text is equal; the emission schedule is not part of the term.
"""

from __future__ import annotations

import json

from model import Value


def _canonical(graph, value, memo):
    if value.origin == "input":
        return ["in", value.index]
    if value.index in memo:
        return memo[value.index]
    node = graph.nodes[value.index]
    term = [
        node.op,
        [_canonical(graph, operand, memo) for operand in node.operands],
        [rtype.key() for rtype in node.rtypes],
        sorted(node.attrs.items()),
    ]
    memo[value.index] = term
    return term


def canonical_form(graph):
    """A JSON string that is equal exactly for isomorphic graphs."""
    nodes = []
    for index, node in enumerate(graph.nodes):
        term = _canonical(graph, Value("node", index, 0, node.rtypes[0]), {})
        nodes.append(json.dumps(term, sort_keys=True))
    slots = [
        json.dumps(_canonical(graph, slot, {}), sort_keys=True) for slot in graph.slots
    ]
    inputs = [[value.index, value.rtype.key()] for value in graph.inputs]
    return json.dumps(
        {"inputs": inputs, "nodes": sorted(nodes), "slots": sorted(slots)},
        sort_keys=True,
    )


def isomorphic(left, right):
    return canonical_form(left) == canonical_form(right)


def node_multiset(graph):
    """(op, part) pairs, matching the [VMI-RE] golden trace granularity."""
    return sorted((node.op, node.attrs.get("part", "")) for node in graph.nodes)
