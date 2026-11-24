# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Order-insensitive SSA isomorphism for the spike.

The acceptance relation ignores the emission schedule and compares the SSA
data flow: for every result slot the structural term of its producer, and the
multiset of all node terms.  A node term is (op, canonical operands, result
types, attributes), so op plus operand plus type plus result slot is the whole
comparison surface.
"""

from __future__ import annotations

from eel.model import Graph


def _type_key(type_def) -> tuple:
    return (type_def.kind, type_def.name)


def _attrs_key(attrs: dict) -> tuple:
    # Empty attributes are the declared default; the acceptance criterion is
    # op + operand + type + result slot, so only set attributes participate.
    return tuple(
        sorted((key, str(value)) for key, value in attrs.items() if str(value) != "")
    )


class Canonicalizer:
    """Recursive structural canonicalization with a per-node memo."""

    def __init__(self, graph: Graph):
        self.graph = graph
        self.memo = {}

    def value(self, value) -> tuple:
        if value is None:
            return ("unproduced",)
        if value.origin == "input":
            return ("in", value.index, _type_key(value.rtype))
        return ("node", self.node(value.index), value.result)

    def node(self, index: int) -> tuple:
        cached = self.memo.get(index)
        if cached is not None:
            return cached
        node = self.graph.nodes[index]
        term = (
            node.op,
            tuple(self.value(operand) for operand in node.operands),
            tuple(_type_key(rtype) for rtype in node.rtypes),
            _attrs_key(node.attrs),
        )
        self.memo[index] = term
        return term


def canonical(graph: Graph) -> dict:
    """Reduce a graph to its structural fingerprint."""
    canon = Canonicalizer(graph)
    return {
        "inputs": tuple(_type_key(rtype) for rtype in graph.inputs),
        "slots": tuple(canon.value(value) for value in graph.slots),
        "nodes": tuple(sorted(repr(canon.node(i)) for i in range(len(graph.nodes)))),
    }


def compare(left: Graph, right: Graph) -> tuple:
    """Return (isomorphic, human-readable difference)."""
    a = canonical(left)
    b = canonical(right)
    if a == b:
        return True, ""
    for key in ("inputs", "slots", "nodes"):
        if a[key] != b[key]:
            return False, f"{key} differ:\n  left : {a[key]}\n  right: {b[key]}"
    return False, "unknown difference"
