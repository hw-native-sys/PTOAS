# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Core value, graph and binding types of the EDL spike.

The SSA model is intentionally narrower than MLIR: a Graph holds the bound
inputs, a list of Node operations and the result-slot vector.  That is exactly
the surface the acceptance criterion compares (op, operands, types, result
slot), so the isomorphism check needs no MLIR dependency.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Union


@dataclass(frozen=True)
class TypeDef:
    """One type-system entry from data/types.edl.

    kind is "vreg" (a vector register value) or "mask".  For a vreg,
    elem_bits is the storage element bit width and lanes the element count.  A
    packed type names the element it carries packed times in of (bf16x2 is two
    bf16 in one 32-bit lane).
    """

    name: str
    kind: str
    elem: str = ""
    elem_bits: int = 0
    lanes: int = 0
    gran: str = ""
    packed: int = 1
    of: str = ""

    @property
    def bits(self) -> int:
        """Storage bit width: element width for a mask, lane width for a vreg."""
        if self.kind == "mask":
            return self.elem_bits
        return self.elem_bits * self.packed


@dataclass
class Binding:
    """The runtime cell binding a rule is instantiated against.

    source_parts and result_types are the physical part types the upstream
    layout assignment produced; domains optionally overrides a domain
    cardinality (the closed form is used when it is absent).
    """

    rule_id: str
    source_parts: list[TypeDef]
    result_types: list[TypeDef]
    domains: dict = field(default_factory=dict)


@dataclass
class Value:
    """An SSA value producer: a bound input or one result of a node."""

    origin: str  # "input" | "node"
    index: int  # input index or node index
    result: int  # result index inside the node
    rtype: TypeDef


@dataclass
class Node:
    """One emitted primitive instance."""

    op: str
    operands: list[Value]
    rtypes: list[TypeDef]
    attrs: dict


@dataclass
class Graph:
    """A complete emitted SSA graph for one rule binding."""

    rule_id: str
    inputs: list[TypeDef]
    nodes: list[Node] = field(default_factory=list)
    slots: list[Value] = field(default_factory=list)


#: A resolved leaf argument can be an SSA value or a literal.
Argument = Union[Value, int, str]
