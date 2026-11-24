# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""The SSA model the spike emits and compares.

Deliberately narrower than MLIR: a Graph holds typed inputs, a list of Nodes and
the result-slot vector.  That is exactly the acceptance surface (op, operands,
types, result slot), so the isomorphism check needs no MLIR dependency and the
generated IR stays a pure data file.
"""

from __future__ import annotations

from dataclasses import dataclass, field


class SpikeError(Exception):
    """Base class for spike failures with a user-actionable message."""


@dataclass(frozen=True)
class TypeDef:
    """One type-table entry.  `packed`/`of` describe a packed element pair."""

    name: str
    kind: str
    elem: str = ""
    elem_bits: int = 0
    lanes: int = 0
    packed: int = 1
    of: str = ""

    @property
    def storage_bits(self):
        """Storage bit width: the mask granularity or the packed lane width."""
        if self.kind == "mask":
            return self.elem_bits
        return self.elem_bits * self.packed

    def key(self):
        """Naming-neutral identity used by the isomorphism check."""
        return (self.kind, self.lanes, self.elem, self.elem_bits, self.packed)


@dataclass
class Value:
    """A typed SSA value: an input binding or one result of an emitted node."""

    origin: str
    index: int
    result: int
    rtype: TypeDef


@dataclass
class Node:
    """One constructed VPTO op instance."""

    op: str
    operands: list
    rtypes: list
    attrs: dict


@dataclass
class Graph:
    """A complete emitted SSA graph for one rule binding."""

    rule_id: str
    inputs: list = field(default_factory=list)
    nodes: list = field(default_factory=list)
    slots: list = field(default_factory=list)


@dataclass(frozen=True)
class Rule:
    """One rule record from data/rules.json."""

    rule_id: str
    plan: str
    case: str
    facts: dict
    source: dict
    result: dict
    attrs: dict
    derive: dict = field(default_factory=dict)
