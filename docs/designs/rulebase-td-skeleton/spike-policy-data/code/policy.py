# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""The declarative parameter policy and its single closed evaluator.

The policy file names derivation kinds.  Each kind below is the only place its
behaviour lives; a new *parameter* of an existing kind is data, and a new
*kind* is the only thing that needs new evaluator code.  No derivation branches
on a rule id or a leaf name.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from model import SpikeError, TypeDef


@dataclass(frozen=True)
class RuntimePattern:
    """A prefix pattern that has no static token and needs a runtime op."""

    op_template: str


class PolicyError(SpikeError):
    """Raised when policy data is missing or malformed."""


def load_types(path):
    """Load the type table; the map key becomes TypeDef.name."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    table = {}
    for name, fields in raw.items():
        table[name] = TypeDef(
            name=name,
            kind=fields["kind"],
            elem=fields.get("elem", ""),
            elem_bits=fields.get("elem_bits", 0),
            lanes=fields.get("lanes", 0),
            packed=fields.get("packed", 1),
            of=fields.get("of", ""),
        )
    return table


class Policy:
    """Loads policy data and evaluates its named derivations generically."""

    def __init__(self, data, types):
        self._types = types
        self._derivations = {item["name"]: item for item in data["derivations"]}
        self._packed_view = data["packed_view"]

    def derive(self, name, args):
        """Evaluate a named derivation against the closed fact dictionary."""
        derivation = self._derivations.get(name)
        if derivation is None:
            raise PolicyError("unknown derivation: " + name)
        kind = derivation["kind"]
        if kind == "prefix_table":
            return self._prefix_table(derivation, args)
        if kind == "prefix_table_gated":
            return self._prefix_table_gated(derivation, args)
        if kind == "lookup_default":
            return self._lookup_default(derivation, args)
        raise PolicyError("unknown derivation kind: " + kind)

    def _prefix_table(self, derivation, args):
        lane = args[derivation["params"][0]]
        if lane <= 0:
            return derivation["all_false"]
        if lane in derivation["supported_lanes"]:
            return derivation["vl_template"].format(lane=lane)
        template = derivation["fallback"]["op_template"]
        return RuntimePattern(template.format(bits=args.get("bits", 0)))

    def _prefix_table_gated(self, derivation, args):
        lane = args[derivation["params"][0]]
        lanes_per_part = args[derivation["params"][1]]
        if lane <= 0:
            return derivation["all_false"]
        if lane >= lanes_per_part:
            return derivation["all_true"]
        return self.derive(derivation["base"], args)

    def _lookup_default(self, derivation, args):
        for clause in derivation["table"]:
            if self._match(clause["when"], args):
                return clause["value"]
        return derivation["default"]

    @staticmethod
    def _match(predicate, args):
        kind = predicate["op"]
        lhs = args[predicate["param"]]
        rhs = predicate["value"]
        if kind == "eq":
            return lhs == rhs
        if kind == "in":
            return lhs in rhs
        if kind == "le":
            return lhs <= rhs
        if kind == "ge":
            return lhs >= rhs
        raise PolicyError("unknown predicate: " + kind)

    def packed_view_type(self, element_type):
        """The unpacked view of a packed element type, or None when not packed."""
        detect = self._packed_view["detect"]
        if detect["attr"] != "packed" or element_type.packed <= detect["gt"]:
            return None
        return TypeDef(
            name=element_type.of,
            kind="vreg",
            elem=element_type.of,
            elem_bits=element_type.elem_bits,
            lanes=element_type.lanes * element_type.packed,
            packed=1,
            of=element_type.of,
        )

    def unpack_op(self):
        """The op that exposes the unpacked view of a packed value."""
        return self._packed_view["unpack_op"]

    def wrap_op(self):
        """The op that reinterprets a view back into the packed result."""
        return self._packed_view["wrap_op"]
