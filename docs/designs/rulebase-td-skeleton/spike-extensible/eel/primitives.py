# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Construction strategies and type rules of the primitive registry.

This module is the closed infrastructure of the registry, not a per-rule or
per-shape branch.  A primitive registration in data/primitives.edl names one
builder from BUILDERS and one type rule from TYPE_RULES; the interpreter looks
both up generically.  In the product the registry records are generated from
the dialect ODS definitions, and this table is the single place a new ISA op
adds a construction strategy (see the design document, section 3).
"""

from __future__ import annotations

from eel.data import Ref
from eel.errors import EelError
from eel.model import TypeDef


class BuildContext:
    """Everything a builder or type rule may read.

    The interpreter fills the fields and passes the context to the registered
    strategy; strategies never see the rule AST, so they cannot depend on a
    rule identity.
    """

    def __init__(self, graph, binding, types, node_sink):
        self.graph = graph
        self.binding = binding
        self.types = types
        self.node_sink = node_sink  # callable(op, operands, rtypes, attrs) -> Value list


def _fill_template(template: str, attrs: dict) -> str:
    """Replace braces holes with attribute values; no eval and no format string."""
    result = template
    for key, attribute in attrs.items():
        result = result.replace("{" + key + "}", str(attribute))
    if "{" in result or "}" in result:
        raise EelError(f"unfilled op template '{template}'")
    return result


def resolve_op(prim, attrs: dict) -> str:
    """Resolve the emitted op name from the record (literal or template)."""
    if prim.op_template:
        return _fill_template(prim.op_template, attrs)
    if prim.op:
        return prim.op
    raise EelError(f"primitive {prim.name} has neither op nor op_template")


def mask_for_bits(types: dict, bits: int) -> TypeDef:
    """Look up the mask type whose granularity carries the given bit width."""
    for type_def in types.values():
        if type_def.kind == "mask" and type_def.elem_bits == bits:
            return type_def
    raise EelError(f"no mask type with granularity b{bits} in the type table")


def build_value(ctx, op, operands, rtypes, attrs):
    """Default builder: one node per declared result, unchanged operands."""
    return ctx.node_sink(op, operands, rtypes, attrs)


def builder_value(ctx) -> list:
    """Builder kind value: construct the op from its resolved operands."""
    return build_value(ctx, ctx.op, ctx.operands, ctx.rtypes, ctx.attrs)


def builder_mask(ctx) -> list:
    """Builder kind mask: a mask producer has no value operands."""
    return build_value(ctx, ctx.op, [], ctx.rtypes, ctx.attrs)


def builder_bitcast(ctx) -> list:
    """Builder kind bitcast: identity when the source and result type agree."""
    if ctx.operands and ctx.operands[0].rtype == ctx.rtypes[0]:
        return [ctx.operands[0]]
    return build_value(ctx, ctx.op, ctx.operands, ctx.rtypes, ctx.attrs)


#: Builder kind -> strategy.  One entry per construction strategy, not per op.
BUILDERS = {
    "value": builder_value,
    "mask": builder_mask,
    "bitcast": builder_bitcast,
}


def typerule_result_slot(ctx) -> list:
    """Type rule: the result type is the type bound to the result slot."""
    if ctx.slot_type is None:
        raise EelError(
            "leaf " + ctx.prim.name + " is not bound to a result slot "
            "and declares no explicit type"
        )
    return [ctx.slot_type] * ctx.prim.results


def typerule_same_as_src(ctx) -> list:
    """Type rule: the result keeps the first value operand's type."""
    if not ctx.operands:
        raise EelError("leaf " + ctx.prim.name + " needs a value operand for its type")
    return [ctx.operands[0].rtype] * ctx.prim.results


def typerule_mask_bits(ctx) -> list:
    """Type rule: a mask producer derives its granularity from the bits attribute.

    The declared width must equal a bound source-part or result-part storage
    width, mirroring the emitter's mask-granularity rule; the mask type itself
    comes from the type table, so a new mask width is a type-table entry.
    """
    bits = ctx.attrs.get("bits", 0)
    widths = {type_def.bits for type_def in ctx.binding.source_parts}
    widths |= {type_def.bits for type_def in ctx.binding.result_types}
    if bits not in widths:
        raise EelError(
            f"Pset bits={bits} does not match a bound source/result storage width "
            f"(bound: {sorted(widths)})"
        )
    return [mask_for_bits(ctx.types, bits)] * ctx.prim.results


#: Type-rule name -> derivation.  Data points at one of these by name.
TYPE_RULES = {
    "result_slot": typerule_result_slot,
    "same_as_src": typerule_same_as_src,
    "mask_bits": typerule_mask_bits,
}


def eval_type_expr(value, ctx) -> TypeDef:
    """Evaluate a type expression from a leaf's type= clause.

    Supported forms: a type name from the table, a source reference and a
    result reference.  The forms are closed; a new type is a type-table entry,
    not a new expression form.
    """
    if isinstance(value, Ref):
        if not value.dollar:
            raise EelError(
                "type expression must be a source or result reference, found %"
                + value.name
            )
        index = ctx.eval_index(value.index) if value.index else 0
        if value.name == "result":
            if index < 0 or index >= len(ctx.binding.result_types):
                raise EelError(f"type result[{index}] is out of range")
            return ctx.binding.result_types[index]
        if value.name == "src":
            if index < 0 or index >= len(ctx.binding.source_parts):
                raise EelError(f"type src[{index}] is out of range")
            return ctx.binding.source_parts[index]
        raise EelError("unknown type namespace " + value.name)
    if isinstance(value, str):
        type_def = ctx.types.get(value)
        if type_def is None:
            raise EelError(f"unknown type '{value}'")
        return type_def
    raise EelError(f"unsupported type expression {value!r}")
