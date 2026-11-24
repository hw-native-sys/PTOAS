# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""The fixed interpreter: one execution rule, no per-leaf branch.

emit(rule, binding) walks the rule body, resolves domains and index
expressions against the binding, resolves operands against the values bound so
far, asks the primitive registry for the result type and construction, and
records the SSA graph.  It never tests a leaf name and never tests a rule id;
both are looked up in data.
"""

from __future__ import annotations

from eel.data import ForeachStmt, LetStmt, Ref
from eel.errors import EelError
from eel.model import Graph, Node, Value
from eel.primitives import BUILDERS, TYPE_RULES, eval_type_expr, resolve_op


class EmitContext:
    """Mutable per-binding emission state: graph, loop variables, value scope."""

    def __init__(self, types: dict, primitives: dict, binding):
        self.types = types
        self.primitives = primitives
        self.binding = binding
        self.graph = Graph(binding.rule_id, list(binding.source_parts))
        self.graph.slots = [None] * len(binding.result_types)
        self.vars = {}
        self.env = {}

    def size(self, domain: str) -> int:
        """Closed-form domain cardinality; never solved from an emitted count."""
        if domain in self.binding.domains:
            return int(self.binding.domains[domain])
        if domain == "ResultChunks":
            return len(self.binding.result_types)
        if domain in ("SourceChunks", "GSChunks"):
            return len(self.binding.source_parts)
        raise EelError(f"unknown domain '{domain}'")

    def eval_index(self, terms, where: str) -> int:
        """Evaluate an additive slot/source index expression."""
        total = 0
        for term in terms:
            if term.kind == "int":
                total += int(term.text)
            elif term.kind == "var":
                if term.text not in self.vars:
                    raise EelError(f"{where}: index %{term.text} is not bound here")
                total += self.vars[term.text]
            else:
                total += self.size(term.text)
        return total

    def node_sink(self, op, operands, rtypes, attrs) -> list:
        """Append a node and return one Value per result."""
        node = Node(op, list(operands), list(rtypes), dict(attrs))
        self.graph.nodes.append(node)
        index = len(self.graph.nodes) - 1
        return [Value("node", index, i, rtypes[i]) for i in range(len(rtypes))]


class LeafContext:
    """The view of one leaf that builders and type rules are allowed to read."""

    def __init__(self, emit: EmitContext, prim, operands, attrs, slot_type):
        self.emit = emit
        self.prim = prim
        self.operands = operands
        self.attrs = attrs
        self.slot_type = slot_type
        self.op = ""
        self.rtypes = []

    @property
    def binding(self):
        return self.emit.binding

    @property
    def types(self):
        return self.emit.types

    @property
    def graph(self):
        return self.emit.graph

    def eval_index(self, terms):
        return self.emit.eval_index(terms, "type expression")

    def node_sink(self, op, operands, rtypes, attrs):
        return self.emit.node_sink(op, operands, rtypes, attrs)


def _find_arg(leaf, name):
    for arg in leaf.args:
        if arg.name == name:
            return arg
    return None


class Interpreter:
    """The fixed, data-driven interpreter over the EDL rule table."""

    def __init__(self, types: dict, primitives: dict):
        self.types = types
        self.primitives = primitives

    def emit(self, rule, binding) -> Graph:
        """Instantiate one rule against one binding and return its SSA graph."""
        if rule.name != binding.rule_id:
            raise EelError(f"rule '{rule.name}' does not match binding '{binding.rule_id}'")
        emit = EmitContext(self.types, self.primitives, binding)
        self._exec_body(emit, rule.body)
        self._check_slots(emit)
        return emit.graph

    def _exec_body(self, emit: EmitContext, body: list) -> None:
        for statement in body:
            if isinstance(statement, ForeachStmt):
                count = emit.size(statement.domain)
                for index in range(count):
                    emit.vars[statement.index] = index
                    if statement.cardinality:
                        emit.vars[statement.cardinality] = count
                    self._exec_body(emit, statement.body)
                emit.vars.pop(statement.index, None)
                if statement.cardinality:
                    emit.vars.pop(statement.cardinality, None)
            elif isinstance(statement, LetStmt):
                self._exec_let(emit, statement)
            else:
                raise EelError(f"unsupported statement {statement!r}")

    def _exec_let(self, emit: EmitContext, statement: LetStmt) -> None:
        prim = self.primitives.get(statement.leaf.name)
        if prim is None:
            raise EelError(
                f"rule {emit.binding.rule_id}: leaf '{statement.leaf.name}' "
                "is not a registered primitive"
            )
        operands = self._resolve_operands(emit, statement.leaf, prim)
        attrs = self._resolve_attrs(emit, statement.leaf, prim)
        result_binds = [bind for bind in statement.binds if bind.is_result]
        if result_binds:
            if len(result_binds) != 1 or len(statement.binds) != 1:
                raise EelError(
                    f"leaf {statement.leaf.name}: a result sink takes exactly one %out[...] binding"
                )
            slot_index = emit.eval_index(result_binds[0].slot_terms, "result slot")
            if slot_index < 0 or slot_index >= len(emit.binding.result_types):
                raise EelError(
                    f"leaf {statement.leaf.name}: result slot {slot_index} is out of range"
                )
            slot_type = emit.binding.result_types[slot_index]
        else:
            slot_index = None
            slot_type = None
        ctx = LeafContext(emit, prim, operands, attrs, slot_type)
        ctx.rtypes = self._resolve_types(ctx, statement.leaf, prim)
        ctx.op = resolve_op(prim, attrs)
        builder = BUILDERS.get(prim.builder)
        if builder is None:
            raise EelError(f"leaf {statement.leaf.name}: unknown builder '{prim.builder}'")
        produced = builder(ctx)
        if len(produced) != prim.results:
            raise EelError(
                f"leaf {statement.leaf.name}: builder returned {len(produced)} results, "
                f"the registry declares {prim.results}"
            )
        if result_binds:
            emit.graph.slots[slot_index] = produced[0]
            return
        if len(statement.binds) != len(produced):
            raise EelError(
                f"leaf {statement.leaf.name}: {len(produced)} results for "
                f"{len(statement.binds)} bindings"
            )
        for bind, value in zip(statement.binds, produced):
            emit.env[bind.name] = value

    def _resolve_operands(self, emit: EmitContext, leaf, prim) -> list:
        positional = [arg for arg in leaf.args if not arg.name]
        known = {name for name, _ in prim.operands}
        known |= {spec.name for spec in prim.attrs}
        known.add("type")
        for arg in leaf.args:
            if arg.name and arg.name not in known:
                raise EelError(f"leaf {leaf.name}: unknown argument '{arg.name}'")
        operands = []
        for position, (argname, role) in enumerate(prim.operands):
            arg = _find_arg(leaf, argname)
            if arg is None and position < len(positional):
                arg = positional[position]
            if arg is None:
                raise EelError(f"leaf {leaf.name}: missing operand '{argname}'")
            operands.append(self._resolve_operand(emit, leaf, arg.value, argname, role))
        return operands

    def _resolve_operand(self, emit: EmitContext, leaf, value, argname: str, role: str):
        if not isinstance(value, Ref):
            raise EelError(f"leaf {leaf.name}: operand {argname} needs a value reference")
        if value.name == "src":
            index = emit.eval_index(value.index, f"leaf {leaf.name} source index")
            if index < 0 or index >= len(emit.binding.source_parts):
                raise EelError(f"leaf {leaf.name}: source index {index} is out of range")
            resolved = Value("input", index, 0, emit.binding.source_parts[index])
        else:
            if value.index:
                raise EelError(f"leaf {leaf.name}: value %{value.name} takes no index")
            if value.name not in emit.env:
                raise EelError(f"leaf {leaf.name}: value %{value.name} is not bound here")
            resolved = emit.env[value.name]
        if role == "mask" and resolved.rtype.kind != "mask":
            raise EelError(
                f"leaf {leaf.name}: operand {argname} must be a mask, got {resolved.rtype.name}"
            )
        return resolved

    def _resolve_attrs(self, emit: EmitContext, leaf, prim) -> dict:
        attrs = {}
        for spec in prim.attrs:
            arg = _find_arg(leaf, spec.name)
            if arg is not None:
                attrs[spec.name] = arg.value
            elif spec.required:
                raise EelError(f"leaf {leaf.name}: missing attribute '{spec.name}'")
            else:
                attrs[spec.name] = spec.default
        return attrs

    def _resolve_types(self, ctx: LeafContext, leaf, prim) -> list:
        type_arg = _find_arg(leaf, "type")
        if type_arg is not None:
            resolved = eval_type_expr(type_arg.value, ctx)
            return [resolved] * prim.results
        if ctx.slot_type is not None:
            return [ctx.slot_type] * prim.results
        rule = TYPE_RULES.get(prim.typerule)
        if rule is None:
            raise EelError(
                f"leaf {leaf.name}: no result-slot binding, no type= clause and "
                f"no usable type rule ('{prim.typerule}')"
            )
        return rule(ctx)

    def _check_slots(self, emit: EmitContext) -> None:
        for index, value in enumerate(emit.graph.slots):
            if value is None:
                raise EelError(
                    f"rule {emit.binding.rule_id}: result slot {index} was never produced"
                )
