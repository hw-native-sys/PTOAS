# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Static-range slot rewriters for the PTODSL source-to-source AST rewrite."""

from __future__ import annotations

import ast
import copy

from ._ast_rewrite_analysis import (
    _is_pto_attr_call,
    _loop_control_flags,
    _resolve_subscript_slots,
    _scope_stores,
    _static_iters_after_range_body,
    _static_iters_for_range_body,
    _static_iters_without_assignments,
    _try_eval_static_range,
)


def _name(name: str, ctx=ast.Load()):
    return ast.Name(id=name, ctx=ctx)


def _rewrite_static_range_for_body(node, static_env, static_iters, visit):
    """Rewrite body/orelse of a ``pto.static_range`` for under a temporary binding."""
    if not (_is_pto_attr_call(node.iter, "static_range") and isinstance(node.target, ast.Name)):
        return None
    saved_iters = dict(static_iters)
    target_name = node.target.id
    values = _try_eval_static_range(node.iter, static_env, saved_iters)
    assigned_in_body = _scope_stores(node.body)
    static_iters.clear()
    static_iters.update(
        _static_iters_for_range_body(saved_iters, target_name, values, ())
    )
    try:
        rewritten_body = []
        for stmt in node.body:
            rewritten_body.append(visit(stmt))
            for name in _scope_stores([stmt]):
                static_iters.pop(name, None)
        node.body = rewritten_body
        static_iters.clear()
        static_iters.update(
            _static_iters_after_range_body(
                saved_iters, target_name, values, assigned_in_body,
                has_break=_loop_control_flags(node.body)["break"],
            )
        )
        rewritten_orelse = []
        for stmt in node.orelse:
            rewritten_orelse.append(visit(stmt))
            for name in _scope_stores([stmt]):
                static_iters.pop(name, None)
        node.orelse = rewritten_orelse
    finally:
        static_iters.clear()
        static_iters.update(saved_iters)
    return node


class _StaticRangeForRewriter(ast.NodeTransformer):
    """Lower ``pto.static_range`` loops under a shared lexical binding."""

    def __init__(self, static_env, static_iters=None):
        self._static_env = static_env
        self._static_iters = dict(static_iters or {})

    def visit_For(self, node):
        rewritten = _rewrite_static_range_for_body(
            node, self._static_env, self._static_iters, self.visit
        )
        if rewritten is None:
            return self.generic_visit(node)
        return rewritten


class _SlotCarryRewriter(_StaticRangeForRewriter):
    def __init__(self, slot_maps, static_env, static_iters=None):
        super().__init__(static_env, static_iters)
        self._slot_maps = slot_maps

    def visit_Subscript(self, node):
        slots = _resolve_subscript_slots(node, self._static_env, self._static_iters, require_static=False)
        if slots and len({slot.base for slot in slots}) == 1:
            base = next(iter(slots)).base
            if base in self._slot_maps and slots <= set(self._slot_maps[base]["slots"]):
                return ast.copy_location(
                    ast.Subscript(
                        value=_name(self._slot_maps[base]["map_name"]),
                        slice=copy.deepcopy(node.slice),
                        ctx=node.ctx,
                    ),
                    node,
                )
        return self.generic_visit(node)


class _SlotValueRewriter(_StaticRangeForRewriter):
    """Replace selected static list slots with scalar branch state names."""

    def __init__(self, slot_values, static_env, static_iters=None):
        super().__init__(static_env, static_iters)
        self._slot_values = dict(slot_values)

    def visit_Subscript(self, node):
        slots = _resolve_subscript_slots(node, self._static_env, self._static_iters, require_static=False)
        if len(slots) == 1:
            slot = next(iter(slots))
            value_name = self._slot_values.get(slot)
            if value_name is not None:
                return ast.copy_location(_name(value_name, node.ctx), node)
        return self.generic_visit(node)
