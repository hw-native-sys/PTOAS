# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Static analysis helpers for the PTODSL source-to-source AST rewrite."""

from __future__ import annotations

import ast
import itertools
import operator
from dataclasses import dataclass

from ._ast_rewrite_errors import (
    PTODSLAstRewriteError,
    _MISSING_GLOBAL,
)


@dataclass(frozen=True)
class _NameInfo:
    loads: set[str]
    stores: set[str]


@dataclass(frozen=True, order=True)
class _SubscriptSlot:
    base: str
    index: int

    @property
    def display(self) -> str:
        return f"{self.base}[{self.index}]"


@dataclass(frozen=True)
class _SlotInfo:
    loads: set[_SubscriptSlot]
    stores: set[_SubscriptSlot]
    invalid_stores: tuple[str, ...] = ()


class _NameInfoVisitor(ast.NodeVisitor):
    def __init__(self):
        self.loads = set()
        self.stores = set()

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load):
            self.loads.add(node.id)
        elif isinstance(node.ctx, (ast.Store, ast.Del)):
            self.stores.add(node.id)

    def visit_AugAssign(self, node):
        self._visit_augassign_target_load(node.target)
        self.visit(node.value)
        self.visit(node.target)

    def visit_For(self, node):
        self.visit(node.iter)
        bound = _target_stores(node.target)
        body_info = _name_info(node.body)
        orelse_info = _name_info(node.orelse)
        self.loads.update((body_info.loads | orelse_info.loads) - bound)
        self.stores.update((body_info.stores | orelse_info.stores) - bound)

    def visit_While(self, node):
        self.visit(node.test)
        body_info = _name_info(node.body)
        orelse_info = _name_info(node.orelse)
        self.loads.update(body_info.loads | orelse_info.loads)
        self.stores.update(body_info.stores | orelse_info.stores)

    def visit_FunctionDef(self, node):
        self.stores.add(node.name)
        for decorator in node.decorator_list:
            self.visit(decorator)
        self._visit_arguments_defaults(node.args)
        self.loads.update(_function_free_vars(node))

    def visit_AsyncFunctionDef(self, node):
        self.visit_FunctionDef(node)

    def visit_Lambda(self, node):
        self._visit_arguments_defaults(node.args)
        self.loads.update(_lambda_free_vars(node))

    def visit_ClassDef(self, node):
        self.stores.add(node.name)
        for decorator in node.decorator_list:
            self.visit(decorator)
        for base in node.bases:
            self.visit(base)
        for keyword in node.keywords:
            self.visit(keyword.value)
        self.loads.update(_class_body_free_vars(node))

    def visit_ListComp(self, node):
        self._visit_comprehension(node.generators, (node.elt,))

    def visit_SetComp(self, node):
        self._visit_comprehension(node.generators, (node.elt,))

    def visit_GeneratorExp(self, node):
        self._visit_comprehension(node.generators, (node.elt,))

    def visit_DictComp(self, node):
        self._visit_comprehension(node.generators, (node.key, node.value))

    def _visit_augassign_target_load(self, node):
        if isinstance(node, ast.Name):
            self.loads.add(node.id)
            return
        if isinstance(node, (ast.Attribute, ast.Subscript)):
            self.visit(node.value)
            return
        self.visit(node)

    def _visit_arguments_defaults(self, args):
        for default in args.defaults:
            self.visit(default)
        for default in args.kw_defaults:
            if default is not None:
                self.visit(default)

    def _visit_comprehension(self, generators, result_nodes):
        bound = set()
        for generator in generators:
            self._visit_comprehension_expr(generator.iter, bound)
            bound |= _target_stores(generator.target)
            for if_node in generator.ifs:
                self._visit_comprehension_expr(if_node, bound)
        for result_node in result_nodes:
            self._visit_comprehension_expr(result_node, bound)

    def _visit_comprehension_expr(self, node, bound):
        info = _name_info(node)
        self.loads.update(info.loads - set(bound))
        self.stores.update(info.stores - set(bound))


def _name_info(node) -> _NameInfo:
    visitor = _NameInfoVisitor()
    if isinstance(node, list):
        for item in node:
            visitor.visit(item)
    else:
        visitor.visit(node)
    return _NameInfo(visitor.loads, visitor.stores)


def _assigned_values_by_name(function_def) -> dict[str, list]:
    """Map each plain local name to the values assigned to it in @p function_def.

    Both the array-handle set and the type-descriptor set are built from this view:
    a name qualifies only when *every* assignment to it qualifies, so a rebinding
    that changes the kind of value drops the name.
    """
    values_by_name: dict[str, list] = {}
    for node in ast.walk(function_def):
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        for target in targets:
            if isinstance(target, ast.Name):
                values_by_name.setdefault(target.id, []).append(value)
    return values_by_name


def _propagate_qualifying_names(values_by_name, qualifies, names: set[str]) -> set[str]:
    """Grow @p names by the bindings that only alias an already qualifying name.

    ``alias = element_type`` and ``b = a`` are the same kind of rebinding: the
    right-hand side is a name that already qualifies, so the left one does too. A
    fixed point keeps the outcome independent of assignment order.
    """
    grew = True
    while grew:
        grew = False
        for name, values in values_by_name.items():
            if name in names:
                continue
            if all(qualifies(value) or (isinstance(value, ast.Name) and value.id in names) for value in values):
                names.add(name)
                grew = True
    return names


def _is_vreg_type_descriptor(node) -> bool:
    """Whether @p node spells a vreg element type."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in {"vreg_type", "vreg"}
    )


def _vreg_type_descriptor_names(function_def) -> frozenset[str]:
    """Names bound to a vreg type descriptor in @p function_def.

    ``element_type = pto.vmi.vreg_type(4, pto.f32)`` followed by
    ``pto.alloc_buffer((3,), element_type)`` is the same allocation as the inline
    spelling, so the descriptor binding has to be followed.
    """
    values_by_name = _assigned_values_by_name(function_def)
    names = {
        name
        for name, values in values_by_name.items()
        if all(_is_vreg_type_descriptor(value) for value in values)
    }
    return frozenset(_propagate_qualifying_names(values_by_name, _is_vreg_type_descriptor, names))


def _is_vreg_array_alloc(node, descriptor_names=frozenset()) -> bool:
    """Whether @p node is a ``pto`` call that allocates a vreg array.

    The buffer form spells the element type with a vreg type descriptor
    (``pto.vmi.vreg_type(L, dtype)``, or the legacy ``pto.vmi.vreg(L, dtype)``),
    possibly through a local name; ``pto.alloc_vreg_array`` is the dedicated
    helper behind it.
    """
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
        return False
    if node.func.attr == "alloc_vreg_array":
        return True
    if node.func.attr != "alloc_buffer":
        return False
    dtype = node.args[1] if len(node.args) >= 2 else None
    for keyword in node.keywords:
        if keyword.arg == "dtype":
            dtype = keyword.value
    if _is_vreg_type_descriptor(dtype):
        return True
    return isinstance(dtype, ast.Name) and dtype.id in descriptor_names


def _vreg_array_handles(function_def) -> frozenset[str]:
    """Names that only ever hold a vreg array handle in @p function_def.

    A vreg array is function-local storage, so ``a[i]`` and ``a[i] = value``
    lower to ``pto.local_array_get`` / ``pto.local_array_set``: real buffer
    accesses with a side effect, not Python container slots. The subscript slot
    ledger exists for Python lists, whose writes have to become loop-carried
    values, and applying it to an array would demand a statically known index --
    exactly the runtime indexing the array exists for.

    A name qualifies only when *every* assignment to it is an array allocation or
    another qualifying name. ``b = a`` therefore keeps the exclusion, while
    ``b = a`` followed by ``b = [None] * Q`` does not: a rebound name falls back
    to the container slot rules instead of silently losing them. Reading an
    element into a name (``v = a[i]``) is never an alias -- that is a value
    snapshot, and the name holds a vector, not the array.
    """
    values_by_name = _assigned_values_by_name(function_def)
    descriptor_names = _vreg_type_descriptor_names(function_def)
    handles = {
        name
        for name, values in values_by_name.items()
        if all(_is_vreg_array_alloc(value, descriptor_names) for value in values)
    }

    def qualifies(value) -> bool:
        return _is_vreg_array_alloc(value, descriptor_names)

    return frozenset(_propagate_qualifying_names(values_by_name, qualifies, handles))


class _SlotInfoVisitor(ast.NodeVisitor):
    def __init__(self, static_env, static_iters=None, array_handles=frozenset()):
        self._static_env = static_env
        self._static_iters = dict(static_iters or {})
        self._array_handles = frozenset(array_handles)
        self.loads = set()
        self.stores = set()
        self.invalid_stores = []

    def visit_Subscript(self, node):
        if self._is_array_access(node):
            # A buffer access, not a container slot: the write is a side effect and
            # carries no loop value, so it never enters the slot ledger. The index
            # expression is still analysed -- ``array[slots[0]] = v`` reads a
            # Python container, and that read is a loop-carried dependency of the
            # subscript, not of the buffer.
            self.visit(node.slice)
            return
        if isinstance(node.ctx, ast.Load):
            self.loads.update(
                _resolve_subscript_slots(
                    node, self._static_env, self._static_iters, require_static=False
                )
            )
            return
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            slots = _resolve_subscript_slots(node, self._static_env, self._static_iters, require_static=True)
            if slots:
                self.stores.update(slots)
            else:
                self.invalid_stores.append(_unsupported_subscript_store_message(node))
            return
        self.generic_visit(node)

    def visit_AugAssign(self, node):
        if isinstance(node.target, ast.Subscript):
            if self._is_array_access(node.target):
                self.visit(node.value)
                return
            slots = _resolve_subscript_slots(node.target, self._static_env, self._static_iters, require_static=True)
            if slots:
                self.loads.update(slots)
                self.stores.update(slots)
            else:
                self.invalid_stores.append(_unsupported_subscript_store_message(node.target))
        else:
            self.visit(node.target)
        self.visit(node.value)

    def visit_For(self, node):
        if _is_pto_attr_call(node.iter, "static_range") and isinstance(node.target, ast.Name):
            self._visit_static_range_for(node)
            return
        self._visit_runtime_for(node)

    def visit_FunctionDef(self, node):
        return

    def visit_AsyncFunctionDef(self, node):
        return

    def visit_Lambda(self, node):
        return

    def visit_ClassDef(self, node):
        return

    def _visit_loop_body(self, stmts):
        for stmt in stmts:
            self.visit(stmt)
            for name in _scope_stores([stmt]):
                self._static_iters.pop(name, None)

    def _visit_static_range_for(self, node):
        saved_iters = dict(self._static_iters)
        target_name = node.target.id
        values = _try_eval_static_range(node.iter, self._static_env, saved_iters)
        assigned_in_body = _scope_stores(node.body)
        try:
            self._static_iters = _static_iters_for_range_body(
                saved_iters, target_name, values, ()
            )
            self._visit_loop_body(node.body)
            self._static_iters = _static_iters_after_range_body(
                saved_iters, target_name, values, assigned_in_body,
                has_break=_loop_control_flags(node.body)["break"],
            )
            self._static_iters = _static_iters_without_assignments(
                self._static_iters, _scope_stores(node.orelse)
            )
            self._visit_loop_body(node.orelse)
        finally:
            self._static_iters = saved_iters

    def _visit_runtime_for(self, node):
        saved_iters = dict(self._static_iters)
        target_name = node.target.id if isinstance(node.target, ast.Name) else None
        target_names = _simple_name_targets(node.target)
        assigned = _scope_stores(node.body) | target_names
        self.visit(node.iter)
        self.visit(node.target)
        try:
            self._static_iters = _static_iters_for_range_body(
                saved_iters, target_name, None, assigned
            )
            self._visit_loop_body(node.body)
            self._static_iters = _static_iters_after_range_body(
                saved_iters, target_name, None, assigned
            )
            self._static_iters = _static_iters_without_assignments(
                self._static_iters, _scope_stores(node.orelse)
            )
            self._visit_loop_body(node.orelse)
        finally:
            self._static_iters = saved_iters

    def _is_array_access(self, node) -> bool:
        return isinstance(node.value, ast.Name) and node.value.id in self._array_handles


def _slot_info(node, static_env, static_iters=None, array_handles=frozenset()) -> _SlotInfo:
    visitor = _SlotInfoVisitor(static_env, static_iters, array_handles)
    if isinstance(node, list):
        for item in node:
            visitor.visit(item)
    else:
        visitor.visit(node)
    return _SlotInfo(visitor.loads, visitor.stores, tuple(visitor.invalid_stores))


def _slot_live_before_block(
    stmts, live_after, static_env, static_iters=None, array_handles=frozenset()
) -> set[_SubscriptSlot]:
    live = set(live_after)
    for stmt in reversed(stmts):
        live = _slot_live_before_stmt(stmt, live, static_env, static_iters or {}, array_handles)
    return live


def _slot_live_before_with_stmt(stmt, live_after, static_env, static_iters, array_handles):
    live = _slot_live_before_block(
        stmt.body, live_after, static_env, static_iters, array_handles
    )
    # Python evaluates with-items from left to right and binds each
    # optional_vars immediately.  Reverse the sequence for liveness so a
    # context expression can use a binding produced by an earlier item
    # without incorrectly turning that use into a live-in.
    for item in reversed(stmt.items):
        if item.optional_vars is not None:
            live = _kill_slots_for_with_target(
                live, item.optional_vars, static_env, static_iters
            )
        live |= _slot_info(
            item.context_expr, static_env, static_iters, array_handles
        ).loads
    return live


def _slot_live_before_if_stmt(stmt, live_after, static_env, static_iters, array_handles):
    test_info = _slot_info(stmt.test, static_env, static_iters, array_handles)
    branch = _resolve_const_expr_if_branch(stmt, static_env, static_iters)
    if branch is not None:
        branch_live = _slot_live_before_block(
            branch, live_after, static_env, static_iters, array_handles
        )
        return set(test_info.loads) | branch_live
    body_live = _slot_live_before_block(
        stmt.body, live_after, static_env, static_iters, array_handles
    )
    else_live = _slot_live_before_block(
        stmt.orelse, live_after, static_env, static_iters, array_handles
    )
    return set(test_info.loads) | body_live | else_live


def _slot_live_before_static_range_loop(
    stmt, live_after, static_env, static_iters, array_handles
):
    if not (
        _is_pto_attr_call(stmt.iter, "static_range")
        and isinstance(stmt.target, ast.Name)
    ):
        return None
    values = _try_eval_static_range(stmt.iter, static_env, static_iters)
    if values is None:
        return None
    target_name = stmt.target.id
    assigned_in_body = _scope_stores(stmt.body)
    body_iters = _static_iters_for_range_body(
        static_iters, target_name, values, assigned_in_body
    )
    else_iters = _static_iters_after_range_body(
        static_iters, target_name, values, assigned_in_body,
        has_break=_loop_control_flags(stmt.body)["break"],
    )
    else_iters = _static_iters_without_assignments(
        else_iters, _scope_stores(stmt.orelse)
    )
    body_live = _slot_live_before_block(
        stmt.body, live_after, static_env, body_iters, array_handles
    )
    else_live = _slot_live_before_block(
        stmt.orelse, live_after, static_env, else_iters, array_handles
    )
    return body_live | else_live


def _slot_live_before_runtime_loop(
    stmt, live_after, static_env, static_iters, array_handles
):
    target_name = stmt.target.id if isinstance(stmt.target, ast.Name) else None
    target_names = _simple_name_targets(stmt.target)
    loop_assigned = _scope_stores(stmt.body) | target_names
    body_iters = _static_iters_for_range_body(
        static_iters, target_name, None, loop_assigned
    )
    else_iters = _static_iters_after_range_body(
        static_iters, target_name, None, loop_assigned
    )
    else_iters = _static_iters_without_assignments(
        else_iters, _scope_stores(stmt.orelse)
    )
    iter_info = _slot_info(stmt.iter, static_env, static_iters, array_handles)
    body_info = _slot_info(stmt.body, static_env, body_iters, array_handles)
    orelse_info = _slot_info(stmt.orelse, static_env, else_iters, array_handles)
    assigned = body_info.stores | orelse_info.stores
    body_live = _slot_live_before_block(
        stmt.body, set(), static_env, body_iters, array_handles
    )
    else_live = _slot_live_before_block(
        stmt.orelse, set(), static_env, else_iters, array_handles
    )
    return (
        (set(live_after) - assigned)
        | set(iter_info.loads)
        | body_live
        | else_live
    )


def _slot_live_before_stmt(stmt, live_after, static_env, static_iters, array_handles=frozenset()):
    if isinstance(stmt, (ast.With, ast.AsyncWith)):
        return _slot_live_before_with_stmt(
            stmt, live_after, static_env, static_iters, array_handles
        )
    if isinstance(stmt, ast.If):
        return _slot_live_before_if_stmt(
            stmt, live_after, static_env, static_iters, array_handles
        )
    if isinstance(stmt, ast.For):
        static_live = _slot_live_before_static_range_loop(
            stmt, live_after, static_env, static_iters, array_handles
        )
        if static_live is not None:
            return static_live
        return _slot_live_before_runtime_loop(
            stmt, live_after, static_env, static_iters, array_handles
        )
    info = _slot_info(stmt, static_env, static_iters, array_handles)
    live = _kill_slots_for_assigned_bases(live_after, stmt)
    return (set(live) - info.stores) | info.loads


def _read_before_assignment_slots(
    stmts, static_env, static_iters=None, live_after=None, array_handles=frozenset()
) -> set[_SubscriptSlot]:
    return _slot_live_before_block(stmts, set(live_after or ()), static_env, static_iters, array_handles)


def _kill_slots_for_assigned_bases(slots, stmt) -> set[_SubscriptSlot]:
    assigned_bases = _assigned_name_targets(stmt)
    if not assigned_bases:
        return set(slots)
    return {
        slot
        for slot in slots
        if slot.base not in assigned_bases
    }


def _kill_slots_for_with_target(
    slots, target, static_env, static_iters
) -> set[_SubscriptSlot]:
    target_info = _slot_info(target, static_env, static_iters)
    bound_bases = _simple_name_targets(target)
    dynamic_subscript_bases = set()
    for subscript in _target_subscripts(target):
        if not _resolve_subscript_slots(
            subscript, static_env, static_iters, require_static=True
        ) and isinstance(subscript.value, ast.Name):
            dynamic_subscript_bases.add(subscript.value.id)
    killed_bases = bound_bases | dynamic_subscript_bases
    return {
        slot
        for slot in slots
        if slot.base not in killed_bases and slot not in target_info.stores
    }


def _target_subscripts(target):
    if isinstance(target, ast.Subscript):
        yield target
        return
    if isinstance(target, (ast.Tuple, ast.List)):
        for element in target.elts:
            yield from _target_subscripts(element)
        return
    if isinstance(target, ast.Starred):
        yield from _target_subscripts(target.value)


def _assigned_name_targets(stmt) -> set[str]:
    if isinstance(stmt, ast.Assign):
        names = set()
        for target in stmt.targets:
            names.update(_simple_name_targets(target))
        return names
    if isinstance(stmt, ast.AnnAssign):
        return _simple_name_targets(stmt.target)
    if isinstance(stmt, (ast.For, ast.AsyncFor)):
        return _simple_name_targets(stmt.target)
    if isinstance(stmt, (ast.With, ast.AsyncWith)):
        names = set()
        for item in stmt.items:
            if item.optional_vars is not None:
                names.update(_simple_name_targets(item.optional_vars))
        return names
    return set()


def _simple_name_targets(target) -> set[str]:
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        names = set()
        for elt in target.elts:
            names.update(_simple_name_targets(elt))
        return names
    return set()


def _definite_stores(stmt) -> set[str]:
    """Names definitely (unconditionally) bound by one statement.

    Conservative on purpose: names assigned inside conditionals or loop bodies
    are not treated as definite, so implicit loop carries are only inferred for
    names that are provably bound before the loop statement.
    """
    if isinstance(stmt, ast.Assign):
        names = set()
        for target in stmt.targets:
            names.update(_simple_name_targets(target))
        return names
    if isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
        return _simple_name_targets(stmt.target)
    return set()


def _deleted_names(node) -> set[str]:
    """Names whose local bindings may be deleted while executing node."""
    deleted = set()

    class Visitor(ast.NodeVisitor):
        def visit_Delete(self, delete):
            for target in delete.targets:
                deleted.update(_simple_name_targets(target))

        def visit_FunctionDef(self, function):
            return

        def visit_AsyncFunctionDef(self, function):
            return

        def visit_Lambda(self, function):
            return

        def visit_ClassDef(self, class_def):
            return

    visitor = Visitor()
    if isinstance(node, list):
        for item in node:
            visitor.visit(item)
    else:
        visitor.visit(node)
    return deleted


_STATIC_EVAL_STEP_LIMIT = 64
_STATIC_PRIMITIVE_VALUES = (bool, int, float, str, bytes, type(None))


class _StaticEvalEnv(dict):
    """Static environment carrying names that local Python bindings shadow."""

    def __init__(self, values=(), *, hidden_names=()):
        super().__init__(values)
        self.hidden_names = frozenset(hidden_names)

    def static_values_for(self, name, static_iters=None):
        """Possible static values for *name*, respecting loop bindings/scope."""
        if static_iters is not None and name in static_iters:
            return tuple(static_iters[name])
        if name in self.hidden_names:
            return None
        if name in self:
            return (self[name],)
        return None


def _static_name_values(name, static_env, static_iters):
    """Resolve one name through static loop bindings and the lexical env."""
    if isinstance(static_env, _StaticEvalEnv):
        return static_env.static_values_for(name, static_iters)
    if static_iters is not None and name in static_iters:
        return tuple(static_iters[name])
    if static_env is not None and name in static_env:
        return (static_env[name],)
    return None


def _scope_stores(stmts):
    """Names bound/deleted directly in *stmts* (nested function bodies excluded)."""
    visitor = _ScopeBindingVisitor()
    for stmt in stmts:
        visitor.visit(stmt)
    return visitor.stores


def _static_iters_for_range_body(static_iters, target_name, target_values, assigned_names):
    """Static iteration values inside a static_range body.

    A rebound iteration variable has no stable static value for the rest of the
    traced body, so invalidate it (and any other rebound outer static name)
    conservatively instead of using a stale compile-time value.
    """
    out = dict(static_iters or {})
    if target_name is not None:
        out.pop(target_name, None)
        if target_values is not None:
            out[target_name] = tuple(target_values)
    for name in assigned_names:
        out.pop(name, None)
    return out


def _static_iters_without_assignments(static_iters, assigned_names):
    out = dict(static_iters or {})
    for name in assigned_names:
        out.pop(name, None)
    return out


def _static_iters_after_range_body(
    static_iters, target_name, values, assigned_names, *, has_break=False
):
    """Static iteration values after a static_range/else boundary."""
    out = dict(static_iters or {})
    if values == ():
        # Zero iterations do not execute the body or bind the target.
        return out
    if target_name is not None:
        out.pop(target_name, None)
        has_last_value = values is not None and bool(values)
        if has_last_value:
            has_last_value = not has_break and target_name not in assigned_names
        if has_last_value:
            out[target_name] = (values[-1],)
    for name in assigned_names:
        out.pop(name, None)
    return out


def _static_eval_hidden_names(function_def, static_binding_keys=()):
    """Names whose static_env values are stale/different inside this function."""
    visitor = _ScopeBindingVisitor()
    for stmt in function_def.body:
        visitor.visit(stmt)
    arg_names = _argument_names(function_def.args)
    static_keys = set(static_binding_keys or ())
    return frozenset(visitor.stores | (arg_names - static_keys))


def _static_value_set(values):
    if not isinstance(values, (tuple, list, set, frozenset)):
        values = (values,)
    result = set()
    for value in values:
        if type(value) not in _STATIC_PRIMITIVE_VALUES:
            return None
        result.add(value)
        if len(result) > _STATIC_EVAL_STEP_LIMIT:
            return None
    return frozenset(result)


_STATIC_EVAL_UNKNOWN = object()


def _try_static_operation(operation, *operands):
    try:
        return operation(*operands)
    except (TypeError, ValueError, ArithmeticError):
        return _STATIC_EVAL_UNKNOWN


def _static_in(left, right):
    return left in right


def _static_not_in(left, right):
    return left not in right


_STATIC_UNARY_OPS = {
    ast.Not: operator.not_,
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Invert: operator.invert,
}
_STATIC_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
}
_STATIC_COMPARE_OPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
    ast.In: _static_in,
    ast.NotIn: _static_not_in,
}


def _eval_static_call_node(node, static_env, static_iters):
    if not _is_pto_attr_call(node, "const_expr"):
        return None
    if len(node.args) != 1 or node.keywords:
        return None
    values = _eval_static_python_values(node.args[0], static_env, static_iters)
    if values is None:
        return None
    return _static_value_set({bool(value) for value in values})


def _eval_static_unary_node(node, static_env, static_iters):
    values = _eval_static_python_values(node.operand, static_env, static_iters)
    operation = _STATIC_UNARY_OPS.get(type(node.op))
    if values is None or operation is None:
        return None
    result = []
    for value in values:
        converted = _try_static_operation(operation, value)
        if converted is _STATIC_EVAL_UNKNOWN:
            return None
        result.append(converted)
    return _static_value_set(result)


def _eval_static_binop_node(node, static_env, static_iters):
    left_values = _eval_static_python_values(node.left, static_env, static_iters)
    right_values = _eval_static_python_values(node.right, static_env, static_iters)
    operation = _STATIC_BINARY_OPS.get(type(node.op))
    if left_values is None or right_values is None or operation is None:
        return None
    if len(left_values) * len(right_values) > _STATIC_EVAL_STEP_LIMIT:
        return None
    result = []
    for left, right in itertools.product(left_values, right_values):
        converted = _try_static_operation(operation, left, right)
        if converted is _STATIC_EVAL_UNKNOWN:
            return None
        result.append(converted)
    return _static_value_set(result)


def _eval_static_boolop_node(node, static_env, static_iters):
    if isinstance(node.op, ast.And):
        is_and = True
    elif isinstance(node.op, ast.Or):
        is_and = False
    else:
        return None
    results = set()
    active = frozenset((True,))
    for value_node in node.values:
        if not active:
            break
        values = _eval_static_python_values(value_node, static_env, static_iters)
        if values is None:
            return None
        true_values = {value for value in values if bool(value)}
        false_values = {value for value in values if not bool(value)}
        if is_and:
            results.update(false_values)
            active = frozenset(true_values)
        else:
            results.update(true_values)
            active = frozenset(false_values)
    else:
        results.update(active)
    return _static_value_set(results)


def _eval_static_compare_step(current, comparison_op, comparators, outcomes):
    operation = _STATIC_COMPARE_OPS.get(type(comparison_op))
    if operation is None:
        return None
    next_values = set()
    for current_left, right in itertools.product(current, comparators):
        passed = _try_static_operation(operation, current_left, right)
        if passed is _STATIC_EVAL_UNKNOWN:
            return None
        if passed:
            next_values.add(right)
        else:
            outcomes.add(False)
    if len(next_values) > _STATIC_EVAL_STEP_LIMIT:
        return None
    return next_values


def _eval_static_compare_node(node, static_env, static_iters):
    left_values = _eval_static_python_values(node.left, static_env, static_iters)
    if left_values is None:
        return None
    right_values = []
    for comparator in node.comparators:
        values = _eval_static_python_values(comparator, static_env, static_iters)
        if values is None:
            return None
        right_values.append(values)
    widest = max((len(values) for values in right_values), default=1)
    if len(left_values) * widest > _STATIC_EVAL_STEP_LIMIT:
        return None
    current = set(left_values)
    outcomes = set()
    for operator, comparators in zip(node.ops, right_values):
        current = _eval_static_compare_step(current, operator, comparators, outcomes)
        if current is None:
            return None
        if not current:
            outcomes.add(False)
            break
    if current:
        outcomes.add(True)
    if not outcomes:
        outcomes.add(False)
    return _static_value_set(outcomes)


def _eval_static_python_values(node, static_env=None, static_iters=None):
    """Return the frozenset of possible primitive values, or None if unknown.

    The evaluator is deliberately pure and restricted to primitive values so
    static decisions cannot execute overloaded operators or other user code.
    ``and``/``or`` preserve Python short-circuiting over possible static values.
    """
    if isinstance(node, ast.Constant):
        return _static_value_set((node.value,))
    if isinstance(node, ast.Name):
        values = _static_name_values(node.id, static_env, static_iters)
        if values is None:
            return None
        return _static_value_set(values)
    if isinstance(node, ast.Call):
        return _eval_static_call_node(node, static_env, static_iters)
    if isinstance(node, ast.UnaryOp):
        return _eval_static_unary_node(node, static_env, static_iters)
    if isinstance(node, ast.BinOp):
        return _eval_static_binop_node(node, static_env, static_iters)
    if isinstance(node, ast.BoolOp):
        return _eval_static_boolop_node(node, static_env, static_iters)
    if isinstance(node, ast.Compare):
        return _eval_static_compare_node(node, static_env, static_iters)
    return None


def _resolve_const_expr_if_branch(stmt, static_env, static_iters):
    """Return the selected branch list of a resolvable const_expr if, else None."""
    if not isinstance(stmt, ast.If):
        return None
    if not _is_pto_attr_call(stmt.test, "const_expr"):
        return None
    values = _eval_static_python_values(stmt.test, static_env, static_iters)
    if not values:
        return None
    outcomes = {bool(value) for value in values}
    if outcomes == {True}:
        return stmt.body
    if outcomes == {False}:
        return stmt.orelse
    return None


def _definite_out_stmt(stmt, bound_in, static_env=None, static_iters=None) -> set[str]:
    """Definite-assignment dataflow through one statement (not a block)."""
    if isinstance(stmt, ast.Assign) or (isinstance(stmt, ast.AnnAssign) and stmt.value is not None):
        return set(bound_in) | _definite_stores(stmt)
    if isinstance(stmt, ast.Delete):
        out = set(bound_in)
        for target in stmt.targets:
            out -= _simple_name_targets(target)
        return out
    if isinstance(stmt, ast.If):
        branch = _resolve_const_expr_if_branch(stmt, static_env, static_iters)
        if branch is not None:
            return _definite_out_block(branch, bound_in, static_env, static_iters)
        return _definite_out_block(stmt.body, bound_in, static_env, static_iters) & _definite_out_block(
            stmt.orelse, bound_in, static_env, static_iters
        )
    if isinstance(stmt, ast.With):
        out = set(bound_in)
        for item in stmt.items:
            if item.optional_vars is not None:
                out |= _simple_name_targets(item.optional_vars)
        return _definite_out_block(stmt.body, out, static_env, static_iters)
    if isinstance(stmt, ast.For):
        return _definite_out_for(stmt, bound_in, static_env, static_iters)
    # Everything else does not definitely bind names: loop bodies may not run
    # and the loop variable is unbound for empty ranges.
    return set(bound_in)


def _definite_out_for(stmt, bound_in, static_env=None, static_iters=None) -> set[str]:
    """Definite-assignment flow for ``for`` statements.

    Runtime loop bodies or targets are not definite because the loop may not
    run. A known static_range, however, executes at trace time, so its body and
    normal-completion else clause update bindings exactly like a Python
    for-loop.
    """
    if not _is_pto_attr_call(stmt.iter, "static_range"):
        return set(bound_in)
    values = _try_eval_static_range(
                stmt.iter,
                static_env if static_env is not None else {},
                static_iters or {},
            )
    if values is None:
        return set(bound_in)
    out = set(bound_in)
    if not values:
        else_iters = _static_iters_without_assignments(
            static_iters, _scope_stores(stmt.orelse)
        )
        return _definite_out_block(stmt.orelse, out, static_env, else_iters)

    target_names = _simple_name_targets(stmt.target)
    target_name = stmt.target.id if isinstance(stmt.target, ast.Name) else None
    assigned_in_body = _scope_stores(stmt.body)
    control = _loop_control_flags(stmt.body)
    if control["break"] or control["continue"]:
        # Do not credit body assignments that a transfer may skip.
        # The target is rebound before every entered iteration, but
        # a body deletion can still leave it (or another incoming
        # name) unbound on the final/breaking path.
        out |= target_names
        out -= _deleted_names(stmt.body)
        if control["break"]:
            # The else clause is optional when a break is possible:
            # keep no additions from it, and remove bindings it may
            # delete on the normal-completion path.
            return out - _deleted_names(stmt.orelse)
        else_iters = _static_iters_after_range_body(
            static_iters, target_name, values, assigned_in_body, has_break=False
        )
        else_iters = _static_iters_without_assignments(
            else_iters, _scope_stores(stmt.orelse)
        )
        return _definite_out_block(stmt.orelse, out, static_env, else_iters)

    for value in values:
        iteration_static_iters = _static_iters_for_range_body(
            static_iters, target_name, (value,), assigned_in_body
        )
        out |= target_names
        out = _definite_out_block(stmt.body, out, static_env, iteration_static_iters)
    else_iters = _static_iters_after_range_body(
        static_iters, target_name, values, assigned_in_body, has_break=False
    )
    else_iters = _static_iters_without_assignments(
        else_iters, _scope_stores(stmt.orelse)
    )
    return _definite_out_block(stmt.orelse, out, static_env, else_iters)


def _definite_out_block(stmts, bound_in, static_env=None, static_iters=None) -> set[str]:
    out = set(bound_in)
    for stmt in stmts:
        out = _definite_out_stmt(stmt, out, static_env, static_iters)
    return out


def _maybe_out_delete(stmt, bound_in):
    out = set(bound_in)
    for target in stmt.targets:
        out -= _simple_name_targets(target)
    return out


def _maybe_out_if(stmt, bound_in, static_env, static_iters):
    branch = _resolve_const_expr_if_branch(stmt, static_env, static_iters)
    if branch is not None:
        return _maybe_out_block(branch, bound_in, static_env, static_iters)
    body_out = _maybe_out_block(stmt.body, bound_in, static_env, static_iters)
    else_out = _maybe_out_block(stmt.orelse, bound_in, static_env, static_iters)
    return body_out | else_out


def _maybe_out_with(stmt, bound_in, static_env, static_iters):
    out = set(bound_in)
    for item in stmt.items:
        if item.optional_vars is not None:
            out |= _simple_name_targets(item.optional_vars)
    return _maybe_out_block(stmt.body, out, static_env, static_iters)


def _maybe_out_static_range(
    stmt, bound_in, static_env, static_iters,
    target_name, target_names, assigned_in_body, values,
):
    out = set(bound_in)
    if not values:
        else_iters = _static_iters_without_assignments(
            static_iters, _scope_stores(stmt.orelse)
        )
        return _maybe_out_block(stmt.orelse, out, static_env, else_iters)
    for value in values:
        iteration_static_iters = _static_iters_for_range_body(
            static_iters, target_name, (value,), assigned_in_body
        )
        out |= target_names
        out = _maybe_out_block(stmt.body, out, static_env, iteration_static_iters)
    else_iters = _static_iters_after_range_body(
        static_iters, target_name, values, assigned_in_body, has_break=False
    )
    else_iters = _static_iters_without_assignments(
        else_iters, _scope_stores(stmt.orelse)
    )
    return _maybe_out_block(stmt.orelse, out, static_env, else_iters)


def _maybe_out_for(stmt, bound_in, static_env, static_iters):
    target_names = _simple_name_targets(stmt.target)
    target_name = stmt.target.id if isinstance(stmt.target, ast.Name) else None
    assigned_in_body = _scope_stores(stmt.body)
    values = None
    if _is_pto_attr_call(stmt.iter, "static_range"):
        env = static_env if static_env is not None else {}
        values = _try_eval_static_range(stmt.iter, env, static_iters or {})
    if values is not None:
        return _maybe_out_static_range(
            stmt, bound_in, static_env, static_iters,
            target_name, target_names, assigned_in_body, values,
        )
    body_in = set(bound_in) | target_names
    body_iters = _static_iters_for_range_body(
        static_iters, target_name, None, assigned_in_body
    )
    else_iters = _static_iters_after_range_body(
        static_iters, target_name, None, assigned_in_body, has_break=False
    )
    else_iters = _static_iters_without_assignments(
        else_iters, _scope_stores(stmt.orelse)
    )
    body_out = _maybe_out_block(stmt.body, body_in, static_env, body_iters)
    else_out = _maybe_out_block(stmt.orelse, bound_in, static_env, else_iters)
    return set(bound_in) | body_out | else_out


def _maybe_out_while(stmt, bound_in, static_env, static_iters):
    out = set(bound_in)
    out |= _maybe_out_block(stmt.body, bound_in, static_env, static_iters)
    out |= _maybe_out_block(stmt.orelse, bound_in, static_env, static_iters)
    out |= _name_info(stmt.test).stores
    return out


def _maybe_out_stmt(stmt, bound_in, static_env=None, static_iters=None) -> set[str]:
    """Names that may be bound after attempting @p stmt (conservative upper bound).

    ``_definite_out_stmt`` tracks must-bound names.  This companion tracks names
    that might be bound on any statically possible path, so diagnostics can
    distinguish definitely-unbound values from values whose binding depends on
    trace-time Python state.
    """
    if isinstance(stmt, ast.AnnAssign) and stmt.value is None:
        return set(bound_in)
    if isinstance(stmt, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
        return set(bound_in) | _name_info(stmt).stores
    if isinstance(stmt, ast.Delete):
        return _maybe_out_delete(stmt, bound_in)
    if isinstance(stmt, ast.If):
        return _maybe_out_if(stmt, bound_in, static_env, static_iters)
    if isinstance(stmt, ast.With):
        return _maybe_out_with(stmt, bound_in, static_env, static_iters)
    if isinstance(stmt, ast.For):
        return _maybe_out_for(stmt, bound_in, static_env, static_iters)
    if isinstance(stmt, ast.While):
        return _maybe_out_while(stmt, bound_in, static_env, static_iters)
    return set(bound_in) | _name_info(stmt).stores


def _maybe_out_block(stmts, bound_in, static_env=None, static_iters=None) -> set[str]:
    out = set(bound_in)
    for stmt in stmts:
        out = _maybe_out_stmt(stmt, out, static_env, static_iters)
    return out


def _resolve_subscript_slots(node, static_env, static_iters, *, require_static) -> set[_SubscriptSlot]:
    if not isinstance(node.value, ast.Name):
        return set()
    index_values = _static_index_values(node.slice, static_env, static_iters)
    if index_values is None:
        return set()
    return {
        _SubscriptSlot(node.value.id, index)
        for index in index_values
    }


def _static_index_values(node, static_env, static_iters):
    try:
        return _eval_static_int_values(node, static_env, static_iters)
    except PTODSLAstRewriteError:
        return None


def _unsupported_subscript_store_message(node) -> str:
    try:
        text = ast.unparse(node)
    except Exception:
        text = "<subscript>"
    return (
        "ast_rewrite=True only supports static subscript carry stores of the form "
        f"simple_name[static_int_or_static_range_iv]; got {text!r}"
    )


def _try_eval_static_range(call, static_env, static_iters=None):
    if not _is_pto_attr_call(call, "static_range") or call.keywords:
        return None
    try:
        values = [_eval_static_int(arg, static_env, static_iters) for arg in call.args]
    except PTODSLAstRewriteError:
        return None
    if len(values) == 1:
        return tuple(range(values[0]))
    if len(values) == 2:
        return tuple(range(values[0], values[1]))
    if len(values) == 3:
        return tuple(range(values[0], values[1], values[2]))
    return None


def _eval_static_int(node, static_env, static_iters=None) -> int:
    values = _eval_static_int_values(node, static_env, static_iters or {})
    if len(values) != 1:
        raise PTODSLAstRewriteError("static integer expression must resolve to one value")
    return values[0]


def _eval_static_int_values(node, static_env, static_iters) -> tuple[int, ...]:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return (node.value,)
    if isinstance(node, ast.Name):
        values = _static_name_values(node.id, static_env, static_iters)
        if values is not None and all(
            isinstance(value, int) and not isinstance(value, bool)
            for value in values
        ):
            return tuple(values)
        raise PTODSLAstRewriteError("static value is not an integer")
    if isinstance(node, ast.UnaryOp):
        return _eval_static_unary_values(node, static_env, static_iters)
    if isinstance(node, ast.BinOp):
        return _eval_static_binop_values(node, static_env, static_iters)
    raise PTODSLAstRewriteError("unsupported static integer expression")


def _eval_static_unary_values(node, static_env, static_iters) -> tuple[int, ...]:
    """Evaluate a unary static integer expression to all its possible values."""
    if isinstance(node.op, ast.UAdd):
        return tuple(+value for value in _eval_static_int_values(node.operand, static_env, static_iters))
    if isinstance(node.op, ast.USub):
        return tuple(-value for value in _eval_static_int_values(node.operand, static_env, static_iters))
    raise PTODSLAstRewriteError("unsupported static integer expression")


def _eval_static_binop_values(node, static_env, static_iters) -> tuple[int, ...]:
    """Evaluate a binary static integer expression over its value cross-product."""
    lhs_values = _eval_static_int_values(node.left, static_env, static_iters)
    rhs_values = _eval_static_int_values(node.right, static_env, static_iters)
    values = []
    seen = set()
    for lhs in lhs_values:
        for rhs in rhs_values:
            value = _eval_static_binop_scalar(node.op, lhs, rhs)
            if value not in seen:
                seen.add(value)
                values.append(value)
    return tuple(values)


def _eval_static_binop_scalar(op, lhs, rhs) -> int:
    """Apply one static integer binary operator to two scalar values."""
    if isinstance(op, ast.Add):
        return lhs + rhs
    if isinstance(op, ast.Sub):
        return lhs - rhs
    if isinstance(op, ast.Mult):
        return lhs * rhs
    if isinstance(op, ast.FloorDiv):
        return lhs // rhs
    if isinstance(op, ast.Mod):
        return lhs % rhs
    raise PTODSLAstRewriteError("unsupported static integer expression")


class _ScopeBindingVisitor(ast.NodeVisitor):
    def __init__(self):
        self.stores = set()
        self.globals = set()
        self.nonlocals = set()

    def visit_Name(self, node):
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.stores.add(node.id)

    def visit_FunctionDef(self, node):
        self.stores.add(node.name)

    def visit_AsyncFunctionDef(self, node):
        self.visit_FunctionDef(node)

    def visit_Lambda(self, node):
        return

    def visit_ClassDef(self, node):
        self.stores.add(node.name)

    def visit_ListComp(self, node):
        self._visit_comprehension(node.generators, (node.elt,))

    def visit_SetComp(self, node):
        self._visit_comprehension(node.generators, (node.elt,))

    def visit_GeneratorExp(self, node):
        self._visit_comprehension(node.generators, (node.elt,))

    def visit_DictComp(self, node):
        self._visit_comprehension(node.generators, (node.key, node.value))

    def visit_Global(self, node):
        self.globals.update(node.names)

    def visit_Nonlocal(self, node):
        self.nonlocals.update(node.names)

    def visit_Import(self, node):
        for alias in node.names:
            self.stores.add(alias.asname or alias.name.split(".", 1)[0])

    def visit_ImportFrom(self, node):
        for alias in node.names:
            if alias.name == "*":
                continue
            self.stores.add(alias.asname or alias.name)

    def _visit_comprehension(self, generators, result_nodes):
        for generator in generators:
            self.visit(generator.iter)
            for if_node in generator.ifs:
                self.visit(if_node)
        for result_node in result_nodes:
            self.visit(result_node)


def _argument_names(args) -> set[str]:
    names = {arg.arg for arg in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs)}
    if args.vararg is not None:
        names.add(args.vararg.arg)
    if args.kwarg is not None:
        names.add(args.kwarg.arg)
    return names


def _local_bindings(stmts) -> tuple[set[str], set[str]]:
    visitor = _ScopeBindingVisitor()
    for stmt in stmts:
        visitor.visit(stmt)
    local_stores = visitor.stores - visitor.globals - visitor.nonlocals
    return local_stores, visitor.globals


def _function_free_vars(node) -> set[str]:
    local_stores, globals_declared = _local_bindings(node.body)
    bound = _argument_names(node.args) | local_stores
    body_info = _name_info(node.body)
    return body_info.loads - bound - globals_declared


def _lambda_free_vars(node) -> set[str]:
    bound = _argument_names(node.args)
    body_info = _name_info(node.body)
    return body_info.loads - bound


def _class_body_free_vars(node) -> set[str]:
    local_stores, globals_declared = _local_bindings(node.body)
    body_info = _name_info(node.body)
    return body_info.loads - local_stores - globals_declared


def _target_stores(node) -> set[str]:
    return _name_info(node).stores


def _live_before_block(stmts, live_after, static_env=None, static_iters=None) -> set[str]:
    live = set(live_after)
    for stmt in reversed(stmts):
        live = _live_before_stmt(stmt, live, static_env, static_iters)
    return live


def _live_before_while(stmt, live_after, static_env=None, static_iters=None) -> set[str]:
    """Compute the while-entry live set without carrying local temporaries."""
    test_loads = set(_name_info(stmt.test).loads)
    else_live = _live_before_block(stmt.orelse, live_after, static_env, static_iters)
    loop_live = set(live_after) | test_loads | else_live
    next_live = loop_live | _live_before_block(stmt.body, loop_live, static_env, static_iters)
    while next_live != loop_live:
        loop_live = next_live
        next_live = loop_live | _live_before_block(stmt.body, loop_live, static_env, static_iters)
    return next_live


def _live_before_loop_fixed_point(
    stmt, live_after, static_env, body_iters, iter_loads, else_live, target_stores
):
    loop_live = set(live_after) | iter_loads | else_live
    next_live = loop_live | (
        _live_before_block(stmt.body, loop_live, static_env, body_iters) - target_stores
    )
    while next_live != loop_live:
        loop_live = next_live
        next_live = loop_live | (
            _live_before_block(stmt.body, loop_live, static_env, body_iters) - target_stores
        )
    return next_live


def _live_before_static_range_for(stmt, live_after, static_env, static_iters) -> set[str]:
    """Compute loop-entry liveness for a trace-time ``static_range`` loop.

    A statically known trip count is reversed in execution order with the
    target bound to each iteration value, so a body that definitely overwrites
    a name does not keep the pre-loop value live.  An empty range keeps only
    the else-clause requirement; unknown trip counts and control transfers use
    the conservative runtime-loop fixed point, which includes the zero-trip
    path.
    """
    iter_loads = set(_name_info(stmt.iter).loads)
    target_stores = _target_stores(stmt.target)
    target_name = stmt.target.id if isinstance(stmt.target, ast.Name) else None
    env = static_env if static_env is not None else {}
    iters = dict(static_iters or {})
    values = _try_eval_static_range(stmt.iter, env, iters)
    assigned_in_body = _scope_stores(stmt.body)
    control = _loop_control_flags(stmt.body)
    else_iters = _static_iters_after_range_body(
        iters, target_name, values, assigned_in_body, has_break=control["break"]
    )
    else_iters = _static_iters_without_assignments(
        else_iters, _scope_stores(stmt.orelse)
    )
    else_live = _live_before_block(stmt.orelse, live_after, env, else_iters)
    if values is not None and not values:
        return else_live | iter_loads
    has_control_transfer = (
        control["break"]
        or control["continue"]
        or _loop_has_return(stmt.body)
    )
    if values is None or has_control_transfer:
        body_iters = _static_iters_for_range_body(
            iters, target_name, None, assigned_in_body
        )
        return _live_before_loop_fixed_point(
            stmt, live_after, env, body_iters, iter_loads, else_live, target_stores
        )
    live = set(else_live)
    depends_on_target = (
        target_name is not None
        and target_name not in assigned_in_body
        and target_name in _name_info(stmt.body).loads
    )
    for value in reversed(values):
        iteration_iters = _static_iters_for_range_body(
            iters, target_name, (value,), assigned_in_body
        )
        next_live = _live_before_block(stmt.body, live, env, iteration_iters) - target_stores
        converged = not depends_on_target and next_live == live
        live = next_live
        if converged:
            break
    return live | iter_loads


def _live_before_stmt(stmt, live_after, static_env=None, static_iters=None) -> set[str]:
    if isinstance(stmt, (ast.With, ast.AsyncWith)):
        context_loads = set()
        bound = set()
        for item in stmt.items:
            context_loads |= _name_info(item.context_expr).loads
            if item.optional_vars is not None:
                bound |= _target_stores(item.optional_vars)
        return context_loads | (
            _live_before_block(stmt.body, live_after, static_env, static_iters) - bound
        )
    if isinstance(stmt, ast.If):
        test_info = _name_info(stmt.test)
        branch = _resolve_const_expr_if_branch(stmt, static_env, static_iters)
        if branch is not None:
            return set(test_info.loads) | _live_before_block(
                branch, live_after, static_env, static_iters
            )
        return (
            set(test_info.loads)
            | _live_before_block(stmt.body, live_after, static_env, static_iters)
            | _live_before_block(stmt.orelse, live_after, static_env, static_iters)
        )
    if isinstance(stmt, ast.For):
        iter_info = _name_info(stmt.iter)
        target_stores = _target_stores(stmt.target)
        if _is_pto_attr_call(stmt.iter, "static_range"):
            return _live_before_static_range_for(stmt, live_after, static_env, static_iters)
        # A runtime range-for may execute zero times, so a value that is live
        # after the loop is still needed at loop entry: the loop's iter_args
        # carry it back unchanged on the zero-iteration path and expose the
        # final body assignment otherwise.  Values needed by the else clause
        # likewise flow back into the body.  Solve the body fixed point like
        # _live_before_while so nested stores cannot hide an earlier read.  The
        # induction target is re-bound at every iteration entry and therefore
        # never needs a pre-loop value just because the body reads it.
        target_name = stmt.target.id if isinstance(stmt.target, ast.Name) else None
        loop_assigned = _scope_stores(stmt.body) | _simple_name_targets(stmt.target)
        body_iters = _static_iters_for_range_body(
            static_iters, target_name, None, loop_assigned
        )
        else_iters = _static_iters_after_range_body(
            static_iters, target_name, None, loop_assigned
        )
        else_iters = _static_iters_without_assignments(
            else_iters, _scope_stores(stmt.orelse)
        )
        else_live = _live_before_block(stmt.orelse, live_after, static_env, else_iters)
        return _live_before_loop_fixed_point(
            stmt, live_after, static_env, body_iters,
            set(iter_info.loads), else_live, target_stores,
        )
    if isinstance(stmt, ast.While):
        return _live_before_while(stmt, live_after, static_env, static_iters)
    info = _name_info(stmt)
    return (set(live_after) - info.stores) | info.loads


def _read_before_assignment_names(
    stmts, live_after=None, static_env=None, static_iters=None
):
    """Return the names read (or implicitly relied on) before assignment.

    live_after seeds backward liveness. Without a seed only explicit reads are
    visible; with a seed, the partial-assignment default paths of nested
    conditionals surface their implicit reads of the entering value.
    """
    return _live_before_block(stmts, set(live_after or ()), static_env, static_iters)


def _is_pto_attr_call(node, name: str) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == name
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "pto"
    )


def _is_range_call(node) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "range"


def _is_pto_range_call(node) -> bool:
    return _is_pto_attr_call(node, "range")


_UNROLL_HINT_KWARGS = ("unroll", "unroll_factor")


def _range_triplet_and_hints(call):
    """Return (start, stop, step, hint_keywords) for a loop iterable call.

    Accepts plain ``range(...)`` (no keyword arguments, as before) and the
    ``pto.range(...)`` marker, which additionally takes the ``unroll`` /
    ``unroll_factor`` hint keywords forwarded to the generated ``pto.for_``.
    """
    if _is_range_call(call):
        if call.keywords:
            raise PTODSLAstRewriteError("ast_rewrite=True range(...) loops do not support keyword arguments")
        hint_keywords = []
    elif _is_pto_range_call(call):
        hint_keywords = []
        for keyword in call.keywords:
            if keyword.arg not in _UNROLL_HINT_KWARGS:
                raise PTODSLAstRewriteError(
                    "ast_rewrite=True pto.range(...) loops only support the "
                    f"'unroll' and 'unroll_factor' keyword arguments; got {keyword.arg!r}"
                )
            hint_keywords.append(keyword)
    else:
        raise PTODSLAstRewriteError(
            "ast_rewrite=True only rewrites for-loops over range(...) or pto.range(...)"
        )
    args = call.args
    if len(args) == 1:
        return ast.Constant(0), args[0], ast.Constant(1), hint_keywords
    if len(args) == 2:
        return args[0], args[1], ast.Constant(1), hint_keywords
    if len(args) == 3:
        return args[0], args[1], args[2], hint_keywords
    raise PTODSLAstRewriteError("ast_rewrite=True range(...) loops require 1 to 3 arguments")


def _pto_attr(name: str, ctx=ast.Load()):
    return ast.Attribute(value=ast.Name(id="pto", ctx=ast.Load()), attr=name, ctx=ctx)


def _loop_control_flags(stmts):
    """Return break/continue presence for the current loop only.

    ``ast.walk`` is deliberately not used here: a control transfer in a
    nested loop belongs to that nested loop, not to the enclosing loop.
    """
    result = {"break": False, "continue": False}

    class Visitor(ast.NodeVisitor):
        def visit_For(self, node):
            return

        def visit_While(self, node):
            return

        def visit_Break(self, node):
            result["break"] = True

        def visit_Continue(self, node):
            result["continue"] = True

    visitor = Visitor()
    for stmt in stmts:
        visitor.visit(stmt)
    return result


def _stmt_always_transfers(stmt):
    """True when *stmt* cannot complete normally in the current iteration.

    A bare break/continue, or a compound statement whose every path exits
    the iteration: an ``if`` whose both branches always transfer, a ``with``
    whose body always transfers, or a ``try`` whose body and caught handlers
    transfer (or whose ``finally`` transfers).  Nested loops belong to
    themselves: a break inside one says nothing about the outer iteration.
    """
    if isinstance(stmt, (ast.Break, ast.Continue)):
        return True
    if isinstance(stmt, ast.If):
        return (
            bool(stmt.orelse)
            and _block_always_transfers(stmt.body)
            and _block_always_transfers(stmt.orelse)
        )
    if isinstance(stmt, (ast.With, ast.AsyncWith)):
        return _block_always_transfers(stmt.body)
    if isinstance(stmt, ast.Try) or type(stmt).__name__ == "TryStar":
        # A transfer in the try body does not cover an exception path caught
        # by a handler.  A finally transfer, on the other hand, overrides
        # every normal or exceptional path through the statement.
        if _block_always_transfers(stmt.finalbody):
            return True
        return (
            _block_always_transfers(stmt.body)
            and all(_block_always_transfers(handler.body) for handler in stmt.handlers)
        )
    return False


def _block_always_transfers(stmts):
    # _drop_unreachable_tails has already removed everything after the first
    # guaranteed transfer in each child block.  Looking only at the final
    # reachable statement keeps this helper correct when called independently
    # and avoids treating an earlier conditional transfer as unconditional.
    return bool(stmts) and _stmt_always_transfers(stmts[-1])


def _drop_unreachable_tails(stmts):
    """Truncate each statement list after a guaranteed transfer and recurse.

    Statements following a statement that always exits the current iteration
    (bare break/continue, both-branches-transfer if, transfer-bodied
    with/try) are unreachable in Python semantics.  Dropping them before
    name/slot analysis keeps dead names out of the carry computation and,
    more importantly, keeps the tracer from executing bodies that reference
    locals Python itself would never bind (``while ...: break; dead = dead +
    1`` is legal Python yet raised UnboundLocalError when the dead tail was
    still analyzed/traced).

    The recursion stops at nested loops' own statements only in the sense of
    ownership: their bodies are cleaned too, since each list is truncated at
    its own control transfers.
    """
    cleaned = []
    for stmt in stmts:
        cleaned.append(stmt)
        for field in ("body", "orelse", "finalbody"):
            value = getattr(stmt, field, None)
            if isinstance(value, list) and value and isinstance(value[0], ast.stmt):
                setattr(stmt, field, _drop_unreachable_tails(value))
        for handler in getattr(stmt, "handlers", []):
            handler.body = _drop_unreachable_tails(handler.body)
        if _stmt_always_transfers(stmt):
            return cleaned
    return cleaned


def _loop_has_return(stmts):
    """Check returns in the current loop body, excluding nested functions."""
    class Visitor(ast.NodeVisitor):
        found = False

        def visit_FunctionDef(self, node):
            return

        def visit_AsyncFunctionDef(self, node):
            return

        def visit_Lambda(self, node):
            return

        def visit_Return(self, node):
            self.found = True

    visitor = Visitor()
    for stmt in stmts:
        visitor.visit(stmt)
    return visitor.found


__all__ = [
    "_NameInfo",
    "_SubscriptSlot",
    "_vreg_array_handles",
    "_SlotInfo",
    "_NameInfoVisitor",
    "_name_info",
    "_SlotInfoVisitor",
    "_slot_info",
    "_slot_live_before_block",
    "_slot_live_before_stmt",
    "_read_before_assignment_slots",
    "_kill_slots_for_assigned_bases",
    "_kill_slots_for_with_target",
    "_target_subscripts",
    "_assigned_name_targets",
    "_simple_name_targets",
    "_definite_stores",
    "_deleted_names",
    "_definite_out_stmt",
    "_definite_out_for",
    "_definite_out_block",
    "_resolve_subscript_slots",
    "_static_index_values",
    "_unsupported_subscript_store_message",
    "_try_eval_static_range",
    "_eval_static_int",
    "_eval_static_int_values",
    "_eval_static_unary_values",
    "_eval_static_binop_values",
    "_eval_static_binop_scalar",
    "_ScopeBindingVisitor",
    "_argument_names",
    "_local_bindings",
    "_function_free_vars",
    "_lambda_free_vars",
    "_class_body_free_vars",
    "_target_stores",
    "_live_before_block",
    "_live_before_stmt",
    "_read_before_assignment_names",
    "_is_pto_attr_call",
    "_is_range_call",
    "_is_pto_range_call",
    "_UNROLL_HINT_KWARGS",
    "_range_triplet_and_hints",
    "_pto_attr",
    "_loop_control_flags",
    "_stmt_always_transfers",
    "_block_always_transfers",
    "_drop_unreachable_tails",
    "_loop_has_return",
]
