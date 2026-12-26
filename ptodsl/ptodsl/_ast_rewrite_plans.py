# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Plan dataclasses and exit validation for PTODSL control-flow lowering."""

from __future__ import annotations

import ast
from dataclasses import dataclass

from ._ast_rewrite_errors import PTODSLAstRewriteError
from ._ast_rewrite_analysis import _NameInfo, _SlotInfo


class _ControlFlowExitVisitor(ast.NodeVisitor):
    def __init__(self, *, reject_bare_returns: bool):
        self.exit_node = None
        self._reject_bare_returns = reject_bare_returns

    def visit_Return(self, node):
        if self._reject_bare_returns:
            self.exit_node = node

    def visit_Yield(self, node):
        self.exit_node = node

    def visit_YieldFrom(self, node):
        self.exit_node = node

    def visit_FunctionDef(self, node):
        return

    def visit_AsyncFunctionDef(self, node):
        return

    def visit_Lambda(self, node):
        return

    def visit_ClassDef(self, node):
        return


def _reject_control_flow_exits(stmts, context: str, *, reject_bare_returns: bool):
    visitor = _ControlFlowExitVisitor(reject_bare_returns=reject_bare_returns)
    for stmt in stmts:
        visitor.visit(stmt)
        if visitor.exit_node is not None:
            raise PTODSLAstRewriteError(
                f"ast_rewrite=True does not support return/yield inside rewritten {context}; "
                "assign values to locals and return after the rewritten control flow"
            )


@dataclass
class _IfRewriteAnalysis:
    """Precomputed state for lowering one runtime ``if`` statement."""
    cond_name: str
    then_info: _NameInfo
    else_info: _NameInfo
    then_slot_info: _SlotInfo
    else_slot_info: _SlotInfo
    merge_slots: tuple
    merge_names: tuple
    old_value_names: dict
    control_state: object
    then_control: dict
    else_control: dict
    assigned_any: set


@dataclass
class _IfBranchPlan:
    """Generated names shared by the branch/merge lowering of one runtime if."""
    branch_name: str
    if_entry_names: dict
    slot_value_names: dict
    old_slot_value_names: dict


@dataclass
class _ForRangeSpec:
    """Range bounds plus hint keywords parsed from one runtime range-for."""
    start: object
    stop: object
    step: object
    hint_keywords: tuple


@dataclass
class _ForCarryPlan:
    """Reserved SSA names for the loop-carried names/slots of one plain for."""
    loop_carried: tuple
    loop_carried_slots: tuple
    slot_carry_names: dict
    slot_maps: dict


@dataclass
class _PlainForPlan:
    """Shared context for lowering one plain runtime for-loop with carries."""
    stmt: ast.stmt
    spec: _ForRangeSpec
    loop_name: str
    body: list
    static_iters: dict
    carry: _ForCarryPlan


@dataclass
class _ControlledForPlan:
    """Generated state names for one controlled (break/continue/else) for."""
    iv_name: str
    loop_carried: set
    skip_name: str
    did_break_name: str
    state_name: str
    state_names: tuple
    loop_name: str


@dataclass
class _StaticRangeRewriteContext:
    """Binding context for a static_range body and else clause."""
    next_static_iters: dict
    entry_with_iv: set
    orelse_static_iters: dict
    orelse_with_iv: set
    body_may: set
    orelse_may: set


@dataclass
class _WhilePlan:
    """Generated state names for one runtime while lowering."""
    loop_name: str
    carry_names: tuple
    active_name: str
    did_break_name: str
    state_name: str
    state_names: tuple
    controlled: bool
