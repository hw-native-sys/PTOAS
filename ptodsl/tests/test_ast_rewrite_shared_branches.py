#!/usr/bin/env python3
# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Regression checks for functionized PTODSL conditional branches."""

import ast
import traceback
import unittest

from ptodsl._ast_rewrite import rewrite_jit_function
from ptodsl._ast_rewrite_lowering import _ControlFlowRewriter


class _DynamicPredicate:
    pass


class _FakeBranchArm:
    def __init__(self, branch, name):
        self.branch = branch
        self.name = name

    def __enter__(self):
        self.branch.active = self.name

    def __exit__(self, exc_type, exc_value, tb):
        self.branch.active = None


class _FakeBranch:
    def __init__(self):
        self.active = None
        self.values = {}
        self.then_ = _FakeBranchArm(self, "then")
        self.else_ = _FakeBranchArm(self, "else")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, tb):
        self.active = None
        return None

    def assign(self, **values):
        self.values[self.active] = values

    def get(self, name):
        return ("if", self.values["then"][name], self.values["else"][name])


class _FakePto:
    @staticmethod
    def if_(condition):
        return _FakeBranch()

    @staticmethod
    def static_range(stop):
        return range(stop)


pto = _FakePto()


def nested_conditionals(outer, inner):
    value = 10
    if outer:
        value = 20
    else:
        if inner:
            value = 30
    return value


def slot_conditional(condition):
    slots = [10, 20]
    if condition:
        slots[0] = 30
    return slots[0]


def initialized_in_both_branches(condition):
    if condition:
        result = 1
    else:
        result = 2
    return result


_global_branch_value = 0


def global_assignment(condition):
    global _global_branch_value
    if condition:
        _global_branch_value = 1
    else:
        _global_branch_value = 2
    return _global_branch_value


def nested_nonlocal_assignment(condition):
    value = 0

    def inner():
        nonlocal value
        if condition:
            value = 1
        else:
            value = 2

    inner()
    return value


def static_loop_with_if(condition):
    total = 0
    for index in pto.static_range(3):
        if condition:
            total += index
    return total


def initialized_before_partial_loop(choose, condition):
    if choose:
        value = 10
    else:
        value = 20
    for _ in pto.static_range(2):
        if condition:
            value += 1
    return value


def import_in_both_branches(condition):
    if condition:
        import math
    else:
        import math
    return math


def import_from_branch(condition):
    if condition:
        from math import pi
    else:
        from math import pi
    return pi


def import_rebinds_existing_name(condition):
    math = None
    if condition:
        import math
    return math


def static_loop_target_rebinding(condition):
    index = 7
    observed = []
    if condition:
        for index in pto.static_range(3):
            observed.append(index)
    return index, observed


def partially_initialized_before_loop(choose, condition):
    if choose:
        value = 1
    else:
        pass
    for _ in pto.static_range(2):
        if condition:
            value = 2
    return value


def return_with_missing_key(condition, data):
    if condition:
        return data["missing"]
    return 0


class FunctionizedBranchTest(unittest.TestCase):
    def test_python_and_device_conditions_share_semantics(self):
        rewritten = rewrite_jit_function(nested_conditionals)
        for outer in (False, True):
            for inner in (False, True):
                self.assertEqual(rewritten(outer, inner), nested_conditionals(outer, inner))
        self.assertEqual(rewritten(_DynamicPredicate(), False), ("if", 20, 10))
        self.assertEqual(rewritten(_DynamicPredicate(), True), ("if", 20, 30))
        self.assertEqual(
            rewritten(_DynamicPredicate(), _DynamicPredicate()),
            ("if", 20, ("if", 30, 10)),
        )

    def test_branch_can_initialize_a_live_out(self):
        rewritten = rewrite_jit_function(initialized_in_both_branches)
        self.assertEqual(rewritten(True), 1)
        self.assertEqual(rewritten(False), 2)
        self.assertEqual(rewritten(_DynamicPredicate()), ("if", 1, 2))

    def test_slot_carry_keeps_existing_isolation_path(self):
        rewritten = rewrite_jit_function(slot_conditional)
        self.assertEqual(rewritten(False), 10)
        self.assertEqual(rewritten(True), 30)

    def test_explicit_scope_declarations_keep_parent_binding(self):
        global _global_branch_value
        rewritten_global = rewrite_jit_function(global_assignment)
        for condition, expected in ((True, 1), (False, 2)):
            _global_branch_value = 0
            self.assertEqual(rewritten_global(condition), expected)
            self.assertEqual(_global_branch_value, expected)

        rewritten_nonlocal = rewrite_jit_function(nested_nonlocal_assignment)
        self.assertEqual(rewritten_nonlocal(True), 1)
        self.assertEqual(rewritten_nonlocal(False), 2)

    def test_static_loop_keeps_outer_accumulator_binding(self):
        rewritten = rewrite_jit_function(static_loop_with_if)
        self.assertEqual(rewritten(True), 3)
        self.assertEqual(rewritten(False), 0)

    def test_branch_initialized_value_is_visible_to_later_loop(self):
        rewritten = rewrite_jit_function(initialized_before_partial_loop)
        for choose in (False, True):
            for condition in (False, True):
                self.assertEqual(
                    rewritten(choose, condition),
                    initialized_before_partial_loop(choose, condition),
                )

    def test_import_bindings_remain_visible_after_branches(self):
        for function in (import_in_both_branches, import_from_branch, import_rebinds_existing_name):
            rewritten = rewrite_jit_function(function)
            for condition in (False, True):
                self.assertEqual(rewritten(condition), function(condition))

    def test_static_loop_target_rebinds_parent(self):
        rewritten = rewrite_jit_function(static_loop_target_rebinding)
        for condition in (False, True):
            self.assertEqual(rewritten(condition), static_loop_target_rebinding(condition))

    def test_partial_branch_binding_before_loop_stays_visible(self):
        rewritten = rewrite_jit_function(partially_initialized_before_loop)
        for choose, condition in ((True, False), (True, True), (False, True)):
            self.assertEqual(
                rewritten(choose, condition),
                partially_initialized_before_loop(choose, condition),
            )

    def test_return_branch_keeps_source_traceback_line(self):
        def failure_line(function):
            try:
                function(True, {})
            except KeyError as error:
                frames = traceback.extract_tb(error.__traceback__)
            else:
                self.fail("expected a missing key")
            return next(frame.lineno for frame in frames if frame.name == function.__name__)

        rewritten = rewrite_jit_function(return_with_missing_key)
        self.assertEqual(failure_line(rewritten), failure_line(return_with_missing_key))

    def test_unknown_function_scope_does_not_functionalize(self):
        source = """def kernel(condition):
    global result
    if condition:
        result = 1
    return result
"""
        function = ast.parse(source).body[0]
        function.body = _ControlFlowRewriter().rewrite_block(
            function.body, live_after=set(), bound_on_entry={"condition"},
        )
        module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
        compile(module, "<test>", "exec")

    def test_controlled_loop_with_nested_if_compiles(self):
        source = """def kernel(count):
    value = 0
    for index in range(count):
        if index:
            value += 1
            if value:
                continue
        value += 2
    return value
"""
        function = ast.parse(source).body[0]
        function.body = _ControlFlowRewriter(function_body=function.body).rewrite_block(
            function.body, live_after=set(), bound_on_entry={"count"},
        )
        module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
        compile(module, "<test>", "exec")

    def test_deep_nesting_has_linear_generated_ast(self):
        depth = 9
        params = ", ".join(f"c{index}" for index in range(depth))
        lines = [f"def kernel({params}):", "    value = 0"]
        for index in range(depth):
            lines.append("    " * (index + 1) + f"if c{index}:")
            lines.append("    " * (index + 2) + "value += 1")
        lines.append("    return value")
        function = ast.parse("\n".join(lines)).body[0]
        function.body = _ControlFlowRewriter(function_body=function.body).rewrite_block(
            function.body, live_after=set(),
            bound_on_entry={f"c{index}" for index in range(depth)},
        )
        module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
        self.assertEqual(sum(isinstance(node, ast.FunctionDef) for node in ast.walk(function)), 2 * depth + 1)
        self.assertLess(sum(1 for _ in ast.walk(function)), 1000)
        compile(module, "<test>", "exec")


if __name__ == "__main__":
    unittest.main()
