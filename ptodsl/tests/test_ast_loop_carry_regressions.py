#!/usr/bin/env python3
# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Regressions for runtime loop binding, carry coercion, and static evaluation."""

from contextlib import contextmanager
import logging

from ptoas.mlir.ir import Module
from ptodsl import pto
from ptodsl._context import make_context


LOGGER = logging.getLogger(__name__)

# These lowercase module globals intentionally match function-local names in
# the shadowing probes below.  Populate them through the module namespace so
# the module-level bindings are not flagged as wrongly-cased constants.
globals()["shadow_flag"] = True
globals()["flag"] = True
globals()["k"] = 0


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def expect_raises(exc_type, func, message_substring: str) -> Exception:
    try:
        func()
    except exc_type as exc:
        if message_substring not in str(exc):
            raise AssertionError(
                f"expected {exc_type.__name__} containing {message_substring!r}, got {exc!r}"
            ) from exc
        return exc
    except Exception as exc:
        raise AssertionError(
            f"expected {exc_type.__name__}, got {exc.__class__.__name__}: {exc}"
        ) from exc
    raise AssertionError(f"expected {exc_type.__name__} to be raised")


def _all_operations(operation):
    yield operation
    for region in operation.regions:
        for block in region.blocks:
            for nested in block.operations:
                yield from _all_operations(nested)


def _same_ssa(left, right) -> bool:
    try:
        return left == right
    except Exception:
        return str(left) == str(right)


@contextmanager
def _parsed_function(text: str, label: str):
    with make_context() as ctx:
        module = Module.parse(text, ctx)
        module.operation.verify()
        funcs = [
            op
            for op in _all_operations(module.operation)
            if op.operation.name == "func.func"
        ]
        expect(bool(funcs), f"{label} should contain a func.func op")
        yield module, funcs[0]


def _loop_ops(operation, name: str):
    return [
        op
        for op in _all_operations(operation)
        if op.operation.name == name
    ]


def _assert_for_accumulates_body(mlir_text: str, label: str, expected_loops=1):
    with _parsed_function(mlir_text, label) as (_, func):
        loops = _loop_ops(func, "scf.for")
        expect(len(loops) == expected_loops, f"{label} should contain {expected_loops} scf.for ops")
        for loop in loops:
            block = loop.regions[0].blocks[0]
            expect(len(block.arguments) == 2, f"{label} should carry y as a second iter_arg")
            addis = [
                op
                for op in block.operations
                if op.operation.name == "pto.addi"
            ]
            expect(len(addis) == 1, f"{label} loop body should add once")
            expect(
                _same_ssa(addis[0].operands[0], block.arguments[1]),
                f"{label} add must read the loop-carried y block argument",
            )
            yields = [
                op
                for op in block.operations
                if op.operation.name == "scf.yield"
            ]
            expect(
                _same_ssa(yields[0].operands[0], addis[0].results[0]),
                f"{label} loop must yield the updated y",
            )


def _assert_while_accumulates_body(mlir_text: str, label: str, expected_loops=1):
    with _parsed_function(mlir_text, label) as (_, func):
        loops = _loop_ops(func, "scf.while")
        expect(len(loops) == expected_loops, f"{label} should contain {expected_loops} scf.while ops")
        for loop in loops:
            block = loop.regions[1].blocks[0]
            expect(len(block.arguments) == 2, f"{label} should carry i and y states")
            addis = [
                op
                for op in block.operations
                if op.operation.name == "pto.addi"
            ]
            y_updates = [
                op
                for op in addis
                if _same_ssa(op.operands[0], block.arguments[1])
            ]
            expect(len(y_updates) == 1, f"{label} y update must read the loop-carried block argument")
            yields = [
                op
                for op in block.operations
                if op.operation.name == "scf.yield"
            ]
            expect(
                _same_ssa(yields[0].operands[1], y_updates[0].results[0]),
                f"{label} while loop must yield the updated y",
            )


@pto.jit(target="a5")
def shadow_global_for_probe(n: pto.i32):
    shadow_flag = False
    y = pto.const(2, dtype=pto.i32)
    one = pto.const(1, dtype=pto.i32)
    for _ in range(n):
        if pto.const_expr(shadow_flag):
            y = one
        y = y + one


@pto.jit(target="a5")
def shadow_global_while_probe(limit: pto.i32):
    shadow_flag = False
    y = pto.const(2, dtype=pto.i32)
    one = pto.const(1, dtype=pto.i32)
    i = pto.const(0, dtype=pto.i32)
    while i < limit:
        if pto.const_expr(shadow_flag):
            y = one
        y = y + one
        i = i + one


def _make_closure_shadow_probe():
    flag = False

    @pto.jit(target="a5")
    def closure_shadow_for_probe(n: pto.i32):
        y = pto.const(2, dtype=pto.i32)
        one = pto.const(1, dtype=pto.i32)
        for _ in range(n):
            if pto.const_expr(flag):
                y = one
            y = y + one

    return closure_shadow_for_probe


closure_shadow_kernel = _make_closure_shadow_probe()


@pto.jit(target="a5")
def vector_i16_overflow_for_probe(n: pto.i32):
    x = pto.Vec(pto.i16, 4, init=0)
    for _ in range(n):
        x = 65537
    _ = x


@pto.jit(target="a5")
def vector_i16_overflow_while_probe(limit: pto.i32):
    x = pto.Vec(pto.i16, 4, init=0)
    i = pto.const(0, dtype=pto.i32)
    one = pto.const(1, dtype=pto.i32)
    while i < limit:
        x = 65537
        i = i + one
    _ = x


@pto.jit(target="a5")
def vector_i16_boundary_probe(n: pto.i32):
    x = pto.Vec(pto.i16, 4, init=0)
    for _ in range(n):
        x = 32767
    _ = x


@pto.jit(target="a5")
def vector_shape_mismatch_probe(n: pto.i32):
    x = pto.Vec(pto.i16, 4, init=0)
    for _ in range(n):
        x = pto.Vec(pto.i16, 8, init=0)
    _ = x


@pto.jit(target="a5")
def local_const_init_for_probe(n: pto.i32):
    enable = True
    if pto.const_expr(enable):
        y = pto.const(2, dtype=pto.i32)
    for _ in range(n):
        y = y + 1


@pto.jit(target="a5")
def local_const_init_while_probe(limit: pto.i32):
    enable = True
    i = pto.const(0, dtype=pto.i32)
    one = pto.const(1, dtype=pto.i32)
    if pto.const_expr(enable):
        y = pto.const(2, dtype=pto.i32)
    while i < limit:
        y = y + one
        i = i + one


@pto.jit(target="a5")
def static_range_condition_for_probe(n: pto.i32):
    for j in pto.static_range(2):
        if pto.const_expr(j >= 0):
            y = pto.const(2, dtype=pto.i32)
        for _ in range(n):
            y = y + 1


@pto.jit(target="a5")
def static_range_condition_while_probe(n: pto.i32):
    one = pto.const(1, dtype=pto.i32)
    for j in pto.static_range(2):
        if pto.const_expr(j >= 0):
            y = pto.const(2, dtype=pto.i32)
            i = pto.const(0, dtype=pto.i32)
        while i < n:
            y = y + one
            i = i + one


@pto.jit(target="a5", mode="explicit")
def static_range_shadowed_bound_probe(n: pto.i32):
    k = 1
    y = pto.const(2, dtype=pto.i32)
    one = pto.const(1, dtype=pto.i32)
    for _ in range(n):
        for _ in pto.static_range(k):
            y = y + one
            pto.wait_flag(pto.Pipe.V, pto.Pipe.MTE2, event_id=y)


@pto.jit(target="a5", mode="explicit")
def static_range_rebind_for_probe(n: pto.i32):
    for j in pto.static_range(1):
        j = 1
        y = pto.const(2, dtype=pto.i32)
        one = pto.const(1, dtype=pto.i32)
        for _ in range(n):
            if pto.const_expr(j == 0):
                y = one
            y = y + one
            pto.wait_flag(pto.Pipe.V, pto.Pipe.MTE2, event_id=y)


@pto.jit(target="a5", mode="explicit")
def static_range_rebind_while_probe(limit: pto.i32):
    for j in pto.static_range(1):
        j = 1
        y = pto.const(2, dtype=pto.i32)
        one = pto.const(1, dtype=pto.i32)
        i = pto.const(0, dtype=pto.i32)
        while i < limit:
            if pto.const_expr(j == 0):
                y = one
            y = y + one
            i = i + one
        pto.wait_flag(pto.Pipe.V, pto.Pipe.MTE2, event_id=y)


@pto.jit(target="a5")
def static_range_augassign_probe(n: pto.i32):
    for j in pto.static_range(1):
        j += 1
        y = pto.const(2, dtype=pto.i32)
        one = pto.const(1, dtype=pto.i32)
        for _ in range(n):
            if pto.const_expr(j == 0):
                y = one
            y = y + one


@pto.jit(target="a5")
def static_range_conditional_rebind_probe(n: pto.i32):
    for j in pto.static_range(1):
        if pto.const_expr(True):
            j = 1
        y = pto.const(2, dtype=pto.i32)
        one = pto.const(1, dtype=pto.i32)
        for _ in range(n):
            if pto.const_expr(j == 0):
                y = one
            y = y + one


@pto.jit(target="a5", mode="explicit")
def int_width_update_for_probe(n: pto.i32):
    x = pto.const(0, dtype=pto.i32)
    for _ in range(n):
        x = pto.const(4294967297, dtype=pto.i64)
    pto.wait_flag(pto.Pipe.V, pto.Pipe.MTE2, event_id=x)


@pto.jit(target="a5", mode="explicit")
def int_width_update_while_probe(limit: pto.i32):
    x = pto.const(0, dtype=pto.i32)
    i = pto.const(0, dtype=pto.i32)
    one = pto.const(1, dtype=pto.i32)
    while i < limit:
        x = pto.const(4294967297, dtype=pto.i64)
        i = i + one
    pto.wait_flag(pto.Pipe.V, pto.Pipe.MTE2, event_id=x)


def test_shadowing():
    _assert_for_accumulates_body(
        shadow_global_for_probe.compile().mlir_text(),
        "local shadowing of a global const_expr flag in for",
    )
    _assert_while_accumulates_body(
        shadow_global_while_probe.compile().mlir_text(),
        "local shadowing of a global const_expr flag in while",
    )
    _assert_for_accumulates_body(
        closure_shadow_kernel.compile().mlir_text(),
        "closure shadowing of a global const_expr flag in for",
    )


def test_vector_literal_overflow():
    for probe, label in (
        (vector_i16_overflow_for_probe, "for"),
        (vector_i16_overflow_while_probe, "while"),
    ):
        error = expect_raises(
            TypeError,
            lambda p=probe: p.compile(),
            "carry 'x'",
        )
        text = str(error)
        expect("vector<4xi16>" in text, f"{label} overflow diagnostic should include vector type")
        expect("65537" in text, f"{label} overflow diagnostic should include the literal")
        expect("out of range" in text, f"{label} overflow diagnostic should mention range")

    boundary_text = vector_i16_boundary_probe.compile().mlir_text()
    with _parsed_function(boundary_text, "i16 vector boundary literal") as (_, func):
        expect(
            "dense<32767>" in str(func),
            "i16 vector boundary literal should materialize without truncation",
        )

    shape_error = expect_raises(
        TypeError,
        lambda: vector_shape_mismatch_probe.compile(),
        "carry 'x'",
    )
    text = str(shape_error)
    expect("vector<4xi16>" in text and "vector<8xi16>" in text, "shape mismatch should include both types")


def test_definite_binding_compatibility():
    _assert_for_accumulates_body(
        local_const_init_for_probe.compile().mlir_text(),
        "local compile-time constant initialization in for",
    )
    _assert_while_accumulates_body(
        local_const_init_while_probe.compile().mlir_text(),
        "local compile-time constant initialization in while",
    )
    _assert_for_accumulates_body(
        static_range_condition_for_probe.compile().mlir_text(),
        "multi-value static_range condition in for",
        expected_loops=2,
    )
    _assert_while_accumulates_body(
        static_range_condition_while_probe.compile().mlir_text(),
        "multi-value static_range condition in while",
        expected_loops=2,
    )


def test_static_range_scope_and_rebinding():
    _assert_for_accumulates_body(
        static_range_shadowed_bound_probe.compile().mlir_text(),
        "static_range bound reading a local shadow of a global",
    )
    _assert_for_accumulates_body(
        static_range_rebind_for_probe.compile().mlir_text(),
        "static_range iteration target rebound before nested for",
    )
    _assert_while_accumulates_body(
        static_range_rebind_while_probe.compile().mlir_text(),
        "static_range iteration target rebound before nested while",
    )
    _assert_for_accumulates_body(
        static_range_augassign_probe.compile().mlir_text(),
        "static_range iteration target rebound by AugAssign before nested for",
    )
    _assert_for_accumulates_body(
        static_range_conditional_rebind_probe.compile().mlir_text(),
        "static_range iteration target conditionally rebound before nested for",
    )


def test_typed_integer_width_update():
    for probe, label in (
        (int_width_update_for_probe, "for"),
        (int_width_update_while_probe, "while"),
    ):
        text = probe.compile().mlir_text()
        with _parsed_function(text, f"i64 to i32 carry update in {label}") as (_, func):
            operations = list(_all_operations(func))
            ops = [
                op.operation.name
                for op in operations
            ]
            expect("pto.trunci" in ops, f"{label} carry update should use legal integer truncation")
            index_casts = [
                op
                for op in operations
                if op.operation.name == "pto.index_cast"
            ]
            expect(
                all(
                    str(list(op.operands)[0].type) not in ("i64", "si64")
                    for op in index_casts
                ),
                f"{label} carry update must not emit an index_cast between integers",
            )


def main():
    test_shadowing()
    test_vector_literal_overflow()
    test_definite_binding_compatibility()
    test_static_range_scope_and_rebinding()
    test_typed_integer_width_update()
    LOGGER.info("ptodsl_ast_loop_carry_regressions: PASS")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
