#!/usr/bin/env python3
# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Tests for the ``pto.assume_divisible`` divisibility/alignment fact.

The op is value-attached: it accepts a typed pointer (its byte address is the
multiple) and an integer address value. It returns the input unchanged, so the
surrounding IR must be unchanged apart from the fact op itself.
"""

import logging

from ptodsl import pto


def _compile_integer_probe(name, divisor):
    @pto.jit(name=name, target="a5", backend="vpto", mode="explicit")
    def kernel(addr: pto.i64):
        aligned = pto.assume_divisible(addr, divisor)
        dst = pto.castptr(aligned, pto.ptr(pto.f32, "ub"))
        pto.store(pto.f32(0.0), dst, 0)

    return kernel.compile().mlir_text()


def _compile_pointer_probe(name, divisor):
    @pto.jit(name=name, target="a5", backend="vpto", mode="explicit")
    def kernel(dst: pto.ptr(pto.f32, "gm")):
        aligned = pto.assume_divisible(dst, divisor)
        pto.store(pto.f32(0.0), aligned, 0)

    return kernel.compile().mlir_text()


def _expect_raises(expected, divisor, tag):
    try:
        _compile_integer_probe(f"assume_divisible_invalid_{tag}", divisor)
    except expected:
        return
    except Exception as exc:  # noqa: BLE001 - report the unexpected exception type
        raise AssertionError(
            f"divisor={divisor!r} should raise {expected.__name__}, got {type(exc).__name__}: {exc}"
        ) from exc
    raise AssertionError(f"divisor={divisor!r} should raise {expected.__name__}")


def main() -> None:
    # Integer address form: the fact is on the i64 value, then the cast.
    integer_form = _compile_integer_probe("assume_divisible_integer", 32)
    if "pto.assume_divisible %arg0, 32 : i64" not in integer_form:
        raise AssertionError(
            "assume_divisible(addr, 32) should emit "
            "`pto.assume_divisible %arg0, 32 : i64`; got:\n" + integer_form
        )
    if "pto.castptr" not in integer_form:
        raise AssertionError("the integer probe must still emit pto.castptr; got:\n" + integer_form)
    if "pto.alignment" in integer_form:
        raise AssertionError("the removed pto.alignment attribute must not be emitted; got:\n" + integer_form)

    # Pointer form: the same fact on a typed pointer value.
    pointer_form = _compile_pointer_probe("assume_divisible_pointer", 64)
    if "pto.assume_divisible %arg0, 64 : !pto.ptr<f32, gm>" not in pointer_form:
        raise AssertionError(
            "assume_divisible(ptr, 64) should emit "
            "`pto.assume_divisible %arg0, 64 : !pto.ptr<f32, gm>`; got:\n" + pointer_form
        )

    # The op is a no-op, so the plain call is still a valid kernel.
    plain = _compile_integer_probe("assume_divisible_plain", 1)
    if "pto.assume_divisible %arg0, 1 : i64" not in plain:
        raise AssertionError("divisor=1 should still be a legal fact; got:\n" + plain)

    _expect_raises(ValueError, 0, "zero")
    _expect_raises(ValueError, -8, "negative")
    _expect_raises(TypeError, True, "bool")
    _expect_raises(TypeError, "32", "string")
    _expect_raises(TypeError, 32.0, "float")

    logging.info("assume_divisible: PASS")


if __name__ == "__main__":
    main()
