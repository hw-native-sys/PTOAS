#!/usr/bin/env python3
# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Surface coverage for pto.alloc_buffer(..., pto.vmi.vreg_type(...)).

The array is addressable storage, not a traced Python value: declaring it emits
one pto.declare_local_array and every read/write is a real array access, so the
index may be a runtime scalar. These tests assert the traced IR directly, which
is the contract the rest of the pipeline (layout normalization, per-part split,
A5 lowering) builds on.
"""

import unittest

from ptoas.mlir.dialects import func as _func
from ptoas.mlir.ir import FunctionType, IndexType, InsertionPoint, Location, Module

from ptodsl import pto
from ptodsl._context import make_context


def _trace(build_body):
    """Trace @p build_body inside a fresh module and return the printed module."""
    context = make_context()
    with context, Location.unknown():
        module = Module.create()
        with InsertionPoint(module.body):
            fn = _func.FuncOp(
                "probe", FunctionType.get([IndexType.get()], [])
            )
        with InsertionPoint(fn.add_entry_block()):
            build_body(fn.arguments[0])
            _func.ReturnOp([])
        module.operation.verify()
        return str(module)


class VRegArraySurfaceTest(unittest.TestCase):
    def test_declares_one_function_local_array(self):
        def body(_index):
            pto.alloc_buffer((2,), pto.vmi.vreg_type(128, pto.f32))

        ir = _trace(body)
        self.assertIn(
            "pto.declare_local_array -> !pto.local_array<2x!pto.vmi.vreg<128xf32>>",
            ir,
        )

    def test_runtime_index_reads_and_writes_the_same_array(self):
        def body(index):
            array = pto.alloc_buffer((2,), pto.vmi.vreg_type(128, pto.f32))
            value = pto.vmi.vbrc(pto.f32(1.0), size=128)
            array[index] = value
            array[index]

        ir = _trace(body)
        # One declaration, and both accesses carry the runtime index argument
        # rather than a materialized constant.
        self.assertEqual(ir.count("pto.declare_local_array"), 1)
        self.assertIn("pto.local_array_set", ir)
        self.assertIn("pto.local_array_get", ir)
        self.assertNotIn("arith.constant", ir)
        self.assertEqual(ir.count("%arg0"), 3)  # signature use plus two accesses

    def test_constant_index_uses_the_same_ops(self):
        def body(_index):
            array = pto.alloc_buffer((2,), pto.vmi.vreg_type(64, pto.f32))
            value = pto.vmi.vbrc(pto.f32(1.0), size=64)
            array[0] = value
            array[1]

        ir = _trace(body)
        self.assertIn("pto.local_array_set", ir)
        self.assertIn("pto.local_array_get", ir)

    def test_vreg_value_spelling_is_accepted(self):
        # pto.vmi.vreg(...) builds an unspecified vector value, not a type, so a
        # caller already writing it inside a kernel can hand the value over and
        # the array takes its type. pto.vmi.vreg_type(...) stays the canonical
        # spelling.
        def body(index):
            array = pto.alloc_buffer((2,), pto.vmi.vreg(64, pto.f32))
            value = pto.vmi.vbrc(pto.f32(2.0), size=64)
            array[index] = value
            array[index]

        ir = _trace(body)
        self.assertIn(
            "pto.declare_local_array -> !pto.local_array<2x!pto.vmi.vreg<64xf32>>",
            ir,
        )
        self.assertIn("pto.local_array_set", ir)
        self.assertIn("pto.local_array_get", ir)

    def test_simple_alias_is_the_same_array(self):
        def body(index):
            array = pto.alloc_buffer((2,), pto.vmi.vreg_type(64, pto.f32))
            alias = array
            value = pto.vmi.vbrc(pto.f32(0.0), size=64)
            alias[index] = value
            array[index]

        ir = _trace(body)
        # An alias binds the handle, not the contents: still one array, and both
        # accesses target it.
        self.assertEqual(ir.count("pto.declare_local_array"), 1)
        self.assertIn("pto.local_array_set %0[%arg0]", ir)
        self.assertIn("pto.local_array_get %0[%arg0]", ir)

    def test_handle_reports_its_static_length(self):
        def body(_index):
            array = pto.alloc_buffer((4,), pto.vmi.vreg_type(64, pto.f32))
            self.assertEqual(len(array), 4)
            self.assertEqual(array.length, 4)

        _trace(body)


class VRegArrayDiagnosticTest(unittest.TestCase):
    def test_rank_two_is_rejected(self):
        def body(_index):
            pto.alloc_buffer((2, 2), pto.vmi.vreg_type(64, pto.f32))

        with self.assertRaises(ValueError):
            _trace(body)

    def test_dynamic_length_is_rejected(self):
        def body(_index):
            pto.alloc_buffer((_index,), pto.vmi.vreg_type(64, pto.f32))

        with self.assertRaises(TypeError):
            _trace(body)

    def test_non_positive_length_is_rejected(self):
        def body(_index):
            pto.alloc_buffer((0,), pto.vmi.vreg_type(64, pto.f32))

        with self.assertRaises(ValueError):
            _trace(body)

    def test_out_of_range_literal_is_rejected(self):
        # PTODSL materializes the literal with `pto.constant`, so the verifier has
        # to recognize that spelling too, not just arith.constant.
        def body(_index):
            array = pto.alloc_buffer((2,), pto.vmi.vreg_type(64, pto.f32))
            array[5]

        with self.assertRaises(Exception) as caught:
            _trace(body)
        self.assertIn("out of range", str(caught.exception))

    def test_slicing_is_rejected(self):
        def body(_index):
            array = pto.alloc_buffer((2,), pto.vmi.vreg_type(64, pto.f32))
            array[0:1]

        with self.assertRaises(TypeError):
            _trace(body)

    def test_tuple_index_is_rejected(self):
        def body(_index):
            array = pto.alloc_buffer((2,), pto.vmi.vreg_type(64, pto.f32))
            array[(0, 1)]

        with self.assertRaises(TypeError):
            _trace(body)

    def test_iteration_is_rejected(self):
        def body(_index):
            array = pto.alloc_buffer((2,), pto.vmi.vreg_type(64, pto.f32))
            for _ in array:
                pass

        with self.assertRaises(TypeError):
            _trace(body)

    def test_trailing_arguments_are_rejected(self):
        def body(_index):
            pto.alloc_buffer((2,), pto.vmi.vreg_type(64, pto.f32), scope="ub")

        with self.assertRaises(TypeError):
            _trace(body)


if __name__ == "__main__":
    unittest.main()
