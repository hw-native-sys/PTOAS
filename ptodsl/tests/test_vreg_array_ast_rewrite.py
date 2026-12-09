#!/usr/bin/env python3
# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Native loop syntax over a vreg array through ``@pto.jit``.

A vreg array is function-local storage: ``a[q] = value`` lowers to
``pto.local_array_set``, a buffer store with a side effect, not a Python
container slot write. The AST rewrite's subscript-slot ledger exists so a
Python *list* write inside a runtime loop becomes a loop-carried value; it must
not claim an array access, otherwise the runtime index the array exists for is
rejected before tracing ever sees it.

The loop forms are spelled out per kernel on purpose: the rewrite is a
source-to-source pass, so ``for q in ...`` has to name ``range``/``pto.range``/
``pto.static_range`` literally.
"""

import unittest

from ptodsl import pto
from ptodsl._ast_rewrite_errors import PTODSLAstRewriteError

_Q = 4
_L = 128


def _traced(builder):
    return str(builder().mlir_module())


class VRegArrayLoopSyntaxTest(unittest.TestCase):
    def test_pto_range_traces_runtime_index(self):
        """`pto.range` keeps the loop and indexes the array by its IV."""

        @pto.jit(name="fill_pto_range", kernel_kind="vector", target="a5", mode="explicit", insert_sync=False)
        def kernel(dst: pto.ptr(pto.f32, "gm")):
            array = pto.alloc_buffer((_Q,), pto.vmi.vreg_type(_L, pto.f32))
            value = pto.vmi.vbrc(pto.f32(1.0), size=_L)
            for q in pto.range(_Q, unroll="full"):
                array[q] = value

        text = _traced(lambda: kernel)
        self.assertIn("scf.for", text)
        self.assertEqual(text.count("pto.local_array_set"), 1)
        self.assertIn("pto.unroll", text)

    def test_python_range_traces_runtime_index(self):
        """A plain `range` loop is a runtime loop too."""

        @pto.jit(name="fill_py_range", kernel_kind="vector", target="a5", mode="explicit", insert_sync=False)
        def kernel(dst: pto.ptr(pto.f32, "gm")):
            array = pto.alloc_buffer((_Q,), pto.vmi.vreg_type(_L, pto.f32))
            value = pto.vmi.vbrc(pto.f32(1.0), size=_L)
            for q in range(_Q):
                array[q] = value

        text = _traced(lambda: kernel)
        self.assertIn("scf.for", text)
        self.assertEqual(text.count("pto.local_array_set"), 1)

    def test_static_range_unrolls_to_constant_indices(self):
        """`pto.static_range` still unrolls into one store per element."""

        @pto.jit(name="fill_static_range", kernel_kind="vector", target="a5", mode="explicit", insert_sync=False)
        def kernel(dst: pto.ptr(pto.f32, "gm")):
            array = pto.alloc_buffer((_Q,), pto.vmi.vreg_type(_L, pto.f32))
            value = pto.vmi.vbrc(pto.f32(1.0), size=_L)
            for q in pto.static_range(_Q):
                array[q] = value

        text = _traced(lambda: kernel)
        self.assertEqual(text.count("pto.local_array_set"), _Q)
        self.assertNotIn("scf.for", text)

    def test_alias_write_is_also_a_buffer_store(self):
        """A local alias of the array is not a Python container either."""

        @pto.jit(name="fill_alias", kernel_kind="vector", target="a5", mode="explicit", insert_sync=False)
        def kernel(dst: pto.ptr(pto.f32, "gm")):
            array = pto.alloc_buffer((_Q,), pto.vmi.vreg_type(_L, pto.f32))
            alias = array
            value = pto.vmi.vbrc(pto.f32(1.0), size=_L)
            for q in pto.range(_Q, unroll="full"):
                alias[q] = value

        text = _traced(lambda: kernel)
        self.assertEqual(text.count("pto.local_array_set"), 1)

    def test_name_rebound_to_a_list_keeps_the_slot_rules(self):
        """An alias that is later rebound is a container again, not an array."""

        def build():
            @pto.jit(name="rebind_alias", kernel_kind="vector", target="a5", mode="explicit", insert_sync=False)
            def kernel(dst: pto.ptr(pto.f32, "gm")):
                array = pto.alloc_buffer((_Q,), pto.vmi.vreg_type(_L, pto.f32))
                alias = array
                alias = [None] * _Q
                value = pto.vmi.vbrc(pto.f32(1.0), size=_L)
                for q in pto.range(_Q, unroll="full"):
                    alias[q] = value

            return kernel

        with self.assertRaises(PTODSLAstRewriteError) as caught:
            build().mlir_module()
        self.assertIn("static subscript carry stores", str(caught.exception))

    def test_python_list_store_is_still_rejected(self):
        """A real Python container keeps the slot rules and its diagnostic."""

        def build():
            @pto.jit(name="fill_list", kernel_kind="vector", target="a5", mode="explicit", insert_sync=False)
            def kernel(dst: pto.ptr(pto.f32, "gm")):
                slots = [None] * _Q
                value = pto.vmi.vbrc(pto.f32(1.0), size=_L)
                for q in pto.range(_Q, unroll="full"):
                    slots[q] = value

            return kernel

        with self.assertRaises(PTODSLAstRewriteError) as caught:
            build().mlir_module()
        self.assertIn("static subscript carry stores", str(caught.exception))



    def test_index_read_of_container_stays_loop_carried(self):
        """A container read *inside* the index is analysed, not skipped.

        ``array[slots[0]] = value`` writes the buffer, but the index expression
        reads ``slots[0]``; that read is what makes the slot a loop-carried
        value. Skipping the whole subscript would pin the index to its initial
        value and silently pick the wrong element.
        """

        @pto.jit(name="index_container_read", kernel_kind="vector", target="a5", mode="explicit",
                 insert_sync=False)
        def kernel(dst: pto.ptr(pto.f32, "gm")):
            array = pto.alloc_buffer((_Q,), pto.vmi.vreg_type(_L, pto.f32))
            value = pto.vmi.vbrc(pto.f32(1.0), size=_L)
            slots = [0]
            for q in pto.range(_Q):
                array[slots[0]] = value
                slots[0] = q

        text = _traced(lambda: kernel)
        # The loop-carried slot value must reach the access, so the index is a
        # block argument rather than a constant folded to 0.
        self.assertIn("scf.for", text)
        self.assertEqual(text.count("pto.local_array_set"), 1)
        index_line = next(line for line in text.splitlines() if "pto.local_array_set" in line)
        self.assertNotIn("pto.constant 0", index_line)

    def test_descriptor_bound_to_a_local_name(self):
        """A vreg type descriptor may be bound before the allocation."""

        @pto.jit(name="descriptor_name", kernel_kind="vector", target="a5", mode="explicit", insert_sync=False)
        def kernel(dst: pto.ptr(pto.f32, "gm")):
            element_type = pto.vmi.vreg_type(_L, pto.f32)
            array = pto.alloc_buffer((_Q,), element_type)
            value = pto.vmi.vbrc(pto.f32(1.0), size=_L)
            for q in pto.range(_Q, unroll="full"):
                array[q] = value

        text = _traced(lambda: kernel)
        self.assertEqual(text.count("pto.local_array_set"), 1)
        self.assertIn("scf.for", text)


    def test_descriptor_alias_of_a_local_name(self):
        """A descriptor may be rebound before the allocation."""

        @pto.jit(name="descriptor_alias", kernel_kind="vector", target="a5", mode="explicit", insert_sync=False)
        def kernel(dst: pto.ptr(pto.f32, "gm")):
            element_type = pto.vmi.vreg_type(_L, pto.f32)
            alias = element_type
            array = pto.alloc_buffer((_Q,), alias)
            value = pto.vmi.vbrc(pto.f32(1.0), size=_L)
            for q in pto.range(_Q, unroll="full"):
                array[q] = value

        text = _traced(lambda: kernel)
        self.assertEqual(text.count("pto.local_array_set"), 1)
        self.assertIn("scf.for", text)

if __name__ == "__main__":
    unittest.main()
