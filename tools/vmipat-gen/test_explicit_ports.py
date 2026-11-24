# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Explicit variadic port declarations for large finite arities."""

import unittest

from vmipat_framework import N, Registry, Scalar, VReg


CHANNEL = VReg[1, "f32", "contiguous"]
RESULT = VReg[8, "f32", "contiguous"]


class ExplicitPortsTest(unittest.TestCase):
    def setUp(self):
        self.registry = Registry((1, 2, 4, 8, 64, 128, 256))

    def test_scalar_domains_expand_independently(self):
        @self.registry.pattern("test.address", N=(1, 2), attrs={"mode": (0, 1)})
        def address(offset: Scalar[("index", "i32", "i64")],
                    stride: Scalar[("i16", "index")],
                    length: Scalar["index"], mode) -> ():
            return ()

        self.assertEqual(len(self.registry.rules), 24)
        self.assertEqual(len({rule.pattern for rule in self.registry.rules}), 24)
        self.assertEqual({rule.sources[0].type for rule in self.registry.rules},
                         {"index", "i32", "i64"})
        self.assertTrue(all(rule.sources[2] == Scalar["index"]
                            for rule in self.registry.rules))

    def test_scalar_domain_validation(self):
        for types in ((), ("i32", "i32"), ("i32", ""), ("i32", None)):
            with self.subTest(types=types), self.assertRaises(ValueError):
                Scalar[types]
        with self.assertRaises(ValueError):
            @self.registry.pattern("test.result", N=(1,))
            def result() -> Scalar[("i32", "i64")]:
                return ()

    def test_variadic_merge_declares_all_sources(self):
        seen = []

        @self.registry.pattern("pto.vmi.channel_merge", N=(8,),
                               sources=(CHANNEL,) * 8, results=RESULT,
                               name="explicit_merge8")
        def merge(*parts):
            seen.extend(parts)
            return RESULT

        self.assertEqual(len(self.registry.rules), 1)
        rule = self.registry.rules[0]
        self.assertEqual(len(rule.sources), 8)
        self.assertEqual(rule.results, (RESULT,))
        dummy = tuple(f"p{index}" for index in range(8))
        rule.emit(dummy, tuple((value,) for value in dummy))
        self.assertEqual(seen, [(value,) for value in dummy])

    def test_variadic_split_declares_all_results(self):
        channel = VReg[1, "f32", "contiguous"]
        source = VReg[8, "f32", "contiguous"]

        @self.registry.pattern("pto.vmi.channel_split", N=(8,),
                               sources=source, results=(channel,) * 8,
                               name="explicit_split8")
        def split(src):
            return src

        rule = self.registry.rules[0]
        self.assertEqual(len(rule.sources), 1)
        self.assertEqual(len(rule.results), 8)
        rule.emit(("packet",), (("packet",),))

    def test_annotated_operands_reject_explicit_sources(self):
        with self.assertRaisesRegex(TypeError, "annotated operands"):

            @self.registry.pattern("pto.vmi.channel_merge", N=(8,),
                                   sources=(CHANNEL,) * 8, results=RESULT)
            def merge(src: CHANNEL):
                return src

    def test_symbolic_count_is_accepted(self):
        channel = VReg[N, "f32", "contiguous"]

        @self.registry.pattern("pto.vmi.channel_merge", N=(8, 64),
                               sources=(channel,) * 8, results=RESULT,
                               name="explicit_symbolic")
        def merge(*parts):
            return parts[0]

        self.assertEqual([rule.count for rule in self.registry.rules], [8, 64])

    def test_zero_ports(self):
        @self.registry.pattern("test.empty", N=(1,), sources=(), results=())
        def empty():
            return ()

        self.assertEqual(self.registry.rules[0].emit((), ()), ())

    def test_reject_return_annotation_override(self):
        with self.assertRaisesRegex(TypeError, "return annotation"):
            @self.registry.pattern("test.dual", N=(1,),
                                   sources=CHANNEL, results=RESULT)
            def dual(src) -> CHANNEL:
                return src
        self.assertEqual(self.registry.rules, [])

    def test_reject_incompatible_signatures(self):
        def missing(src, extra):
            return src

        def excess():
            return ()

        def keyword_only(*, src):
            return src

        for lowering in (missing, excess, keyword_only):
            with self.subTest(lowering=lowering.__name__):
                with self.assertRaises(TypeError):
                    self.registry.pattern("test.bad", N=(1,),
                                          sources=CHANNEL, results=RESULT)(lowering)
        self.assertEqual(self.registry.rules, [])

    def test_explicit_sources_bind_named_attribute(self):
        @self.registry.pattern("test.attr", N=(1,), sources=CHANNEL,
                               results=CHANNEL, attrs={"mode": (0, 1)})
        def lower(src, *, mode):
            return src, mode

        self.assertEqual(self.registry.rules[1].emit(("v",), (("v",),)),
                         (("v",), 1))

    def test_reject_positional_only_attribute(self):
        with self.assertRaises(TypeError):
            @self.registry.pattern("test.attr", N=(1,), sources=CHANNEL,
                                   results=CHANNEL, attrs={"mode": 0})
            def lower(src, mode, /):
                return src
        self.assertEqual(self.registry.rules, [])


if __name__ == "__main__":
    unittest.main()
