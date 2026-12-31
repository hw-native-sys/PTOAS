#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Unit tests for the tile-native compute bindings.

The wrappers forward their parameters to the generated PTO bindings.  These
tests pin the dispatch surface – namespace exposure, positional forwarding,
and enum-token normalization – without building real MLIR modules.

Sibling of ``test_vector_cube_ops.py``: mock-level wiring tests for new tile
ops belong next to the existing ones there, but that file is close to the
2000-nbnc-line limit enforced by CodeCheck, so these tests live in their own
file.  The ``patch_ops`` below is a local two-module variant of the
family-wide seam defined in ``test_vector_cube_ops.py``.
"""

import unittest
from contextlib import ExitStack, contextmanager
from unittest.mock import MagicMock, patch

from ptodsl import pto
import ptodsl._ops as _ops
import ptodsl._ops_tile as _ops_tile
from ptodsl._context import make_context

_OPS_FAMILY = (_ops, _ops_tile)


@contextmanager
def patch_ops(name, **kwargs):
    """Patch ``name`` on every ``_ops``-family module that binds it.

    A local variant of the family-wide seam in ``test_vector_cube_ops``;
    the tile-native wrappers live in ``_ops``/``_ops_tile`` only.
    """
    mock = MagicMock(**kwargs)
    with ExitStack() as stack:
        targets = [module for module in _OPS_FAMILY if hasattr(module, name)]
        assert targets, f"no _ops-family module binds {name!r}"
        for module in targets:
            stack.enter_context(patch.object(module, name, mock))
        yield mock


def identity(value):
    return value


class TileNativeOpsTest(unittest.TestCase):
    def test_tile_native_compute_names_are_exposed(self):
        preferred_names = [
            "addc", "subc", "addsc", "subsc", "axpy",
            "pow", "pows",
            "interleave", "deinterleave", "concatidx",
            "partsel", "partargmax", "partargmin",
            "mgather", "mscatter",
            "quant", "quant_mx",
            "prefetch",
        ]

        for name in preferred_names:
            with self.subTest(name=name):
                self.assertTrue(hasattr(pto.tile, name), name)

    def test_retired_tile_sync_is_not_exposed(self):
        self.assertFalse(hasattr(pto.tile, "sync"))
        self.assertFalse(hasattr(_ops, "tsync"))

    def test_tile_native_compute_wrappers_dispatch_to_generated_ops(self):
        a, b, c, d = (object() for _ in range(4))
        scalar, idx0, idx1 = object(), object(), object()

        dispatch_cases = [
            ("taddc", (a, b, c, d), {}, (a, b, c, d)),
            ("tsubc", (a, b, c, d), {}, (a, b, c, d)),
            ("taddsc", (a, scalar, b, d), {}, (a, "coerced", b, d)),
            ("tsubsc", (a, scalar, b, d), {}, (a, "coerced", b, d)),
            ("taxpy", (a, scalar, d), {}, (a, "coerced", d)),
            ("tpow", (a, b, d), {}, (a, b, d)),
            ("tpows", (a, scalar, d), {}, (a, "coerced", d)),
            ("tinterleave", (a, b, c, d), {}, (a, b, c, d)),
            ("tdeinterleave", (a, c, d), {}, ([a], [c, d])),
            ("tdeinterleave", (a, c, d), {"src1": b}, ([a, b], [c, d])),
            ("tconcatidx", (a, b, idx0, idx1, d), {}, (a, b, idx0, idx1, d)),
            ("tpartargmax", (a, b, idx0, idx1, c, d), {}, (a, b, idx0, idx1, c, d)),
            ("tpartargmin", (a, b, idx0, idx1, c, d), {}, (a, b, idx0, idx1, c, d)),
            ("tpartsel", (a, b, c, d), {}, (a, b, c, d)),
            ("tprefetch", (a, d), {}, (a, d)),
            ("tquant", (a, b, d, "INT8_SYM"), {}, (a, b, d, "attr:INT8_SYM")),
            ("tquant_mx", (a, d, b, c, d, "MXFP8"), {}, (a, d, b, c, d, "attr:MXFP8")),
            ("mgather", (a, idx0, d), {"coalesce": "row"}, (a, idx0, d, "attr:row")),
            ("mscatter", (a, idx0, d), {}, (a, idx0, d)),
        ]

        with patch_ops("unwrap_surface_value", side_effect=identity), \
             patch_ops("_coerce_tile_scalar_operand",
                       side_effect=lambda tile, value, *, context: "coerced"), \
             patch_ops("_normalize_enum_attr",
                       side_effect=lambda value, *, enum_cls, attr_cls, context: f"attr:{value}"), \
             patch_ops("_parse_pto_enum_attr",
                       side_effect=lambda value, *, attr_name, tokens, context: f"attr:{value}"), \
             patch_ops("_resolve_selection_tmp",
                       side_effect=lambda dst, tmp, *, context: "resolved_tmp"), \
             patch_ops("_pto") as pto_mod:
            for func_name, args, kwargs, expected_call in dispatch_cases:
                with self.subTest(func=func_name, kwargs=sorted(kwargs)):
                    builder = getattr(pto_mod, func_name)
                    getattr(_ops, func_name)(*args, **kwargs)
                    self.assertEqual(builder.call_args.args, expected_call)

    def test_mscatter_optional_controls_forward_normalized_attrs(self):
        a, idx, mem = object(), object(), object()

        with patch_ops("unwrap_surface_value", side_effect=identity), \
             patch_ops("_normalize_enum_attr",
                       side_effect=lambda value, *, enum_cls, attr_cls, context: f"attr:{value}"), \
             patch_ops("_parse_pto_enum_attr",
                       side_effect=lambda value, *, attr_name, tokens, context: f"parsed:{value}"), \
             patch_ops("_pto") as pto_mod:
            _ops.mscatter(
                a, idx, mem,
                coalesce="elem",
                atomic_op="add",
                oob="skip",
                conflict="last",
            )
        self.assertEqual(pto_mod.mscatter.call_args.args, (a, idx, mem))
        self.assertEqual(
            pto_mod.mscatter.call_args.kwargs,
            {
                "coalesce": "attr:elem",
                "scatter_atomic_op": "parsed:add",
                "scatter_oob": "parsed:skip",
                "scatter_conflict": "parsed:last",
            },
        )

    def test_tile_native_enum_tokens_are_parsed_and_forwarded(self):
        base, exp, dst = object(), object(), object()

        with make_context(), \
             patch_ops("unwrap_surface_value", side_effect=identity), \
             patch("ptodsl._ops_tile._pto.tpow") as tpow_builder:
            _ops.tpow(base, exp, dst, precision="high_precision")
        forwarded = tpow_builder.call_args.kwargs["precision_type"]
        self.assertIn("pow_precision", str(forwarded))
        self.assertIn("high_precision", str(forwarded))

        with make_context(), \
             patch_ops("unwrap_surface_value", side_effect=identity), \
             patch("ptodsl._ops_tile._pto.mgather") as mgather_builder:
            _ops.mgather(object(), object(), object(), coalesce="row", gather_oob="clamp")
        self.assertIn("gather_oob", str(mgather_builder.call_args.kwargs["gather_oob"]))
        self.assertIn("clamp", str(mgather_builder.call_args.kwargs["gather_oob"]))

        with make_context(), \
             patch_ops("unwrap_surface_value", side_effect=identity), \
             patch("ptodsl._ops_tile._pto.tquant") as tquant_builder:
            _ops.tquant(object(), object(), object(), "int8_sym")
        self.assertIn("INT8_SYM", str(tquant_builder.call_args.args[3]))

    def test_tile_native_enum_tokens_reject_unknown_values(self):
        invokers = [
            lambda: _ops.tpow(object(), object(), object(), precision="bogus"),
            lambda: _ops.mgather(object(), object(), object(), coalesce="row", gather_oob="bogus"),
            lambda: _ops.tquant(object(), object(), object(), "int4"),
        ]

        with make_context(), patch_ops("unwrap_surface_value", side_effect=identity):
            for invoke in invokers:
                with self.subTest(invoke=invoke), self.assertRaises(ValueError):
                    invoke()


if __name__ == "__main__":
    unittest.main()
