#!/usr/bin/env python3
# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exact DivPrecision dispatch for A5 row/column expand division."""

import json

import pytest

from ptoas.mlir.dialects import pto as pto_dialect
from ptoas.mlir.ir import Context

from ptodsl.tilelib import ScalarType, TileSpec, select
from ptodsl.tilelib._compiler_runtime import materialize

from TileOps.a5 import _expand_binary
from TileOps.a5.elementwise import div_dispatch


ROW = "pto.trowexpanddiv"
COL = "pto.tcolexpanddiv"


def _specs(op, dtype, *, tmp=False):
    if op == ROW:
        specs = {
            "src0": TileSpec(shape=(8, 64), dtype=ScalarType(dtype)),
            "src1": TileSpec(
                shape=(8, 1),
                dtype=ScalarType(dtype),
                valid_shape=(8, 1),
            ),
            "dst": TileSpec(shape=(8, 64), dtype=ScalarType(dtype)),
        }
    else:
        specs = {
            "src0": TileSpec(shape=(8, 64), dtype=ScalarType(dtype)),
            "src1": TileSpec(
                shape=(1, 64),
                dtype=ScalarType(dtype),
                valid_shape=(1, 64),
            ),
            "dst": TileSpec(shape=(8, 64), dtype=ScalarType(dtype)),
        }
    if tmp:
        specs["tmp"] = TileSpec(shape=(8, 64), dtype=ScalarType(dtype))
    return specs


def _render(op, dtype, selector, *, tmp=False):
    specs = _specs(op, dtype, tmp=tmp)
    context_attrs = {"precisionType": selector}
    descriptor = select(op, "a5", specs, context_attrs=context_attrs)
    text = descriptor.specialize(
        context_attrs=context_attrs, **specs
    ).mlir_text()
    return descriptor.name, text


def _op_counts(text):
    return {
        name: text.count(name)
        for name in ("pto.vdiv", "pto.vmula", "pto.vmul", "pto.vsel")
    }


def test_tmp_variant_is_selected_exactly_for_the_legacy_tmp_form():
    without_tmp, _ = _render(ROW, "f32", "default")
    with_tmp, _ = _render(ROW, "f32", "default", tmp=True)
    assert without_tmp == "template_trowexpanddiv"
    assert with_tmp == "template_trowexpanddiv_tmp"


def test_tmp_variant_accepts_a_different_floating_tmp_dtype():
    specs = _specs(ROW, "f32", tmp=True)
    specs["tmp"] = TileSpec(shape=(8, 64), dtype=ScalarType("f16"))
    descriptor = select(
        ROW, "a5", specs, context_attrs={"precisionType": "high_precision"}
    )
    assert descriptor.name == "template_trowexpanddiv_tmp"


def _wire_spec(shape, valid_shape=None, dtype="f32"):
    valid_shape = shape if valid_shape is None else valid_shape
    return {
        "kind": "tile",
        "shape": list(shape),
        "valid_shape": list(valid_shape),
        "dtype": dtype,
        "memory_space": "ub",
        "config": {"b_layout": "row_major", "s_layout": "none_box"},
    }


def test_bridge_materializes_the_legacy_tmp_form():
    specs = [
        _wire_spec((8, 64)),
        _wire_spec((8, 1)),
        _wire_spec((8, 64)),
        _wire_spec((8, 64)),
    ]
    context = Context()
    pto_dialect.register_dialect(context, load=True)
    module, entry = materialize(
        "a5",
        ROW,
        json.dumps(specs),
        json.dumps({"precisionType": "high_precision"}),
        None,
        context,
    )
    assert entry == "template_trowexpanddiv_tmp"
    assert module.operation.verify()
    assert "pto.vmula" not in str(module)


def test_expand_binary_routes_only_vdiv_through_the_shared_dispatch(monkeypatch):
    dispatched = []
    seen = {}

    def fake_divide(lhs, rhs, dtype, mask, precision):
        dispatched.append((lhs, rhs, dtype, mask, precision))
        seen.update(lhs=lhs, rhs=rhs, dtype=dtype, mask=mask, precision=precision)
        return "dispatched"

    monkeypatch.setattr(_expand_binary.div_dispatch, "divide", fake_divide)
    monkeypatch.setattr(
        _expand_binary.pto,
        "get_op_attr",
        lambda name, default=None: "precision_0ulp_ftz_true",
    )
    result = _expand_binary._binary_result(
        "lhs", "rhs", "mask", "f32", _expand_binary.pto.vdiv
    )
    assert result == "dispatched"
    assert seen == {
        "lhs": "lhs",
        "rhs": "rhs",
        "dtype": "f32",
        "mask": "mask",
        "precision": "precision_0ulp_ftz_true",
    }

    calls = []

    def native_op(lhs, rhs, mask):
        calls.append((lhs, rhs, mask))
        return "native"

    assert _expand_binary._binary_result(
        "lhs", "rhs", "mask", "f32", native_op
    ) == "native"
    assert calls == [("lhs", "rhs", "mask")]
    assert dispatched == [
        ("lhs", "rhs", "f32", "mask", "precision_0ulp_ftz_true")
    ]


@pytest.mark.parametrize(
    "selector",
    (
        "default",
        "intrinsic",
        "high_precision",
        "diff_compensation",
        "precision_1ulp_ftz_true",
        "precision_0ulp_ftz_true",
        "precision_0ulp_ftz_false",
        "precision_1ulp_ftz_false",
    ),
)
def test_expand_binary_forwards_every_selector_exactly(selector, monkeypatch):
    seen = []

    def fake_divide(*args):
        seen.append(args)
        return "dispatched"

    monkeypatch.setattr(_expand_binary.div_dispatch, "divide", fake_divide)
    monkeypatch.setattr(
        _expand_binary.pto,
        "get_op_attr",
        lambda name, default=None: selector,
    )
    assert _expand_binary._binary_result(
        "lhs", "rhs", "mask", "f32", _expand_binary.pto.vdiv
    ) == "dispatched"
    assert seen == [("lhs", "rhs", "f32", "mask", selector)]


@pytest.mark.parametrize("op", (ROW, COL))
def test_default_and_compensated_graphs_are_selector_specific(op):
    _, native = _render(op, "f32", "default")
    _, compensated = _render(op, "f32", "diff_compensation")
    _, zero_ulp = _render(op, "f32", "precision_0ulp_ftz_true")

    assert "pto.vdiv" in native
    assert "pto.vmula" not in native
    assert compensated == zero_ulp
    assert "pto.vmula" in compensated
    assert compensated != native


@pytest.mark.parametrize("op", (ROW, COL))
def test_f32_high_precision_keeps_the_legacy_graph(op):
    legacy_tmp = op == ROW
    _, legacy = _render(op, "f32", "high_precision", tmp=legacy_tmp)
    _, compensated = _render(op, "f32", "diff_compensation")
    assert "pto.vdiv" in legacy
    assert "pto.vmula" not in legacy
    assert "pto.vmula" in compensated
    assert legacy != compensated


@pytest.mark.parametrize("op", (ROW, COL))
def test_f16_one_ulp_false_matches_the_legacy_high_precision_graph(op):
    legacy_tmp = op == ROW
    _, one_ulp = _render(
        op, "f16", "precision_1ulp_ftz_false", tmp=legacy_tmp
    )
    _, legacy = _render(op, "f16", "high_precision", tmp=legacy_tmp)
    assert _op_counts(one_ulp) == _op_counts(legacy)


def test_column_integer_division_ignores_the_selector():
    _, native = _render(COL, "i32", "default")
    for selector in ("high_precision", "diff_compensation",
                     "precision_0ulp_ftz_false"):
        _, other = _render(COL, "i32", selector)
        assert other == native


@pytest.mark.parametrize("op", (ROW, COL))
@pytest.mark.parametrize(
    ("dtype", "selector"),
    (
        ("f32", "precision_0ulp_ftz_false"),
        ("f32", "precision_1ulp_ftz_false"),
        ("f16", "precision_0ulp_ftz_true"),
        ("f16", "precision_0ulp_ftz_false"),
    ),
)
def test_unsupported_selector_fails_with_the_shared_boundary(
    op, dtype, selector
):
    with pytest.raises(ValueError, match="A5 tile division"):
        _render(op, dtype, selector)


def test_shared_dispatch_diagnostics_name_the_boundary():
    with pytest.raises(ValueError, match="mainline IEEE-754 SoftOps helper"):
        div_dispatch.divide(None, None, "f32", None, "precision_0ulp_ftz_false")
    with pytest.raises(ValueError, match="is f32-only"):
        div_dispatch.divide(None, None, "f16", None, "precision_0ulp_ftz_true")
