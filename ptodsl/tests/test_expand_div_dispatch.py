#!/usr/bin/env python3
# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise expand division dispatch through public TileLib specialization."""

import pytest

from ptodsl.tilelib import ScalarType, TileSpec, select

ROW = "pto.trowexpanddiv"
COL = "pto.tcolexpanddiv"


def _render(op, dtype, selector):
    broadcast_shape = (8, 1) if op == ROW else (1, 64)
    specs = {
        "src0": TileSpec(shape=(8, 64), dtype=ScalarType(dtype)),
        "src1": TileSpec(shape=broadcast_shape, dtype=ScalarType(dtype), valid_shape=broadcast_shape),
        "dst": TileSpec(shape=(8, 64), dtype=ScalarType(dtype)),
    }
    attrs = {"precisionType": selector}
    descriptor = select(op, "a5", specs, context_attrs=attrs)
    return descriptor.specialize(context_attrs=attrs, **specs).mlir_text()


@pytest.mark.parametrize("op", (ROW, COL))
@pytest.mark.parametrize("selector", ("intrinsic", "precision_1ulp_ftz_true"))
def test_native_selectors_use_hardware_divide(op, selector):
    text = _render(op, "f32", selector)
    assert "pto.vdiv" in text
    assert "pto.vmula" not in text


@pytest.mark.parametrize("op", (ROW, COL))
def test_compensated_selectors_share_the_residual_graph(op):
    compensated = _render(op, "f32", "diff_compensation")
    zero_ulp = _render(op, "f32", "precision_0ulp_ftz_true")
    assert compensated == zero_ulp
    assert "pto.vmula" in compensated


@pytest.mark.parametrize("op", (ROW, COL))
@pytest.mark.parametrize("selector", ("precision_0ulp_ftz_false", "precision_1ulp_ftz_false"))
def test_f32_ftz_false_selectors_normalize_subnormals(op, selector):
    text = _render(op, "f32", selector)
    assert "pto.vdiv" in text
    assert "pto.vshl" in text
    assert "pto.vshr" in text
    assert ("pto.vmula" in text) == (selector == "precision_0ulp_ftz_false")


@pytest.mark.parametrize("op", (ROW, COL))
def test_f16_one_ulp_false_expands_software_division(op):
    native = _render(op, "f16", "intrinsic")
    software = _render(op, "f16", "precision_1ulp_ftz_false")
    assert software != native
    assert "pto.vshrs" in software
    assert "pto.vsel" in software


@pytest.mark.parametrize("op", (ROW, COL))
@pytest.mark.parametrize("selector", ("precision_0ulp_ftz_true", "precision_0ulp_ftz_false"))
def test_f16_rejects_f32_only_selectors(op, selector):
    with pytest.raises(ValueError, match="is f32-only"):
        _render(op, "f16", selector)


def test_column_integer_division_ignores_float_precision_selectors():
    native = _render(COL, "i32", "intrinsic")
    for selector in ("diff_compensation", "precision_0ulp_ftz_false", "precision_1ulp_ftz_false"):
        assert _render(COL, "i32", selector) == native
