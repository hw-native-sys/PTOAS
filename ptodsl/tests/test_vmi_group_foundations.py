#!/usr/bin/env python3
# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from ptodsl import pto


@pto.jit(target="a5", backend="vpto", mode="explicit")
def legal_group_probe():
    src = pto.alloc_tile(shape=[1, 64], dtype=pto.f32)
    dst = pto.alloc_tile(shape=[1, 64], dtype=pto.f32)
    offset = pto.const(0, dtype=pto.index)
    stride = pto.const(4, dtype=pto.index)
    mask = pto.vmi.create_mask(16, size=64, group=4)
    value = pto.vmi.vload(src.as_ptr(), offset, size=64, group=4, stride=stride)
    slots = pto.vmi.vcmax(value, mask, group=4)
    dense = pto.vmi.vbrc(slots, size=64, group=4)
    pto.vmi.vstore(dense, dst.as_ptr(), offset, group=4, stride=stride)


@pto.jit(target="a5", backend="vpto", mode="explicit")
def legal_mask_arbitrary_group_probe():
    mask = pto.vmi.create_mask(7, size=256, group=16)
    zero = pto.vmi.vbrc(pto.f32(0.0), size=256)
    one = pto.vmi.vbrc(pto.f32(1.0), size=256)
    _ = pto.vmi.vsel(mask, zero, one)


@pto.jit(target="a5", backend="vpto", mode="explicit")
def invalid_group_probe():
    _ = pto.vmi.create_mask(1, size=64, group=3)


@pto.jit(target="a5", backend="vpto", mode="explicit")
def invalid_reduce_group_probe():
    value = pto.vmi.vbrc(pto.f32(0.0), size=64)
    mask = pto.vmi.create_mask(64, size=64)
    _ = pto.vmi.vcmax(value, mask, group=16)


@pto.jit(target="a5", backend="vpto", mode="explicit")
def invalid_reinterpret_lane_count_probe():
    # 8xf32 (256 bits) -> si8 must derive 32 lanes, which is outside the legal
    # lane-count domain; the derivation must not bypass the constructor whitelist.
    value = pto.vmi.vbrc(pto.f32(0.0), size=8)
    _ = pto.vmi.vinterpret_cast(value, pto.si8)


def _parse_vreg_type(lanes):
    return pto.vmi.vreg_type(lanes, pto.f32)


def _reject_lane_type(factory, lanes, kind):
    try:
        factory(lanes)
    except ValueError as exc:
        assert "1, 2, 4, 8, 64, 128, 256" in str(exc)
    else:
        raise AssertionError(f"PTODSL VMI {kind} must reject lanes={lanes}")


def _check_lane_types() -> None:
    for lanes in (1, 2, 4, 8, 64, 128, 256):
        pto.vmi.vreg_type(lanes, pto.f32)
        pto.vmi.mask_type(lanes)
    for lanes in (3, 16, 32, 512):
        _reject_lane_type(_parse_vreg_type, lanes, "vreg")
        _reject_lane_type(pto.vmi.mask_type, lanes, "mask")


def _check_legal_group_lowering() -> None:
    text = legal_group_probe.compile().mlir_text()
    for spelling in (
        "pto.vmi.create_group_mask",
        "pto.vmi.vload",
        "pto.vmi.vcmax",
        "pto.vmi.vbrc",
        "pto.vmi.vstore",
    ):
        assert spelling in text
    assert text.count("group = 4") >= 4


def _check_legal_mask_group_lowering() -> None:
    mask_text = legal_mask_arbitrary_group_probe.compile().mlir_text()
    assert "pto.vmi.create_group_mask" in mask_text
    assert "num_groups = 16" in mask_text
    assert "group_size = 16" in mask_text
    assert "pto.vmi.vsel" in mask_text


def _assert_compile_error(probe, message, reason) -> None:
    try:
        probe.compile()
    except ValueError as exc:
        assert message in str(exc)
    else:
        raise AssertionError(reason)


def _check_invalid_groups() -> None:
    _assert_compile_error(
        invalid_group_probe,
        "size to be divisible by group",
        "grouped mask must reject a group that does not divide size",
    )
    _assert_compile_error(
        invalid_reduce_group_probe,
        "group to be one of 1, 2, 4, 8",
        "PTODSL grouped reduce must reject group=16",
    )
    _assert_compile_error(
        invalid_reinterpret_lane_count_probe,
        "1, 2, 4, 8, 64, 128, 256",
        "PTODSL vinterpret_cast must reject a derived lane count outside "
        "1, 2, 4, 8, 64, 128, 256",
    )


def _check_layout_change_rejection() -> None:
    # A bit-reinterpretation that changes the lane count must not silently
    # reuse the source layout (group/slot counts are tied to the source lanes).
    from types import SimpleNamespace

    from ptoas.mlir.dialects import pto as _pto
    from ptoas.mlir.ir import Attribute, Context, F32Type
    from ptodsl._vmi_namespace import _derive_vinterpret_cast_result_type

    with Context() as ctx:
        _pto.register_dialect(ctx)
        layout = Attribute.parse("#pto.vmi.layout<deinterleaved = 2>")
        source_type = _pto.VMIVRegType.get(64, F32Type.get(), layout=layout)
        try:
            _derive_vinterpret_cast_result_type(
                SimpleNamespace(type=source_type), pto.f16, context="test"
            )
        except TypeError as exc:
            assert "layout" in str(exc)
        else:
            raise AssertionError(
                "vinterpret_cast across a lane-count change must reject a "
                "layout-assigned source"
            )


def main() -> None:
    _check_lane_types()
    _check_legal_group_lowering()
    _check_legal_mask_group_lowering()
    _check_invalid_groups()
    _check_layout_change_rejection()


if __name__ == "__main__":
    main()
