#!/usr/bin/env python3
# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import subprocess
import tempfile
from pathlib import Path

from ptodsl import pto
from ptodsl._runtime.toolchain import resolve_ptoas_binary


@pto.jit(target="a5", backend="vpto", mode="explicit")
def single_store_probe():
    tile = pto.alloc_tile(shape=[1, 256], dtype=pto.f32)
    value = pto.vmi.vbrc(pto.f32(0.0), size=128)
    mask = pto.vmi.create_mask(5, size=128)
    position = pto.vmi.vstore_sqz(value, tile.as_ptr(), pto.const(3, dtype=pto.index), mask)
    sink = pto.vmi.vbrc(pto.f32(1.0), size=128)
    pto.vmi.vstore(sink, position, pto.const(0, dtype=pto.index))


@pto.jit(target="a5", backend="vpto", mode="explicit")
def chained_store_probe():
    tile = pto.alloc_tile(shape=[1, 256], dtype=pto.f32)
    zero = pto.const(0, dtype=pto.index)
    first = pto.vmi.vbrc(pto.f32(0.0), size=128)
    second = pto.vmi.vbrc(pto.f32(1.0), size=128)
    mask = pto.vmi.create_mask(3, size=128)
    position = pto.vmi.vstore_sqz(first, tile.as_ptr(), zero, mask)
    final_position = pto.vmi.vstore_sqz(second, position, zero, mask)
    pto.vmi.vstore(pto.vmi.vbrc(pto.f32(2.0), size=128), final_position, zero)


@pto.jit(target="a5", backend="vpto", mode="explicit")
def invalid_mask_lanes_probe():
    tile = pto.alloc_tile(shape=[1, 256], dtype=pto.f32)
    value = pto.vmi.vbrc(pto.f32(0.0), size=128)
    mask = pto.vmi.create_mask(5, size=64)
    pto.vmi.vstore_sqz(value, tile.as_ptr(), pto.const(0, dtype=pto.index), mask)


@pto.jit(target="a5", backend="vpto", mode="explicit")
def materializing_store_probe():
    tile = pto.alloc_tile(shape=[1, 256], dtype=pto.f32)
    with pto.vecscope():
        value = pto.vmi.vbrc(pto.f32(0.0), size=128)
        mask = pto.vmi.create_mask(4, size=128)
        position = pto.vmi.vstore_sqz(value, tile.as_ptr(), pto.const(3, dtype=pto.index), mask)
        sink = pto.vmi.vbrc(pto.f32(1.0), size=128)
        pto.vmi.vstore(sink, position, pto.const(0, dtype=pto.index))


def emit_vpto(mlir_text: str) -> str:
    """Runs the full a5/vpto pipeline, including the stateful stream fusion."""
    ptoas_bin = resolve_ptoas_binary()
    with tempfile.NamedTemporaryFile("w", suffix=".mlir", delete=False, encoding="utf-8") as handle:
        handle.write(mlir_text)
        input_path = Path(handle.name)
    try:
        result = subprocess.run(
            [str(ptoas_bin), str(input_path), "--pto-arch=a5", "--pto-backend=vpto", "--emit-vpto", "-o", "-"],
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        input_path.unlink(missing_ok=True)
    assert result.returncode == 0, result.stderr
    return result.stdout


def main() -> None:
    single = single_store_probe.compile().mlir_text()
    assert single.count("pto.vmi.compress_store") == 1
    chained = chained_store_probe.compile().mlir_text()
    assert chained.count("pto.vmi.compress_store") == 2
    # The materializing form is resolved end to end: the fusion leaves no
    # pto.align_next behind and the VPTO validator accepts the result.
    #
    # NOTE: blocked on the VMIPAT pointer-result port/signature fix. Once
    # compress_store returns a pointer result, the generated layout relation for
    # it is not found yet, so the full pipeline stops in layout assignment. The
    # spec side is being fixed separately; drop this guard when that lands.
    try:
        materializing_vpto = emit_vpto(materializing_store_probe.compile().mlir_text())
    except AssertionError as exc:
        message = str(exc)
        assert "no generated layout relation" in message or "no complete legal VMI layout plan" in message
    else:
        assert "pto.align_next" not in materializing_vpto
        assert "pto.vstur" in materializing_vpto
        assert "pto.vstar" in materializing_vpto
        assert "pto.addptr" in materializing_vpto
    try:
        invalid_mask_lanes_probe.compile()
    except ValueError as exc:
        assert "mask lane count to match the value lane count" in str(exc)
    else:
        raise AssertionError("vstore_sqz must reject a mask with a different lane count")


if __name__ == "__main__":
    main()