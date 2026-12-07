#!/usr/bin/env python3
# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared body for the nine pto.ttrans runtime shapes split out of ttrans/kernel.py."""

import zlib

import numpy as np

from ptodsl import pto


_DEVICE = "npu:0"


def _ttrans_body(src_ptr, dst_ptr, *, rows, cols, dtype):
    src_view = pto.make_tensor_view(src_ptr, shape=[rows, cols], strides=[cols, 1])
    dst_view = pto.make_tensor_view(dst_ptr, shape=[cols, rows], strides=[rows, 1])
    src = pto.alloc_tile(
        shape=[rows, cols], dtype=dtype, valid_shape=[rows, cols], blayout="RowMajor"
    )
    tmp = pto.alloc_tile(
        shape=[rows, cols], dtype=dtype, valid_shape=[rows, cols], blayout="RowMajor"
    )
    dst = pto.alloc_tile(
        shape=[cols, rows], dtype=dtype, valid_shape=[cols, rows], blayout="RowMajor"
    )
    pto.tile.load(src_view, src)
    pto.tile.transpose(src, tmp, dst)
    pto.tile.store(dst, dst_view)


def _make_ttrans_kernel(name, dtype, rows, cols):
    @pto.jit(name=name, target="a5")
    def _kernel(
        src_ptr: pto.ptr(dtype, "gm"),
        dst_ptr: pto.ptr(dtype, "gm"),
    ):
        _ttrans_body(src_ptr, dst_ptr, rows=rows, cols=cols, dtype=dtype)

    return _kernel


def _make_source(name, np_dtype, rows, cols):
    rng = np.random.default_rng(zlib.crc32(name.encode("utf-8")))
    if np_dtype == np.float16:
        return rng.uniform(-4.0, 4.0, size=(rows, cols)).astype(np.float16)
    if np_dtype == np.uint8:
        return rng.integers(0, 256, size=(rows, cols)).astype(np.uint8)
    return rng.integers(-100, 101, size=(rows, cols)).astype(np.int8)


def _init_runtime():
    import torch
    import torch_npu  # noqa: F401

    torch.npu.config.allow_internal_format = False
    torch_npu.npu.set_compile_mode(jit_compile=False)
    torch.npu.set_device(_DEVICE)
    return torch


def run_shape(name, dtype, np_dtype, rows, cols):
    torch = _init_runtime()
    src = _make_source(name, np_dtype, rows, cols)
    golden = np.ascontiguousarray(src.T)

    src_dev = torch.from_numpy(src).to(_DEVICE)
    dst_dev = torch.from_numpy(np.zeros((cols, rows), dtype=np_dtype)).to(_DEVICE)

    compiled = _make_ttrans_kernel(name, dtype, rows, cols).compile()
    stream = torch.npu.current_stream()._as_parameter_  # noqa: SLF001
    compiled[1, stream](src_dev.data_ptr(), dst_dev.data_ptr())
    torch.npu.synchronize()

    out = dst_dev.cpu().numpy()
    mismatched = int((out != golden).sum())
    ok = mismatched == 0
    print(
        f"{'PASS' if ok else 'FAIL'} {name} shape={rows}x{cols} "
        f"mismatched={mismatched}/{out.size}"
    )
    if not ok:
        print(f"  golden row0: {golden[0, :8].tolist()}")
        print(f"  actual row0: {out[0, :8].tolist()}")
    return 0 if ok else 1
