#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Function-local vreg array round trip on the device.

The kernel copies a tile from global memory into a function-local array of
`Q` logical vregs, then stores the slots back in reverse order. The element
indices are loop induction variables, so the array is only expressible because
`vmi-vreg-array-sroa` unrolls the index loops and promotes every element to its
own SSA value before layout assignment. A run-time element address is a
pre-lowering construct this target cannot express, so if the promotion stops
happening this kernel fails to compile instead of producing a wrong result.

The comparison is exact: the kernel moves the same bits it read, only the slot
order changes.
"""

import time

import numpy as np

from ptodsl import pto

#: Number of logical vregs held by the function-local array.
SLOTS = 4
#: Runtime shapes: 64 lanes is one full vreg, 128 lanes spans two.
LANES = (64, 128)
_DEVICE = "npu:0"


def _build_kernel(lanes: int):
    elements = SLOTS * lanes

    @pto.jit(
        name=f"vreg_array_slots_l{lanes}",
        target="a5",
        backend="vpto",
        kernel_kind="vector",
        mode="explicit",
        insert_sync=False,
    )
    def kernel(src: pto.ptr(pto.f32, "gm"), dst: pto.ptr(pto.f32, "gm")):
        src_ub = pto.castptr(pto.i64(0), pto.ptr(pto.f32, "ub"))
        dst_ub = pto.castptr(pto.i64(0x10000), pto.ptr(pto.f32, "ub"))
        pto.mte_gm_ub(
            src, src_ub, 0, elements * 4, nburst=(1, elements * 4, elements * 4)
        )
        pto.set_flag("MTE2", "V", event_id=0)
        pto.wait_flag("MTE2", "V", event_id=0)

        slots = pto.alloc_buffer((SLOTS,), pto.vmi.vreg_type(lanes, pto.f32))
        for q in pto.range(SLOTS):
            slots[q] = pto.vmi.vload(src_ub, q * lanes, size=lanes)
        for q in pto.range(SLOTS):
            pto.vmi.vstore(slots[SLOTS - 1 - q], dst_ub, q * lanes)

        pto.set_flag("V", "MTE3", event_id=0)
        pto.wait_flag("V", "MTE3", event_id=0)
        pto.mte_ub_gm(
            dst_ub, dst, elements * 4, nburst=(1, elements * 4, elements * 4)
        )
        pto.pipe_barrier(pto.Pipe.ALL)

    return kernel


def _init_runtime():
    import torch
    import torch_npu  # noqa: F401

    torch.npu.config.allow_internal_format = False
    torch_npu.npu.set_compile_mode(jit_compile=False)
    torch.npu.set_device(_DEVICE)
    return torch


def _npu_stream(torch):
    return torch.npu.current_stream()._as_parameter_  # noqa: SLF001


def _run_shape(torch, lanes: int):
    elements = SLOTS * lanes
    rng = np.random.default_rng(7)
    src = rng.standard_normal(elements).astype(np.float32)
    # The kernel reverses the slot order, so the whole tile is rotated by one slot.
    expected = src.reshape(SLOTS, lanes)[::-1].reshape(-1)

    src_dev = torch.from_numpy(src).to(_DEVICE)
    dst_dev = torch.from_numpy(np.zeros(elements, dtype=np.float32)).to(_DEVICE)

    start = time.perf_counter()
    compiled = _build_kernel(lanes).compile()
    compile_seconds = time.perf_counter() - start

    start = time.perf_counter()
    compiled[1, _npu_stream(torch)](src_dev.data_ptr(), dst_dev.data_ptr())
    torch.npu.synchronize()
    launch_seconds = time.perf_counter() - start

    out = dst_dev.cpu().numpy()
    np.testing.assert_array_equal(out, expected)
    print(
        f"PASS vreg-array-slots slots={SLOTS} lanes={lanes} "
        f"compile={compile_seconds:.3f}s launch={launch_seconds:.3f}s"
    )


def main():
    torch = _init_runtime()
    for lanes in LANES:
        _run_shape(torch, lanes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
