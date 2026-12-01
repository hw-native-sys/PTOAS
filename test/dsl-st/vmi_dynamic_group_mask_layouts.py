#!/usr/bin/env python3
# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Observe every physical predicate lane, including padding, through vsel and store."""

import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from common import auto_main, golden_output_case
from ptodsl import pto


def make_case(name, bits, lanes, group, count, layout, packets):
    # Each list gives the logical lanes in a layout part or a register-aligned slot packet.
    capacity = 2048 // bits
    chunks = []
    for packet in packets:
        for start in range(0, len(packet), capacity):
            ids = packet[start:start + capacity]
            values = np.zeros(capacity, dtype=f"int{bits}")
            values[:len(ids)] = ids % group < count
            chunks.append(values)
    golden = np.concatenate(chunks)
    physical = f"!pto.mask<b{bits}>"
    vector = f"!pto.vreg<{capacity}xi{bits}>"
    ub = f"!pto.ptr<i{bits}, ub>"
    gm = f"!pto.ptr<i{bits}, gm>"
    mask = f"!pto.vmi.mask<{lanes}xb{bits}, #pto.vmi.layout<{layout}>>"
    stores = []
    for i in range(len(chunks)):
        stores.append(f"""
        %offset{i} = arith.constant {i * capacity} : index
        %result{i} = pto.vsel %ones, %zeros, %parts#{i} : {vector}, {vector}, {physical} -> {vector}
        pto.vsts %result{i}, %ub[%offset{i}], %all : {vector}, {ub}, index, {physical}""")
    source = f"""
    module attributes {{pto.target_arch = "a5", pto.kernel_kind = #pto.kernel_kind<vector>}} {{
      func.func @{name}(%dst: {gm}, %count: index) attributes {{pto.kernel}} {{
        %addr = arith.constant 0 : i64
        %one = arith.constant 1 : i64
        %size = arith.constant {golden.nbytes} : i64
        %ub = pto.castptr %addr : i64 -> {ub}
        pto.vecscope {{
          %m = pto.vmi.create_group_mask %count {{num_groups = {lanes // group}, group_size = {group}}}
              : index -> {mask}
          %parts:{len(chunks)} = "pto.vmi.unpack"(%m) : ({mask}) -> ({', '.join([physical] * len(chunks))})
          %all = pto.pset_b{bits} "PAT_ALL" : {physical}
          %s1 = arith.constant 1 : i{bits}
          %s0 = arith.constant 0 : i{bits}
          %ones = pto.vdup %s1, %all : i{bits}, {physical} -> {vector}
          %zeros = pto.vdup %s0, %all : i{bits}, {physical} -> {vector}
          {''.join(stores)}
        }}
        pto.set_flag["PIPE_V", "PIPE_MTE3", "EVENT_ID0"]
        pto.wait_flag["PIPE_V", "PIPE_MTE3", "EVENT_ID0"]
        pto.mte_ub_gm %ub, %dst, %size nburst(%one, %size, %size) : {ub}, {gm}, i64, i64, i64, i64
        pto.barrier #pto.pipe<PIPE_ALL>
        return
      }}
    }}
    """
    dtype = {8: pto.i8, 16: pto.i16, 32: pto.i32}[bits]

    @pto.jit(name=name, backend="vpto", mode="explicit", source=source)
    def kernel(dst: pto.ptr(dtype, "gm"), active: pto.index):
        pass

    case = golden_output_case(name, kernel, inputs=[], expected=golden, launch_args=[count], rtol=0, atol=0)

    def run(device_inputs, launch_args, stream):
        # This fixture starts after layout assignment. The regular kernel entry expects surface VMI.
        build = Path(os.getenv("PTO_BUILD_DIR", Path(__file__).resolve().parents[2] / "build"))
        opt = shutil.which("pto-test-opt") or build / "tools/pto-test-opt/pto-test-opt"
        lowered = subprocess.run([opt, "-vmi-to-vpto"], input=source, text=True, stdout=subprocess.PIPE, check=True)

        @pto.jit(name=name, backend="vpto", mode="explicit", source=lowered.stdout)
        def physical_kernel(dst: pto.ptr(dtype, "gm"), active: pto.index):
            pass

        physical_kernel.compile()[1, stream](*device_inputs, *launch_args)

    case["run"] = run
    return case


ids = np.arange(544)
CASES = [
    make_case("group_mask_even_odd_tail", 8, 544, 32, 13, "deinterleaved = 2", [ids[::2], ids[1::2]]),
    make_case("group_mask_block_tail", 16, 288, 32, 19, "block_deinterleaved = 2",
              [part.reshape(-1) for part in (ids[:288].reshape(-1, 16)[::2], ids[:288].reshape(-1, 16)[1::2])]),
    make_case("group_mask_wide_slot_tail", 32, 192, 64, 45, "num_groups = 192, slots = 80",
              [ids[:80], ids[80:160], ids[160:192]]),
]
auto_main(globals())
