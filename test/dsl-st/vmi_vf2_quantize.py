#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Full VF2 automatic synchronization, including dynamic fast/fallback paths."""

from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from common import auto_main, assert_close
from ptoas import _core
from ptoas.mlir import ir
from ptoas.mlir.dialects import arith, scf
from ptoas.mlir.dialects import pto as pto_ir
from ptodsl import pto


PTOAS_FLAGS = ("--enable-vecscope-mem-bar=true", "--vmi-fastmath=false")

SOURCE = r'''
module attributes {pto.target_arch = "a5", pto.backend = "vpto"} {
  func.func @vf2_quantize_runtime(%src: !pto.ptr<bf16, gm>, %dst: !pto.ptr<ui8, gm>,
        %n: i32) attributes {pto.kernel} {
  %rows = arith.index_cast %n : i32 to index
  %zero64 = arith.constant 0 : i64
  %sourceAddress = arith.constant 8704 : i64
  %sourceBytes = arith.constant 9216 : i64
  %outputBytes = arith.constant 8704 : i64
  %one64 = arith.constant 1 : i64
  %base = pto.castptr %zero64 : i64 -> !pto.ptr<ui8, ub>
  %ubsrc = pto.castptr %sourceAddress : i64 -> !pto.ptr<bf16, ub>
  pto.section.vector {
  pto.mte_gm_ub %src, %ubsrc, %zero64, %sourceBytes
    nburst(%one64, %sourceBytes, %sourceBytes)
    : !pto.ptr<bf16, gm>, !pto.ptr<bf16, ub>, i64, i64, i64, i64, i64
  pto.set_flag["PIPE_MTE2", "PIPE_V", "EVENT_ID0"]
  pto.wait_flag["PIPE_MTE2", "PIPE_V", "EVENT_ID0"]
  %c12288_i64 = arith.constant 12288 : i64
  %c14848_i64 = arith.constant 14848 : i64
  %c12800_i64 = arith.constant 12800 : i64
  %c8192_i64 = arith.constant 8192 : i64
  %c1_index = arith.constant 1 : index
  %c4096_index = arith.constant 4096 : index
  %c0_i64 = arith.constant 0 : i64
  %c256_index = arith.constant 256 : index
  %c512_index = arith.constant 512 : index
  %c32_index = arith.constant 32 : index
  %0 = arith.constant 0 : i32
  %c0_ui32 = builtin.unrealized_conversion_cast %0 : i32 to ui32
  %c4_i16 = arith.constant 4 : i16
  %c0_index = arith.constant 0 : index
  %c4_index = arith.constant 4 : index
  %c128_index = arith.constant 128 : index
  %4 = arith.constant 32767 : i16
  %c32767_ui16 = builtin.unrealized_conversion_cast %4 : i16 to ui16
  %c8_index = arith.constant 8 : index
  %cst_17 = arith.constant 1.66666666666666657e-01 : f32
  %cst_18 = arith.constant 1.95312500000000000e-03 : f32
  %c64_index = arith.constant 64 : index
  %c0_i32 = arith.constant 0 : i32
  %cst_21 = arith.constant 2.50000000000000000e-01 : f32
  %c1_i32 = arith.constant 1 : i32
  %cst_23 = arith.constant 7.50000000000000000e-01 : f32
  %c2_i32 = arith.constant 2 : i32
  %cst_25 = arith.constant 1.25000000000000000e+00 : f32
  %c3_i32 = arith.constant 3 : i32
  %cst_27 = arith.constant 1.75000000000000000e+00 : f32
  %c4_i32 = arith.constant 4 : i32
  %cst_29 = arith.constant 2.50000000000000000e+00 : f32
  %c5_i32 = arith.constant 5 : i32
  %cst_31 = arith.constant 3.50000000000000000e+00 : f32
  %c6_i32 = arith.constant 6 : i32
  %cst_33 = arith.constant 5.00000000000000000e+00 : f32
  %c7_i32 = arith.constant 7 : i32
  %c28_i16 = arith.constant 28 : i16
  %c8_i32 = arith.constant 8 : i32
  %bfbase = pto.castptr %base : !pto.ptr<ui8, ub> -> !pto.ptr<bf16, ub>
  %fbase = pto.castptr %base : !pto.ptr<ui8, ub> -> !pto.ptr<f32, ub>
  %source_off = arith.constant 4352 : index
  %maxima_off = arith.constant 2048 : index
  %rounded_off = arith.constant 1152 : index
  %factors_off = arith.constant 3328 : index
  %source__ssa_v0_reg_ptr = pto.addptr %bfbase, %source_off : <bf16, ub>, index -> <bf16, ub>
  %maxima__ssa_v0_reg_ptr = pto.addptr %bfbase, %maxima_off : <bf16, ub>, index -> <bf16, ub>
  %rounded_ptr = pto.addptr %fbase, %rounded_off : <f32, ub>, index -> <f32, ub>
  %factors__ssa_v0_reg_ptr = pto.addptr %bfbase, %factors_off : <bf16, ub>, index -> <bf16, ub>
  pto.vecscope {
    %full__ssa_v0 = pto.vmi.pset "PAT_ALL" : !pto.vmi.mask<64xpred>
    %lower__ssa_v0 = pto.vmi.create_mask %c32_index : index -> !pto.vmi.mask<64xpred>
    %scale_mask__ssa_v0 = pto.vmi.create_mask %c32_index : index -> !pto.vmi.mask<64xpred>
    %full16__ssa_v0 = pto.vmi.pset "PAT_ALL" : !pto.vmi.mask<128xpred>
    %lane__ssa_v0 = pto.vmi.vci %c0_ui32 {order = "ASC"} : ui32 -> !pto.vmi.vreg<64xui32>
    %group_indices__ssa_v0 = pto.vmi.vshrs %lane__ssa_v0, %c4_i16, %full__ssa_v0 {pmode = "zero"} :
        !pto.vmi.vreg<64xui32>, i16, !pto.vmi.mask<64xpred> -> !pto.vmi.vreg<64xui32>
    scf.for %row__idx_v0 = %c0_index to %rows step %c1_index {
      scf.for %chunk__idx_v0 = %c0_index to %c4_index step %c1_index {
        %1 = arith.muli %row__idx_v0, %c512_index : index
        %2 = arith.muli %chunk__idx_v0, %c128_index : index
        %3 = arith.addi %1, %2 : index
        %bf__ssa_v0 = pto.vmi.vload %source__ssa_v0_reg_ptr[%3] : !pto.ptr<bf16, ub>, index -> !pto.vmi.vreg<128xbf16>
        %bits__ssa_v0 = pto.vmi.vinterpret_cast %bf__ssa_v0 : !pto.vmi.vreg<128xbf16> -> !pto.vmi.vreg<128xui16>
        %t__tmp_v0 = pto.vmi.vbrc %c32767_ui16 : ui16 -> !pto.vmi.vreg<128xui16>
        %abs_bits__ssa_v0 = pto.vmi.vand %bits__ssa_v0, %t__tmp_v0, %full16__ssa_v0 {pmode = "zero"} :
        !pto.vmi.vreg<128xui16>, !pto.vmi.vreg<128xui16>, !pto.vmi.mask<128xpred> -> !pto.vmi.vreg<128xui16>
        %compact__ssa_v0 = pto.vmi.vcmax %abs_bits__ssa_v0, %full16__ssa_v0 {group = 8} : !pto.vmi.vreg<128xui16>,
        !pto.vmi.mask<128xpred> -> !pto.vmi.vreg<8xui16>
        %bf_max__ssa_v0 = pto.vmi.vinterpret_cast %compact__ssa_v0 : !pto.vmi.vreg<8xui16> -> !pto.vmi.vreg<8xbf16>
        %5 = arith.muli %row__idx_v0, %c32_index : index
        %6 = arith.muli %chunk__idx_v0, %c8_index : index
        %7 = arith.addi %5, %6 : index
        pto.vmi.vstore %bf_max__ssa_v0, %maxima__ssa_v0_reg_ptr[%7] : !pto.vmi.vreg<8xbf16>, !pto.ptr<bf16, ub>, index
      }
      %8 = arith.muli %row__idx_v0, %c32_index : index
      // A legal 64-lane carrier; only 32 scale values are consumed/stored.
      // The extra load stays inside the allocated maxima scratch region.
      %t__tmp_v1 = pto.vmi.vload %maxima__ssa_v0_reg_ptr[%8]
          : !pto.ptr<bf16, ub>, index -> !pto.vmi.vreg<64xbf16>
      %maximum__ssa_v0 = pto.vmi.vcvt %t__tmp_v1 : !pto.vmi.vreg<64xbf16> -> !pto.vmi.vreg<64xf32>
      %t__tmp_v2 = pto.vmi.vmuls %maximum__ssa_v0, %cst_17, %scale_mask__ssa_v0 {pmode = "zero"} :
        !pto.vmi.vreg<64xf32>, f32, !pto.vmi.mask<64xpred> -> !pto.vmi.vreg<64xf32>
      %scale32__ssa_v0 = pto.vmi.vmaxs %t__tmp_v2, %cst_18, %scale_mask__ssa_v0 {pmode = "zero"} :
        !pto.vmi.vreg<64xf32>, f32, !pto.vmi.mask<64xpred> -> !pto.vmi.vreg<64xf32>
      %bf_scale__ssa_v0 = pto.vmi.vcvt %scale32__ssa_v0 {rounding = "R", saturate = "NOSAT"} :
        !pto.vmi.vreg<64xf32> -> !pto.vmi.vreg<64xbf16>
      %9 = arith.muli %row__idx_v0, %c64_index : index
      pto.vmi.vstore %bf_scale__ssa_v0, %factors__ssa_v0_reg_ptr[%9], %scale_mask__ssa_v0
          : !pto.vmi.vreg<64xbf16>, !pto.ptr<bf16, ub>, index, !pto.vmi.mask<64xpred>
      %rscale = pto.vmi.vcvt %bf_scale__ssa_v0 : !pto.vmi.vreg<64xbf16> -> !pto.vmi.vreg<64xf32>
      %10 = arith.muli %row__idx_v0, %c64_index : index
      pto.vmi.vstore %rscale, %rounded_ptr[%10], %scale_mask__ssa_v0
          : !pto.vmi.vreg<64xf32>, !pto.ptr<f32, ub>, index, !pto.vmi.mask<64xpred>
      scf.for %segment__idx_v0 = %c0_index to %c8_index step %c1_index {
        %11 = arith.muli %row__idx_v0, %c512_index : index
        %12 = arith.muli %segment__idx_v0, %c64_index : index
        %13 = arith.addi %11, %12 : index
        %t__tmp_v3 = pto.vmi.vload %source__ssa_v0_reg_ptr[%13] : !pto.ptr<bf16, ub>, index -> !pto.vmi.vreg<64xbf16>
        %value__ssa_v0 = pto.vmi.vcvt %t__tmp_v3 : !pto.vmi.vreg<64xbf16> -> !pto.vmi.vreg<64xf32>
        %14 = arith.muli %row__idx_v0, %c64_index : index
        %15 = arith.muli %segment__idx_v0, %c4_index : index
        %16 = arith.addi %14, %15 : index
        %18 = arith.index_cast %16 : index to i32
        %17 = builtin.unrealized_conversion_cast %18 : i32 to ui32
        %offsets__ssa_v0 = pto.vmi.vadds %group_indices__ssa_v0, %17, %full__ssa_v0 {pmode = "zero"} :
        !pto.vmi.vreg<64xui32>, ui32, !pto.vmi.mask<64xpred> -> !pto.vmi.vreg<64xui32>
        %scale__ssa_v0 = pto.vmi.vgather %rounded_ptr, %offsets__ssa_v0, %full__ssa_v0 {pmode =
        "zero"} : !pto.ptr<f32, ub>, !pto.vmi.vreg<64xui32>, !pto.vmi.mask<64xpred> -> !pto.vmi.vreg<64xf32>
        %normalized__ssa_v0 = pto.vmi.vdiv %value__ssa_v0, %scale__ssa_v0, %full__ssa_v0 {pmode = "zero"} :
        !pto.vmi.vreg<64xf32>, !pto.vmi.vreg<64xf32>, !pto.vmi.mask<64xpred> -> !pto.vmi.vreg<64xf32>
        %magnitude__ssa_v0 = pto.vmi.vabs %normalized__ssa_v0, %full__ssa_v0 {pmode = "zero"} :
        !pto.vmi.vreg<64xf32>, !pto.vmi.mask<64xpred> -> !pto.vmi.vreg<64xf32>
        %broadcast_scalar = builtin.unrealized_conversion_cast %c0_i32 : i32 to si32
        %codes__ssa_v0 = pto.vmi.vbrc %broadcast_scalar : si32 -> !pto.vmi.vreg<64xsi32>
        %selected__ssa_v0 = pto.vmi.vcmps %magnitude__ssa_v0, %cst_21, %full__ssa_v0 {cmp = "gt"} :
        !pto.vmi.vreg<64xf32>, f32, !pto.vmi.mask<64xpred> -> !pto.vmi.mask<64xpred>
        %19 = builtin.unrealized_conversion_cast %c1_i32 : i32 to si32
        %t__tmp_v4 = pto.vmi.vbrc %19 : si32 -> !pto.vmi.vreg<64xsi32>
        %codes__ssa_v1 = pto.vmi.vsel %selected__ssa_v0, %t__tmp_v4, %codes__ssa_v0 : !pto.vmi.mask<64xpred>,
        !pto.vmi.vreg<64xsi32>, !pto.vmi.vreg<64xsi32> -> !pto.vmi.vreg<64xsi32>
        %selected__ssa_v1 = pto.vmi.vcmps %magnitude__ssa_v0, %cst_23, %full__ssa_v0 {cmp = "ge"} :
        !pto.vmi.vreg<64xf32>, f32, !pto.vmi.mask<64xpred> -> !pto.vmi.mask<64xpred>
        %20 = builtin.unrealized_conversion_cast %c2_i32 : i32 to si32
        %t__tmp_v5 = pto.vmi.vbrc %20 : si32 -> !pto.vmi.vreg<64xsi32>
        %codes__ssa_v2 = pto.vmi.vsel %selected__ssa_v1, %t__tmp_v5, %codes__ssa_v1 : !pto.vmi.mask<64xpred>,
        !pto.vmi.vreg<64xsi32>, !pto.vmi.vreg<64xsi32> -> !pto.vmi.vreg<64xsi32>
        %selected__ssa_v2 = pto.vmi.vcmps %magnitude__ssa_v0, %cst_25, %full__ssa_v0 {cmp = "gt"} :
        !pto.vmi.vreg<64xf32>, f32, !pto.vmi.mask<64xpred> -> !pto.vmi.mask<64xpred>
        %21 = builtin.unrealized_conversion_cast %c3_i32 : i32 to si32
        %t__tmp_v6 = pto.vmi.vbrc %21 : si32 -> !pto.vmi.vreg<64xsi32>
        %codes__ssa_v3 = pto.vmi.vsel %selected__ssa_v2, %t__tmp_v6, %codes__ssa_v2 : !pto.vmi.mask<64xpred>,
        !pto.vmi.vreg<64xsi32>, !pto.vmi.vreg<64xsi32> -> !pto.vmi.vreg<64xsi32>
        %selected__ssa_v3 = pto.vmi.vcmps %magnitude__ssa_v0, %cst_27, %full__ssa_v0 {cmp = "ge"} :
        !pto.vmi.vreg<64xf32>, f32, !pto.vmi.mask<64xpred> -> !pto.vmi.mask<64xpred>
        %22 = builtin.unrealized_conversion_cast %c4_i32 : i32 to si32
        %t__tmp_v7 = pto.vmi.vbrc %22 : si32 -> !pto.vmi.vreg<64xsi32>
        %codes__ssa_v4 = pto.vmi.vsel %selected__ssa_v3, %t__tmp_v7, %codes__ssa_v3 : !pto.vmi.mask<64xpred>,
        !pto.vmi.vreg<64xsi32>, !pto.vmi.vreg<64xsi32> -> !pto.vmi.vreg<64xsi32>
        %selected__ssa_v4 = pto.vmi.vcmps %magnitude__ssa_v0, %cst_29, %full__ssa_v0 {cmp = "gt"} :
        !pto.vmi.vreg<64xf32>, f32, !pto.vmi.mask<64xpred> -> !pto.vmi.mask<64xpred>
        %23 = builtin.unrealized_conversion_cast %c5_i32 : i32 to si32
        %t__tmp_v8 = pto.vmi.vbrc %23 : si32 -> !pto.vmi.vreg<64xsi32>
        %codes__ssa_v5 = pto.vmi.vsel %selected__ssa_v4, %t__tmp_v8, %codes__ssa_v4 : !pto.vmi.mask<64xpred>,
        !pto.vmi.vreg<64xsi32>, !pto.vmi.vreg<64xsi32> -> !pto.vmi.vreg<64xsi32>
        %selected__ssa_v5 = pto.vmi.vcmps %magnitude__ssa_v0, %cst_31, %full__ssa_v0 {cmp = "ge"} :
        !pto.vmi.vreg<64xf32>, f32, !pto.vmi.mask<64xpred> -> !pto.vmi.mask<64xpred>
        %24 = builtin.unrealized_conversion_cast %c6_i32 : i32 to si32
        %t__tmp_v9 = pto.vmi.vbrc %24 : si32 -> !pto.vmi.vreg<64xsi32>
        %codes__ssa_v6 = pto.vmi.vsel %selected__ssa_v5, %t__tmp_v9, %codes__ssa_v5 : !pto.vmi.mask<64xpred>,
        !pto.vmi.vreg<64xsi32>, !pto.vmi.vreg<64xsi32> -> !pto.vmi.vreg<64xsi32>
        %selected__ssa_v6 = pto.vmi.vcmps %magnitude__ssa_v0, %cst_33, %full__ssa_v0 {cmp = "gt"} :
        !pto.vmi.vreg<64xf32>, f32, !pto.vmi.mask<64xpred> -> !pto.vmi.mask<64xpred>
        %25 = builtin.unrealized_conversion_cast %c7_i32 : i32 to si32
        %t__tmp_v10 = pto.vmi.vbrc %25 : si32 -> !pto.vmi.vreg<64xsi32>
        %codes__ssa_v7 = pto.vmi.vsel %selected__ssa_v6, %t__tmp_v10, %codes__ssa_v6 : !pto.vmi.mask<64xpred>,
        !pto.vmi.vreg<64xsi32>, !pto.vmi.vreg<64xsi32> -> !pto.vmi.vreg<64xsi32>
        %sign__ssa_v0 = pto.vmi.vinterpret_cast %normalized__ssa_v0 : !pto.vmi.vreg<64xf32> -> !pto.vmi.vreg<64xsi32>
        %sign__ssa_v1 = pto.vmi.vshrs %sign__ssa_v0, %c28_i16, %full__ssa_v0 {pmode = "zero"} :
        !pto.vmi.vreg<64xsi32>, i16, !pto.vmi.mask<64xpred> -> !pto.vmi.vreg<64xsi32>
        %26 = builtin.unrealized_conversion_cast %c8_i32 : i32 to si32
        %t__tmp_v11 = pto.vmi.vbrc %26 : si32 -> !pto.vmi.vreg<64xsi32>
        %sign__ssa_v2 = pto.vmi.vand %sign__ssa_v1, %t__tmp_v11, %full__ssa_v0 {pmode = "zero"} :
        !pto.vmi.vreg<64xsi32>, !pto.vmi.vreg<64xsi32>, !pto.vmi.mask<64xpred> -> !pto.vmi.vreg<64xsi32>
        %codes__ssa_v8 = pto.vmi.vor %codes__ssa_v7, %sign__ssa_v2, %full__ssa_v0 {pmode = "zero"} :
        !pto.vmi.vreg<64xsi32>, !pto.vmi.vreg<64xsi32>, !pto.vmi.mask<64xpred> -> !pto.vmi.vreg<64xsi32>
        %_tuple_tmp__ssa_v0_0, %_tuple_tmp__ssa_v0_1 = pto.vmi.vdintlv %codes__ssa_v8, %codes__ssa_v8,
        %full__ssa_v0 {pmode = "zero"} : !pto.vmi.vreg<64xsi32>, !pto.vmi.vreg<64xsi32>, !pto.vmi.mask<64xpred> ->
        !pto.vmi.vreg<64xsi32>, !pto.vmi.vreg<64xsi32>
        %odd_code__ssa_v1 = pto.vmi.vshls %_tuple_tmp__ssa_v0_1, %c4_i16, %lower__ssa_v0 {pmode = "zero"} :
        !pto.vmi.vreg<64xsi32>, i16, !pto.vmi.mask<64xpred> -> !pto.vmi.vreg<64xsi32>
        %byte_code__ssa_v0 = pto.vmi.vor %_tuple_tmp__ssa_v0_0, %odd_code__ssa_v1, %lower__ssa_v0 {pmode =
        "zero"} : !pto.vmi.vreg<64xsi32>, !pto.vmi.vreg<64xsi32>, !pto.vmi.mask<64xpred> -> !pto.vmi.vreg<64xsi32>
        %signed_bytes__ssa_v0 = pto.vmi.vcvt %byte_code__ssa_v0 {saturate = "NOSAT"} : !pto.vmi.vreg<64xsi32> ->
        !pto.vmi.vreg<64xsi8>
        %bytes8__ssa_v0 = pto.vmi.vinterpret_cast %signed_bytes__ssa_v0 : !pto.vmi.vreg<64xsi8> ->
        !pto.vmi.vreg<64xui8>
        %27 = arith.muli %row__idx_v0, %c512_index : index
        %28 = arith.muli %segment__idx_v0, %c32_index : index
        %29 = arith.addi %27, %28 : index
        pto.vmi.vstore %bytes8__ssa_v0, %base[%29], %lower__ssa_v0 {pmode = "merge"} : !pto.vmi.vreg<64xui8>,
        !pto.ptr<ui8, ub>, index, !pto.vmi.mask<64xpred>
      }
    }
  }
  pto.set_flag["PIPE_V", "PIPE_MTE3", "EVENT_ID0"]
  pto.wait_flag["PIPE_V", "PIPE_MTE3", "EVENT_ID0"]
  pto.mte_ub_gm %base, %dst, %outputBytes
    nburst(%one64, %outputBytes, %outputBytes)
    : !pto.ptr<ui8, ub>, !pto.ptr<ui8, gm>, i64, i64, i64, i64
  pto.barrier #pto.pipe<PIPE_ALL>
  }
  return
  }
}'''


@pto.jit(name="vf2_quantize_runtime", target="a5", backend="vpto", mode="explicit",
         source=SOURCE, insert_sync=False, kernel_kind="vector",
         ptoas_flags=PTOAS_FLAGS)
def _kernel(src: pto.ptr(pto.bf16, "gm"), dst: pto.ptr(pto.ui8, "gm"), rows: pto.i32):
    pass


def _operations(region):
    for block in region.blocks:
        for op in block.operations:
            yield op.operation
            for nested in op.regions:
                yield from _operations(nested)


def _is_rows_guard(branch):
    condition = branch.operands[0].owner
    if not isinstance(condition, ir.Operation) or condition.name != "arith.andi":
        return False
    comparisons = []
    for value, predicate, bound in zip(condition.operands, (arith.CmpIPredicate.sge, arith.CmpIPredicate.sle), (0, 8)):
        cmp = value.owner
        if not isinstance(cmp, ir.Operation) or cmp.name != "arith.cmpi":
            return False
        limit = cmp.operands[1].owner
        if not isinstance(limit, ir.Operation) or limit.name != "arith.constant":
            return False
        if int(ir.IntegerAttr(cmp.attributes["predicate"])) != int(predicate):
            return False
        if int(ir.IntegerAttr(limit.attributes["value"])) != bound:
            return False
        comparisons.append(cmp.operands[0])
    rows = comparisons[0].owner
    return (comparisons[0] == comparisons[1] and isinstance(rows, ir.Operation)
            and rows.name == "arith.index_cast" and str(rows.operands[0].type) == "i32")


def _check_fast_branch(branch):
    fast = list(_operations(branch.thenRegion))
    barriers = [str(op.attributes["kind"]) for op in fast if op.name == "pto.mem_bar"]
    if barriers != ["#pto.membar<VST_VLD>"] * 2:
        raise AssertionError(f"expected two VST_VLD cuts in the VF2 fast branch, got {barriers}")
    rows = branch.condition.owner.operands[0].owner.operands[0]
    row_loops = [op for op in branch.then_block.operations if isinstance(op, scf.ForOp) and op.upperBound == rows]
    if len(row_loops) != 1:
        raise AssertionError("VF2 fast branch must iterate over the guarded row count")
    flushes = [op for op in fast if op.name == "pto.vstas"]
    if len(flushes) != 1 or flushes[0].parent != row_loops[0].operation:
        raise AssertionError("VF2 fast branch must flush once after the chunk loop in each row")
    if not any(op.name == "pto.vstas" for op in _operations(branch.elseRegion)):
        raise AssertionError("expected the original short-store loop in the VF2 fallback")


@lru_cache(maxsize=1)
def _check_runtime_compilation():
    # Inspect the same dynamic ABI and compiler options used for the launch.
    with TemporaryDirectory() as work:
        source = Path(work) / "input.pto"
        output = Path(work) / "vpto.mlir"
        _kernel.compile().emit(source)
        status = _core.main(["ptoas", "--pto-arch=a5", "--pto-backend=vpto", "--pto-level=level3",
                             "--enable-tile-op-expand", "--emit-vpto", *PTOAS_FLAGS, str(source), "-o", str(output)])
        if status != 0:
            raise AssertionError(f"VF2 VPTO compilation failed with exit code {status}")
        lowered = output.read_text(encoding="utf-8")
    with ir.Context() as context:
        pto_ir.register_dialect(context, load=True)
        module = ir.Module.parse(lowered)
        branches = [
            op.opview
            for op in _operations(module.operation.regions[0])
            if op.name == "scf.if" and _is_rows_guard(op)
        ]
        if len(branches) != 1 or len(branches[0].elseRegion.blocks) != 1:
            raise AssertionError("expected a VF2 fast/fallback split for 0 <= index_cast(rows) <= 8")
        _check_fast_branch(branches[0])


def _make_case(rows):
    def make():
        _check_runtime_compilation()
        rng = np.random.default_rng(1764)
        values = rng.uniform(-12.0, 12.0, (9, 512)).astype(np.float32)
        bits = (values.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
        bf = (bits.astype(np.uint32) << np.uint32(16)).view(np.float32)
        maximum = np.abs(bf).reshape(9, 32, 16).max(axis=2)
        scales = np.maximum(maximum / np.float32(6.0), np.float32(1.0 / 512.0))
        raw = scales.view(np.uint32)
        rounded_bits = ((raw + np.uint32(0x7FFF) + ((raw >> 16) & 1)) >> 16).astype(np.uint16)
        rounded = (rounded_bits.astype(np.uint32) << 16).view(np.float32)
        normalized = bf / np.repeat(rounded, 16, axis=1)
        magnitude = np.abs(normalized)
        codes = np.zeros_like(magnitude, dtype=np.uint8)
        for code, threshold in enumerate((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0), 1):
            selected = magnitude >= threshold if code % 2 == 0 else magnitude > threshold
            codes = np.where(selected, code, codes).astype(np.uint8)
        codes |= np.where(normalized < 0, 8, 0).astype(np.uint8)
        payload = codes[:, 0::2] | (codes[:, 1::2] << 4)
        return [bits, np.zeros(8704, dtype=np.uint8)], (payload, rounded_bits), [rows]

    def check(tensors, expected):
        actual = tensors[-1].cpu().numpy()
        payload, factors = expected
        for row in range(rows):
            assert_close(actual[row * 512:row * 512 + 256], payload[row], rtol=0.0, atol=0.0)
            # The ninth row deliberately reuses the first factor row as rounded
            # scratch. Validate its final bytes according to program order.
            if rows == 9 and row == 0:
                rounded = (factors[8].astype(np.uint32) << 16).view(np.float32)
                assert_close(actual[6656:6784].view(np.float32), rounded, rtol=0.0, atol=0.0)
            else:
                offset = 6656 + row * 128
                assert_close(actual[offset:offset + 64].view(np.uint16), factors[row], rtol=0.0, atol=0.0)

    return {"name": f"vf2_quantize_rows_{rows}", "kernel": _kernel, "grid": 1,
            "make_case": make, "check": check}


# 9 takes the fallback and exercises ordered scratch reuse beyond the fast
# path. Its final layout includes overwritten first-row factors.
CASES = [_make_case(rows) for rows in (0, 1, 2, 8, 9)]


auto_main(globals())
