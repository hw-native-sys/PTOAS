#!/usr/bin/env python3
# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Issue #1690: emitted MTE parameters for the acc2gm NZ paths.

Pins the two template parameters that used to be derived from the valid
region instead of the physical tile geometry:

- template_tload_gm_to_mat_nd2nz: the NZ loop3 destination stride is the
  tile's physical rows, so a 31-of-32 valid region still pitches C0
  fractals at 32 rows;
- template_tstore_acc_to_gm_nz2nz: the destination stride is the view's
  column-block pitch, including any gap left by slicing the GM rows.
"""

import unittest
from dataclasses import replace
from itertools import product

from ptodsl.tilelib import NoMatchingTemplate, ScalarType, TileSpec, ViewSpec, select


def _nd_view_spec(rows, cols):
    span = rows * cols
    return ViewSpec(
        shape=(1, 1, 1, rows, cols),
        dtype=ScalarType("f32"),
        strides=(span, span, span, cols, 1),
    )


def _mat_tile(rows, cols, valid_rows, valid_cols):
    return TileSpec(
        shape=(rows, cols),
        dtype=ScalarType("f32"),
        memory_space="mat",
        valid_shape=(valid_rows, valid_cols),
        b_layout="col_major",
        s_layout="row_major",
    )


class Acc2gmNzStrideTest(unittest.TestCase):
    def test_nd2nz_loop3_stride_is_physical_rows(self):
        specs = {
            "src": _nd_view_spec(32, 16),
            "dst": _mat_tile(32, 16, 31, 15),
        }
        selected = select("pto.tload", "a5", specs)
        text = selected.specialize(**specs).mlir_text()
        # The valid region is 31 rows; the emitted NZ loop3 stride constant
        # must still be the physical 32.
        self.assertIn("pto.constant 32 : i64", text)
        self.assertNotIn("pto.constant 31 : i64", text)

    def test_nz2nz_dst_stride_is_view_rows_times_c0(self):
        # 32x64 f32 store into a C0=8 NZ view: the view's 2 row tiles (32
        # rows) times C0 (8) pitch the column blocks at 256, not n = 64.
        # The specialization emits exactly these i64 constants: 32 (source
        # stride), 256 (destination stride), 0, 0, 1 — so both directions of
        # the assertion are unambiguous.
        text = self._tstore_text(self._nz2nz_specs(32, 32))
        self.assertIn("pto.constant 256 : i64", text)
        self.assertNotIn("pto.constant 64 : i64", text)
        self.assertRegex(text, r"pto\.mte_l0c_gm [^\n]*nz2nz\(%[\w.]+\)")

    def test_nz2nz_dst_stride_ignores_padded_acc_rows(self):
        # Padded ACC tile: 64 physical rows, 32 valid rows.
        text = self._tstore_text(self._nz2nz_specs(64, 32))
        self.assertIn("pto.constant 256 : i64", text)
        self.assertNotIn("pto.constant 512 : i64", text)

    def test_nz2nz_dst_stride_uses_parent_pitch_for_row_slice(self):
        specs = self._nz2nz_specs(32, 32, n_cols=32, c0=16)
        specs["dst"] = replace(specs["dst"], strides=(2048, 1024, 256, 16, 1))
        text = self._tstore_text(specs)
        self.assertIn("pto.constant 1024 : i64", text)
        self.assertNotIn("pto.constant 512 : i64", text)

    def test_nz2nz_rejects_invalid_column_block_strides(self):
        for stride in (None, -1, -(2**63), 256, 513, 2**32):
            specs = self._nz2nz_specs(32, 32, n_cols=32, c0=16)
            specs["dst"] = replace(specs["dst"], strides=(2048, stride, 256, 16, 1))
            with self.subTest(stride=stride), self.assertRaises(NoMatchingTemplate):
                select("pto.tstore", "a5", specs)

    def test_nz2nz_uses_compact_pitch_when_stride_is_not_needed(self):
        specs = self._nz2nz_specs(32, 32, n_cols=16, c0=16)
        view = specs["dst"]
        for strides in (None, (512, None, 256, 16, 1)):
            specs["dst"] = replace(view, strides=strides)
            with self.subTest(strides=strides):
                self.assertIn("pto.constant 512 : i64", self._tstore_text(specs))

    def test_wide_nz2nz_disables_channel_split(self):
        for dtype in ("f32", "i32", "si32"):
            with self.subTest(dtype=dtype):
                text = self._tstore_text(self._nz2nz_specs(32, 32, dtype=dtype, c0=16))
                self.assertIn("pto.constant 512 : i64", text)
                self.assertRegex(text, r"pto\.mte_l0c_gm [^\n]*nz2nz :")

    def test_acc_i32_rejects_c0_8(self):
        for dtype in ("i32", "si32"):
            with self.subTest(dtype=dtype), self.assertRaises(NoMatchingTemplate):
                select("pto.tstore", "a5", self._nz2nz_specs(32, 32, dtype=dtype))

    def test_acc_nz2nz_rejects_dynamic_pitch_dimensions(self):
        dtype_pairs = (("f32", "f32"), ("i32", "i32"), ("f32", "f16"))
        dynamic_extents = (None, -1, -(2**63))
        for (src_dtype, dst_dtype), axis, extent in product(dtype_pairs, (2, 3, 4), dynamic_extents):
            specs = self._nz2nz_specs(32, 32, dtype=src_dtype, c0=16)
            view = specs["dst"]
            shape = (*view.shape[:axis], extent, *view.shape[axis + 1:])
            specs["dst"] = replace(view, dtype=ScalarType(dst_dtype), shape=shape)
            with (
                self.subTest(src=src_dtype, dst=dst_dtype, axis=axis, extent=extent),
                self.assertRaises(NoMatchingTemplate),
            ):
                select("pto.tstore", "a5", specs)

    def test_acc_nz2nz_specialization_rejects_dynamic_c0(self):
        specs = self._nz2nz_specs(32, 32)
        template = select("pto.tstore", "a5", specs)
        view = specs["dst"]
        specs["dst"] = replace(view, shape=(*view.shape[:4], None))
        with self.assertRaisesRegex(ValueError, r"NZ.*static.*shape\[4\]"):
            template.specialize(**specs).mlir_text()

    def test_acc_nz2nz_allows_dynamic_column_block_count(self):
        specs = self._nz2nz_specs(32, 32)
        view = specs["dst"]
        specs["dst"] = replace(view, shape=(view.shape[0], None, *view.shape[2:]))
        text = self._tstore_text(specs)
        self.assertIn("pto.constant 256 : i64", text)
        self.assertRegex(text, r"pto\.mte_l0c_gm [^\n]*nz2nz\(%[\w.]+\)")

    def _nz2nz_specs(self, acc_rows, valid_rows, n_cols=64, *, dtype="f32", c0=8):
        n_tiles, k_tiles = valid_rows // 16, n_cols // c0
        stride2 = 16 * c0
        stride1 = n_tiles * stride2
        return {
            "src": TileSpec(
                shape=(acc_rows, n_cols),
                dtype=ScalarType(dtype),
                memory_space="acc",
                valid_shape=(valid_rows, n_cols),
                b_layout="col_major",
                s_layout="row_major",
            ),
            "dst": ViewSpec(
                shape=(1, k_tiles, n_tiles, 16, c0),
                dtype=ScalarType(dtype),
                strides=(k_tiles * stride1, stride1, stride2, c0, 1),
                layout="nz",
            ),
        }

    def _tstore_text(self, specs):
        selected = select("pto.tstore", "a5", specs)
        return selected.specialize(**specs).mlir_text()


if __name__ == "__main__":
    unittest.main()
