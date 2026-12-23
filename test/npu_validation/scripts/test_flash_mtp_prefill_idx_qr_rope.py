#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check sample asset selection and the binary files consumed by the NPU harness."""

import os
import runpy
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from generate_testcase import _find_custom_case_asset

SAMPLES = Path(__file__).resolve().parents[2] / "samples"
FLASH = SAMPLES / "DeepseekV4FlashMtpPrefillA5"
CASE = "prefill_idx_qr_rope"


class FlashRopeInputsTest(unittest.TestCase):
    def test_selection(self):
        for sample in (FLASH, SAMPLES / "DeepseekV4ProPrefillA5"):
            self.assertEqual(_find_custom_case_asset(sample, CASE, "golden.py"), sample / f"{CASE}_golden.py")
        self.assertIsNone(_find_custom_case_asset(FLASH, "gather_ori_kv", "golden.py"))
        self.assertNotEqual(_find_custom_case_asset(SAMPLES / "DeepseekV4FlashDsparkA5", CASE, "golden.py"),
                            FLASH / f"{CASE}_golden.py")

    def test_binary_files(self):
        # Three token slots, with only the middle slot selected by the host.
        params = (("float", 3 * 64 * 128), ("int32_t", 4096), ("float", 192),
                  ("float", 192), ("bfloat16_t", 3 * 64 * 128))
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            declarations = [f'size_t elemCount_v{i} = {size};\n'
                            f'size_t fileSize_v{i} = elemCount_v{i} * sizeof({ctype});\n'
                            f'ReadFile("./v{i}.bin", fileSize_v{i});'
                            for i, (ctype, size) in enumerate(params, start=1)]
            (work / 'main.cpp').write_text('\n'.join(declarations + ['int32_t v6 = 1;', 'int32_t v7 = 1;']))
            (work / 'outputs.txt').write_text('v5\n')
            asset = _find_custom_case_asset(FLASH, CASE, 'golden.py')
            previous_dir = Path.cwd()
            sys.path.insert(0, str(SAMPLES))
            try:
                os.chdir(work)
                runpy.run_path(str(asset), run_name='__main__')
            finally:
                os.chdir(previous_dir)
                sys.path.pop(0)

            idx = np.fromfile(work / 'v2.bin', np.int32).reshape(64, 64)
            row_base = np.arange(64)[:, None] * 64
            np.testing.assert_array_equal(row_base + idx, (row_base + np.arange(64)) ^ 1)
            rng = np.random.RandomState(19)
            query, cos, sin = [np.fromfile(work / f'v{i}.bin', np.float32) for i in (1, 3, 4)]
            for values, i in zip((query, cos, sin), (1, 3, 4)):
                np.testing.assert_array_equal(values, rng.random_sample(params[i - 1][1]).astype(np.float32))
            np.testing.assert_array_equal(np.fromfile(work / 'v5.bin', np.uint16), np.zeros(query.size, np.uint16))
            tile = query.reshape(3, 64, 128)[1].copy()
            rotary = tile[:, 64:]
            rotary[:] = rotary * cos[64:128] + rotary.ravel()[row_base + idx] * sin[64:128]
            # Round the positive float32 values to nearest-even BF16 independently.
            bits = tile.view(np.uint32)
            expected = np.zeros((3, 64, 128), np.uint16)
            expected[1] = np.rint(bits.astype(np.float64) / 65536).astype(np.uint16)
            np.testing.assert_array_equal(np.fromfile(work / 'golden_v5.bin', np.uint16), expected.ravel())


if __name__ == '__main__':
    unittest.main()
