#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Flash MTP RoPE: row-local swap indices and a reference for the selected token."""

import numpy as np

from validation_runtime import (
    default_buffers, float32_to_bf16, load_case_meta, load_int32_assignments,
    write_buffers, write_golden,
)


def main():
    meta = load_case_meta()
    buffers = default_buffers(meta)
    # Match the generic generator's seed and draw order for every float input.
    generator = np.random.RandomState(19)
    for name in ("v1", "v3", "v4"):
        buffers[name] = generator.random_sample(meta.elem_counts[name]).astype(np.float32)
    buffers["v2"] = np.tile(np.arange(64, dtype=np.int32) ^ 1, (64, 1))

    token, _ = load_int32_assignments()
    rows = slice(token * 64, (token + 1) * 64)
    query = buffers["v1"].reshape(-1, 128)[rows]
    rotary = query[:, 64:]
    cos = buffers["v3"].reshape(-1, 64)[token]
    signed_sin = buffers["v4"].reshape(-1, 64)[token]
    # Reverse pairs directly, independently of the gather index input.
    partner = rotary.reshape(64, 32, 2)[:, :, ::-1].reshape(64, 64)
    expected = buffers["v5"].copy().reshape(-1, 128)
    expected[rows, :64] = float32_to_bf16(query[:, :64])
    expected[rows, 64:] = float32_to_bf16(rotary * cos + partner * signed_sin)
    write_buffers(meta, buffers)
    write_golden(meta, {"v5": expected})


if __name__ == "__main__":
    main()
