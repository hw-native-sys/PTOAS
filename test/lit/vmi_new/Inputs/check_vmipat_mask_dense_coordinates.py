#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check dense mask coordinates against an independent byte-layout oracle."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/vmipat-gen"))

from arity_contract import physical_parts_mask
from patterns.ensure_masks import _physical_lane_map
import vmipat_lane_oracle as reference


def main():
    cases = 0
    for count in (1, 2, 4, 8):
        for bits in (8, 16, 32):
            layout = f"num_groups = {count}"
            mapping = _physical_lane_map(count, f"b{bits}", layout)
            masks = physical_parts_mask(count, f"b{bits}", layout)
            data_parts, _ = reference._flat_map(count, f"i{bits}", layout)
            assert len(masks) == len(data_parts), (count, bits, layout)
            for logical in range(count):
                part, chunk, lane = reference._logical_physical(count, f"i{bits}", layout, logical)
                flat = reference._flat(count, f"i{bits}", layout, part, chunk)
                actual_part, actual_lane = mapping(logical)
                assert actual_part < len(masks), (count, bits, layout, logical)
                assert (actual_part, actual_lane * bits) == (flat, lane * bits), (
                    count, bits, layout, logical)
            cases += 1
    assert _physical_lane_map(2, "b32", "num_groups = 2")(1) == (0, 1)
    print(f"MASK_DENSE_COORDINATES cases={cases}")


if __name__ == "__main__":
    main()
