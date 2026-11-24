# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check generic graph comparison preserves all multi-result ports."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools/vmipat-gen"))
from check_vmipat_indexed_layouts import canonical_block


def block(name, port):
    return [
        "^bb0(%arg0: !pto.ptr<f16, ub>, %arg1: !pto.align, %arg2: index):",
        f'{name}:3 = "pto.vldus"(%arg0, %arg1, %arg2) : '
        '(!pto.ptr<f16, ub>, !pto.align, index) -> '
        '(!pto.vreg<128xf16>, !pto.align, !pto.ptr<f16, ub>)',
        f'"func.return"({name}#{port}) : (!pto.ptr<f16, ub>) -> ()',
    ]


for interner in (None, {}):
    expected = canonical_block(block("%first", 2), interner=interner)
    renamed = canonical_block(block("%renamed", 2), interner=interner)
    swapped = canonical_block(block("%renamed", 1), interner=interner)
    if expected != renamed:
        raise ValueError("third result depends on SSA spelling")
    if expected == swapped:
        raise ValueError("wrong result port was accepted")
print("MULTI_RESULT_DAG_PASS")
