#!/usr/bin/env python3
# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""pto.ttrans runtime shape: i8 wide 32x64 (UNPK_B8 load + even-byte vscatter)."""

import numpy as np

from _ttrans_common import run_shape
from ptodsl import pto

SHAPE = ("ttrans_i8_wide_32x64", pto.i8, np.int8, 32, 64)


def main():
    return run_shape(*SHAPE)


if __name__ == "__main__":
    raise SystemExit(main())
