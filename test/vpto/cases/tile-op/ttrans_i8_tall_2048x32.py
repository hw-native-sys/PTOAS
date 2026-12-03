#!/usr/bin/env python3
# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""pto.ttrans runtime shape: boundary: exactly 2**16 elements, max offset 65535 of the old single-base form."""

import numpy as np

from _ttrans_common import run_shape
from ptodsl import pto

SHAPE = ("ttrans_i8_tall_2048x32", pto.i8, np.int8, 2048, 32)


def main():
    return run_shape(*SHAPE)


if __name__ == "__main__":
    raise SystemExit(main())
