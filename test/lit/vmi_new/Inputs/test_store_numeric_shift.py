# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exhaustive defined-bit propagation against concrete four-bit values."""
from types import SimpleNamespace
from check_vmipat_store_numeric import CompositionInterpreter, NumericVector

interpreter = CompositionInterpreter.__new__(CompositionInterpreter)
checks = 0
for signed in (False, True):
    element = "i4" if signed else "ui4"
    node = SimpleNamespace(results=(SimpleNamespace(type=f"!pto.vreg<1x{element}>"),))
    for known in range(16):
        for value in range(16):
            possibilities = [x for x in range(16) if x & known == value & known]
            for amount in range(5):
                for op in ("pto.vshls", "pto.vshrs"):
                    output = interpreter._shift(op, (NumericVector(4, (value,), (known,)), amount, (True,)), node)
                    concrete = []
                    for x in possibilities:
                        if op == "pto.vshls":
                            y = x << amount
                        else:
                            y = (x - 16 if signed and x & 8 else x) >> amount
                        concrete.append(y & 15)
                    variable = 0
                    for y in concrete:
                        variable |= y ^ concrete[0]
                    expected = 15 ^ variable
                    if output.defined != (expected,):
                        raise ValueError((signed, known, value, amount, op, output, expected))
                    if output.lanes[0] & expected != concrete[0] & expected:
                        raise ValueError("known output bits disagree with concrete values")
                    checks += 1
print(f"SHIFT_DEFINED exhaustive={checks} PASS")
