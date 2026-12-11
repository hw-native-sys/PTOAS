# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Physical-part wrappers shared by selector registration.

The wrappers do not enumerate layouts and do not align masks.  A registration
site calls ``align`` first, exactly like the current ``binary.py`` masked
wrapper, then hands the per-part sequence to these functions.
"""

from definitions.patterns.vdiv_compensated import compensated_divide
from definitions.patterns.vdiv_ieee754 import div_vf32_ieee754


def _require_same_arity(lhs, rhs, mask):
    if not (len(lhs) == len(rhs) == len(mask)):
        raise ValueError("vdiv physical operand and predicate arity mismatch")


def intrinsic_divide(pto, lhs, rhs, mask):
    """Emit the intrinsic seed divide without a software precision attribute."""
    return pto.vdiv(lhs, rhs, mask, result=lhs.type, role="semantic")


def compensated_divide_parts(pto, lhs, rhs, mask):
    """Map the compensated graph over one or more physical parts."""
    _require_same_arity(lhs, rhs, mask)
    return tuple(compensated_divide(pto, left, right, part_mask)
                 for left, right, part_mask in zip(lhs, rhs, mask))


def ieee754_divide_parts(pto, lhs, rhs, mask, *, ulp0):
    """Map one IEEE FTZ-false graph over one or more physical parts."""
    _require_same_arity(lhs, rhs, mask)
    return tuple(div_vf32_ieee754(pto, left, right, part_mask, ulp0=ulp0)
                 for left, right, part_mask in zip(lhs, rhs, mask))
