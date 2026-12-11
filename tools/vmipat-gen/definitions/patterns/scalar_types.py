# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Scalar type spelling and exact integer literals shared by iota patterns."""
from framework.model.spec_layouts import layouts as layout_types
from framework.model.spec_types import builtin


def is_float(element):
    return element in (builtin.f16, builtin.f32)


def is_explicit_signedness(element):
    return element.signedness in ("signed", "unsigned")


def signless(element):
    """Signless spelling of an integer element/base type."""
    if element.signedness in ("signed", "unsigned"):
        return element.with_signedness("signless")
    return element


def element_bits(element):
    return element.width


def integer_literal(value, bits):
    """Print an integer as the signed representative of its bit pattern."""
    modulus = 1 << bits
    value %= modulus
    if value >= modulus // 2:
        value -= modulus
    return value


NONCONTIGUOUS_CAST_LAYOUTS = (
    ("ls2", layout_types.contiguous(lane_stride=2)),
    ("ls4", layout_types.contiguous(lane_stride=4)),
    ("d2", layout_types.deinterleaved(2)),
    ("d4", layout_types.deinterleaved(4)),
    ("d2ls2", layout_types.deinterleaved(2, lane_stride=2)),
    ("d2ls4", layout_types.deinterleaved(2, lane_stride=4)),
    ("d4ls2", layout_types.deinterleaved(4, lane_stride=2)),
    ("d4ls4", layout_types.deinterleaved(4, lane_stride=4)),
    ("bd2", layout_types.block_deinterleaved(2)),
    ("bd4", layout_types.block_deinterleaved(4)),
)
