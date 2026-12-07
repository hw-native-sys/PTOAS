# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Scalar type spelling and exact integer literals shared by iota patterns."""


def is_float(element):
    return element in ("f16", "f32")


def is_explicit_signedness(element):
    return element.startswith(("si", "ui"))


def signless(element):
    """Signless spelling of an integer element/base type."""
    if element.startswith(("si", "ui")):
        return "i" + element[2:]
    return element


def element_bits(element):
    return int("".join(character for character in element
                       if character.isdigit()))


def integer_literal(value, bits):
    """Print an integer as the signed representative of its bit pattern."""
    modulus = 1 << bits
    value %= modulus
    if value >= modulus // 2:
        value -= modulus
    return str(value)


NONCONTIGUOUS_CAST_LAYOUTS = (
    ("ls2", "contiguous, lane_stride = 2"),
    ("ls4", "contiguous, lane_stride = 4"),
    ("d2", "deinterleaved = 2"),
    ("d4", "deinterleaved = 4"),
    ("d2ls2", "deinterleaved = 2, lane_stride = 2"),
    ("d2ls4", "deinterleaved = 2, lane_stride = 4"),
    ("d4ls2", "deinterleaved = 4, lane_stride = 2"),
    ("d4ls4", "deinterleaved = 4, lane_stride = 4"),
    ("bd2", "block_deinterleaved = 2"),
    ("bd4", "block_deinterleaved = 4"),
)
