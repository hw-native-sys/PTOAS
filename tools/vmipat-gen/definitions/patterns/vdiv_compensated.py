# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""VMIPAT physical graph for the upstream f32 compensated divide.

Transcribed from ``gitcode/master:lib/SoftOps/div_vector.py``.  The graph keeps
the upstream order and the fused residual:

    z      = vdiv(lhs, rhs, mask)              # intrinsic seed, no attribute
    y      = -rhs
    r      = |lhs + z*y|                       # one fused vmula
    zPre   = bitwise neighbour of z (-1)
    zNext  = bitwise neighbour of z (+1)
    rPre   = |lhs + zPre*y|, rNext = |lhs + zNext*y|
    the first strict comparison selects zPre on equal residuals; zNext wins
    only on strict improvement. Special lanes keep z.
"""

from framework.model.spec_types import builtin
from definitions.patterns.vdiv_common import (
    bitcast,
    broadcast_integer,
    integer_constant,
    scalar_constant,
    vector_type,
)


_F32_INF_BITS = 0xFF800000
_SIGN_BIT = 0x80000000


def _u32(pto, reference, value):
    return broadcast_integer(pto, reference, value, builtin.ui32)


def _si32_scalar(pto, value):
    return integer_constant(pto, value, builtin.i32)


def _f32_scalar(pto, value):
    return scalar_constant(pto, float(value), builtin.f32)


def _special_mask(pto, quotient, mask, bits=None):
    """Classify non-finite and zero quotients, preserving the native value.

    ``|bits| >= 0x7F800000`` covers both infinities and every NaN payload; the
    separate zero compare covers both signed zeros.  Ordinary finite values
    therefore stay eligible for residual compensation.  The tag is formed with
    the upstream ``0x80000000`` OR and the upstream ``0xFF800000`` threshold.
    ``bits`` lets the caller reuse its quotient view instead of emitting a
    second identical ``vbitcast``.
    """
    if bits is None:
        bits = bitcast(pto, quotient, builtin.ui32)
    tagged = pto.vor(bits, _u32(pto, bits, _SIGN_BIT), mask,
                     result=bits.type, role="semantic")
    non_finite = pto.vcmps(
        tagged, scalar_constant(pto, _F32_INF_BITS, builtin.i32), mask,
        cmp_mode='ge', result=mask.type, role="semantic")
    zero = pto.vcmps(quotient, scalar_constant(pto, 0.0, builtin.f32), mask,
                     cmp_mode='eq', result=mask.type, role="semantic")
    return pto.por(non_finite, zero, mask, result=mask.type,
                   role="predicateSetup")


def _residuals_and_neighbors(pto, lhs, rhs, quotient, mask):
    """Measure the quotient and its adjacent representable candidates."""
    negative_rhs = pto.vmuls(rhs, _f32_scalar(pto, -1.0), mask,
                             result=rhs.type, role="semantic")
    residual = pto.vabs(
        pto.vmula(lhs, quotient, negative_rhs, mask,
                  result=lhs.type, role="semantic"),
        mask, result=lhs.type, role="semantic")

    previous_bits = pto.vadds(bitcast(pto, quotient, builtin.si32),
                              _si32_scalar(pto, -1), mask,
                              result=vector_type(quotient, builtin.si32),
                              role="semantic")
    previous = bitcast(pto, previous_bits, builtin.f32)
    following_bits = pto.vadds(bitcast(pto, quotient, builtin.si32),
                               _si32_scalar(pto, 1), mask,
                               result=vector_type(quotient, builtin.si32),
                               role="semantic")
    following = bitcast(pto, following_bits, builtin.f32)

    residual_previous = pto.vabs(
        pto.vmula(lhs, previous, negative_rhs, mask,
                  result=lhs.type, role="semantic"),
        mask, result=lhs.type, role="semantic")
    residual_following = pto.vabs(
        pto.vmula(lhs, following, negative_rhs, mask,
                  result=lhs.type, role="semantic"),
        mask, result=lhs.type, role="semantic")
    return previous, following, residual, residual_previous, residual_following


def compensated_divide(pto, lhs, rhs, mask, *, result_role="semantic"):
    """Emit the product 0-ULP f32 compensated divide for one part.

    Match mainline: ties select the previous neighbour, then keep the best.
    Underflowed residuals can therefore produce a one-ULP error.
    """
    quotient = pto.vdiv(lhs, rhs, mask, result=lhs.type, role="semantic")
    quotient_bits = bitcast(pto, quotient, builtin.ui32)
    special = _special_mask(pto, quotient, mask, quotient_bits)
    previous, following, residual, prior_residual, next_residual = (
        _residuals_and_neighbors(pto, lhs, rhs, quotient, mask))
    current_better = pto.vcmp(residual, prior_residual, mask, cmp_mode='lt',
                              result=mask.type, role="semantic")
    best = pto.vsel(quotient, previous, current_better,
                    result=quotient.type, role="semantic")
    best_residual = pto.vsel(residual, prior_residual, current_better,
                             result=residual.type, role="semantic")
    following_better = pto.vcmp(next_residual, best_residual, mask, cmp_mode='lt',
                                result=mask.type, role="semantic")
    best = pto.vsel(following, best, following_better,
                    result=quotient.type, role="semantic")
    return pto.vsel(quotient, best, special,
                    result=quotient.type, role=result_role)


div_vf32_compensated = compensated_divide
