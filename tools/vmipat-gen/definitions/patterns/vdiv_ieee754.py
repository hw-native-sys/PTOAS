# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""VMIPAT physical graph for the upstream IEEE-754 f32 FTZ-false divide.

Transcribed from ``origin/master:lib/SoftOps/div_ieee754.py``.  The module is
split by the upstream helper structure: operand classification, normalization,
sticky direction, exponent re-application and subnormal rounding, and NaN
application.  Both FTZ-false variants share the normalization and rounding
path; only the normalized quotient and the sticky tie input differ.
"""

from typing import NamedTuple

from framework.model.spec_types import builtin

from definitions.patterns.vdiv_common import (
    bitcast,
    broadcast_integer,
    scalar_constant,
    vector_type,
)
from definitions.patterns.vdiv_compensated import compensated_divide


_F32_INF = 0x7F800000
_F32_NAN = 0x7FC00000
_SIGN_BIT = 0x80000000
_EXP_MASK = 0x7F800000
_MANTISSA_MASK = 0x007FFFFF
_IMPLICIT_BIT = 0x00800000
_EXP_NORMALIZER = 0x3F800000
_EXPONENT_EXTRACTOR = 0x807FFFFF


class _SubnormalRemainder(NamedTuple):
    dst: object
    round_mask: object
    one: object
    kept: object
    rem: object
    half: object


def _u32(pto, reference, value):
    return broadcast_integer(pto, reference, value, builtin.ui32)


def _i32(pto, reference, value):
    return broadcast_integer(pto, reference, value, builtin.si32)


def _f32(pto, reference, value):
    return pto.vbr(scalar_constant(pto, float(value), builtin.f32),
                   result=vector_type(reference, builtin.f32), role="semantic")


def _i16(pto, value):
    return scalar_constant(pto, value, builtin.i16)


def _f32_scalar(pto, value):
    return scalar_constant(pto, float(value), builtin.f32)


def _i32_scalar(pto, value):
    return scalar_constant(pto, value, builtin.i32)


def _classify_operands(pto, src0, src1, mask):
    """Absolute values, inf/zero predicates, and the subnormal masks."""
    src0_abs = pto.vabs(src0, mask, result=src0.type, role="semantic")
    src1_abs = pto.vabs(src1, mask, result=src1.type, role="semantic")

    src0_bits = bitcast(pto, src0_abs, builtin.ui32)
    src1_bits = bitcast(pto, src1_abs, builtin.ui32)
    inf = _u32(pto, src0_bits, _F32_INF)
    invalid = pto.por(
        pto.vcmp(src0_bits, inf, mask, cmp_mode='eq',
                 result=mask.type, role="semantic"),
        pto.vcmp(src1_bits, inf, mask, cmp_mode='eq',
                 result=mask.type, role="semantic"),
        mask, result=mask.type, role="predicateSetup")

    zero = _u32(pto, src0_bits, 0)
    invalid = pto.por(
        invalid,
        pto.vcmp(src0_bits, zero, mask, cmp_mode='eq',
                 result=mask.type, role="semantic"),
        mask, result=mask.type, role="predicateSetup")
    invalid = pto.por(
        invalid,
        pto.vcmp(src1_bits, zero, mask, cmp_mode='eq',
                 result=mask.type, role="semantic"),
        mask, result=mask.type, role="predicateSetup")
    valid = pto.pnot(invalid, mask, result=mask.type, role="predicateSetup")

    min_normal = _f32(pto, src0_abs, float.fromhex("0x1p-126"))
    src0_subnormal = pto.vcmp(src0_abs, min_normal, mask, cmp_mode='lt',
                              result=mask.type, role="semantic")
    src0_normal = pto.pnot(src0_subnormal, mask, result=mask.type,
                           role="predicateSetup")
    src1_subnormal = pto.vcmp(src1_abs, min_normal, mask, cmp_mode='lt',
                              result=mask.type, role="semantic")
    src1_normal = pto.pnot(src1_subnormal, mask, result=mask.type,
                           role="predicateSetup")

    return {
        "src0_abs": src0_abs,
        "src1_abs": src1_abs,
        "src0_subnormal": src0_subnormal,
        "src0_normal": src0_normal,
        "src1_subnormal": src1_subnormal,
        "src1_normal": src1_normal,
        "valid": valid,
    }


def _normalize_operands(pto, src0, src1, mask, state):
    """Scale subnormal operands by 2^23 and standardize both exponents."""
    enlarge = _f32_scalar(pto, float.fromhex("0x1p23"))
    src0_sub_scaled = pto.vmuls(src0, enlarge, state["src0_subnormal"],
                                result=src0.type, role="semantic")
    src1_sub_scaled = pto.vmuls(src1, enlarge, state["src1_subnormal"],
                                result=src1.type, role="semantic")

    src0_all = pto.vsel(src0, src0_sub_scaled, state["src0_normal"],
                        result=src0.type, role="semantic")
    src1_all = pto.vsel(src1, src1_sub_scaled, state["src1_normal"],
                        result=src1.type, role="semantic")

    valid = state["valid"]
    extractor = _u32(pto, src0_all, _EXPONENT_EXTRACTOR)
    normalizer = _u32(pto, src0_all, _EXP_NORMALIZER)
    src0_norm = pto.vadd(
        pto.vand(bitcast(pto, src0_all, builtin.ui32), extractor, valid,
                 result=vector_type(src0_all, builtin.ui32), role="semantic"),
        normalizer, valid, result=vector_type(src0_all, builtin.ui32),
        role="semantic")
    src1_norm = pto.vadd(
        pto.vand(bitcast(pto, src1_all, builtin.ui32), extractor, valid,
                 result=vector_type(src1_all, builtin.ui32), role="semantic"),
        normalizer, valid, result=vector_type(src1_all, builtin.ui32),
        role="semantic")
    src0_norm = pto.vsel(bitcast(pto, src0_norm, builtin.f32), src0_all, valid,
                         result=src0.type, role="semantic")
    src1_norm = pto.vsel(bitcast(pto, src1_norm, builtin.f32), src1_all, valid,
                         result=src1.type, role="semantic")

    return {
        "src0_all": src0_all,
        "src1_all": src1_all,
        "src0_norm": src0_norm,
        "src1_norm": src1_norm,
    }


def _normalize(pto, src0, src1, mask):
    """Acquire the normalized operands and masks shared by both variants."""
    state = _classify_operands(pto, src0, src1, mask)
    state.update(_normalize_operands(pto, src0, src1, mask, state))
    return state


def _sticky_direction(pto, state, quotient, mask):
    """``DivF32StickyDir``: sticky-positive / sticky-zero masks of the residual."""
    src0_norm = state["src0_norm"]
    neg_src1 = pto.vmuls(state["src1_norm"], _f32_scalar(pto, -1.0), mask,
                         result=state["src1_norm"].type, role="semantic")
    residual = pto.vmula(src0_norm, quotient, neg_src1, mask,
                         result=src0_norm.type, role="semantic")

    gt_zero = pto.vcmps(residual, _f32_scalar(pto, 0.0), mask, cmp_mode='gt',
                        result=mask.type, role="semantic")
    lt_zero = pto.vcmps(residual, _f32_scalar(pto, 0.0), mask, cmp_mode='lt',
                        result=mask.type, role="semantic")
    sticky_zero = pto.vcmps(residual, _f32_scalar(pto, 0.0), mask,
                            cmp_mode='eq', result=mask.type, role="semantic")

    src0_sign = pto.vand(bitcast(pto, src0_norm, builtin.ui32),
                         _u32(pto, src0_norm, _SIGN_BIT), mask,
                         result=vector_type(src0_norm, builtin.ui32),
                         role="semantic")
    src0_positive = pto.vcmp(src0_sign, _u32(pto, src0_norm, 0), mask,
                             cmp_mode='eq', result=mask.type,
                             role="semantic")
    src0_negative = pto.pnot(src0_positive, mask, result=mask.type,
                             role="predicateSetup")

    same_sign = pto.pand(gt_zero, src0_positive, mask, result=mask.type,
                         role="predicateSetup")
    other_sign = pto.pand(lt_zero, src0_negative, mask, result=mask.type,
                          role="predicateSetup")
    return pto.por(same_sign, other_sign, mask, result=mask.type,
                   role="predicateSetup"), sticky_zero


def _scaled_mantissa(pto, dst, scale, mask):
    """Recover the signed quotient exponent and its implicit mantissa bit."""
    sign_mask = _u32(pto, dst, _SIGN_BIT)
    mantissa_mask = _u32(pto, dst, _MANTISSA_MASK)
    dst_bits = bitcast(pto, dst, builtin.ui32)
    q_sign = pto.vand(dst_bits, sign_mask, mask,
                      result=dst_bits.type, role="semantic")
    q_exp = pto.vshrs(
        pto.vand(dst_bits, _u32(pto, dst, _EXP_MASK), mask,
                 result=dst_bits.type, role="semantic"),
        _i16(pto, 23), mask, result=dst_bits.type, role="semantic")
    e = pto.vadd(
        pto.vsub(bitcast(pto, q_exp, builtin.si32), _i32(pto, dst, 127), mask,
                 result=vector_type(dst, builtin.si32), role="semantic"),
        scale, mask, result=scale.type, role="semantic")

    q_mantissa = pto.vand(dst_bits, mantissa_mask, mask,
                          result=dst_bits.type, role="semantic")
    m24 = pto.vor(q_mantissa, _u32(pto, dst, _IMPLICIT_BIT), mask,
                  result=dst_bits.type, role="semantic")
    return q_sign, q_mantissa, m24, e


def _normal_scaled_result(pto, dst, q_sign, q_mantissa, e, mask):
    """Apply overflow and normal-range exponent results."""
    overflow = pto.vcmp(e, _i32(pto, dst, 127), mask, cmp_mode='gt',
                        result=mask.type, role="semantic")
    inf_bits = pto.vor(q_sign, _u32(pto, dst, _F32_INF), overflow,
                       result=q_sign.type, role="semantic")
    dst = pto.vsel(bitcast(pto, inf_bits, builtin.f32), dst, overflow,
                   result=dst.type, role="semantic")

    not_overflow = pto.pnot(overflow, mask, result=mask.type, role="predicateSetup")
    normal = pto.vcmp(e, _i32(pto, dst, -126), not_overflow, cmp_mode='ge',
                      result=mask.type, role="semantic")
    normal_exp = pto.vshls(
        pto.vadds(e, _i32_scalar(pto, 127), normal,
                  result=e.type, role="semantic"),
        _i16(pto, 23), normal, result=e.type, role="semantic")
    normal_bits = pto.vor(q_sign, bitcast(pto, normal_exp, builtin.ui32), normal,
                          result=q_sign.type, role="semantic")
    normal_bits = pto.vor(normal_bits, q_mantissa, normal,
                          result=normal_bits.type, role="semantic")
    dst = pto.vsel(bitcast(pto, normal_bits, builtin.f32), dst, normal,
                   result=dst.type, role="semantic")
    return dst, normal, not_overflow


def _subnormal_remainder(pto, dst, q_sign, m24, e, normal, not_overflow, mask):
    """Form the kept significand and discarded remainder for subnormals."""
    subnormal = pto.pnot(normal, not_overflow, result=mask.type,
                         role="predicateSetup")
    drop = pto.vsub(_i32(pto, dst, -126), e, subnormal,
                    result=e.type, role="semantic")
    zero_mask = pto.vcmp(drop, _i32(pto, dst, 24), subnormal, cmp_mode='gt',
                         result=mask.type, role="semantic")
    dst = pto.vsel(bitcast(pto, q_sign, builtin.f32), dst, zero_mask,
                   result=dst.type, role="semantic")

    round_mask = pto.pnot(zero_mask, subnormal, result=mask.type,
                          role="predicateSetup")
    one = _u32(pto, dst, 1)
    drop_shift = bitcast(pto, drop, builtin.si32)
    kept = pto.vshr(m24, drop_shift, round_mask, result=m24.type,
                    role="semantic")
    rem_mask = pto.vsub(pto.vshl(one, drop_shift, round_mask, result=one.type,
                                 role="semantic"), one, round_mask,
                        result=one.type, role="semantic")
    rem = pto.vand(m24, rem_mask, round_mask, result=m24.type,
                   role="semantic")
    drop_minus_one = pto.vsub(drop, _i32(pto, dst, 1), round_mask,
                              result=drop.type, role="semantic")
    half = pto.vshl(one, bitcast(pto, drop_minus_one, builtin.si32), round_mask,
                    result=one.type, role="semantic")
    return _SubnormalRemainder(dst, round_mask, one, kept, rem, half)


def _subnormal_round_result(pto, dst, q_sign, m24, e, normal, not_overflow, sticky, mask):
    """Round the underflow range to nearest even with the sticky residual."""
    dst, round_mask, one, kept, rem, half = _subnormal_remainder(
        pto, dst, q_sign, m24, e, normal, not_overflow, mask)
    rem_gt_half = pto.vcmp(rem, half, round_mask, cmp_mode='gt',
                           result=mask.type, role="semantic")
    rem_eq_half = pto.vcmp(rem, half, round_mask, cmp_mode='eq',
                           result=mask.type, role="semantic")
    kept_lsb = pto.vand(kept, one, round_mask, result=kept.type,
                        role="semantic")
    kept_odd = pto.vcmp(kept_lsb, _u32(pto, dst, 0), round_mask,
                        cmp_mode='ne', result=mask.type, role="semantic")

    if sticky is None:
        tie_up = pto.pand(rem_eq_half, kept_odd, round_mask,
                          result=mask.type, role="predicateSetup")
    else:
        sticky_positive, sticky_zero = sticky
        tie_up = pto.por(
            sticky_positive,
            pto.pand(sticky_zero, kept_odd, round_mask, result=mask.type,
                     role="predicateSetup"),
            round_mask, result=mask.type, role="predicateSetup")
        tie_up = pto.pand(tie_up, rem_eq_half, round_mask, result=mask.type,
                          role="predicateSetup")
    round_up = pto.por(rem_gt_half, tie_up, round_mask, result=mask.type,
                       role="predicateSetup")
    kept = pto.vsel(pto.vadd(kept, one, round_up, result=kept.type,
                             role="semantic"), kept, round_up,
                    result=kept.type, role="semantic")

    result_bits = pto.vor(q_sign, kept, round_mask, result=q_sign.type,
                          role="semantic")
    return pto.vsel(bitcast(pto, result_bits, builtin.f32), dst, round_mask,
                    result=dst.type, role="semantic")


def _scale_round(pto, dst, scale, sticky, mask):
    """``DivF32ScaleRound``: exponent re-application and subnormal rounding."""
    q_sign, q_mantissa, m24, exponent = _scaled_mantissa(pto, dst, scale, mask)
    dst, normal, not_overflow = _normal_scaled_result(
        pto, dst, q_sign, q_mantissa, exponent, mask)
    return _subnormal_round_result(
        pto, dst, q_sign, m24, exponent, normal, not_overflow, sticky, mask)


def _quotient_scale(pto, state, mask):
    """Exponent difference ``e0 - e1``, corrected for scaled subnormals."""
    exp_mask = _u32(pto, state["src0_all"], _EXP_MASK)
    src0_exp = pto.vshrs(
        pto.vand(bitcast(pto, state["src0_all"], builtin.ui32), exp_mask, mask,
                 result=vector_type(state["src0_all"], builtin.ui32),
                 role="semantic"),
        _i16(pto, 23), mask, result=vector_type(state["src0_all"], builtin.ui32),
        role="semantic")
    src1_exp = pto.vshrs(
        pto.vand(bitcast(pto, state["src1_all"], builtin.ui32), exp_mask, mask,
                 result=vector_type(state["src1_all"], builtin.ui32),
                 role="semantic"),
        _i16(pto, 23), mask, result=vector_type(state["src1_all"], builtin.ui32),
        role="semantic")
    scale = pto.vsub(bitcast(pto, src0_exp, builtin.si32),
                     bitcast(pto, src1_exp, builtin.si32), mask,
                     result=vector_type(state["src0_all"], builtin.si32),
                     role="semantic")
    src0_sub = state["src0_subnormal"]
    scale = pto.vsel(pto.vadds(scale, _i32_scalar(pto, -23), src0_sub,
                               result=scale.type, role="semantic"),
                     scale, src0_sub, result=scale.type, role="semantic")
    src1_sub = state["src1_subnormal"]
    return pto.vsel(pto.vadds(scale, _i32_scalar(pto, 23), src1_sub,
                              result=scale.type, role="semantic"),
                    scale, src1_sub, result=scale.type, role="semantic")


def _apply_nan(pto, state, dst, mask, result_role):
    """Propagate NaN operands into the result."""
    nan = pto.por(
        pto.vcmp(state["src0_abs"], state["src0_abs"], mask, cmp_mode='ne',
                 result=mask.type, role="semantic"),
        pto.vcmp(state["src1_abs"], state["src1_abs"], mask, cmp_mode='ne',
                 result=mask.type, role="semantic"),
        mask, result=mask.type, role="predicateSetup")
    return pto.vsel(bitcast(pto, _u32(pto, state["src0_abs"], _F32_NAN),
                            builtin.f32), dst, nan, result=dst.type,
                    role=result_role)


def div_vf32_ieee754(pto, lhs, rhs, mask, *, ulp0, result_role="semantic"):
    """``DivIEEE754FloatImpl`` for A5 f32, for one physical part."""
    state = _normalize(pto, lhs, rhs, mask)
    if ulp0:
        dst = compensated_divide(pto, state["src0_norm"],
                                 state["src1_norm"], mask)
        sticky = _sticky_direction(pto, state, dst, state["valid"])
    else:
        dst = pto.vdiv(state["src0_norm"], state["src1_norm"], mask,
                       result=state["src0_norm"].type, role="semantic")
        sticky = None
    dst = _scale_round(pto, dst, _quotient_scale(pto, state, mask), sticky,
                       state["valid"])
    return _apply_nan(pto, state, dst, mask, result_role)


ieee754_divide = div_vf32_ieee754


def div_vf32_ulp0_ftz_false(pto, lhs, rhs, mask):
    """IEEE 0-ULP FTZ-false variant for one physical part."""
    return div_vf32_ieee754(pto, lhs, rhs, mask, ulp0=True)


def div_vf32_ulp1_ftz_false(pto, lhs, rhs, mask):
    """IEEE 1-ULP FTZ-false variant for one physical part."""
    return div_vf32_ieee754(pto, lhs, rhs, mask, ulp0=False)
