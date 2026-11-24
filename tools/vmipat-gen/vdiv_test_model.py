# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host-side exact model and graph interpreter for the division helper tests.

The model uses ``Fraction`` for finite values and explicit IEEE-754 special
handling.  It is independent of the SoftOps transcription and of the graph
interpreter.  It models correctly rounded binary32 add, multiply, fused
multiply-add, and divide.  It is evidence about the emitted algorithm on the
host, not evidence about device behavior or hardware FTZ.

The interpreter evaluates the actual physical graph emitted by the production
helpers, including the caller mask on every masked node.  Masked-off lanes are
defined by VMI zero mode and are evaluated as the all-zero value; the tests
assert those zero outputs rather than treating inactive lanes as undefined.
"""

import re
import struct
from fractions import Fraction


NAN_BITS = 0x7FC00000
INF_BITS = 0x7F800000
SIGN_BITS = 0x80000000
EXP_BITS = 0x7F800000
MANTISSA_BITS = 0x007FFFFF
HIDDEN_BIT = 0x00800000
TWO = Fraction(2)
LANES = 64
_MASK_ALL = (1 << LANES) - 1
_VREG = re.compile(r"^!pto\.vreg<(\d+)x(.+)>$")


def bits_to_float(bits):
    """Interpret a 32-bit pattern as the nearest Python float."""
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def float_to_bits(value):
    """Round a Python float to binary32 and return its bit pattern."""
    return struct.unpack("<I", struct.pack("<f", value))[0]


def is_nan(bits):
    return (bits & EXP_BITS) == EXP_BITS and (bits & MANTISSA_BITS) != 0


def is_inf(bits):
    return (bits & 0x7FFFFFFF) == INF_BITS


def is_zero(bits):
    return (bits & 0x7FFFFFFF) == 0


def sign_of(bits):
    return 1 if bits & SIGN_BITS else 0


def finite_fraction(bits):
    """Return the exact value of a finite binary32 bit pattern."""
    sign = -1 if bits & SIGN_BITS else 1
    exponent = (bits >> 23) & 0xFF
    fraction = bits & MANTISSA_BITS
    if exponent == 0:
        value = Fraction(fraction, 1 << 149)
    else:
        value = Fraction(HIDDEN_BIT | fraction, 1 << 23) * TWO ** (exponent - 127)
    return sign * value


def _round_half_even(value):
    numerator, denominator = value.numerator, value.denominator
    quotient, remainder = divmod(numerator, denominator)
    twice = 2 * remainder
    if twice > denominator or (twice == denominator and quotient & 1):
        quotient += 1
    return quotient


def _floor_log2(value):
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    while TWO ** exponent > value:
        exponent -= 1
    while TWO ** (exponent + 1) <= value:
        exponent += 1
    return exponent


def round_fraction(value, *, negative_zero=False):
    """Round an exact rational to binary32, round-to-nearest-even."""
    sign = SIGN_BITS if (value < 0 or (value == 0 and negative_zero)) else 0
    magnitude = abs(value)
    if magnitude == 0:
        return sign
    exponent = _floor_log2(magnitude)
    if exponent > 127:
        return sign | INF_BITS
    if exponent >= -126:
        scaled = magnitude / TWO ** (exponent - 23)
        significand = _round_half_even(scaled)
        if significand == 1 << 24:
            significand >>= 1
            exponent += 1
            if exponent > 127:
                return sign | INF_BITS
        return sign | ((exponent + 127) << 23) | (significand - (1 << 23))
    subnormal = _round_half_even(magnitude / TWO ** -149)
    if subnormal == 0:
        return sign
    if subnormal >= 1 << 23:
        return sign | (1 << 23)
    return sign | subnormal


def _zero(sign):
    return SIGN_BITS if sign else 0


def add_bits(lhs, rhs):
    if is_nan(lhs) or is_nan(rhs):
        return NAN_BITS
    lhs_sign, rhs_sign = sign_of(lhs), sign_of(rhs)
    if is_inf(lhs) or is_inf(rhs):
        if is_inf(lhs) and is_inf(rhs) and lhs_sign != rhs_sign:
            return NAN_BITS
        return INF_BITS | (SIGN_BITS if (lhs_sign if is_inf(lhs) else rhs_sign) else 0)
    if is_zero(lhs) and is_zero(rhs):
        return _zero(lhs_sign and rhs_sign)
    return round_fraction(finite_fraction(lhs) + finite_fraction(rhs))


def sub_bits(lhs, rhs):
    return add_bits(lhs, rhs ^ SIGN_BITS)


def mul_bits(lhs, rhs):
    if is_nan(lhs) or is_nan(rhs):
        return NAN_BITS
    sign = sign_of(lhs) ^ sign_of(rhs)
    if (is_inf(lhs) and is_zero(rhs)) or (is_zero(lhs) and is_inf(rhs)):
        return NAN_BITS
    if is_inf(lhs) or is_inf(rhs):
        return INF_BITS | (SIGN_BITS if sign else 0)
    if is_zero(lhs) or is_zero(rhs):
        return _zero(sign)
    return round_fraction(finite_fraction(lhs) * finite_fraction(rhs),
                          negative_zero=bool(sign))


def fma_bits(acc, lhs, rhs):
    """Exact ``acc + lhs * rhs`` with one final binary32 rounding."""
    if is_nan(acc) or is_nan(lhs) or is_nan(rhs):
        return NAN_BITS
    product_sign = sign_of(lhs) ^ sign_of(rhs)
    if is_inf(lhs) or is_inf(rhs):
        if is_zero(lhs) or is_zero(rhs):
            return NAN_BITS
        if is_inf(acc) and sign_of(acc) != product_sign:
            return NAN_BITS
        return INF_BITS | (SIGN_BITS if product_sign else 0)
    if is_inf(acc):
        return acc
    value = finite_fraction(lhs) * finite_fraction(rhs) + finite_fraction(acc)
    if value == 0:
        product_zero = is_zero(lhs) or is_zero(rhs)
        if product_zero and is_zero(acc):
            return _zero(product_sign and sign_of(acc))
        return 0
    return round_fraction(value)


def div_bits(lhs, rhs):
    if is_nan(lhs) or is_nan(rhs):
        return NAN_BITS
    sign = sign_of(lhs) ^ sign_of(rhs)
    if (is_inf(lhs) and is_inf(rhs)) or (is_zero(lhs) and is_zero(rhs)):
        return NAN_BITS
    if is_inf(lhs):
        return INF_BITS | (SIGN_BITS if sign else 0)
    if is_inf(rhs):
        return _zero(sign)
    if is_zero(rhs):
        return INF_BITS | (SIGN_BITS if sign else 0)
    if is_zero(lhs):
        return _zero(sign)
    return round_fraction(finite_fraction(lhs) / finite_fraction(rhs),
                          negative_zero=bool(sign))


def abs_bits(bits):
    return bits & 0x7FFFFFFF


def compare_bits(lhs, rhs, mode):
    if mode in ("eq", "ne"):
        if is_nan(lhs) or is_nan(rhs):
            return mode == "ne"
        equal = lhs == rhs or (is_zero(lhs) and is_zero(rhs))
        return equal if mode == "eq" else not equal
    if is_nan(lhs) or is_nan(rhs):
        return False
    left = bits_to_float(lhs)
    right = bits_to_float(rhs)
    return {
        "lt": left < right,
        "le": left <= right,
        "gt": left > right,
        "ge": left >= right,
    }[mode]


def ulp_distance(lhs, rhs):
    """Distance on the monotonic integer ordering of finite bit patterns."""
    def ordered(bits):
        signed = bits if bits < 0x80000000 else bits - 0x100000000
        return 0x80000000 - signed if signed < 0 else signed

    return abs(ordered(lhs) - ordered(rhs))


def _lanes(typ):
    match = _VREG.match(typ)
    if match is None:
        raise ValueError(f"unsupported physical type {typ}")
    return int(match.group(1), 10)


def _element(typ):
    match = _VREG.match(typ)
    if match is not None:
        return match.group(2)
    if typ.startswith("!pto.mask<"):
        return "mask"
    return typ


def _is_active(mask, lane):
    return (mask >> lane) & 1


def _masked_binary(lhs, rhs, mask, operation, zero):
    return [operation(left, right) if _is_active(mask, lane) else zero
            for lane, (left, right) in enumerate(zip(lhs, rhs))]


def _masked_unary(value, mask, operation, zero):
    return [operation(item) if _is_active(mask, lane) else zero
            for lane, item in enumerate(value)]


def _integer_bits(value, width=32):
    return value & ((1 << width) - 1)


def _signed32(value):
    value = _integer_bits(value)
    return value - (1 << 32) if value & 0x80000000 else value


def _compare_values(lhs, rhs, mode, element):
    if element == "f32":
        return compare_bits(lhs, rhs, mode)
    if element.startswith("si"):
        left, right = _signed32(lhs), _signed32(rhs)
    elif element.startswith("ui"):
        left, right = _integer_bits(lhs), _integer_bits(rhs)
    else:
        left, right = lhs, rhs
    return {
        "eq": left == right,
        "ne": left != right,
        "lt": left < right,
        "le": left <= right,
        "gt": left > right,
        "ge": left >= right,
    }[mode]


class Machine:
    """Evaluate one Graph on concrete input values."""

    def __init__(self, graph):
        self.graph = graph
        self.values = {}
        self.attrs = {}

    def _operand(self, value):
        if value not in self.values:
            raise ValueError(f"undefined interpretation of {value.name}")
        return self.values[value]

    def _attr(self, node, name):
        for key, value in node.attrs:
            if key == name:
                return value
        raise ValueError(f"missing attribute {name} on {node.op}")

    def _constant(self, node):
        literal = self._attr(node, "value")
        text = literal.text if hasattr(literal, "text") else str(literal)
        payload, scalar_type = (part.strip() for part in text.split(":", 1))
        if scalar_type == "f32":
            return float_to_bits(float(payload))
        return int(payload, 0)

    def _run_node(self, node):
        op = node.op.removeprefix("pto.")
        operands = [self._operand(value) for value in node.operands]
        if op == "constant":
            return self._constant(node)
        if op == "pset_b32":
            return _MASK_ALL
        if op == "vbr":
            lanes = _lanes(node.results[0].type)
            return [operands[0]] * lanes
        if op == "vdup":
            scalar, mask = operands
            return [scalar if _is_active(mask, lane) else 0
                    for lane in range(_lanes(node.results[0].type))]
        if op == "vbitcast":
            return operands[0]
        if op == "vsel":
            true_value, false_value, predicate = operands
            return [yes if _is_active(predicate, lane) else no
                    for lane, (yes, no) in enumerate(zip(true_value, false_value))]
        if op == "vdiv":
            left, right, mask = operands
            return _masked_binary(left, right, mask, div_bits, 0)
        if op in ("vadd", "vsub"):
            left, right, mask = operands
            element = _element(node.results[0].type)
            operation = add_bits if op == "vadd" else sub_bits
            if element == "f32":
                return _masked_binary(left, right, mask, operation, 0)
            integer = ((lambda a, b: _integer_bits(a + b)) if op == "vadd"
                       else (lambda a, b: _integer_bits(a - b)))
            return _masked_binary(left, right, mask, integer, 0)
        if op == "vmula":
            acc, left, right, mask = operands
            return [fma_bits(a, b, c) if _is_active(mask, lane) else 0
                    for lane, (a, b, c) in enumerate(zip(acc, left, right))]
        if op == "vmuls":
            value, scalar, mask = operands
            element = _element(node.results[0].type)
            if element == "f32":
                return _masked_unary(value, mask, lambda item: mul_bits(item, scalar), 0)
            return _masked_unary(
                value, mask, lambda item: _integer_bits(item * scalar), 0)
        if op == "vadds":
            value, scalar, mask = operands
            element = _element(node.results[0].type)
            if element == "f32":
                return _masked_unary(value, mask, lambda item: add_bits(item, scalar), 0)
            return _masked_unary(
                value, mask, lambda item: _integer_bits(item + scalar), 0)
        if op == "vabs":
            value, mask = operands
            return _masked_unary(value, mask, abs_bits, 0)
        if op in ("vand", "vor"):
            left, right, mask = operands
            operation = ((lambda a, b: a & b) if op == "vand"
                         else (lambda a, b: a | b))
            return _masked_binary(left, right, mask, operation, 0)
        if op in ("vshl", "vshr"):
            left, right, mask = operands

            def shift_vector(a, b):
                if op == "vshl":
                    return _integer_bits(a << (b & 31))
                return _integer_bits(a) >> (b & 31)

            return _masked_binary(left, right, mask, shift_vector, 0)
        if op in ("vshls", "vshrs"):
            value, scalar, mask = operands
            shift = int(scalar) & 31

            def shift_scalar(item):
                if op == "vshls":
                    return _integer_bits(item << shift)
                return _integer_bits(item) >> shift

            return _masked_unary(value, mask, shift_scalar, 0)
        if op == "vcmp":
            left, right, mask = operands
            mode = str(self._attr(node, "cmp_mode"))
            element = _element(node.operands[0].type)
            return sum(1 << lane for lane, (a, b) in enumerate(zip(left, right))
                       if _is_active(mask, lane) and
                       _compare_values(a, b, mode, element))
        if op == "vcmps":
            value, scalar, mask = operands
            mode = str(self._attr(node, "cmp_mode"))
            element = _element(node.operands[0].type)
            return sum(1 << lane for lane, item in enumerate(value)
                       if _is_active(mask, lane) and
                       _compare_values(item, scalar, mode, element))
        if op == "pnot":
            value, mask = operands
            return (_MASK_ALL ^ value) & mask
        if op == "pand":
            left, right, mask = operands
            return left & right & mask
        if op == "por":
            left, right, mask = operands
            return (left | right) & mask
        raise ValueError(f"unsupported graph operation {node.op}")

    def run(self, inputs):
        if len(inputs) != len(self.graph.inputs):
            raise ValueError("input count does not match graph inputs")
        for value, item in zip(self.graph.inputs, inputs):
            self.values[value] = item
        for node in self.graph.nodes:
            result = self._run_node(node)
            for value in node.results:
                self.values[value] = result
        return tuple(self.values[value] for value in self.graph.outputs)


def interpret(graph, inputs):
    """Evaluate ``graph`` with concrete per-input lane values."""
    return Machine(graph).run(inputs)
