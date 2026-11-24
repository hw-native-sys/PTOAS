# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Numerical and zero-mode regressions for the division helpers.

Masked-off logical lanes are asserted to be zero before any active-lane oracle
comparison.  The seed-correction tests inject an inexact native seed through a
scoped mock, so they prove the compensation path rather than merely repeating
the exact host divide.  Special-value tests split ordinary finite values from
inf/NaN/zero for all three algorithms.
"""

import random
import unittest
from unittest.mock import patch

import vdiv_test_model

from vdiv_test_graphs import (
    ALGORITHMS,
    LANES,
    SCHEMAS,
    evaluate,
    evaluate_parts,
)
from vdiv_test_model import (
    NAN_BITS,
    abs_bits,
    div_bits,
    float_to_bits,
    fma_bits,
    ulp_distance,
)


SCHEMA_REASON = "VMIPAT_TEST_ODS_JSON or PTO_TEST_OPT must select a real ODS schema"

SPECIAL_VALUES = (
    ("finite", 1.0, 3.0),
    ("positive-zero", 0.0, 1.0),
    ("negative-zero", -0.0, 1.0),
    ("divide-by-zero", 1.0, 0.0),
    ("divide-by-negative-zero", 1.0, -0.0),
    ("zero-over-zero", 0.0, 0.0),
    ("inf-over-one", float("inf"), 1.0),
    ("one-over-inf", 1.0, float("inf")),
    ("inf-over-inf", float("inf"), float("inf")),
    ("nan-over-one", float("nan"), 1.0),
    ("one-over-nan", 1.0, float("nan")),
)


def _normal_bits(rng, minimum_exponent, maximum_exponent):
    sign = rng.getrandbits(1) << 31
    exponent = rng.randint(minimum_exponent, maximum_exponent) << 23
    return sign | exponent | rng.getrandbits(23)


def _subnormal_bits(rng):
    return (rng.getrandbits(1) << 31) | rng.randint(1, 0x7FFFFF)


def _assert_lane_results(testcase, algorithm, actual, lhs, rhs, mask):
    """Assert zero on inactive lanes and the oracle on active lanes."""
    for lane in range(LANES):
        if not (mask >> lane) & 1:
            testcase.assertEqual(actual[lane], 0,
                                 f"inactive lane {lane} is not zero")
            continue
        expected = div_bits(lhs[lane], rhs[lane])
        if algorithm == "ieee754_1ulp":
            testcase.assertLessEqual(ulp_distance(actual[lane], expected), 1)
        else:
            testcase.assertEqual(actual[lane], expected)


@unittest.skipUnless(SCHEMAS is not None, SCHEMA_REASON)
class ZeroModeTests(unittest.TestCase):
    def test_empty_mask_returns_all_zero(self):
        for algorithm in ALGORITHMS:
            with self.subTest(algorithm=algorithm):
                lhs = [NAN_BITS] * LANES
                rhs = [0x7F7FFFFF] * LANES
                actual = evaluate(algorithm, lhs, rhs, 0)
                self.assertEqual(actual, [0] * LANES)

    def test_holey_mask_poisoned_inactive_lanes_are_zero(self):
        mask = 0x00FF00FF00FF00FF
        rng = random.Random(671)
        lhs = [_normal_bits(rng, 40, 210) for _ in range(LANES)]
        rhs = [_normal_bits(rng, 40, 210) for _ in range(LANES)]
        for lane in range(LANES):
            if not (mask >> lane) & 1:
                lhs[lane] = NAN_BITS
                rhs[lane] = 0x7F7FFFFF
        for algorithm in ALGORITHMS:
            with self.subTest(algorithm=algorithm):
                actual = evaluate(algorithm, lhs, rhs, mask)
                _assert_lane_results(self, algorithm, actual, lhs, rhs, mask)
                self.assertTrue(any(value == 0 for value in actual))

    def test_multipart_poisoned_lanes_are_zero(self):
        rng = random.Random(672)
        for parts in (2, 4):
            for algorithm in ALGORITHMS:
                with self.subTest(algorithm=algorithm, parts=parts):
                    masks = [0x0F0F0F0F0F0F0F0F for _ in range(parts)]
                    if parts > 1:
                        masks[1] = 0
                    if parts > 2:
                        masks[2] = 0x00FF00FF00FF00FF
                    lhs_parts, rhs_parts = [], []
                    for part in range(parts):
                        lhs = [_normal_bits(rng, 40, 210) for _ in range(LANES)]
                        rhs = [_normal_bits(rng, 40, 210) for _ in range(LANES)]
                        for lane in range(LANES):
                            if not (masks[part] >> lane) & 1:
                                lhs[lane] = NAN_BITS
                                rhs[lane] = 0x7F7FFFFF
                        lhs_parts.append(lhs)
                        rhs_parts.append(rhs)
                    outputs = evaluate_parts(
                        algorithm, lhs_parts, rhs_parts, masks)
                    self.assertEqual(len(outputs), parts)
                    for part, actual in enumerate(outputs):
                        if masks[part] == 0:
                            self.assertEqual(actual, [0] * LANES)
                        _assert_lane_results(
                            self, algorithm, actual, lhs_parts[part],
                            rhs_parts[part], masks[part])


@unittest.skipUnless(SCHEMAS is not None, SCHEMA_REASON)
class SeedCorrectionTests(unittest.TestCase):
    def test_perturbed_seed_is_corrected(self):
        exact_div = div_bits
        cases = ((1.0, 3.0), (10.0, 3.0), (3.0, 7.0))
        for lhs_value, rhs_value in cases:
            lhs = float_to_bits(lhs_value)
            rhs = float_to_bits(rhs_value)
            expected = exact_div(lhs, rhs)
            for delta in (-1, 1):
                def seed(first, second, offset=delta):
                    bits = exact_div(first, second)
                    if 0 < (bits & 0x7FFFFFFF) < 0x7F800000:
                        return (bits + offset) & 0xFFFFFFFF
                    return bits

                self.assertNotEqual(seed(lhs, rhs), expected)
                with patch.object(vdiv_test_model, "div_bits", seed):
                    for algorithm in ALGORITHMS:
                        with self.subTest(algorithm=algorithm, delta=delta,
                                          lhs=lhs_value, rhs=rhs_value):
                            actual = evaluate(
                                algorithm, [lhs] * LANES, [rhs] * LANES)[0]
                            if algorithm == "ieee754_1ulp":
                                self.assertLessEqual(
                                    ulp_distance(actual, expected), 1)
                            else:
                                self.assertEqual(actual, expected)
                                self.assertNotEqual(
                                    actual, (expected + delta) & 0xFFFFFFFF)


@unittest.skipUnless(SCHEMAS is not None, SCHEMA_REASON)
class SpecialValueTests(unittest.TestCase):
    def test_finite_inf_nan_zero_are_classified(self):
        for algorithm in ALGORITHMS:
            for label, lhs_value, rhs_value in SPECIAL_VALUES:
                with self.subTest(algorithm=algorithm, label=label):
                    lhs = float_to_bits(lhs_value)
                    rhs = float_to_bits(rhs_value)
                    expected = div_bits(lhs, rhs)
                    actual = evaluate(
                        algorithm, [lhs] * LANES, [rhs] * LANES)[0]
                    self.assertEqual(actual, expected)


@unittest.skipUnless(SCHEMAS is not None, SCHEMA_REASON)
class NumericalAccuracyTests(unittest.TestCase):
    def test_explicit_normal_cases(self):
        cases = ((1.0, 3.0), (3.0, 7.0), (10.0, 3.0), (2.0, 3.0),
                 (7.0, 9.0), (-5.0, 11.0))
        for algorithm in ALGORITHMS:
            for lhs, rhs in cases:
                with self.subTest(algorithm=algorithm, lhs=lhs, rhs=rhs):
                    lhs_bits = [float_to_bits(lhs)] * LANES
                    rhs_bits = [float_to_bits(rhs)] * LANES
                    expected = div_bits(lhs_bits[0], rhs_bits[0])
                    actual = evaluate(algorithm, lhs_bits, rhs_bits)[0]
                    if algorithm == "ieee754_1ulp":
                        self.assertLessEqual(ulp_distance(actual, expected), 1)
                    else:
                        self.assertEqual(actual, expected)

    def test_explicit_subnormal_cases(self):
        cases = ((2.0 ** -126, 3.0), (2.0 ** -149, 3.0),
                 (1.0, 2.0 ** -126), (2.0 ** -149, 1.0),
                 (1.0, 2.0 ** -149), (2.0 ** -149, 2.0 ** -149))
        for algorithm in ("ieee754_0ulp", "ieee754_1ulp"):
            for lhs, rhs in cases:
                with self.subTest(algorithm=algorithm, lhs=lhs, rhs=rhs):
                    lhs_bits = [float_to_bits(lhs)] * LANES
                    rhs_bits = [float_to_bits(rhs)] * LANES
                    expected = div_bits(lhs_bits[0], rhs_bits[0])
                    actual = evaluate(algorithm, lhs_bits, rhs_bits)[0]
                    self.assertLessEqual(ulp_distance(actual, expected), 1)
                    if algorithm == "ieee754_0ulp":
                        self.assertEqual(actual, expected)

    def test_compensated_subnormal_residual_boundary(self):
        # Residual underflow makes both neighbours tie with the seed once the
        # operands reach the smallest-subnormal scale.  Tie-even is still exact
        # for an even quotient but moves an odd quotient to the even (and thus
        # one-ULP-away) neighbour, so the reference sequence is not
        # unconditionally 0-ULP in this regime.  Record both sides rather than
        # claiming a weaker bound.
        lhs = [float_to_bits(2.0 ** -149)] * LANES
        even_rhs = [float_to_bits(2.0 ** -149)] * LANES
        even_expected = div_bits(lhs[0], even_rhs[0])
        self.assertEqual(even_expected & 1, 0)
        self.assertEqual(evaluate("compensated", lhs, even_rhs)[0],
                         even_expected)

        odd_rhs = [float_to_bits(3.0 * 2.0 ** -149)] * LANES
        odd_expected = div_bits(lhs[0], odd_rhs[0])
        self.assertEqual(odd_expected & 1, 1)
        actual = evaluate("compensated", lhs, odd_rhs)[0]
        self.assertEqual(actual, (odd_expected - 1) & 0xFFFFFFFF)
        self.assertEqual(ulp_distance(actual, odd_expected), 1)

    def test_random_normal_range(self):
        rng = random.Random(20261116)
        for trial in range(4):
            lhs = [_normal_bits(rng, 27, 227) for _ in range(LANES)]
            rhs = [_normal_bits(rng, 27, 227) for _ in range(LANES)]
            expected = [div_bits(a, b) for a, b in zip(lhs, rhs)]
            for algorithm in ("compensated", "ieee754_0ulp"):
                with self.subTest(trial=trial, algorithm=algorithm):
                    actual = evaluate(algorithm, lhs, rhs)
                    self.assertEqual(actual, expected)
            with self.subTest(trial=trial, algorithm="ieee754_1ulp"):
                actual = evaluate("ieee754_1ulp", lhs, rhs)
                self.assertTrue(all(ulp_distance(a, b) <= 1
                                    for a, b in zip(actual, expected)))

    def test_random_subnormal_range(self):
        rng = random.Random(660)
        for trial in range(4):
            lhs = [_subnormal_bits(rng) for _ in range(LANES)]
            rhs = [_subnormal_bits(rng) for _ in range(LANES)]
            expected = [div_bits(a, b) for a, b in zip(lhs, rhs)]
            with self.subTest(trial=trial, algorithm="ieee754_0ulp"):
                actual = evaluate("ieee754_0ulp", lhs, rhs)
                self.assertEqual(actual, expected)
            with self.subTest(trial=trial, algorithm="ieee754_1ulp"):
                actual = evaluate("ieee754_1ulp", lhs, rhs)
                self.assertTrue(all(ulp_distance(a, b) <= 1
                                    for a, b in zip(actual, expected)))
            with self.subTest(trial=trial, algorithm="compensated"):
                actual = evaluate("compensated", lhs, rhs)
                self.assertTrue(all(ulp_distance(a, b) <= 1
                                    for a, b in zip(actual, expected)))


@unittest.skipUnless(SCHEMAS is not None, SCHEMA_REASON)
class TieEvenTests(unittest.TestCase):
    """Explicit positive and negative residual-tie examples.

    Each case first proves the tie precondition on the host model, then checks
    the emitted-graph result bit-for-bit.  Odd significands must move to the
    even neighbour; even significands must stay where they are.
    """

    @staticmethod
    def _residuals(lhs_bits, rhs_bits):
        """Return the seed quotient and its current/previous/following residuals."""
        quotient = div_bits(lhs_bits, rhs_bits)
        negative_rhs = rhs_bits ^ 0x80000000

        def residual(candidate):
            return abs_bits(fma_bits(lhs_bits, candidate, negative_rhs))

        return (quotient,
                residual(quotient),
                residual((quotient - 1) & 0xFFFFFFFF),
                residual((quotient + 1) & 0xFFFFFFFF))

    def _evaluate_splat(self, lhs_bits, rhs_bits):
        return evaluate("compensated", [lhs_bits] * LANES,
                        [rhs_bits] * LANES)[0]

    def test_previous_tie_moves_odd_quotient_to_even(self):
        lhs_bits, rhs_bits = 0x00000001, 0x00000003
        quotient, current, previous, _ = self._residuals(lhs_bits, rhs_bits)
        self.assertEqual(quotient & 1, 1)
        self.assertEqual(current, previous)
        expected = (quotient - 1) & 0xFFFFFFFF
        self.assertEqual(expected & 1, 0)
        actual = self._evaluate_splat(lhs_bits, rhs_bits)
        self.assertEqual(actual, expected)
        self.assertEqual(ulp_distance(actual, quotient), 1)

    def test_previous_tie_keeps_even_quotient(self):
        lhs_bits = rhs_bits = 0x00000001
        quotient, current, previous, _ = self._residuals(lhs_bits, rhs_bits)
        self.assertEqual(quotient & 1, 0)
        self.assertEqual(current, previous)
        actual = self._evaluate_splat(lhs_bits, rhs_bits)
        self.assertEqual(actual, quotient)
        self.assertEqual(ulp_distance(actual, quotient), 0)

    def test_following_tie_moves_odd_best_to_even(self):
        lhs_bits, rhs_bits = 0x00600003, 0x00800003
        quotient, current, previous, following = self._residuals(
            lhs_bits, rhs_bits)
        self.assertEqual(quotient & 1, 1)
        self.assertGreater(previous, current)
        self.assertEqual(following, current)
        expected = (quotient + 1) & 0xFFFFFFFF
        self.assertEqual(expected & 1, 0)
        actual = self._evaluate_splat(lhs_bits, rhs_bits)
        self.assertEqual(actual, expected)
        self.assertEqual(ulp_distance(actual, quotient), 1)

    def test_following_tie_keeps_even_best(self):
        lhs_bits, rhs_bits = 0x00600001, 0x00800001
        quotient, current, previous, following = self._residuals(
            lhs_bits, rhs_bits)
        self.assertEqual(quotient & 1, 0)
        self.assertGreater(previous, current)
        self.assertEqual(following, current)
        actual = self._evaluate_splat(lhs_bits, rhs_bits)
        self.assertEqual(actual, quotient)
        self.assertEqual(ulp_distance(actual, quotient), 0)

    def test_tie_even_survives_holey_mask(self):
        # The masked wrapper computes all lanes and applies the caller
        # predicate only to the final zero select, so a tie-even active lane
        # keeps its even neighbour while inactive lanes are zero.
        lhs_bits, rhs_bits = 0x00000001, 0x00000003
        mask = 0x00FF00FF00FF00FF
        expected = 0x3EAAAAAA
        actual = evaluate("compensated", [lhs_bits] * LANES,
                          [rhs_bits] * LANES, mask)
        for lane in range(LANES):
            if (mask >> lane) & 1:
                self.assertEqual(actual[lane], expected,
                                 f"active lane {lane} lost tie-even")
            else:
                self.assertEqual(actual[lane], 0,
                                 f"inactive lane {lane} is not zero")


if __name__ == "__main__":
    unittest.main()
