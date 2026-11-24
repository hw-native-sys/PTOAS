# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Unit checks for the explicit executable-subset producer acceptance gate.

The checks use synthetic rules so they do not run a native compiler or a
lowering batch.  They pin the two acceptance outcomes:

* without ``--executable-subset`` an excluded signature fails full acceptance;
* with ``--executable-subset`` the run reports the same exclusions but is
  explicitly labelled as an incomplete subset run.
"""

from contextlib import redirect_stdout
from dataclasses import dataclass, replace
from io import StringIO
from pathlib import Path
import sys
import unittest
from unittest import mock

INPUTS = Path(__file__).resolve().parent
REPO_ROOT = INPUTS.parents[3]
sys.path.insert(0, str(INPUTS))
sys.path.insert(0, str(REPO_ROOT / "tools/vmipat-gen"))

import check_vmipat_producers as checker  # noqa: E402
import vmipat_constant_contract as contract  # noqa: E402
from patterns import constants  # noqa: E402


@dataclass(frozen=True)
class _Result:
    element: str


@dataclass(frozen=True)
class _Rule:
    op: str
    results: tuple
    pattern: str


def _constant_rule(element, index):
    return _Rule("pto.vmi.constant", (_Result(element),),
                 f"constant_{element.replace('!', '')}_{index}")


def _constant_rules():
    executable = [_constant_rule("f32", index) for index in range(1356)]
    blocked = []
    for element in sorted(constants.BLOCKED_ELEMENT_REASONS):
        blocked.extend(_constant_rule(element, index) for index in range(113))
    return executable + blocked, blocked


class ProducerSubsetContractTest(unittest.TestCase):
    def test_exclusion_report_counts_and_reasons(self):
        _, blocked = _constant_rules()
        lines = checker._exclusion_report(blocked, 2825, 2825)
        self.assertEqual(len(lines), 14)
        self.assertEqual(
            lines[0],
            "PRODUCERS_EXCLUDED rules=1469 required=2825 accepted=1356 "
            "constant_required=2825 constant_accepted=1356 tf32=113 "
            "custom=678 contract=blocked subset=explicit")
        self.assertEqual(lines[1].split()[1], "element=tf32")
        self.assertIn("19 bits", lines[1])
        for line in lines[2:]:
            self.assertTrue("DenseStringElementsAttr" in line or "FP8" in line)
            self.assertIn("rules=113", line)
        self.assertEqual(checker._exclusion_report([], 2825, 2825), [])

    def test_full_acceptance_error_names_exclusions(self):
        _, blocked = _constant_rules()
        message = checker._full_acceptance_error(blocked, 2825)
        self.assertIn("1469 of 2825", message)
        self.assertIn("tf32=113, custom=678", message)
        self.assertIn("--executable-subset", message)
        self.assertIn("Full acceptance was not recorded.", message)

    def test_option_is_opt_in(self):
        self.assertFalse(checker._parse_args(["pto-test-opt"]).executable_subset)
        self.assertTrue(
            checker._parse_args(["pto-test-opt", "--executable-subset"]).executable_subset)

    def test_full_run_fails_before_lowering(self):
        rules, blocked = _constant_rules()
        output = StringIO()
        with mock.patch.object(checker, "_registry", return_value=(rules, blocked)), \
                mock.patch.object(checker, "load_schemas", return_value={}), \
                mock.patch.object(checker.shutil, "which", return_value="/bin/true"), \
                redirect_stdout(output):
            self.assertEqual(
                checker.main(["pto-test-opt", "--ods-json", str(Path(__file__))]), 1)
        text = output.getvalue()
        self.assertIn("PRODUCERS_EXCLUDED rules=1469", text)
        self.assertIn("PRODUCERS_ACCEPTANCE full=blocked excluded=1469", text)
        self.assertIn("full acceptance is blocked: 1469 of 2825", text)

    def test_subset_run_is_explicitly_incomplete(self):
        rules, blocked = _constant_rules()

        class _FakeAcceptance:
            def __init__(self, tool, schemas, selected, batch_size, active,
                         blocked_rules):
                self.rules = selected
                self.blocked = blocked_rules
                self.semantic_patterns = frozenset()
                self.semantics = 0

            def run(self):
                return len(self.rules)

            def verify_unassigned(self):
                return 0

        output = StringIO()
        with mock.patch.object(checker, "_registry", return_value=(rules, blocked)), \
                mock.patch.object(checker, "load_schemas", return_value={}), \
                mock.patch.object(checker.shutil, "which", return_value="/bin/true"), \
                mock.patch.object(checker, "ProducerAcceptance", _FakeAcceptance), \
                redirect_stdout(output):
            self.assertEqual(
                checker.main(["pto-test-opt", "--ods-json", str(Path(__file__)),
                              "--executable-subset"]), 0)
        text = output.getvalue()
        self.assertIn("PRODUCERS_EXCLUDED rules=1469", text)
        self.assertIn("PRODUCERS_CHECK rules=1356 physical=pass direct=pass "
                      "assigned=pass subset=pass", text)
        self.assertIn("PRODUCERS_ACCEPTANCE full=not-run subset=pass excluded=1469",
                      text)



@dataclass(frozen=True)
class _CandidateResult:
    element: str
    layout: str


@dataclass(frozen=True)
class _CandidateRule:
    op: str
    count: int
    results: tuple
    attribute_conditions: tuple
    pattern: str


def _candidate_rules():
    rules = []
    for (count, element, layout), conditions in contract.expected_candidates().items():
        for condition in sorted(conditions):
            kind = "splat" if condition else "generic"
            rules.append(_CandidateRule(
                "pto.vmi.constant", count, (_CandidateResult(element, layout),),
                condition, f"constant_{element}_{layout}_{kind}_{count}"))
    return rules


class ConstantCandidateContractTest(unittest.TestCase):
    """Signatures and condition-distinct candidates are separate identities."""

    def test_only_native_splat_signatures_are_registered(self):
        domain = contract.expected_candidates()
        self.assertEqual(len(domain), 1356)
        self.assertTrue(all(conditions == frozenset({contract.SPLAT_CONDITIONS})
                            for conditions in domain.values()))
        executable, blocked = contract.check_constant_contract(_candidate_rules())
        self.assertEqual(len(executable), 1356)
        self.assertEqual(len(blocked), 1469)

    def test_same_condition_duplicate_is_rejected(self):
        rules = _candidate_rules()
        rules.append(rules[0])
        with self.assertRaisesRegex(ValueError, "duplicate constant producer candidate"):
            contract.check_constant_contract(rules)

    def test_missing_alternative_keeps_the_domain_incomplete(self):
        rules = _candidate_rules()
        index = next(index for index, rule in enumerate(rules)
                     if rule.attribute_conditions)
        del rules[index]
        with self.assertRaisesRegex(ValueError, "constant producer domain mismatch"):
            contract.check_constant_contract(rules)

    def test_unknown_predicate_is_rejected(self):
        rules = _candidate_rules()
        rules[0] = replace(rules[0],
                           attribute_conditions=(("value", "not_a_predicate"),))
        with self.assertRaisesRegex(ValueError, "unsupported constant candidate"):
            contract.check_constant_contract(rules)


if __name__ == "__main__":
    unittest.main()
