<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the License).
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN AS IS BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# Closure (a): remove the Python shadow and keep procedures + checks only

> Authority tree: .work/upstream-port/workspaces/port-upgrade-recon
> Branch: feature/vmi-layout-solver-cost-rework; base commit: c88887f5b (batch 2).
> Scope: shrink gap-document item (a).  No product (compiler or generator)
> change: all 32 generated .gen.inc products and both lit baselines are
> unchanged.

## What changed

Deleted -- the second, Python implementation of emission semantics:

* `vmi_rulegen/interp.py` and `vmi_rulegen/vmi_procedures.py`;
* their drivers `vmi_rulegen/shadow.py`, `ruleemit.py`, `bytediff.py`;
* the interpreter rule model `vmi_rulegen/s1_rulebase.py` and the TD-to-model
  projection (`build_rule`/`build_rules`) that `td_table.py` carried;
* `vmi_rulegen/mlirparse.py`, used only by the shadow drivers;
* `tools/vmi-rulegen/data/shadow/**` (418 frozen golden/report files).

Kept -- the pinned-manifest oracle and the CI-gated checks.  The
`llvm-tblgen --dump-json` reader (`sources.dump_records`) stays because those
checks are its only remaining consumers.

## Check disposition (what replaced what)

| Removed or kept | Disposition |
|---|---|
| `--shadow-freeze` | Removed with the golden corpus it wrote. |
| `--shadow-run` (S1 L1/L2 plan diff) | Removed.  The plan-level oracle was the shadow interpreter; the lit suites `test/lit/vmi_new` and `test/lit/vpto` are the emission oracle now. |
| `--shadow-byte-diff` (S2 whole-module byte diff) | Removed.  The same lit suites already compare emitted IR per case. |
| `--shadow-rule-emit` (A-2 C++-vs-Python plan diff) | Removed.  The product pass option `-vmi-to-vpto=vmi-rule-emit=shadow` and its `[VMI-RE]` trace remain; only the Python prediction it was diffed against is gone. |
| `--check-candidates` | Kept.  Tie detection is now also a real-table unit test (`RealTableCandidateGateTest` in `tests/test_checks.py`); see the C++ landing point below. |
| `--check-coverage`, `--hand-rows` | Kept.  Unit-tested and CI-gated; the pinned manifest is the independent oracle. |
| `--check-td-legality` | Kept.  Unit-tested (`tests/test_td_legality.py`); compares TD records against the two frozen manifests, so it is not self-certifying. |
| `--check-dispatch` | Kept.  Unit-tested (`tests/test_checks.py`). |
| `--check-no-handwritten-emit` | Kept.  Never depended on the shadow. |

The old scripts are not used to certify the new state: the unit suite and the
CLI checks read the TD records through `llvm-tblgen` and compare against
manifests that were frozen independently of the run.

## C++ landing point for the candidate tie detection

If the candidate gate is moved into the build, the landing point is
`executableCastRows()` in `tools/pto-tblgen/VMIRuleTableEmitter.cpp`: it already
owns the executable row set and the exact key
`(rank asc, priority desc, packed-class specificity, name)`.  A post-sort scan
that fatal-errors when two adjacent rows share `(opClass, rank, priority)` and
the same packed-class specificity would enforce static uniqueness at build
time.  It is deliberately not added here: the existing rows keep the
`Float`-accepts-`BF16F32` specificity tie-break from batch 2, and the Python
gate already covers the probe-level uniqueness on the real table.

## Behaviour-equivalence evidence

* lit `test/lit/vmi_new`: 617 discovered, 565 passed, 52 failed; failure-name
  set identical to the batch-2 baseline.
* lit `test/lit/vpto`: 630 discovered, 629 passed, 1 failed
  (`vpto/vmi_f4x2_to_bf16x2_vcvt_llvm.pto`); identical to the baseline.
* Unit suite (`python -m unittest discover -s tools/vmi-rulegen/tests`): 35
  tests pass.
* CLI checks: `check-td-legality` 313/313 + 45/45; `check-candidates`
  candidates=127 probeTies=0 staticDuplicateKeys=0; `check-dispatch` 13/269;
  `hand-rows` coverageReady=true phaseMismatches=0; `check-coverage`
  forwardRows=87 reverseRules=127 phaseMismatches=0.
* Products: all 32 `.gen.inc` md5 values unchanged (VMIRuleTable
  `28ff3624...`, MemTable `f341202a...`).
* No-op and incremental builds are clean.

## Residual

L1/L2 plan-level evidence is gone by design; the lit suites are the emission
oracle.  Item (a) is now closed: the Python side is a checker/projection
library only, with no product-path import of a second emitter.
