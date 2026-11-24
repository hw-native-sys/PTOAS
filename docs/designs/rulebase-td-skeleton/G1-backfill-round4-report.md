<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# G1 backfill, round 4 — probe continuation

State at the round-3 hand-off (14f2bd2f7): requirements 178 (VMIEmitRule 132,
VMIMemoryRule 44, DIAG 2), gap 3067, detail 2515, workaround 508.  The three
gates are green and the 114 unit tests keep their 2 pre-existing
`test_emission_inventory` anchor failures.

## Batch 1 — remaining force-true branch signatures

The 56 signatures the round-3 doc left unprobed (55 distinct items; the doc
listed `BRANCH:R_TI_32_16_C_LS2#1` twice) were run with
`--probe-variant force-true` in the reusable probe worktree
(`.work/upstream-port/probe/wt`, base 4da839ce4).  Every run built and ran the
full `test/lit/vmi_new` + `test/lit/vpto` suites and diffed the failing-name
set against the frozen baseline.

* 55 probes executed: 48 turned E4 red, 7 stayed green.
* 7 green signatures (force-true changed no lit outcome, so they are recorded
  detail/no-independent-check, not requirements):
  `R_TF_32_8_C_LS4#3`, `R_TF_BF16X2_F4_D2_LS2#2`, `R_TI_16_8_GS#7`,
  `R_TI_16_8_GS#9`, `R_TI_16_8_GS#10`, `R_XI_16_32_LS2_C#1`,
  `R_XI_16_32_LS2_C#2`.
* `--share-branch-signatures` then spread the non-no-op observations to the
  other items on each probed `(line, condition)` site: 229 shared writes, of
  which 134 are net-new (227 shared observations total, 190 executed probes).
* Several force-true mutations make `ptoas --pto-backend=vpto` spin instead of
  fail on `legacy_aicore_kernel_attr.pto.s`; a watchdog killed the stalled
  child after 180 s so lit could finish and record the run honestly.  This is a
  probe-mutation artifact, not a checked-in behaviour.

After `--classify-evidence` / `--project-registries`:

| register | round 3 | round 4 batch 1 |
|---|---|---|
| requirements | 178 | 351 |
| isolation (detail+workaround) | 3027 | 3050 |
| design-gaps | 3068 | 2872 |
| classification gap entries | 3067 | 2871 |

Requirement families: VMIEmitRule 305, VMIMemoryRule 44, DIAG 2.  Grades:
E4 319, E3 32.  Branch items total 488: 285 requirements, 157 gaps, 46 detail.
The remaining 2871 gap entries are branch 157, diagnostic 599, projected field
1800, handler 195, rule 120.

`--check-classification`, `--check-registries` and `--check-escape-budget`
are all green after the batch.

## Batch 2 — DIAG negative-lit cases

The 10 diagnostics the round-3 doc singled out (unique first source literal that
also occurs in a lit file) were each mutated with the literal-substitution
recipe.  Before probing, one genuinely missing negative case was added:

* `test/lit/vmi_new/vmi_to_vpto_cmpi_predicate_not_lowerable_invalid.pto`
  feeds a legacy `pto.vmi.cmpi "bogus"` so the pre-conversion verifier reaches
  the lowering-side predicate diagnostic in `VMIToVPTOMaskInternals.cpp:1543`
  (the existing `pto.vmi.vcmp` op-verifier test only checks
  `unsupported compare predicate '...'` from `VMIArith.cpp`).

Results: 10 probes executed, 9 turned an independent check red, 1 stayed green.

* Requirements: `ConversionInternals.cpp:520` (E3), `MaskInternals.cpp:1543`
  (E3), `PatternInternals7.cpp:942` (E4), `PatternInternals8.cpp:180` (E3),
  `:280` (E3), `:291` (E3), `:530` (E3), `:1126` (E3), `:1243` (E3).
* Gap: `PatternInternals0.cpp:521`.  That string lives in a
  `notifyMatchFailure` in the static `lowerEnsureMaskLayoutParts` copy in
  `VMIToVPTOPatternInternals0.cpp`; the live rule-drive copy is in
  `VMIRuleEmitter.cpp` and the pre-conversion verifier
  (`PatternInternals8.cpp:530`) already rejects the same fact lookup before the
  pattern can run, so mutating the static copy changes no observable output.
  It stays `gap/needs-negative-lit`.
* The remaining 590 diagnostic gaps have no negative lit case at all and stay
  gap; a green diagnostic mutation is never downgraded to detail.

Registers after `--classify-evidence` / `--project-registries`: requirements
360 (VMIEmitRule 305, VMIMemoryRule 44, DIAG 11), grades E4 320 / E3 40,
classification gap entries 2862 (branch 157, diagnostic 590, projected field
1800, handler 195, rule 120), isolation 3050, design-gaps 2863.  The three
gates are green.

## Batch 3 — memory no-test handlers

The 7 handlers with no shadow-attributed test (LoadDenseFallback, LoadLaneStride,
MaskedLoad, Pack, ReduceAdd, ReduceMinMax, Unpack) belong to 11
VMIMemoryRule rules (`R_LOAD_DENSE_FALLBACK`, `R_LOAD_LS2`, `R_LOAD_LS4`,
`R_MLOAD_C`, `R_PACK_S`, `R_REDUCEADD{F,I}_S`, `R_REDUCE{MIN,MAX}{F,I}_S`,
`R_UNPACK_S`).  Lit tests exercise the ops (`vmi_to_vpto_pack_unpack.pto`,
`vmi_to_vpto_reduce_addi_multichunk.pto`, `vmi_to_vpto_load_deint_multichunk.pto`,
...), but the shadow `[VMI-RE]` trace does not attribute them to these rules, so
the inventory keeps `tests: []`.

No data was moved.  Per the probe contract a no-test item stays a gap, and
beyond that the runner has no handler recipe: `probes.mutation_for_item` returns
`None` for `kind == "handler"` (the probes README describes "delete the handler
plan", but that action is not implemented).  The 7 items therefore stay
`gap/needs-test` (part of the 195 handler gaps); no requirement can be
certified for them from lit alone.  The next step is a tooling one: add a
handler-plan deletion recipe plus focused lit tests that bind the rule through
the shadow trace, then re-probe.  That is not a G3 representation decision.

## Projected-field 1800 — disposition recommendation

1800 gap entries are fields that the G0 extraction marks `projected` (the value
flows into the pto-tblgen build-time tables).  The G1 probe harness is
runtime-only: it mutates source, rebuilds `ptoas`/`pto-test-opt` and diffs the
lit failing set, so a projected field's mutation cannot turn E1-E4 red — it
either fails `llvm-tblgen` in the build or changes a generated `.gen.inc` that
no lit test reads.  The generator-side checks (`--check-candidates`,
`--check-td-legality`) are explicitly non-independent and would at best record
detail/workaround, never a requirement.

Recommendation (does not choose a G3 representation): defer these 1800 to G3.
They are an artifact of the current TD -> generator projection; any of the G3
representation options changes which fields exist and which are projected, so
certifying them now would be premature and would not add requirements.  Keep
them `gap` with reason `projected field; certification needs a probe` and
`blocks: [G3, G4]` until the representation is fixed; then either give them a
generator-side mutation probe (recorded non-independent -> detail) or reclassify
them as generator metadata if the process accepts that they have no independent
runtime check.

## Gate and test state after the round

`--check-classification`, `--check-registries`, `--check-escape-budget`:
all green (6151 G0 items classified; 360 requirements; 2862 classification
gaps; 3050 isolation; 2863 design-gaps).  `python3 -m unittest discover -s
tools/vmi-rulegen/tests`: 114 tests, the same 2 pre-existing
`test_emission_inventory` anchor failures, no new failures.

Requirement families: VMIEmitRule 305, VMIMemoryRule 44, DIAG 11.  Grades:
E4 320, E3 40.

Remaining gaps (2862 classification entries): diagnostic 590 (no negative lit
case), projected field 1800 (see above), handler 195 (no recipe/no test),
branch 157, rule 120.

G3 is not started: this round deliberately stops before the representation
choice (no a/b/c selection, no schema, no representation-spec.md).  The
strongest G3 input is the 305 VMIEmitRule requirements plus the projected-field
disposition above; DEC-6 still reserves the representation decision to the
user.

## Commits

1. `7fac9cf84` tools(vmi-rulegen): probe the remaining force-true branch
   signatures (batch 1).
2. `d7d188a17` tools(vmi-rulegen): probe the diagnostic pool negative-lit
   cases (batch 2).
