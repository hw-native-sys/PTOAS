<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# S4 step 3: the pre-switch emission golden (E2)

Status: **landed; the legacy `evalEmit` path is still authoritative**.  Authority:
[emit-expr-correctness-model.md](emit-expr-correctness-model.md) section 4 (the E2 oracle
and its 57/57 coverage target) and sections 5.1/7.1 (the migration protocol and the
unverifiable items).  Nothing on the emit path changed: the default
`vmi-rule-emit=drive` behaviour, every `.gen.inc`, `evalEmit`, and the
`approvedEmitFuncs` (still empty) are untouched.

The purpose is narrow.  The temporary `declared == emitted` reconciliation compares the
declared step table with `evalEmit`; when S4 deletes `evalEmit`, that comparison loses
its reference and the only strong oracle for the emission would disappear with it.  This
step freezes the pre-switch authoritative emission *before* the switch so the switch has
something to be compared against (correctness model sections 5.2 and 8).

## 1. Golden form: (b) per-rule step signature, file-decoupled

Two forms were considered.

| | (a) per-test expected IR text | **(b) per-rule step/value signature** |
|---|---|---|
| object | the lowered VPTO module text for each lit file | the ordered `(op, part, slots, numGroups)` records the legacy plan emits, per rule and variant |
| coupling | the lit corpus (1250+ files) and its formatting | none; a rule id and a variant |
| coverage | indirect, through file -> rule attribution | direct: one entry per declared rule |
| localization | file + CHECK-line diff | rule + variant + first differing step index + the observing tests |
| slot/operand identity | IR text carries the SSA but not the declared slot number | no better than the trace: still unobserved (section 5) |

**Decision: (b).**  The object the switch threatens is the per-rule plan, so the frozen
oracle is per-rule.  Storing the observing lit paths would recouple the oracle to a corpus
that S5+ may reorganize and would make every test move look like an emission change; the
checker instead reads the *current* tests from the inventory only when it reports a failure.
The signature is exactly the `(op, part)` multiset plus the group-slot facts and the step
count that the design already adjudicates (B13, correctness model section 5.3), which makes
(b) the direct successor of `declared == emitted` rather than a second, differently-shaped
oracle.

The frozen object is the legacy `evalEmit` plan as printed by the `[VMI-RE]` shadow trace
(`vmi-rule-emit=shadow`); that diagnostic is the observable projection of the authoritative
path, and the inventory stores it verbatim.

### Data files

| file | role |
|---|---|
| `tools/vmi-rulegen/data/process/emit-golden.json` | the frozen snapshot (schema `vmi-emit-golden/1`) |
| `tools/vmi-rulegen/data/process/emission-inventory.json` | the source trace the snapshot was, and is, extracted from |
| `tools/vmi-rulegen/data/process/form-a-declarations.json` | the declared rule set (61) the coverage is measured against |

The golden stores, per rule, the sorted, deduplicated set of
`{variant, stepCount, steps:[{op, part, slots, numGroups}]}` signatures, plus a `meta`
block carrying the commit, the authority, the declaration/inventory counts and the
independence limit.  Test paths, occurrence counts and bucket order are deliberately not
stored; they are provenance and would only add churn.

## 2. Coverage

Frozen under `--freeze-golden` at commit `1953b11b7` (schema `vmi-emit-golden/1`):

| quantity | value |
|---|---|
| declared rules in scope | **61** (57 TD `emitExpr` + the 4 tool-only wildcard defs) |
| rules frozen with >= 1 observed path | **61** |
| explicit gaps | **0** |
| distinct observation paths | **113** |
| total frozen steps | 466 |
| paths per rule | 1: 32 rules, 2: 18, 3: 7, 5: 1, 6: 2, 7: 1 (29 multi-path rules) |
| observed variants | `""` 111, `gs_elementwise` 1, `gs_bf16_reduce` 1 |

Coverage is honest by construction: `freeze_golden` walks the declarations and writes a
rule entry only when the inventory carries at least one `[VMI-RE]` path; otherwise it
writes a `gaps` entry with a reason.  A declared rule that is absent from both is
`E_GOLDEN_MISSING` at check time, and a gap that later gains a trace is
`E_GOLDEN_GAP_STALE` until it is re-frozen.  An unobserved rule is therefore never
counted as passing.  The 57-rule target is met with the 4 tool-only wildcard defs included
as a bonus; they are real runtime rules, so their emission is frozen too.

The known unobservable items do not become golden entries; they stay the explicit gaps of
correctness model section 7.1 and are listed in the check's `unjudgedChecks` metrics:
operand identity, slot -> `(part, source)` mapping, the `Vor` folding tree,
`Vdup.kind`, and hardware bit-level semantics.

## 3. The check and its failure semantics

`tools/vmi-rulegen/vmi-rulegen --check-golden [--golden <path>]` compares the current
inventory trace with the frozen snapshot and reports one bounded line per mismatch.  The
check needs no `llvm-tblgen` and no build product: the committed inventory, declarations
and golden carry it.

| code | meaning |
|---|---|
| `E_GOLDEN_MISSING` | a declared rule is neither frozen nor recorded as a gap |
| `E_GOLDEN_GAP_STALE` | a frozen gap now has a trace; re-run `--freeze-golden` |
| `E_GOLDEN_UNKNOWN_RULE` | a frozen rule/gap is no longer declared |
| `E_GOLDEN_RULE_MISSING` | a frozen rule is absent from the emission inventory |
| `E_GOLDEN_PATH_MISSING` | a frozen `(variant, steps)` signature is not observed |
| `E_GOLDEN_STEP_DIFF` | same variant, different steps; names the first differing step index |
| `E_GOLDEN_PATH_EXTRA` | the current trace has a signature the golden does not |

Every mismatch line names the rule id, the variant, and (for a step diff) the first
differing index with both sides and the tests that observed the current path, for example:

```text
E_GOLDEN_STEP_DIFF: RULE:R_BC_EQWIDTH variant='': firstDiff=step#1
  expected=('pto.vdintlv', '', 0, 1) got=('pto.vbitcast', '', 0, 1)
  tests=['test/lit/vmi_new/vmi_bitcast_class_edge_spine_crossing.pto', ...]
```

Reporting is capped at 24 lines; the exact total stays in `metrics.mismatches`.  The
metrics also carry the four-state tally `ruleStates = {ok, gap, red}` recommended by
correctness model section 7.2, so an unjudged or gapped rule cannot masquerade as ok.

## 4. Regression surface

**Captures (machine-checkable):**

- a step added, removed, reordered, or retargeted at any position of any frozen path
  (op token, part token, group-slot count, group count);
- a path (variant + step sequence) that appears or disappears;
- a second/third observation path appearing under an existing rule;
- rule coverage drift: a new declaration with no golden, a removed declaration, or a
  frozen gap that is no longer a gap;
- per-rule results with a rule/variant/first-diff location and the observing test names.

**Does not capture:**

- hardware bit-level semantics (rounding, saturation, NaN, mask-width validity): no
  CA-model oracle is attached (the sampling plan is section 5 of this step's companion
  `S4-step3-ca-model-sampling-plan.md`);
- operand identity (which `Vcvt` consumes which source/pset): the `[VMI-RE]` step has no
  operand id (DEC-17);
- the result slot -> `(part, source)` mapping: the trace has no slot field, so a pure
  permutation of the declared slots is invisible (section 5.3 of the correctness model);
- the `Vor` folding tree shape and `Vdup.kind`;
- bindings no lit test reaches: the golden is only as broad as the observed paths.

**Independence limit (stated verbatim in the golden meta).**  The golden is a snapshot of
the *old implementation's* output, not an ISA specification.  It proves that the emission
does not move across the S4 switch; it cannot prove the frozen sequence is itself correct.
That is why it is layered with the B-class invariants, the lit suites and the CA sampling,
not used alone (correctness model section 4.2).

## 5. Acceptance wiring (default behaviour unchanged)

- The check is an opt-in flag; no existing command changed its default action or output.
  `--freeze-golden` rewrites only `emit-golden.json`; no `.gen.inc` or emitter is
  touched.
- `tools/vmi-rulegen/tests/test_golden.py` pins the canonical signature, the freeze/check
  round trip, the failure codes and the committed golden against the committed inventory
  (`CommittedGoldenTest`), so the unit suite is the primary acceptance hook.
- CI (`.github/workflows/ci.yml`, `ci_sim.yml`) runs `--check-golden` beside
  `--check-td-legality --check-candidates` before the PTOAS build; it needs no build
  product.

## 6. Current-state results

```text
python3 tools/vmi-rulegen/vmi-rulegen --freeze-golden
  declared=61 frozen=61 gaps=0 paths=113 commit=1953b11b75304876469e0e27c9606b9e68f83934
python3 tools/vmi-rulegen/vmi-rulegen --check-golden
  [OK] check-golden
  metrics: declaredRules=61 frozenRules=61 gapRules=0 frozenPaths=113
           okRules=61 mismatches=0 ruleStates={gap:0, ok:61, red:0}
python3 -m unittest discover -s tools/vmi-rulegen/tests
  222 tests, 2 pre-existing test_emission_inventory failures
```

## 7. Remaining before authority switches

- **The 4 tool-only wildcard defs are a prerequisite decision.**
  `R_BC_EQWIDTH`, `R_FPI_16_16_SAMEWIDTH`, `R_FPI_32_32_SAMEWIDTH` and
  `R_SF_32_32_SAME` still cannot be expressed as an `emitExpr` (S3-batches-2-6-findings
  section 2); they are frozen by the golden but not covered by a declaration, so
  deleting `evalEmit` would leave them without a declared emitter.  The switch needs a
  ruling: express them, approve an `emitFunc`, or keep them outside the switch scope.
- The DEC-17 operand-id probe is still required before operand identity can enter the
  oracle (correctness model section 5.2).
- Re-freeze the golden only on a reviewed emission change, never to silence a
  `--check-golden` failure.
