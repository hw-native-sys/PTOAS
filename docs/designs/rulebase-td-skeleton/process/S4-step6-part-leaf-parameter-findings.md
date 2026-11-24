<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# S4 step 6: `part` as a leaf parameter and the wildcard-cell unparking

Status: **landed**.  `part` is a `Vcvt` leaf parameter, not a rule-level view, so
the checker no longer derives a mandatory part set from the cell and the four
tool-only wildcard defs pass the build-time validator on their own cell.  No TD
rule, generated artifact, emitter path or predicate semantic changed.

## 1. Defect

Both checkers modelled `part` as a rule-level view.  `view_for(cell)` returned the
ordered part set induced by `(layout, ratio, laneStride)`, and C2 required a result
group's Vcvt part set to equal it.  A wildcard cell (`AnyLayout`/`SameAsSrc`) has
no enumerable view, so `E_PART_VIEW_MISMATCH: declared view is not enumerable:
wildcard layout needs concretization (spec 1.5)` fired **even when no leaf stated a
part**.  The C++ mirror (`VMIRuleEmitStepsEmitter.cpp`) pushed that failure
unconditionally before any leaf was inspected.

Consequence: the four tool-only wildcard declarations could not be written into the
product TD (S3-batches-2-6-findings.md §2), and the build-time `pto-tblgen` rejected
even the bitcast-only `R_BC_EQWIDTH` whose result group never runs C2:

| rule | cell (TD) | witness (committed) |
|---|---|---|
| `R_BC_EQWIDTH` | `any` / `sameAsSrc`, bits []/[] | `ForEach<ResultChunks,%c>{ let %out[%c] = Vbitcast(%src[%c]); }` |
| `R_FPI_16_16_SAMEWIDTH` | `any` / `sameAsSrc`, 16/16 | `Pset(bits=16)` + `let %out[%c] = Vcvt(src=%src[%c], mask=%v1)` |
| `R_FPI_32_32_SAMEWIDTH` | `any` / `sameAsSrc`, 32/32 | `Pset(bits=32)` + `let %out[%c] = Vcvt(src=%src[%c], mask=%v1)` |
| `R_SF_32_32_SAME` | `sameAsSrc` / `sameAsSrc`, 32/32 | `Pset(bits=32)` + `let %out[%c] = Vcvt(src=%src[%c], mask=%v1)` |

## 2. Change

- `vmi_rulegen/form_a.py`: `view_for` stays the legality-set computation, but
  `_check_groups` now validates **each stated** `part` against it.  A part-less
  Vcvt is the `UNIT` part and gets no part check; a stated part on a wildcard cell
  is `E_PART_UNDECIDABLE` (spec 1.8 stop-and-report).  The group-set equality check
  is gone; the folding checks (`#Vcvt == #parts`, `#Vor == #parts - 1`) stay, and
  C7 still reconciles the emitted `(op, part)` sequence with the `[VMI-RE]` trace.
- `vmi_rulegen/form_a_scan.py`: `_concretize_same_width` is deleted.  A witness is
  declared on the rule's own cell, so the declarations no longer carry an
  `effectiveCell` override.  `E_PART_VIEW_MISMATCH` maps to the deprecated
  `part-view-mismatch` reason and the new `E_PART_UNDECIDABLE` maps to
  `wildcard-layout`.
- `tools/pto-tblgen/VMIRuleEmitStepsEmitter.cpp`: `checkGroups` validates the
  stated parts (same codes, same wildcard stop), so the build-time gate and the
  Python checker agree.
- Spec/model: `representation-spec.md` §1.5/§2.1/§3.2-§3.5 and
  `emit-expr-correctness-model.md` B6 now describe the leaf-parameter model.

The older wildcard-cell stop is not a hard concretization requirement any more; only
a `part` that actually depends on the layout stops the check.

## 3. The four wildcard defs

All four now pass on their own cell, with the committed slot-carrying witnesses
(B4/B5/B11) and the rule's `[VMI-RE]` golden signature (C7/C8):

- `--check-declared-emitted` (61 declarations): ok=61, including the four; the three
  same-width declarations no longer carry a `cell` override.
- `--check-emit-steps`: reconciled 57/57 (the four are not yet in the product TD,
  so they are outside the table-vs-TD parity set).
- Build-time proof: a scratch copy of `lib/PTO/Transforms/VMI/rules/` with the four
  `emitExpr` fields added renders **61** `rule` blocks with
  `pto-tblgen -gen-vmi-emit-steps` and no diagnostic (57 before).  The product TD is
  left untouched, so the four are now **eligible** for the S4 switch.

## 4. Verification

- `--scan-form-a`: rules 208/61/147 and requirements 311/80/231, unchanged.  The
  only scan-field change is the three same-width rules losing `effectiveCell` and
  their `declaredView` becoming `null` (a wildcard cell has no enumerable legal set);
  no rule changed dag/report state.
- `--check-golden` 61/61 (113 frozen paths, 0 mismatches);
  `--check-declared-emitted` 61/61; `--check-emit-steps` reconciled 57/57;
  `--check-emitfunc-approval` `approved=0 / used=0` (`approvedEmitFuncs` empty).
- Shadow double-run `vmi-rule-emit=steps` over the 1250 `.pto` files of
  `test/lit/vmi_new` + `test/lit/vpto`: **57 distinct rules exercised, 57 OK,
  0 FAIL, 0 mismatches, 0 invariantFailures**.
- 35 `.gen.inc`: **35 byte-identical** to the pre-change build (no TD change);
  `VMIRuleTable.gen.inc` in particular is unchanged, so rule ids/variant ids hold.
- lit: 2016 discovered / **53 failures**, name-for-name identical to
  `/tmp/base_fails.txt` (set diff empty).
- unit tests: 236, the same 2 pre-existing `test_emission_inventory` environmental
  failures, none new.
- `--check-candidates` 144/0/1063/0; `--check-predicates` 9/9/0/0;
  `--check-td-legality` 313/313 + 45/45; `--check-classification` 4619/4619.

## 5. Remaining and next step

- The four `emitExpr` were **not** written into `VMICastConvertRules.td`: that is the
  S4 switch step and would change the generated step tables and the migration count.
  The scratch-copy proof above is the eligibility evidence; the exact next step is to
  paste the four committed witnesses into their defs and re-run
  `pto-tblgen` + `--check-emit-steps` (expected tableRules/tdRules 57 -> 61).
- A stated `part` on a wildcard cell remains an explicit stop
  (`E_PART_UNDECIDABLE`); no product rule needs it today because the same-width
  wildcards are part-less and the layout-dependent parts live on concrete cells.
- Operand identity, the `Vor` folding tree and `Vdup.kind` stay unobservable
  (correctness model §3.5).
