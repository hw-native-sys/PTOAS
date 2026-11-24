<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# S3 batches 2-6: the remaining form-A emitExpr declarations

Status: **landed**, emitter behaviour unchanged, S4 not started.  Authority:
[migration-plan-to-product.md](migration-plan-to-product.md) S3 (TD migration
phase 1) and [representation-spec.md](representation-spec.md) form A (spec 1.5
view, spec 1.8 report).  This record continues
[S3-first-batch-findings.md](S3-first-batch-findings.md).

## 1. What was migrated

Each batch copies the already-reviewed tool-side declaration text (from
`data/process/form-a-declarations.json`) verbatim into the matching def's
`emitExpr` field; the def keeps its `emit`/`emitCount`, no `emitFunc` is
written and no `emitFunc` is approved.  The build-time generator
(`-gen-vmi-emit-steps`) is the only parser and the reconciliation still runs
C0-C9 against the \[VMI-RE\] trace.

| batch | family / shape | rules | commit |
|---|---|---|---|
| 1 | pre-landed pilot (R_XF_16_32_LS2_C, R_TF_32_8_D4_C, R_TI_32_16_D2_C) | 3 | 8aad891be |
| 2 | ExtUI group-slot (Dense + Legacy II/IU/UI/UU x 8/16/32) | 15 | 1a9101e48 |
| 3 | ExtSI + ExtUI lane-stride (LS2/LS4) | 11 | da134aac7 |
| 4 | ExtF + bitcast widening | 8 | f004a2e02 |
| 5 | TruncF family (incl. BF16X2 F4) | 11 | e4e8617f9 |
| 6 | TruncI + FpToSi + FpToUi | 9 | 76f430fae |

Batch contents:

- **batch 2 (15)** `R_XU_16_32_GS_DENSE`, `R_XU_16_32_GS_LEGACY_II`, `R_XU_16_32_GS_LEGACY_IU`, `R_XU_16_32_GS_LEGACY_UI`, `R_XU_16_32_GS_LEGACY_UU`, `R_XU_8_16_GS_DENSE`, `R_XU_8_16_GS_LEGACY_II`, `R_XU_8_16_GS_LEGACY_IU`, `R_XU_8_16_GS_LEGACY_UI`, `R_XU_8_16_GS_LEGACY_UU`, `R_XU_8_32_GS_DENSE`, `R_XU_8_32_GS_LEGACY_II`, `R_XU_8_32_GS_LEGACY_IU`, `R_XU_8_32_GS_LEGACY_UI`, `R_XU_8_32_GS_LEGACY_UU`
- **batch 3 (11)** `R_XI_16_32_D2_D4`, `R_XI_16_32_GS_DENSE`, `R_XI_16_32_GS_LEGACY`, `R_XI_16_32_LS2_C`, `R_XI_8_16_GS`, `R_XI_8_32_C_D4`, `R_XI_8_32_GS_DENSE`, `R_XI_8_32_GS_LEGACY`, `R_XU_16_32_LS2_C`, `R_XU_8_16_LS2_C`, `R_XU_8_32_LS4_C`
- **batch 4 (8)** `R_XF_16_32_GS`, `R_XF_8_32_C_D4`, `R_XF_8_32_GS`, `R_XF_8_32_LS2_D2`, `R_XF_8_32_LS4_C`, `R_XF_8_32_LS4_C_F4`, `R_XF_BF16_F32_GS`, `R_BC_WIDENING_C`
- **batch 5 (11)** `R_TF_16_16_CC`, `R_TF_32_16_C_LS2`, `R_TF_32_16_D2_C`, `R_TF_32_16_GS`, `R_TF_32_8_C_LS4`, `R_TF_32_8_D2_LS2`, `R_TF_BF16X2_F4_C_LS4`, `R_TF_BF16X2_F4_D2_LS2`, `R_TF_BF16X2_F4_D4_C`, `R_TF_BF16_F32_GS_ELEM`, `R_TF_BF16_F32_GS_REDUCE`
- **batch 6 (9)** `R_TI_16_8_GS_CARRIER`, `R_TI_16_8_GS_LANE`, `R_TI_32_8_D2_LS2`, `R_TI_32_8_GS`, `R_FS_16_32_LS2_C`, `R_FS_16_8_C_LS2`, `R_FS_32_16_C_LS2`, `R_FS_32_16_GS`, `R_FU_16_8_C_LS2`

Result: **3 + 54 = 57** declarations now live in the TD
(`grep -c 'let emitExpr = [{' ` = 57); the remaining **4** are reported below
under spec 1.8.  The def-name lookup needs no remap: in this HEAD every one of
the 61 declarations already carries the post-predicate-split def id
(`emission-inventory.json` rule `def` == rule name; the inventory has no def
shared by two rules), so the earlier "23 split defs" caution resolves to
name-identity here.

## 2. Report: four declarations cannot be written into the post-split def (spec 1.8)

All four are **wildcard cells** (spec 1.5).  The build-time validator fails them
with `E_PART_VIEW_MISMATCH: declared view is not enumerable: wildcard layout
needs concretization (spec 1.5)`.  Three of them were expanded by the scan to a
concrete `c() -> c()` cell in the declaration, but the product def keeps the
wildcard (`AnyLayout`/`SameAsSrc`), so the declaration face and the def face
disagree.  Per spec 1.8 the author reports instead of writing `emitFunc` or
silently narrowing the def; **the declaration text was not changed**.

```text
rule id   : R_BC_EQWIDTH
cell      : op="pto.vmi.bitcast", srcLayout=any, dstLayout=sameAsSrc, srcBits=[], dstBits=[], guards=[G_SameWidth]
why       : the def cell is a same-width wildcard, so view_for() has no finite part set; the C++ validator rejects it with E_PART_VIEW_MISMATCH before C2/C3 can run
options   : (a) concretize the def into finite cells (S2 coverage route; changes the cover key)
            (b) keep the rule tool-only until S2 decides (no emitExpr in the TD)
            (c) change the declaration text (rejected: that changes declaration semantics)
recommend : (a) or (b) is an S2/S5 decision; S3 must not guess
```

```text
rule id   : R_FPI_16_16_SAMEWIDTH
cell      : op="pto.vmi.fptosi", srcLayout=any, dstLayout=sameAsSrc, srcBits=[16], dstBits=[16], rank=0 identity
why       : same-width wildcard cell; the scan expanded it to c()->c() and attached that cell to the declaration, but the def keeps AnyLayout/SameAsSrc, so the def view is not enumerable
options   : (a) concretize the def into the finite same-width cells (S2); (b) keep tool-only; (c) change the declaration (rejected)
recommend : S2/S5 decides; S3 leaves the def untouched
```

```text
rule id   : R_FPI_32_32_SAMEWIDTH
cell      : op="pto.vmi.fptosi", srcLayout=any, dstLayout=sameAsSrc, srcBits=[32], dstBits=[32], rank=0 identity
why       : same-width wildcard cell; the scan expanded it to c()->c() and attached that cell to the declaration, but the def keeps AnyLayout/SameAsSrc, so the def view is not enumerable
options   : (a) concretize the def into the finite same-width cells (S2); (b) keep tool-only; (c) change the declaration (rejected)
recommend : S2/S5 decides; S3 leaves the def untouched
```

```text
rule id   : R_SF_32_32_SAME
cell      : op="pto.vmi.sitofp", srcLayout=sameAsSrc, dstLayout=sameAsSrc, srcBits=[32], dstBits=[32], rank=1
why       : both layouts are SameAsSrc (wildcard); the scan expanded it to c()->c() but the def keeps SameAsSrc, so the two faces disagree on the view
options   : (a) concretize the def (S2); (b) keep tool-only; (c) change the declaration (rejected)
recommend : S2/S5 decides; S3 leaves the def untouched
```

## 3. Acceptance (seven criteria, re-run at every batch)

1. **lit** (`llvm-lit -j 8` over vmi_new + vpto, 1250 tests): 53 failures,
   set-identical to `/tmp/base_fails.txt` at every batch (set diff empty).
2. **Generated artifacts**: the 33 pre-existing products are byte-identical to
   the frozen baseline at every batch (only `VMIEmitSteps.gen.inc` changes);
   `VMIRuleTable.gen.inc` and every solver/legality/predicate/mem table match
   the baseline hash, so the new field is a no-op on the emission surface.
   `VMIEmitSteps.gen.inc` grew purely additively to 57 rule blocks
   (425 added lines, 0 removed, 54 new `rule` blocks).
3. **declared == emitted**: `--check-emit-steps` green, reconciled 3 -> 18 -> 29
   -> 37 -> 48 -> 57 (tableRules == tdRules == reconciled at each step);
   `--check-declared-emitted` stays `ok: 61`.
4. **--check-candidates** unchanged at 144 candidates / 1063 probes /
   0 staticDuplicateKeys / 0 probeTies; unit tests 200 with the 2 pre-existing
   `test_emission_inventory` environmental failures; `approvedEmitFuncs` stays
   `[]`.
5. **--scan-form-a** unchanged: rules 208/61/147, requirements 311/80/231; the
   regenerated `form-a-declarations.json`, `form-a-scan.json` and
   `form-a-emitfunc-proposals.json` are byte-identical to their inputs.
6. **rule id / variantId** unchanged: no def was added, renamed or reordered
   (the migration only inserts a field inside existing defs) and the
   `VMIRuleTable.gen.inc` that carries the executable key is byte-identical.
7. **Other gates** green and unchanged: `--check-predicates` (7/7/0/0),
   `--check-td-legality` (313/313 + 45), `--check-classification`,
   `--check-registries`, `--check-escape-budget`,
   `--check-no-handwritten-emit --phase P1` (H_op=0).  `--check-inventory`
   stays red exactly as DEC-18 accepted it.

## 4. Remaining and next step

- The four wildcard defs above: S2/S5 must choose concretize-the-def vs
  keep-tool-only; S3 must not narrow the cell.
- **S4** (not started): switch authority to the generated table, replace the
  `evalEmit` rule-id chain, delete `emit`/`emitCount`.  `emit` (42) and
  `emitCount` (23) are still present and authoritative for emission.
- The other open S2/S5 items (memory `emitFunc` vs vocabulary, variants
  dedup) are untouched.
