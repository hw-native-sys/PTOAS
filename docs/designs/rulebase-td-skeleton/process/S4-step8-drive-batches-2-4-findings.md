<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# S4 step 8: the step-table drive interpreter, batches 2-4

Status: **landed; 25 of the 61 declared rules are emitted by the form-A step
table**.  Authority: [migration-plan-to-product.md](migration-plan-to-product.md)
S4 scope (a), fixing the legacy dispatch for the undeclared and under-specified
rules.  No `emitFunc` is approved, no TD record changed, and the predicate
mechanism is untouched.

## 1. What landed

- **Batch 2 (10 rules):** the single-slot `Vcvt` families whose declaration and
  binding fully determine the SSA -- one all-true `Pset` then one `Vcvt` per
  bound source part.
  `R_FPI_16_16_SAMEWIDTH`, `R_FPI_32_32_SAMEWIDTH`, `R_TF_32_8_C_LS4`,
  `R_XF_8_32_LS4_C`, `R_XI_16_32_LS2_C`, `R_XU_16_32_LS2_C`,
  `R_XU_8_16_LS2_C`, `R_XU_8_32_LS4_C`, `R_XF_16_32_GS`, `R_XF_8_32_GS`.
- **Batch 3 (3 rules):** the multi-slot factor families whose slot index and
  source chunk the declaration fixes.
  `R_XF_8_32_C_D4`, `R_XF_8_32_LS2_D2`, `R_XI_8_32_C_D4`.
- **Batch 4 (1 rule):** the bitcast direct-slot carrier.
  `R_TI_16_8_GS_CARRIER`.

## 2. Emission evidence

- **Whole-corpus IR.**  The 1250 `.pto` files of `test/lit/vmi_new` and
  `test/lit/vpto` lowered through `-vmi-lower-unified-to-legacy
  -vmi-mask-granularity-assignment -vmi-layout-assignment
  -pto-validate-vmi-layout-ir -vmi-to-vpto` are **byte-identical** to the
  pre-batch oracle for every batch.
- **lit.**  2016 discovered / 53 failed, name-for-name identical to
  `/tmp/base_fails.txt`.
- **Generated tables.**  All 35 `vmi-rule-tables/*.gen.inc` are byte-identical
  (no TD change; rule ids and variant ids hold).
- **Unit tests / compliance.**  236 unit tests with the same two pre-existing
  `test_emission_inventory` failures; changed-code compliance 0 error /
  0 warning.

## 3. Stop-report: the 36 rules that keep the legacy path

The remaining 36 declared rules were checked against the executor by a
whole-corpus IR diff; each one changes the emitted SSA, so its declaration does
not yet carry a fact the executor uses.

| group | rules | missing declaration fact |
|---|---|---|
| A. group-slot masks (10) | `R_TF_32_16_GS`, `R_TF_BF16_F32_GS_ELEM`, `R_TI_16_8_GS_LANE`, `R_TI_32_8_GS`, `R_XI_16_32_GS_LEGACY`, `R_XI_8_16_GS`, `R_XI_8_32_GS_LEGACY`, `R_XU_16_32_GS_LEGACY_UU`, `R_XU_8_16_GS_LEGACY_UU`, `R_XU_8_32_GS_LEGACY_UU` | `Pset` cannot express the active-slot prefix mask (`createPrefixMaskForActiveLanes`) or the PAT_VL pattern mask (`emitPatternMask`); an all-true mask is not the same op. |
| B. dense unpack (5) | `R_XI_16_32_GS_DENSE`, `R_XI_8_32_GS_DENSE`, `R_XU_16_32_GS_DENSE`, `R_XU_8_16_GS_DENSE`, `R_XU_8_32_GS_DENSE` | `Vzunpack`/`Vsunpack` carry no declared part index or source width, so the zero/sign-unpack chain is underdetermined. |
| C. Vcvt to Vbitcast view (13) | `R_TF_BF16X2_F4_C_LS4`, `R_TF_BF16X2_F4_D2_LS2`, `R_TF_BF16X2_F4_D4_C`, `R_XF_8_32_LS4_C_F4`, `R_XU_16_32_GS_LEGACY_UI`, `R_XU_16_32_GS_LEGACY_IU`, `R_XU_16_32_GS_LEGACY_II`, `R_XU_8_16_GS_LEGACY_UI`, `R_XU_8_16_GS_LEGACY_IU`, `R_XU_8_16_GS_LEGACY_II`, `R_XU_8_32_GS_LEGACY_UI`, `R_XU_8_32_GS_LEGACY_IU`, `R_XU_8_32_GS_LEGACY_II` | the packed-bf16 / signedness view of the intermediate `Vbitcast` (its source and result types) is not declared, so the intermediate type cannot be resolved. |
| D. Vdup and interleave (2) | `R_TF_BF16_F32_GS_REDUCE`, `R_XF_BF16_F32_GS` | `Vdup.kind` and the `Vintlv`/`Vdintlv` low/high view are not declared. |
| E. Vor fold source chunk (5) | `R_TF_32_16_D2_C`, `R_TF_32_8_D2_LS2`, `R_TF_32_8_D4_C`, `R_TI_32_16_D2_C`, `R_TI_32_8_D2_LS2` | the executor's `sourceIndex = partIndex*resultCount + chunk` mapping is not declared, so the two `Vcvt` sources of a merge cannot both be named by `%src[%c]`. |
| F. part-major schedule (1) | `R_XI_16_32_D2_D4` | the declaration emits chunk-major (EVEN,ODD per chunk) while the executor emits part-major (EVEN for every chunk, then ODD); the SSA is isomorphic but not byte-identical. |

The selectable rules without any `emitExpr` also keep the legacy dispatch;
they are outside the S4 declaration scope.  `R_XF_16_16_C_C` has no `emitExpr`
and no corpus hit, so it stays on the legacy plan too.

## 4. Cumulative

- Switched by the step table: 11 (batch 1) + 10 (batch 2) + 3 (batch 3) +
  1 (batch 4) = **25 / 61**.
