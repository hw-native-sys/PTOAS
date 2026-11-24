<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# S4 step 7: the step-table drive interpreter, batch 1

Status: **landed; the first 11 rules are emitted by the form-A step table**.
Authority: [migration-plan-to-product.md](migration-plan-to-product.md) S4.  The
default `vmi-rule-emit=drive` path now executes the declaration of every rule in
the batch through the shared procedures; every other rule keeps the legacy
`evalEmit` plan.  No `emitFunc` is approved, no TD record changed, and the
predicate mechanism is untouched.

## 1. What landed

- **`VMIRuleEmitter::driveSteps`** expands one rule's canonical declaration
  (through the existing parser/expansion in `VMIRuleStepInterpreter.cpp`),
  resolves each leaf's operands against the values earlier leaves bound, and
  builds real SSA with the same primitives the legacy plans call
  (`emitAllTrueMask`, `emitVcvt`, `emitBitcast`, the `pto.vor` builder).  No
  new primitive and no second emitter: the primitive set is a dispatch
  vocabulary over the shared procedure library.
- The interpreter now keeps the operand tokens (`bind`/`src`/`mask`/`pos0`/
  `pos1`) and the expanded loop index per instance.  The shadow reconciliation
  is unchanged; the tokens are inert for it.
- **Batch 1 (11 rules).**  The interpreter covers the leaves whose value type the
  declaration and the binding determine: `Pset`, `Vcvt`, `Vbitcast`, `Vor`.
  - `R_BC_EQWIDTH`, `R_BC_WIDENING_C` (bitcast per result chunk);
  - `R_TF_16_16_CC`, `R_SF_32_32_SAME` (part-less same-width vcvt per chunk);
  - `R_XF_16_32_LS2_C`, `R_TF_32_16_C_LS2`, `R_FS_16_32_LS2_C`,
    `R_FS_16_8_C_LS2`, `R_FS_32_16_C_LS2`, `R_FS_32_16_GS`,
    `R_FU_16_8_C_LS2` (one `EVEN` vcvt per chunk).
- `R_XF_16_16_C_C` has a declaration but no corpus test reaches it, so it stays
  on the legacy plan until a test exercises it; the batch is verified only for
  rules the corpus actually binds.

## 2. Emission evidence

- **Whole-corpus IR.**  The 1250 `.pto` files of `test/lit/vmi_new` and
  `test/lit/vpto` were lowered through
  `-vmi-lower-unified-to-legacy -vmi-mask-granularity-assignment
  -vmi-layout-assignment -pto-validate-vmi-layout-ir -vmi-to-vpto` before and
  after the change.  The output is **byte-identical**.
- **Rule exercise.**  The `[VMI-RE]` shadow trace over the same corpus reports
  `status=hit` for all 11 switched rules.  The rule cast pattern is the sole
  emitter for the cast keys the rule table owns (A-5 deleted the hand-written
  emitters), so a `driveSteps` failure would fail the conversion instead of
  hiding behind a fallback.
- **lit.**  2016 discovered / 53 failed, name-for-name identical to
  `/tmp/base_fails.txt`.
- **Generated tables.**  All 35 `vmi-rule-tables/*.gen.inc` are byte-identical
  to the pre-change build (no TD change; rule ids and variant ids hold).

## 3. Scope limit (stop-report for the remaining rules)

The drive switch cannot be completed as "delete the whole rule-id dispatch"
from this tree:

1. **Declaration coverage.**  `VMICastConvertRules.td` has 144 `def R_` records
   and 61 `emitExpr` declarations; `VMIRuleTable.gen.inc` has 139 selectable
   rows, and `evalEmit` dispatches all of them.  The 83 records without a
   declaration (about 81 selectable rules, e.g. `R_TF_32_16_D2_C`,
   `R_TF_BF16_F32_CC`, `R_XF_16_32_C_D2`, `R_FS_16_32_GS`) still rely on the
   legacy C++ plan.  Deleting the rule-id dispatch would drop their emission.
2. **Under-specified declarations.**  Even among the 61, several families need
   facts the declaration does not carry to reproduce the emitted SSA exactly:
   the packed-bf16 view `createRuleVcvtResult` inserts before a `Vbitcast`, the
   `Vintlv`/`Vdintlv` low/high view, `Vzunpack`'s part index and source width,
   and `Vdup.kind`.  The S4-step1/2/4/5 findings already list these as
   `[VMI-RE]`-unobservable.  Re-encoding them in the interpreter would move the
   per-family type knowledge, not remove it; extending the declaration (struct
   change or a field the task forbids touching) is the alternative.

The batch therefore stops at the families whose declaration fully determines
the SSA.  A user decision is needed on either (a) keeping the legacy dispatch
for the undeclared and under-specified rules and deleting only the switched
branches, or (b) migrating the remaining declarations (and, where needed, the
declaration semantics) before deleting the dispatch.
