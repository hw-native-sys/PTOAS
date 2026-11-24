<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# S4 step 1: the shadow form-A step-table interpreter and its double-run

Status: **landed; the legacy evalEmit path is still authoritative**.  Authority:
[migration-plan-to-product.md](migration-plan-to-product.md) S4 and
[representation-spec.md](representation-spec.md).  Emitter behaviour is unchanged,
no `emitFunc` is approved, and the default `vmi-rule-emit=drive` path is untouched.

## 1. What landed

- **One parser, two artifacts.**  `pto-tblgen -gen-vmi-emit-steps-text` renders the
  same canonical table as `-gen-vmi-emit-steps`, wrapped in a C++ raw string
  (`VMIEmitStepsText.gen.inc`).  The two backends share `renderStepsTable`, so they
  cannot drift and the emitExpr notation still has exactly one parser.
- **Shadow interpreter** (`VMIRuleStepInterpreter.cpp`).  It parses the embedded
  table once, finds the matched rule's record, expands its loop-free prologue plus
  its single `ForEach` against the live binding, maps each declaration leaf to the
  emitted op token and compares the resulting `(op, part)` sequence with
  `VMIRuleEmitPlan::steps`.
  - Domain binding: `ResultChunks = min(sourceParts, resultTypes)` (the loop
    iterates the narrow physical side); `GSChunks = sourceParts` (physical carrier
    parts).
  - It creates no SSA and never substitutes a plan.  Reusing the existing
    `VMIRuleProcedureLib` / `emitVcvt` primitives to emit the same SSA is the
    follow-up drive step; this stage only reconciles the plan shape.
- **Opt-in switch.**  The existing pass option gains `vmi-rule-emit=steps`: the
  drive path plus this check.  A mismatch is reported with the rule id, variant,
  first differing index and both op/part tokens, and fails the pass.
  `drive` (default) and `shadow` keep the check disarmed.

## 2. Double-run over the existing lit corpus

Command (mirrors the shadow pipeline, changes only the rule-emit mode):

~~~bash
pto-test-opt <test>.pto -vmi-lower-unified-to-legacy -vmi-mask-granularity-assignment \
  -vmi-layout-assignment -vmi-to-vpto=vmi-rule-emit=steps -o /dev/null
~~~

run over the **1111** `.pto` files of `test/lit/vmi_new` and `test/lit/vpto`.
125 matches cover all **57** migrated rules: **54 agree, 3 diverge**.

| rule | declared vs emitted | trigger | cause |
|---|---|---|---|
| `R_XI_8_32_GS_DENSE` | 1 vs 2 | `vmi_to_vpto_group_slot_integer_unpack.pto` | dense group-slot sign extension emits one `Vsunpack` per doubling (8→16→32) per physical part; the declaration has one leaf per `GSChunks` |
| `R_XU_8_32_GS_DENSE` | 1 vs 2 | `vmi_layout_assignment_group_slot_load.pto`, `vmi_to_vpto_group_slot_integer_unpack.pto` | ExtUI mirror of the same chain |
| `R_XI_16_32_D2_D4` | 9 vs 5 | `vmi_layout_assignment_widen_reduce_priority.pto` | the declaration statically unrolls four factor parts as one `ForEach` body, but `evalExtSIFactor` emits `parts × physical sources`; a 2-factor-part / 2-source binding has the same 4-way product and is expanded twice by the single quantifier |

These three are genuine declaration/executor gaps, not interpreter heuristics:
the emitted sequences were read back from the live plans.  They are also why the
python checker (`--check-emit-steps`, 57/57 green) is not sufficient on its own:
it only sees the `[VMI-RE]` trace bindings, while this check runs on every binding
the lit corpus reaches.

## 3. Default-path evidence

- Generated tables: `VMIEmitSteps.gen.inc` byte-identical to the pre-change
  artifact; 31 other `.gen.inc` byte-identical.  `VMIRuleTable.gen.inc` and
  `VMIPredicateTable.gen.inc` changed only because the pre-existing `pto-tblgen`
  binary was stale: a pristine `git show 645f46980:` build regenerates the exact
  same bytes (sha256 `7e2c8039…` / `f05c93f6…`).  No `.td`, `VMIRuleTableEmitter`
  or solver emitter is touched by this change.
- `lit`: 2016 discovered, **53 failures identical to `/tmp/base_fails.txt`**.
- Unit tests: **204**, the same two pre-existing anchor failures, none new.
- `--check-emit-steps` 57/57, `--check-declared-emitted` 61/61,
  `--check-candidates` 144/0/1063/0, `--scan-form-a` 208/61/147 + 311/80/231,
  `--check-predicates` 9/9/0/0, `--check-td-legality` 313/313 + 45/45,
  `--check-classification` 4619/4619; `approvedEmitFuncs = []`.

## 4. Preconditions for the drive step

1. Close the three divergences above in the TD declaration (or re-express the
   executor's nested `parts × chunks` loop and ratio-4 unpack chain so the single
   quantifier describes every binding).
2. Then let the interpreter emit SSA through the existing procedures and compare
   values, not only `(op, part)`.
3. Keep `vmi-rule-emit=drive` as the default until the double-run is green over
   the corpus; do not delete `evalEmit` before that.
