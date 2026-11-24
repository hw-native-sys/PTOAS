<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# S4 step 1 proposal: the `parts x sources` part-major declaration gap

Status: **read-only proposal, stopping for the user.** This document is the spec 1.8
report for the third S4 double-run divergence (`R_XI_16_32_D2_D4`); it writes no
`.td`, no product code and no generated artifact, and it does not extend the closed
vocabulary. Authority: [representation-spec.md](representation-spec.md) sections
1.1/1.3/1.4/1.8 (DEC-9/DEC-12), [S4-step1-emit-steps-interpreter-findings.md](S4-step1-emit-steps-interpreter-findings.md)
section 2, [form-A-small-class-diagnosis.md](form-A-small-class-diagnosis.md) sections
1.2/1.4.

## 1. The fact (declaration vs interpreter vs emitter)

- Rule: `R_XI_16_32_D2_D4` (`pto.vmi.extsi`, `d(2)` 16-bit -> `d(4)` 32-bit, no variant;
  `VMICastConvertRules.td:1834`).
- Emitter `evalExtSIFactor` (`VMIRuleEmitter.cpp:3146-3173`) emits
  `[Pset] ++ for part in extFactorParts(...) { for (source, resultType) in zip(sourceParts, resultTypes) Vcvt(part, source) }`.
  The **outer** loop is the static part list `{EVEN, ODD}` (ratio 2); the **inner** loop is
  the binding-dependent physical source-chunk list. The plan is therefore **part-major**.
- Observed binding (trigger `vmi_layout_assignment_widen_reduce_priority.pto`;
  `emission-inventory.json` `RULE:R_XI_16_32_D2_D4`, handler
  `HANDLER:VMIRuleEmitter::evalExtSIFactor`): `sourceParts=2`, `resultTypes=4`, plan =
  `[pset_b16, vcvt EVEN, vcvt EVEN, vcvt ODD, vcvt ODD]` (5 steps).
- Declaration (TD): `Pset(16); ForEach<ResultChunks,%c> { EVEN; EVEN; ODD; ODD }`. The
  interpreter binds `ResultChunks = min(sourceParts, resultTypes) = 2`, so declared = 9.
  Double-run: `[VMI-RS] MISMATCH rule=R_XI_16_32_D2_D4 variant= declared=9 emitted=5`.

## 2. Why no single-quantifier declaration closes it

A form-A declaration is `prologue ++ repeat_k(body)`. The emitted sequence is
`[Pset] ++ block_EVEN ++ block_ODD`, where each block has `|sourceParts|` leaves and that
length is binding-dependent. To match, the body would have to be the full
`[EVEN, EVEN, ODD, ODD]` sequence and `k = 1`; no closed domain has size 1. A 2-leaf
body `[EVEN, ODD]` with `k = ResultChunks` matches the **count** but not the **order**:
the declaration text order is the emit order (spec 1.1/1.3) and `ForEach` can only sit
outermost, so such a declaration is necessarily source-major while the executor is
part-major. The part-major order is real, not cosmetic: `plan.results` is assigned in
`partIndex * sourceParts + chunkIndex` order, so the emitter's order fixes result slots.
The current 4-leaf body is itself only the shortest period of the **single observed**
path (it hard-codes `|sourceParts| = 2`) and is then multiplied by `ResultChunks = 2`.

(For completeness: a single `ForEach<SourceChunks>` with two static part leaves stays
source-major; putting a Vcvt into the prologue is not declarable because the prologue
cannot consume the loop index, and the first `EVEN` Vcvt does.)

## 3. Minimal extension options and costs

| option | shape | cost | precedent |
|---|---|---|---|
| **(a) product domain + derived index** | new binding-dependent domain `FactorSteps` of size `|parts| x |sources|`; leaf gains `part=PARTS[%r]`, `src=%src[SRC(%r)]` | new domain + index arithmetic grammar + interpreter expansion + view/stepcount/checker + negative tests, ~2-4 d | none: DEC-12 keeps one domain family and removed `SourceChunks` for 0 uses; leaf `part` is a literal today |
| **(b) second quantifier** | nested `ForEach<Parts>` x `ForEach<SourceChunks>` | spec change; parser / interpreter / C4 | none: spec 1.4 forbids nested ForEach and the build rejects it (`E_FOREACH_CARDINALITY`) |
| **(c) record-level `emitFunc`** | `emitFunc = "<Name>"`; trace becomes one `call/<Name>` boundary step | user approval + `approvedEmitFuncs` registration + S4 drive dispatch; procedure body not reconcilable | `R_GSLOT_GS` (`emitFunc = "GroupSlotLoad"`, still pending) |
| **(d) change the executor to source-major** | declare `ForEach<SourceChunks>{EVEN,ODD}` | changes emitted result-slot order (behaviour change) | out of scope; `SourceChunks` is on-demand (0 uses) |

**Recommendation:** report and wait. The author must not extend the closed vocabulary or
change emission behaviour (DEC-9 / spec 1.8). Option (c) is the designed escape if the
user accepts an unreconcilable procedure; option (a) is the only way to keep the
declaration fully declarative and reconcilable.

## 4. Blast radius

- Reconciled today: **1** rule, `R_XI_16_32_D2_D4` (the only migrated/covered binding
  that reaches `sourceParts > 1`).
- Same executor shape if later migrated or reached with `sourceParts > 1`: the
  `parts x sources` family - `evalExtSIFactor` (6 defs: `R_XI_8_16_C_D2`,
  `R_XI_16_32_C_D2`, `R_XI_16_32_D2_D4`, `R_XI_8_32_C_D4`, `R_XI_8_16_D2_D4`,
  `R_XI_8_32_LS2_D2`), `evalExtUIFactor` (6 defs), `evalEvenOddPartMajor` (10 defs,
  including `R_XF_16_32_C_D2`, `R_FS_16_32_D2_D4`, `R_SF_8_16_D2_D4`).
  `form-A-small-class-diagnosis.md` section 1.2 already classifies `R_XF_16_32_C_D2` as a
  real representation gap (d) for the same part-major reason.
- Not affected: the `c() -> d(4)` factor rules (`R_XI_8_32_C_D4`, `R_XF_8_32_C_D4`) have
  `sourceParts = 1` today and reconcile; GS single-carrier, lane-stride single-part and
  Vor-folding rules have no product loop.

## 5. Reproduction

~~~bash
pto-test-opt test/lit/vmi_new/vmi_layout_assignment_widen_reduce_priority.pto \
  -vmi-lower-unified-to-legacy -vmi-mask-granularity-assignment -vmi-layout-assignment \
  -vmi-to-vpto=vmi-rule-emit=steps -o /dev/null
# [VMI-RS] MISMATCH rule=R_XI_16_32_D2_D4 variant= declared=9 emitted=5
~~~

The emitted 5-step plan is read back from the live plan in
`emission-inventory.json` (`RULE:R_XI_16_32_D2_D4` -> `emitted[0].steps`).
