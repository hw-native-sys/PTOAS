<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI lowering rulebase A-1 -> A-2 gap list (rule-driven cast emission)

> Status: **measured gap list** for the A-1 shadow emitter. It records what the
> C++ `VMIRuleEmitter` plus the shared procedure library does and does not
> implement after the first three whole-module byte-identical modules. Every
> row carries a measured or code anchor; nothing here is an estimate.

## Authority and anchors

- Worktree: `.work/upstream-port/workspaces/port-upgrade-recon`, branch
  `feature/vmi-layout-solver-cost-rework`.
- Emitter: `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp` (textual include of
  `VMIToVPTO.cpp`, anonymous namespace).
- Shadow switch: pass option `vmi-rule-emit=shadow` on `vmi-to-vpto`
  (`include/PTO/Transforms/Passes.td`). Default `off` is unchanged.
- Rule/plan data and procedure library live in the same file (`getS1Rules`,
  `VMIRuleProcedureLib`, `VMIRuleEmitter::evalEmit`).
- Shadow report: `docs/designs/rulebase-td-skeleton/shadow/rule-emit.json`,
  rendered in `shadow/RULEEMIT.md`; produced by
  `tools/vmi-rulegen --shadow-rule-emit`.

## A-1 result in one line

The three whole-module-renderable single-function cast modules emit
**whole-module byte-identical** generic-form IR under the rule emitter
(3/3, verified with a temporary per-rule marker that showed the rule path fired):

| case | function | rule | identical |
|---|---|---|---|
| `vmi_layout_assignment_truncf_ensure.pto` | `vmi_layout_assignment_truncf_ensure` | `R_TF_32_16_C_LS2` | yes |
| `vmi_to_vpto_extf_multichunk.pto` | `vmi_to_vpto_extf_multichunk` | `R_XF_16_32_C_D2` | yes |
| `vmi_to_vpto_vcvt_bf16_to_f16_same_width.pto` | `bf16_to_f16_same_width` | `R_TF_16_16_CC` | yes |

All 14 in-scope lower entries also stay byte-identical with the switch on, but
only because a plan that is not implemented falls back to the hand-written
pattern. Byte identity alone therefore does not prove coverage: the per-rule
histogram below is the coverage evidence.

## Measured rule coverage (34 in-scope lower functions, 112 bound cast ops)

`VMIRuleEmitter::evalEmit` currently implements four plan shapes over twelve
rules: lane-stride single `vcvt` (`R_{XF,TF}_*_C_LS2`), even/odd part-major
(`R_XF_16_32_C_D2`, `R_XF_8_16_C_D2`, `R_XF_16_32_CC`, `R_XF_16_32_D2_D4`),
same-width part-less `vcvt` (`R_TF_16_16_CC`) and narrowing with `pto.vor`
(`R_TF_32_16_D2_C`, `R_TF_16_8_D2_C`, `R_TF_32_16_CC`).

| rule | bound ops | C++ plan | gap |
|---|---:|---|---|
| `R_TF_BF16_F32_CC` | 5 | no | G1/G4 |
| `R_XF_BF16_F32_CC` | 6 | no | G1/G4 |
| `R_{TF,XF}_BF16_F32_{LS2_LS2,D2_D2,D4_D4,LS4_LS4}` (8 rules) | 16 | no | G1/G4 |
| `R_TF_32_16_D4_C` | 1 | no | G4 |
| `R_XF_16_32_C_D2` | 4 | yes | - |
| `R_TF_16_16_CC` | 3 | yes | - |
| `R_TF_32_16_C_LS2` | 5 | yes | - |
| `R_TF_32_16_D2_C` | 2 | yes | - |
| `R_XF_16_32_LS2_C` | 2 | yes | - |

Exercised in the frozen corpus: 16 of the 24 S1 rules; **28 / 112 bound cast
ops** bind a rule whose plan is not implemented. `R_TF_32_16_D4_D2`,
`R_XF_8_16_*`, `R_TF_16_8_*` and `R_XF_16_32_D2_D4` are declared and matched
but not exercised by the frozen corpus.

## G1 - zero seed (`arith.constant` leading op)

**What is missing.** `VMIRuleProcedureLib::emitZeroVector` wraps
`createZeroVector`, which is a three-op materialisation: an `arith.constant`
seed scalar, a `pto.pset_b16` mask and the `pto.vdup` splat. No implemented
plan calls it, so the `RO_Zero` / `R_XF_BF16_F32_*` widening sequence
`pset -> vdup(zero) -> vintlv(zero, src) -> vbitcast` is never rule-emitted.

**Measured evidence.**
- 10 in-scope functions bind a BF16 widening rule and cover 14 cast ops
  (histogram above). `evalEmit` returns `notifyMatchFailure` for all of them,
  so the conversion falls back to `OneToNVMIExtFOpPattern`.
- The frozen lower corpus contains 87 `pto.vdup` and 412 `arith.constant` ops,
  so the leading constant seed is a real, frequent emission shape.
- `shadow/BYTEDIFF.md` records `emitted ops 222` vs `predicted steps 269`: the
  plan counts the zero seed as one `vdup_zero` step while the emitter expands it
  into three ops, which is exactly the un-modelled `arith.constant` prefix.

## G2 - zero-emission special cases

**What is missing.** Two zero-emission shapes are reachable in principle but
have no rule path: the identity `vbitcast` short-circuit (`bitcastVReg`
returns its argument and emits nothing) and the VMI ops that are not casts at
all (`pto.vmi.unpack`, `pto.vmi.bitcast`, `pto.vmi.vcvt`).

**Measured evidence.**
- 0 of the 34 in-scope functions have a zero-step predicted plan, so the
  zero-step path is not exercised by the frozen corpus.
- `getVMIRuleOpClass` only accepts `VMIExtFOp` / `VMITruncFOp`;
  `pto.vmi.vcvt` rules (`F24 classifyCvtDirection`) have no C++ op-class
  mapping. The 3 shadow modules contain no `pto.vmi.vcvt`.
- `pto.vmi.unpack` is present in the bind IR of two of the three shadow
  modules (`vmi_to_vpto_extf_multichunk`, `vmi_to_vpto_vcvt_bf16_to_f16_same_width`)
  and is handled by the structural conversion, never by the rule emitter.

## G3 - multiple entry blocks and multiple arguments

**What is proven.** `run()` resolves operands through `adaptor.getSource()`
(a `ValueRange` of physical parts) and results through
`getConvertedResultTypes`, so a multi-part source or result needs no
rule-level argument model. Two of the three shadow modules have multi-argument
lower entry blocks (2 arguments each) and still match byte-for-byte.

**What is missing.**
- `shadow/BYTEDIFF.md` measures **24 / 34** in-scope lower functions with a
  physical multi-argument entry block. Only 3 whole-module modules can be
  rendered whole, and those are single-function modules; the rule path is not
  proven for the other 21 multi-argument functions.
- Multi-block functions: the in-scope lower corpus has 1 entry with more than
  one `^bb`, and none of the three proven modules has one. The emitter state is
  a flat `SmallVector<Value>` keyed by result slot, with no block/CFG notion,
  so a cast that spans an `scf`/`cf` region boundary has no rule-level path.

## G4 - result view and operand role gaps

**What exists.** `VMIRuleOperandRole` (Src0/Src1/Zero/Mask/Carrier/Imm/Mem)
and `VMIRuleResultView` (Both/Low/High) are declared in the A0 section c
schema, and the implemented plans respect them implicitly (mask and `vor`
operands, even/odd parts).

**What is missing.**
- The C++ plans do not build `VMIRuleEmitStep` records. The Python shadow L1/L2
  diff keys on `(op, part, role0, role1, view, dist)`, so there is no C++ plan
  record to diff against; roles and views stay implicit in each plan function.
- `RV_Low` / `RV_High`: the `pto.vintlv` / `pto.vdintlv` halves are needed by
  `R_TF_32_16_D4_C` and every BF16 pair rule. 14 in-scope functions bind these
  rules (histogram). The frozen lower corpus contains 43 `pto.vintlv` and
  42 `pto.vdintlv` ops.
- `RO_Zero`: needed by the widening `vintlv(zero, src)` seed and the fastmath
  `vdintlv(..., zero)` narrowing - 10 in-scope functions (G1).
- `RO_Carrier`: `emitBitcast` covers reinterpretation, but no S1 plan reaches
  it; the source-view decision (`F12 fact_source_view`, packed-bf16x2 bitcast)
  is not modelled in C++.
- Address/dist roles: `emitChunkOffset`, `emitGroupChunkOffset` and `emitAddPtr`
  exist in the procedure library but no implemented plan calls them; the dense
  cast slice has no address arithmetic (the same statement is in
  `shadow/README.md`).

## Cross-language fact gaps carried into A-2

- ExtF rounding/saturation: the Python interpreter emits `sat`/`rnd` for any op
  class, while the hand-written ExtF path and the C++ emitter pass neither.
  A-2 should make the fact explicit instead of relying on corpus absence.
- `getTruncFRoundMode` defaults a HiF8 result to `A` (`VMIToVPTOConversionInternals.cpp:431`),
  while the Python `Env.rounding` default is `R`. S1 excludes fp8, so the
  divergence is latent.
- The C++ rule table is a hand mirror of `s1_rulebase.py` / the pinned TD
  skeleton. Wiring the table to the `vmi-rulegen` generator (single source of
  truth) is A-2 work; until then the two must be edited together.


---

## A-2 resolution (measured)

> Status: the A-1 gaps below are closed in the A-2 shadow emitter. Every number
> here is produced by the tool named in the row on the current build; the
> default path and the 617/565/52 + 630/629/1 lit gates are unchanged.

### G1 - zero seed

`VMIRuleEmitter::evalBf16PairWidening` now calls the shared procedure
`createZeroVector` (arith.constant + pset + vdup) and records the pset/vdup
pair as `VMIRuleEmitStep`s. The plan emits `vdup -> vintlv(zero, src) ->
vbitcast` exactly as `lowerBF16PairWideningResults`
(VMIToVPTOPatternInternals10.cpp:131-174). Coverage: 5 widening rules, the
widening functions in `vmi_to_vpto_bf16_same_layout_intlv.pto` and
`vmi_to_vpto_bf16_pair_zero.pto` are rule-emitted rather than falling back.

### G2 - zero-emission and structural cases

`getVMIRuleOpClass` now maps the unified `pto.vmi.vcvt` through
`getVMIRuleCvtOpClass` (F24 direction: widen -> ExtF, same-width/narrow ->
TruncF), and `OneToNVMIRuleCastOpPattern<VMICvtOp>` is registered in shadow
mode. The zero-step identity `emitBitcast` short-circuit is recorded as a
zero-op step inside a plan (the enclosing plan still emits its mask/vcvt), and
`pto.vmi.unpack` stays a structural `OneToNVMIUnpackOpPattern` conversion;
both are documented in the VMIRuleEmitter.cpp structure header. The bind corpus
contains 0 `pto.vmi.vcvt` ops, so this mapping is latent (as the gap noted).

### G3 - multi-entry and multi-argument modules

`ruleemit.py` replaces the A-1 single-function filter with
`in_scope_modules`, which keeps multi-function modules and physical
multi-argument entry blocks. `--shadow-rule-emit` byte-compares the whole
module and parses the shadow-only `[VMI-RE]` trace the pass writes to stderr to
attribute rule emission per function.

### G4 - plan step records

`evalEmit` returns `VMIRuleEmitPlan { results, steps }`; each procedure call
appends a `VMIRuleEmitStep` carrying roles / view / dist / maskPattern and the
result types. The trace renders them, so the shadow recomputes the C++ plan at
L1/L2 and diffs it against the interpreter. RV_Low/RV_High now reach
`vintlv`/`vdintlv` in the BF16 widening, narrowing and d(4)->c() plans.

### Cross-language facts

* ExtF rnd/sat: `interp.run` passes empty rnd/sat for ExtF, matching the C++
  emitter's null ExtF attributes.
* HiF8 rounding: `interp.default_rounding` derives `A` for a HiF8 result,
  matching `getTruncFRoundModeForResult` (ConvInt:431).
* Single-source rule table: `vmi-rulegen --emit-cpp-rule-table` renders
  `s1_rulebase.S1_RULES` into
  `lib/PTO/Transforms/VMIToVPTO/VMIRuleTable.gen.inc`, which
  `getS1Rules()` includes; `--check-cpp-rule-table` fails closed on drift.

### Measured result

| Metric | Value |
|---|---|
| in-scope modules whole-module byte-identical | 12 / 12 |
| in-scope functions rule-emitted | 32 / 32 |
| in-scope functions in a byte-identical module | 32 / 32 |
| C++ plan L1 / L2 match vs interpreter | 32 / 32 |
| fastmath variants | fastmath_z_nosat=4, strict_or_sat=7 |
| `--shadow-run` | 112/192 bound, 32/32 L1/L2/L3 (unchanged) |
| `--shadow-byte-diff --runs 10` | 14/14 entries, 140/140 observations (unchanged) |
| lit/vmi_new | 617 discovered / 565 passed / 52 failed (unchanged) |
| lit/vpto | 630 discovered / 629 passed / 1 failed (unchanged) |
| `--check-coverage --phase P1` | 27 forward rows, 0 phase mismatches, 62 reverse rules |
| `--check-no-handwritten-emit --phase P1` | H_op=10 (unchanged) |
