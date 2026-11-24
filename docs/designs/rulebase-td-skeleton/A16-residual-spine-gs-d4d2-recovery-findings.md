<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI lowering rulebase A-16 residual spine / 8-bit group-slot / 16->8 d(4)->d(2) findings

> Status: **landed and measured**.  The three residual forms A-14 section 3.3
> still left on the hand-written `OneToNVMIExtFOpPattern` /
> `OneToNVMITruncFOpPattern` are keyed and emitted by the rule table; the
> corresponding hand-written branches are deleted.  Both pattern classes stay
> registered because the A-15 section 4.4 strided BF16-pair residual still
> needs them, so H_op/H_sym are unchanged at 3/2.

- Authoritative tree: `.work/upstream-port/workspaces/port-upgrade-recon`,
  branch `feature/vmi-layout-solver-cost-rework`, base `d72bfb240` (A-15).
- Pre-migration oracle: the A-15 HEAD build itself (the three hand-written
  branches are still present at `d72bfb240`), captured before the A-16 edits;
  probes and outputs under `~/ptmp/a16/{probes,pre}/`.
- Scope source: [A14](A14-final-scope-and-open-items.md) section 3.3,
  [A15](A15-residual-gap-recovery-findings.md) sections 4-5.

## 1. Pre-migration adjudication (oracle)

Each probe was replayed with the pre-A-16 `pto-test-opt` in
`-vmi-to-vpto=vmi-rule-emit=shadow` mode.  The lowered module is the oracle;
the `[VMI-RE]` line reports `rule=unbound status=fallback` (hand-written
emit) for every probe.

| # | form | probe | key | exit | oracle emitter |
|---|---|---|---|---:|---|
| 1 | extf spine | e1/e5 16->32 dls(4,2)->d4 | `R_XF_16_32_D4LS2_D4` | 0 | `tryLowerSpineCompositeWidening` |
| 1 | extf spine | e2 16->32 dls(2,2)->d2 | `R_XF_16_32_D2LS2_D2` | 0 | same |
| 1 | extf spine | e3 8->32 dls(4,4)->d4 | `R_XF_8_32_D4LS4_D4` | 0 | same |
| 1 | extf spine | e4 8->32 dls(2,4)->d2 | `R_XF_8_32_D2LS4_D2` | 0 | same |
| 1 | truncf spine | t1 32->16 d4->dls(4,2) | `R_TF_32_16_D4_D4LS2` | 0 | `tryLowerSpineCompositeNarrowing` |
| 1 | truncf spine | t2 32->16 d2->dls(2,2) | `R_TF_32_16_D2_D2LS2` | 0 | same |
| 1 | truncf spine | t3 32->8 d4->dls(4,4) | `R_TF_32_8_D4_D4LS4` | 0 | same |
| 1 | truncf spine | t4 32->8 d2->dls(2,4) | `R_TF_32_8_D2_D2LS4` | 0 | same |
| 2 | 8-bit gs | g1 32->8 gs1->gs1 | `R_TF_32_8_GS` | 0 | `lowerGroupSlotTrunc` |
| 2 | 8-bit gs | g2 32->8 gs8->gs8(ls4) | `R_TF_32_8_GS` | 0 | same |
| 3 | 16->8 d4->d2 | d1 16->8 d(4)->d(2) | `R_TF_16_8_D4_D2` | 0 | `lowerGenericTruncNarrowing` |
| 3' | 32->16 d4->d2 | y1 (declared, plan-less) | `R_TF_32_16_D4_D2` | 0 | `lowerGenericTruncNarrowing` |

`R_TF_32_16_D4_D2` was already declared in `S1_RULES` but `evalEmit` had no
plan, so the pattern matched and then fell back to the same generic narrowing
helper.  It is routed through the shared plan in this change because it is the
other caller of that helper and has to leave before the helper can be deleted.

Synthetic controls outside the three forms keep the same exit / byte output:
8->16 f8 `c->d2` / `d2->d4` / `gs` (x1/x3/x4, exit 1), 16->8 gs1/gs8
(g3/g4, exit 1), and the A-15 strided BF16 pair (`d2ls2->d2ls2`, exit 0
hand-written).

## 2. Recovered rules and plans

Ten rules are added to `s1_rulebase.S1_RULES` (100 -> **110**), mirrored in
`VMIRuleTable.gen.inc` and routed through shared `VMIRuleEmitter` plans:

| rule | plan | oracle |
|---|---|---|
| `R_XF_16_32_D4LS2_D4` | `evalSpineCompositeWidening` | pre-A-16 |
| `R_XF_16_32_D2LS2_D2` | `evalSpineCompositeWidening` | pre-A-16 |
| `R_XF_8_32_D4LS4_D4` | `evalSpineCompositeWidening` | pre-A-16 |
| `R_XF_8_32_D2LS4_D2` | `evalSpineCompositeWidening` | pre-A-16 |
| `R_TF_32_16_D4_D4LS2` | `evalSpineCompositeNarrowing` | pre-A-16 |
| `R_TF_32_16_D2_D2LS2` | `evalSpineCompositeNarrowing` | pre-A-16 |
| `R_TF_32_8_D4_D4LS4` | `evalSpineCompositeNarrowing` | pre-A-16 |
| `R_TF_32_8_D2_D2LS4` | `evalSpineCompositeNarrowing` | pre-A-16 |
| `R_TF_32_8_GS` | `evalGroupSlotTruncElementwise` (P0 result) | pre-A-16 |
| `R_TF_16_8_D4_D2` | `evalNarrowWithParts` | pre-A-16 |
| `R_TF_32_16_D4_D2` (existing) | `evalNarrowWithParts` | pre-A-16 y1 |

`evalLaneStrideSingleVcvt` was factored into `evalSingleVcvtPerChunk(part)`
so the lane-stride plan (EVEN) and the two spine plans share one body; the
group-slot elementwise plan now selects EVEN/P0 from the result width.  Both
refactors are behaviour-neutral for every key they already served.

**Step vocabulary**: no extension was needed.  The three forms are expressible
with the existing `pset` + `vcvt:{EVEN,ODD,P0}` + `vor` steps and the
existing mask/part facts.  The spine plans need one part-per-chunk vcvt with the
part fixed by the narrow side width, which is a fact (`sourceBits` /
`resultBits`), not a new primitive.

## 3. Verification

Every probe reports `status=hit` on its new rule and the whole lowered module
is byte-identical to the pre-A-16 oracle (`diff pre/<probe>.out new/<probe>.out`
empty for all 19 probes, including the A-15 BF16-pair and the failing controls).

Example oracle IR (e1, extf 16->32 dls(4,2)->d4): `pto.pset_b16 "PAT_ALL"` then
one `pto.vcvt %argN, %0 {part = "EVEN"}` per source chunk.  d1 (16->8
d(4)->d(2)): `pset_b16` then per result chunk `pset_b8`, `vcvt EVEN`,
`vcvt ODD`, `pto.vor`.  g1: `pset_b32 "PAT_VL1"` then one `vcvt {part =
"P0"}` per part.  t3: `pset_b32 "PAT_ALL"` then one `vcvt {part = "P0"}` per
chunk.

## 4. Deleted hand-written branches

| deleted symbol | owner | replaced by |
|---|---|---|
| `tryLowerSpineCompositeWidening` + `lowerLaneStride` | P10 extf | spine widening rules |
| `tryLowerSpineCompositeNarrowing` | P10 truncf | spine narrowing rules |
| `lowerGroupSlotTrunc` + `lowerGroupSlotTruncPart` + `hasGroupSlotTruncFLayouts` + its dispatch | P10 truncf | `R_TF_32_16_GS`, `R_TF_BF16_F32_GS`, `R_TF_32_8_GS` |
| `lowerGenericTruncNarrowing` + `lowerNarrow` + `buildNarrowingPlan` + `TruncFNarrowingPlan` | P10 truncf | `R_TF_16_8_D4_D2`, `R_TF_32_16_D4_D2` + existing narrow rules |

Both `OneToNVMIExtFOpPattern` and `OneToNVMITruncFOpPattern` remain
registered: A-15 section 4.4's non-unit-stride same-layout BF16 pair
(`d{factor}ls{stride}` on both sides) still binds no rule and falls back to
`tryLowerSameLayoutBF16PairExtF` / `...Narrowing`.  Oracle probes y2 (extf,
exit 0) and y3z (truncf, rounding Z / NOSAT, exit 0) are byte-identical after
the deletion.  Deleting the classes would require keying that residual, which is
out of this scope.

## 5. Acceptance

| Gate | Command | Result |
|---|---|---|
| probes | `pto-test-opt <probe> -vmi-to-vpto=vmi-rule-emit=shadow` | 19/19 byte-identical; 11/11 forms `status=hit` |
| rule emit | `--shadow-rule-emit` | **36/36** modules byte-identical, **103/103** functions, L1/L2 97/103 |
| byte diff, N=10 | `--shadow-byte-diff --runs 10` | **380/380** observations, `deterministic=true` |
| frozen replay | `--shadow-run` | bound **288/288**, emittable **288/288**, cases 95/95, L1/L2/L3 **103/103**, visible 107 / latent 1 |
| generated table | `--check-cpp-rule-table` | in sync (110 rules) |
| candidates / dispatch | `--check-candidates --check-dispatch` | 62 candidates / 0 ties / 278 probes; 13 dispatch / 269 probes |
| handwritten emit | `--check-no-handwritten-emit --phase P1` | scopeOps=10, **H_op=3**, **H_sym=2** (unchanged; section 4) |
| lit/vmi_new | `llvm-lit -s -j 32 test/lit/vmi_new` | **617 / 565 / 52**; failset name-identical to `baseline/four_arm_verdict.result.json` DP (`only_in_dp = only_in_now = []`) |
| lit/vpto | `llvm-lit -s -j 16 test/lit/vpto` | **630 / 629 / 1** (`vpto/vmi_f4x2_to_bf16x2_vcvt_llvm.pto`, unchanged) |
| e2e kernel md5 | `run_host_vpto_validation.sh` | cases absent from this worktree; recorded md5s unchanged (A-14 section 4.3) |
| compliance | `check_changed_code.py --repo . --base HEAD` | checked_files=5, **errors=0, warnings=0** |

## 6. Open items

- The A-15 section 4.4 strided same-layout BF16-pair residual is the only
  remaining owner of the two pattern classes; keying it would finish the P1
  scope and drop H_op to 1 (vcvt only) / H_sym to 0.

> **A-17 update.**  The strided same-layout BF16-pair residual is keyed
> ([A17](A17-strided-bf16-pair-migration-findings.md)); both pattern classes and
> their dead helpers are deleted, so H_op/H_sym are now **1/0** (the frozen
> Layer-1 `pto.vmi.vcvt` is the only in-scope hand-written emit).
- The pinned `VMICastConvertRules.td` skeleton is still not updated by the
  A-7..A-16 additions; `s1_rulebase.S1_RULES` remains the executable table.
