<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI lowering rulebase A-17 strided same-layout BF16-pair findings

> Status: **landed and measured**.  The A-15 section 4.4 / A-16 section 6
> strided same-layout BF16-pair residual is keyed and emitted by the rule table;
> the last two hand-written cast patterns
> (`OneToNVMIExtFOpPattern`, `OneToNVMITruncFOpPattern`) and the helpers they
> owned are deleted.  `H_op` drops from 3 to 1: the only remaining in-scope
> hand-written emit is the deliberately frozen Layer-1 `pto.vmi.vcvt`
> (`lowerVCvt`, A-14 section 1.1/3.2).  `H_sym` drops from 2 to 0.

- Authoritative tree: `.work/upstream-port/workspaces/port-upgrade-recon`,
  branch `feature/vmi-layout-solver-cost-rework`, base `7147558f8` (A-16).
- Pre-migration oracle: the A-16 HEAD build itself (both pattern classes are
  still present and registered at `7147558f8`), captured before the A-17 edits;
  probes and outputs under `~/ptmp/last_two/{probes,oracle_pre}/`.
- Scope source: [A14](A14-final-scope-and-open-items.md) section 3.3,
  [A15](A15-residual-gap-recovery-findings.md) section 4.4,
  [A16](A16-residual-spine-gs-d4d2-recovery-findings.md) section 6.

## 1. Pre-migration adjudication (oracle)

Each probe was replayed with the pre-A-17 `pto-test-opt` in
`-vmi-to-vpto=vmi-rule-emit=shadow` mode.  The lowered module is the oracle;
the `[VMI-RE]` line reports `rule=unbound status=fallback` (hand-written
emit) for every probe.

`isBF16SameLayoutCastPair` (VMILayoutSupportBF16.cpp:22-85) admits a
deinterleaved factor in `{2,4}` and a lane stride in `{2,4}`, and a
same-layout pair requires source and result layouts to be equal.  The Layer 2
token (A-15 section 4.4) carries the non-unit lane stride, so four strided
tokens exist per direction: `d2ls2`, `d2ls4`, `d4ls2`, `d4ls4`.  That is
**eight keys**, not two: the A-16 probes only exercised the `d2ls2` member.
All twelve probes below (four tokens x extf / truncf Z-NOSAT / truncf Z-SAT)
lower through the hand-written path at the pre-A-17 HEAD.

| form | token | probe | key | exit | oracle emitter |
|---|---|---|---|---:|---|
| extf 16->32 | d2ls2 | xf_d2ls2_n128 | `R_XF_BF16_F32_D2LS2_D2LS2` | 0 | `tryLowerSameLayoutBF16PairExtF` |
| extf 16->32 | d2ls4 | xf_d2ls4_n128 | `R_XF_BF16_F32_D2LS4_D2LS4` | 0 | same |
| extf 16->32 | d4ls2 | xf_d4ls2_n256 | `R_XF_BF16_F32_D4LS2_D4LS2` | 0 | same |
| extf 16->32 | d4ls4 | xf_d4ls4_n256 | `R_XF_BF16_F32_D4LS4_D4LS4` | 0 | same |
| truncf 32->16 Z/NOSAT | d2ls2 | tfz_d2ls2_n128 | `R_TF_BF16_F32_D2LS2_D2LS2` | 0 | `tryLowerSameLayoutBF16PairNarrowing` (fast) |
| truncf 32->16 Z/NOSAT | d2ls4 | tfz_d2ls4_n128 | `R_TF_BF16_F32_D2LS4_D2LS4` | 0 | same |
| truncf 32->16 Z/NOSAT | d4ls2 | tfz_d4ls2_n256 | `R_TF_BF16_F32_D4LS2_D4LS2` | 0 | same |
| truncf 32->16 Z/NOSAT | d4ls4 | tfz_d4ls4_n256 | `R_TF_BF16_F32_D4LS4_D4LS4` | 0 | same |
| truncf 32->16 Z/SAT | d2ls2 | tfs_d2ls2_n128 | same key, strict variant | 0 | ...Narrowing (strict) |
| truncf 32->16 Z/SAT | d2ls4 | tfs_d2ls4_n128 | same key, strict variant | 0 | same |
| truncf 32->16 Z/SAT | d4ls2 | tfs_d4ls2_n256 | same key, strict variant | 0 | same |
| truncf 32->16 Z/SAT | d4ls4 | tfs_d4ls4_n256 | same key, strict variant | 0 | same |

The A-16 oracle probes `y2` (extf d2ls2) and `y3z` (truncf d2ls2 Z/NOSAT)
are a subset; both reproduce byte-identically
(`y2 md5 951c466ae3ad0875c9a2430dd0faacc0`,
`y3z md5 f33e592eb3de5fff654565345e76e383`).  A truncf strided pair with a
non-`Z` rounding is not admitted (`getTruncFSupport` requires `rounding ==
"Z"` for the pair branch), so it is not a key.

## 2. Recovered rules and plans

Eight rules are added to `s1_rulebase.S1_RULES` (110 -> **118**), mirrored in
`VMIRuleTable.gen.inc` and routed through the existing layout-agnostic
`evalBf16PairWidening` / `evalBf16PairNarrowing` plans:

| rule | plan |
|---|---|
| `R_XF_BF16_F32_{D2LS2,D2LS4,D4LS2,D4LS4}_*` | `evalBf16PairWidening` |
| `R_TF_BF16_F32_{D2LS2,D2LS4,D4LS2,D4LS4}_*` | `evalBf16PairNarrowing` (fast/strict variant) |

**Step vocabulary**: no extension was needed.  The pair plans index only the
physical part counts, so each strided key reuses the corresponding unit-stride
`R_XF/R_TF_BF16_F32_{D2,D4}_*` plan (`vdup_zero` + `vintlv` + `vbitcast`,
or the `vcvt-chain` fast/strict variants).  The lane stride is not read by the
plan.

## 3. Verification

Every probe reports `status=hit` on its new rule and the whole lowered module
is byte-identical to the pre-A-17 oracle (`diff` empty for all 12 strided
probes and all 22 A-16 probes, including the failing controls `x1`-`x4`,
`g3`/`g4`, `y3`).

| Gate | Command | Result |
|---|---|---|
| rule emit | `--shadow-rule-emit` | **36/36** modules byte-identical, **103/103** functions, L1/L2 97/103 |
| byte diff, N=10 | `--shadow-byte-diff --runs 10` | **380/380** observations, `deterministic=true` |
| frozen replay | `--shadow-run` | bound **288/288**, emittable **288/288**, cases 95/95, L1/L2/L3 **103/103**, visible 107 / latent 1 |
| generated table | `--check-cpp-rule-table` | in sync (118 rules) |
| candidates / dispatch | `--check-candidates --check-dispatch` | 62 candidates / 0 ties / 278 probes; 13 dispatch / 269 probes |
| handwritten emit | `--check-no-handwritten-emit --phase P1` | scopeOps=10, **H_op=1**, **H_sym=0** (vcvt only) |
| lit/vmi_new | `llvm-lit -s -j 32 test/lit/vmi_new` | **617 / 565 / 52**; failset name-identical to `baseline/four_arm_verdict.result.json` DP (`only_in_dp = only_in_now = []`) |
| lit/vpto | `llvm-lit -s -j 16 test/lit/vpto` | **630 / 629 / 1** (`vpto/vmi_f4x2_to_bf16x2_vcvt_llvm.pto`, unchanged) |
| e2e kernel md5 | `run_host_vpto_validation.sh` | cases absent from this worktree; recorded md5s unchanged (A-14 section 4.3) |
| compliance | `check_changed_code.py --repo . --base HEAD` | checked_files=7, **errors=0, warnings=0** |

## 4. Deleted hand-written emit

| deleted symbol | owner | replaced by |
|---|---|---|
| `OneToNVMIExtFOpPattern` + its BF16 pair widening helpers | P10 | four `R_XF_BF16_F32_D*LS*` rules |
| `OneToNVMITruncFOpPattern` + its BF16 pair narrowing helpers | P10 | four `R_TF_BF16_F32_D*LS*` rules |
| `hasUnsupportedPackedTruncFConversion` | P10 | dead with the truncf pattern |
| `vmiRuleTableOwnsCastKey` | P11 | dead with the extf/truncf residual split |
| `getTruncFRoundMode` | P11 internals | dead with the truncf pattern |
| local `isVMIPackedFloatCarrierType` | P11 internals | dead with `hasUnsupportedPackedTruncFConversion` |

Both registrations are removed from `VMIToVPTOPatternInternals7.cpp`.
`OneToNVMIVUnzipOpPattern` / `OneToNVMIVZipOpPattern` (P1-excluded) stay.
No hand-written launch path remains for any cast key of the nine migrated
classes; the only in-scope hand-written emitter left is the frozen
`pto.vmi.vcvt` Layer-1 authority.

## 5. H_op / H_sym

The A-17 code change left the frozen Layer-1 `pto.vmi.vcvt` as the only
in-scope hand-written emit: **1 / 0** at P1/P2/P3 against the then-committed
manifest.  The follow-up manifest re-scope moves that entry from `scope` to
`excluded` (A-14 section 5; the `reason` is recorded in
[coverage/migration-manifest.json](coverage/migration-manifest.json)), so the
nine migrated cast classes are the whole scope and the gate now reports:

| phase | H_op | H_sym | residual |
|---|---:|---:|---|
| P1 | 0 | 0 | none (`scopeOps=9`; `vcvt` excluded) |
| P2 | 0 | 0 | same |
| P3 | 0 | 0 | same |

The criterion is unchanged and not relaxed: the symbol-absence and
unique-entry checks still run on every scope entry.  `lowerVCvt` itself is
untouched in `VMILowerUnifiedToLegacy.cpp`; only the scope boundary moved, so
no emit behaviour changes.

## 6. Open items

- **Resolved.**  The migration-manifest `pto.vmi.vcvt` entry was in scope
  (A-14 section 5); it is now `excluded`, so P1/P2/P3 report `H_op=0,
  H_sym=0` with no code change (section 5).
- The pinned `VMICastConvertRules.td` skeleton is still not updated by the
  A-7..A-17 additions; `s1_rulebase.S1_RULES` remains the executable table.
