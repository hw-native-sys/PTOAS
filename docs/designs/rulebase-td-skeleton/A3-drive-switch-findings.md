<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI lowering rulebase A-3 drive switch findings

> Status: **measured**. The S1 rule emitter is the default cast emit path; every
> number below comes from the tool named next to it on the current build. The
> hand-written S1 branch deletion is **not landed**; the measured blocker is in
> section 4.

## 1. Authoritative tree and change

- Worktree: `.work/upstream-port/workspaces/port-upgrade-recon`, branch
  `feature/vmi-layout-solver-cost-rework`, base `fa99fd97d`.
- Pass option `-vmi-to-vpto=vmi-rule-emit` now takes `off` / `shadow` /
  **`drive` (default)** (`include/PTO/Transforms/Passes.td`,
  `VMIToVPTOPatternInternals9.cpp`).
- `drive` and `shadow` both register the S1 rule pattern; `drive` leaves the
  shadow-only `[VMI-RE]` trace off. `off` keeps the previous hand-written-only
  baseline for comparison.
- The registered entry is the named drive entry
  `VMIRuleLoweringDispatch(...)` in `VMIRuleEmitter.cpp`; the conversion
  pattern is a thin adapter over it.

## 2. Acceptance (A0 section e / design section 7.5, S1 scope)

| Gate | Command | Result |
|---|---|---|
| whole-module byte diff, N=10 | `vmi-rulegen --shadow-byte-diff --runs 10` | 14/14 entries, **140/140** observations, deterministic |
| rule coverage | `vmi-rulegen --shadow-rule-emit` | 12/12 modules byte-identical, **32/32** functions rule-emitted, L1/L2 32/32 |
| variant coverage (in scope) | `--shadow-rule-emit` variants | `fastmath_z_nosat=4`, `strict_or_sat=7`; both variants of every variant-carrying rule exercised |
| C_fwd | `vmi-rulegen --check-coverage --hand-rows coverage/hand-rows.pinned.json --phase P1` | exit 0, forwardRows=27, phaseMismatches=0, reverseRules=62 |
| lit/vmi_new | `llvm-lit build/test/lit/vmi_new` | 617 / 565 / 52; failure set byte-identical to the archived DP arm |
| lit/vpto | `llvm-lit build/test/lit/vpto` | 630 / 629 / 1 (`vpto/vmi_f4x2_to_bf16x2_vcvt_llvm.pto`) |
| end-to-end gbmc-amp-dep | `run_host_vpto_validation.sh` DEVICE=SIM | tick 3280, compare passed, kernel md5 `5603aabaa5f8d5904066a4b8af79bfe5` |
| end-to-end truncf-amp2 | same | tick 3036, compare passed, kernel md5 `d4fc02e38f41996277e8a823b69d058a` |
| changed-code compliance | `check_changed_code.py --repo . --base HEAD` | checked_files=4, errors=0, warnings=0 |

The gbmc md5 and both recorded A-2 md5s match exactly; the truncf tick (3036)
is one tick below the A-2 record (3037), inside the documented single-run noise.

## 3. `--check-no-handwritten-emit --phase P1`

| invocation | exit | H_op | H_sym |
|---|---:|---:|---:|
| no `--registry-dump` | 1 | 10 | unknown |
| with `--registry-dump build` | 1 | 10 | 9 |

Unchanged from A-2. The scope ops outside S1 (extsi/extui, trunci, fptosi/fptoui,
sitofp, bitcast, vcvt) keep their hand-written emitters, so `H_op=10` remains.
The registry scan cannot see `lowerRule_<RuleId>` because the drive entry is an
internal-linkage symbol in the anonymous namespace, so the required-entry check
does not pass either.

## 4. Why the S1 hand-written branch deletion is not landed

The S1 rules cover only the dense 16-bit float / BF16-pair keys. Every
hand-written extf/truncf handler that emits those keys also emits an
out-of-scope key, so deleting the S1 branch in isolation also deletes
out-of-scope coverage. Measured on the frozen lower corpus
(`shadow/report.json`): **112/192** cast ops bind an S1 rule, **80/192** do
not (35 `no-s1-rule` + 45 `packed-class-out-of-scope`), and those 80 ops are
emitted by the same handlers:

| hand-written handler (P10) | S1 keys it emits | out-of-scope keys it also emits |
|---|---|---|
| `tryLowerDenseLaneStrideExtF` | `R_XF_16_32_LS2_C` (16-bit) | 8-bit fp8/fp4 lane-stride |
| `lowerGenericExtF`/`lowerFactor` | `R_XF_16_32_C_D2`, `R_XF_16_32_CC` | 8-bit packed-four |
| `tryLowerSameLayoutBF16PairExtF` | `R_XF_BF16_F32_*` | BF16 pair on group-slot layouts |
| `tryLowerSpineCompositeWidening` | `R_XF_16_32_D2_D4` | group-slot single-carrier packets |
| `tryLowerPackedLaneStride2ExtF` | (8-bit S1 keys) | fp8/fp4 |
| `tryLowerSameWidthTrunc` | `R_TF_16_16_CC` | (same-width non-contiguous) |
| `tryLowerDenseLaneStrideTrunc` | `R_TF_32_16_C_LS2`, `R_TF_16_8_C_LS2` | 32->8 packed |
| `tryLowerSameLayoutBF16PairNarrowing` | `R_TF_BF16_F32_*` | BF16 pair on group-slot layouts |
| `lowerGenericTruncNarrowing` | `R_TF_32_16_D2_C`, `R_TF_16_8_D2_C`, `R_TF_32_16_CC` | 32->8, `R_TF_32_16_D4_D2` (no C++ plan yet) |
| `tryLowerDeinterleaved4ToContiguousBF16` | `R_TF_32_16_D4_C` | none (BF16-only) |

Only `tryLowerDeinterleaved4ToContiguousBF16` (and arguably
`tryLowerSameWidthTrunc`) is exclusive to the S1 range. Deleting the shared
handlers would turn the 80 out-of-scope ops into conversion failures, and
`R_TF_32_16_D4_D2` would fail because `evalEmit` has no plan for it.

**Required before deletion**: migrate the fp8/fp4 packed, group-slot, and
`R_TF_32_16_D4_D2` keys to rule plans (design phases P2/P3), or restrict the
deletion to the S1-exclusive `d(4)->contiguous` BF16 path. Per A0 section e.3
this deletion must land in the same commit as the drive switch; since the
switch alone is byte-identical, it is kept and the deletion is reported
blocked rather than forced.
