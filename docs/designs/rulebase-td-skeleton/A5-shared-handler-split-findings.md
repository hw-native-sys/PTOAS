<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI lowering rulebase A-5 shared-handler split findings

> Status: **measured and landed**. The three shared cast handlers named by A-4
> are split by key: the layouts the S1 rule table owns are emitted only through
> `VMIRuleLoweringDispatch`, and the hand-written path keeps only the layouts
> no rule keys. The dead hand-written emission (the group-slot BF16 reduce
> narrowing) is deleted, and the hand-written-only `vmi-rule-emit=off` mode is
> removed with it. Every whole-module byte observation, lit result, coverage
> gate and end-to-end md5 is unchanged.

## 1. Authoritative tree and change

- Worktree: `.work/upstream-port/workspaces/port-upgrade-recon`, branch
  `feature/vmi-layout-solver-cost-rework`, base `3c093183f` (A-4).
- Changed product files:
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp` — the key-ownership
    helper `vmiRuleTableOwnsCastKey`.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals10.cpp` — the three
    handler splits and the deleted reduce-narrowing path.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals7.cpp` — the rule
    pattern is registered unconditionally.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals9.cpp` — `off`
    removed from the mode validation.
  - `include/PTO/Transforms/Passes.td` — the option description.
- No rule-table change: `VMIRuleTable.gen.inc` and `s1_rulebase.S1_RULES` are
  untouched, and `--check-cpp-rule-table` stays in sync.

## 2. Split scheme and deletion list

The split keys on the exact Layer 2 rule lookup the drive pattern performs
(`findS1Rule` plus the F14 BF16-pair guard), exposed as
`vmiRuleTableOwnsCastKey`. A rule-owned key returns before the hand-written
emission; a key no rule owns keeps the hand-written procedure.

| handler (P10) | rule-owned keys removed from the hand-written path | residual hand-written keys kept | residual evidence |
|---|---|---|---|
| `tryLowerDenseLaneStrideExtF` -> `tryLowerResidualCarrierExtF` | dense 16->32 `ls2->c`, dense 8->32 `ls4->c`, multi-carrier `gs8/gs16` (`R_XF_16_32_LS2_C`, `R_XF_8_32_LS4_C/_F4`, `R_XF_*_GS*`) | `gs1/gs2/gs4` carrier widening, incl. the `slots = 8` packet whose carrier lane stride equals the widening factor | `vmi_to_vpto_short_vector_extend_store.pto` (f16 gs1/gs2/gs4 -> f32) |
| `tryLowerSameLayoutBF16PairExtF` | same-layout pair on `c/ls2/ls4/d2/d4/gs8` (the six BF16-pair rules) | same-layout pair on `gs1/gs2/gs4/gs16/d8/...` | `isBF16SameLayoutCastPair` admits `gs{2,4,8}` small shapes and any deinterleaved factor |
| `lowerGroupSlotTrunc` | fastmath Z/NOSAT BF16 reduce narrowing (`R_TF_BF16_F32_GS2/GS4/GS8`, `gs_bf16_reduce` variant) | active-slot elementwise narrowing for `gs1/gs2/gs4` and 8-bit group-slot results | `vmi_to_vpto_short_vector_narrow_store{,_l1}.pto` (f32 gs1/gs2/gs4 -> f16) |

Deleted outright (rule-owned, no residual input):
`isBF16ReduceResultElementCount`, `GroupSlotBF16ReducePlan`,
`buildGroupSlotBF16ReducePlan`, `lowerGroupSlotBF16ReduceResults` and
`tryLowerGroupSlotBF16ReduceNarrowing` (100 lines). The rule variant guard is
the same predicate, so no accepted input loses its emitter.

The residual list is measured, not argued: unregistering the two hand-written
cast patterns and rebuilding fails exactly the three short-vector lit cases
whose keys are `gs1/gs2/gs4`; every other `vmi_new`/`vpto` case still
passes, which bounds the residual to those keys.

## 3. `vmi-rule-emit=off` fate

**Removed.** `off` registered no rule pattern and relied on the hand-written
emitter; with the rule-owned keys' hand-written emitters gone it can no longer
lower them, so it would be a broken mode rather than a baseline. The option now
accepts only `drive` (default) and `shadow` (the same emitter plus the
`[VMI-RE]` trace); an invalid value is rejected with the updated diagnostic.
`shadow` is unaffected and is what the A-2 tooling replays. No lit test or
tool used `off`.

## 4. Acceptance

| Gate | Command | Result |
|---|---|---|
| whole-module byte diff, N=10 | `vmi-rulegen --shadow-byte-diff --runs 10` | 26/26 entries, **260/260** observations, deterministic |
| rule coverage | `--shadow-rule-emit` | **24/24 modules byte-identical, 67/67 functions rule-emitted**, L1/L2 61/67 (same trace-attribution artifact as A-4) |
| variant coverage | `--shadow-rule-emit` | `fastmath_z_nosat=7`, `strict_or_sat=10`, `gs_bf16_reduce=4`, `gs_elementwise=8`; both branches of every variant rule exercised |
| op coverage | `--shadow-run` | bound **192/192**, emittable **192/192**, cases 75/75, L1/L2/L3 1.0 |
| C_fwd | `--check-coverage --hand-rows coverage/hand-rows.pinned.json --phase P1` | exit 0, forwardRows=27, phaseMismatches=0, reverseRules=62 |
| candidates / dispatch / table | `--check-candidates --check-dispatch --check-cpp-rule-table` | 62 candidates / 0 ties / 278 probes; 13 dispatch / 269 probes; table in sync |
| lit/vmi_new | `llvm-lit -s -j 64 build/test/lit/vmi_new` | 617 / 565 / **52**, failure set byte-identical to the baseline |
| lit/vpto | `llvm-lit -s -j 64 build/test/lit/vpto` | 630 / 629 / 1 (unchanged) |
| end-to-end gbmc-amp-dep | `run_host_vpto_validation.sh` DEVICE=SIM | tick 3281, compare passed, kernel md5 `5603aabaa5f8d5904066a4b8af79bfe5` (matches A-3) |
| end-to-end truncf-amp2 | same | tick 3035, compare passed, kernel md5 `d4fc02e38f41996277e8a823b69d058a` (matches A-3) |
| changed-code compliance | `check_changed_code.py --repo . --base HEAD` | checked_files=5, errors=0, warnings=0 |

## 5. `--check-no-handwritten-emit` per phase

The migration manifest has only P1 scope entries, so P1/P2/P3 select the same
ten ops.

| phase | H_op | H_sym |
|---|---:|---:|
| P1 | 10 | 9 |
| P2 | 10 | 9 |
| P3 | 10 | 9 |

**H_op/H_sym are not zero and A-5 does not make them zero.** The manifest's
scope is op-level, and the two A-5 ops keep a pattern class for their residual
keys, so the forbidden symbols stay present:

| op | why the symbol remains |
|---|---|
| `pto.vmi.extf` | `OneToNVMIExtFOpPattern` keeps the `gs1/gs2/gs4` carrier widening no rule keys (3 lit cases) |
| `pto.vmi.truncf` | `OneToNVMITruncFOpPattern` keeps the `gs1/gs2/gs4` / 8-bit elementwise narrowing no rule keys (3 lit cases) |
| `pto.vmi.extsi`, `extui`, `trunci`, `fptosi`, `fptoui`, `sitofp`, `bitcast` | outside A-5 scope; owned by `VMIToVPTOPatternInternals6.cpp` |
| `pto.vmi.vcvt` (Layer 1) | outside A-5 scope; `lowerVCvt` in `VMILowerUnifiedToLegacy.cpp` |

Reaching 0 needs either a rule for the small `gs{n}` keys (the rule table keys
`gs{num_groups}` exactly, so a finite rule set cannot cover every `n`) or a
manifest change, which would relax the gate's scope. Both are out of the A-5
split; the residual is reported instead of hidden. Deleting the two classes
outright instead breaks the three lit cases above, so the split is the
behavior-preserving boundary.
