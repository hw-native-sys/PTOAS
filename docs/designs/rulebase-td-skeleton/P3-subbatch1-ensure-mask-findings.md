<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI lowering rulebase P3 sub-batch 1: ensure_mask_* findings

> Status: **landed and measured**.  `pto.vmi.ensure_mask_layout` and
> `pto.vmi.ensure_mask_granularity` are migrated to the rulebase: the bare-`*`
> rows `R_EMLAYOUT_S` / `R_EMGRAN_S`, the shared
> `lowerEnsureMaskLayoutParts` / `lowerEnsureMaskGranularityParts` procedures in
> `VMIToVPTOPatternInternals0.cpp`, and the C++ drive patterns are landed, the two
> hand-written conversion patterns are deleted, and every replayed RUN argv is
> byte-identical to the pre-deletion build.

## 1. Change

- Worktree: `.work/upstream-port/workspaces/port-upgrade-recon`, branch
  `feature/vmi-layout-solver-cost-rework`, base `e3a362bc1` (the P2 b11 commit).
- Files:
  - `tools/vmi-rulegen/vmi_rulegen/s1_rulebase.py` -- the `R_EMLAYOUT_S` /
    `R_EMGRAN_S` rows and the two `CPP_MEMORY_OP_CLASS` entries.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp` -- the two
    `VMIRuleOpClass` values, the procedure forward declarations and the two
    drive patterns.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleMemTable.gen.inc` -- regenerated.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals0.cpp` -- the two
    shared procedures (the byte-for-byte extraction of the deleted pattern
    bodies); the two hand-written structs are deleted.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals7.cpp` -- the drive
    registrations; the two deleted registrations are removed.
  - `docs/designs/rulebase-td-skeleton/coverage/migration-manifest.json` -- the
    two new P3 scope entries.

## 2. Rule, plan and fact

    {"R_EMLAYOUT_S", VMIRuleOpClass::EnsureMaskLayout, "*", "EnsureMaskLayout", ""}
    {"R_EMGRAN_S", VMIRuleOpClass::EnsureMaskGranularity, "*", "EnsureMaskGranularity", ""}

Both deleted patterns read the bound source/result mask types only to run their
legality query (`getEnsureMaskLayoutFact` /
`getMaskGranularityCastLayoutFactForLayouts`) and to plan the conversion inside
the shared procedure; the layout never selected a different rule, so each has
one bare `*` row and one `call:<procedure>` step.  The procedure bodies keep
every diagnostic string and the identity-forwarding / arity / result-type checks
of the deleted emission bodies:
`ensure_mask_layout has no registered materialization support: …`,
`mask layout helper cannot also change granularity`,
`unsupported mask granularity cast layout relation: …`,
`mask granularity cast result arity mismatch`,
`mask granularity cast result type mismatch`.

## 3. Verification (measured at the change commit)

| Gate | Command | Result |
|---|---|---|
| corpus A/B, byte diff | every `test/lit/vmi_new/**/*.pto` RUN first segment, oracle (HEAD binary) vs new | 617 files / 793 RUN lines / **680 jobs**, 0 mismatches |
| ensure_mask subset A/B | the 45 cases that mention `ensure_mask_` | **70/70 RUN rows byte-identical** |
| synthetic probe | valid `ensure_mask_layout` (d2->c) + `ensure_mask_granularity` (b32 d4->b8 c) + invalid layout, `-vmi-to-vpto` and `vmi-rule-emit=shadow` | rc/stdout/stderr **identical** on both binaries |
| rejection diagnostic | `vmi_layout_gate_helper_materialization_shape_invalid.pto -pto-validate-vmi-layout-ir` | rc/stdout/stderr identical; `ensure_mask_layout has no registered materialization support` unchanged |
| per-rule hit | `-vmi-to-vpto=vmi-rule-emit=shadow` | `R_EMLAYOUT_S` `status=hit` `part=EnsureMaskLayout`; `R_EMGRAN_S` `status=hit` `part=EnsureMaskGranularity` |
| generated tables | `--check-cpp-rule-table` | **in sync** (rule and memory tables) |
| candidates / dispatch | `--check-candidates --check-dispatch` | 62 / 0 / 278 and 13 / 269 (unchanged) |
| coverage | `--check-coverage --hand-rows … --phase P1` | forwardRows=27, phaseMismatches=0, reverseRules=62 (unchanged) |
| handwritten emit P3 | `--check-no-handwritten-emit --phase P3 --registry-dump` | scopeOps=11, **H_op=0, H_sym=0**; old symbols absent, drive entries present |
| handwritten emit P4 | `--check-no-handwritten-emit --phase P4 --registry-dump` | scopeOps=27, **H_op=2, H_sym=2** (the two dense load/store residuals, unchanged) |
| shadow-run | `--shadow-run` | 288/288, 95/95 (1.0), L1/L2/L3 1.0; output files unchanged |
| shadow rule-emit | `--shadow-rule-emit` | 36/36 modules byte-identical, 103/103 functions; output files unchanged |
| shadow byte diff, N=10 | `--shadow-byte-diff --runs 10` | 380/380 identical, deterministic; output files unchanged |
| lit/vmi_new | `llvm-lit -s -j 32` | **617 / 565 / 52**, fail set name-identical to the archived DP arm (`only_in_base = only_in_mine = []`) |
| lit/vpto | `llvm-lit -s -j 16` | **630 / 629 / 1** (`vmi_f4x2_to_bf16x2_vcvt_llvm.pto`), name-identical |
| compliance | `check_changed_code.py --repo . --base HEAD` | checked_files=5, **errors=0 warnings=0** |

The `--check-no-handwritten-emit --registry-dump` run still prints the
pre-existing `required_drive_entry "lowerRule_<RuleId>"` template failures for
the nine P1 cast entries (the tool literal-matches that template); that is the
known limitation recorded in the P2 charter §3.3-5 and is unrelated to this
sub-batch.  The P3 metrics are honest at 0/0.

## 4. Open items

- P3 mask residual: `create_mask`, `create_group_mask`, `constant_mask`
  (VMIToVPTOPatternInternals0.cpp) are not migrated yet; they carry real
  per-pattern planning logic (dynamic/constant branches, factor-4 masks) rather
  than a thin procedure wrapper.
- P4 merge/interleave (`vintlv` / `vdintlv` / the mask binary ops) and the P5
  group/reduce/elementwise/fused classes remain.
- Gen A (generate the `VMILayoutSupport*.inc` legality/cost tables from the
  rulebase) remains.
- The two dense load/store address-illegal / diagnostic fall-throughs
  (`OneToNVMILoadOpPattern`, `OneToNVMIStoreOpPattern`) remain the only
  H_op/H_sym contributors (2/2).
