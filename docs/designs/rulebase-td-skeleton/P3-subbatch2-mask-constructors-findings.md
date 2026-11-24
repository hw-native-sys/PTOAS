<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI lowering rulebase P3 sub-batch 2: mask constructor findings

> Status: **landed and measured**.  `pto.vmi.constant_mask`, `pto.vmi.create_mask`
> and `pto.vmi.create_group_mask` are migrated to the rulebase: the bare-`*`
> rows `R_CMASK_S` / `R_CREATEMASK_S` / `R_CGMASK_S`, the shared
> `lowerConstantMaskParts` / `lowerCreateMaskParts` /
> `lowerCreateGroupMaskParts` procedures in
> `VMIToVPTOPatternInternals0.cpp`, and the C++ drive patterns are landed, the
> three hand-written conversion patterns are deleted, and every replayed RUN
> argv is byte-identical to the pre-deletion build (modulo the two known
> non-deterministic diagnostic-count cases).

## 1. Change

- Worktree: `.work/upstream-port/workspaces/port-upgrade-recon`, branch
  `feature/vmi-layout-solver-cost-rework`, base `b2e2818e9` (the P3 b1 commit).
- Files:
  - `tools/vmi-rulegen/vmi_rulegen/s1_rulebase.py` -- the three `MemRule` rows
    and the three `CPP_MEMORY_OP_CLASS` entries.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp` -- the three
    `VMIRuleOpClass` values, the procedure forward declarations and the three
    drive patterns.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleMemTable.gen.inc` -- regenerated.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals0.cpp` -- the three
    shared procedures and their renamed helpers (the byte-for-byte extraction of
    the deleted pattern bodies); the three hand-written structs are deleted.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals7.cpp` -- the three
    drive registrations; the three deleted registrations are removed.
  - `docs/designs/rulebase-td-skeleton/coverage/migration-manifest.json` -- the
    three new P3 scope entries.

## 2. Rule, plan and fact

    {"R_CMASK_S", VMIRuleOpClass::ConstantMask, "*", "ConstantMask", ""}
    {"R_CREATEMASK_S", VMIRuleOpClass::CreateMask, "*", "CreateMask", ""}
    {"R_CGMASK_S", VMIRuleOpClass::CreateGroupMask, "*", "CreateGroupMask", ""}

The deleted patterns read the bound result mask layout only to select their
materialization plan *inside* the pattern (`computeConstantMaskMaterialization`,
the create_mask dynamic/constant split, the create_group_mask
dynamic/constant/factor-4 split); the layout never selected a different rule, so
each has one bare `*` row and one `call:<procedure>` step.  The procedure
bodies keep every diagnostic string and the original control flow:
`constant_mask produced too many physical masks`,
`constant_mask result must be mask`, `... physical chunk`, `... physical
result count mismatch`, `create_mask requires concrete layout and granularity`,
`dynamic create_mask requires a positive layout factor`, `... physical result
count does not match layout factor`, `create_group_mask ... reason`,
`... contiguous physical result count mismatch`, and every other message.

## 3. Verification (measured at the change commit)

| Gate | Command | Result |
|---|---|---|
| corpus A/B, byte diff | every `test/lit/vmi_new/**/*.pto` RUN first segment, oracle (b2e2818e9 binary) vs new | 617 files / 793 RUN lines, **791/793 identical**; the two diffs are the known diagnostic-count cases `vmi_reduction_element_types` and `vmi_vcvt_fptosi_new_paths_invalid` |
| golden-bind per-rule IR probe | 105 `bind.*.generic.mlir`, `-vmi-to-vpto=vmi-rule-emit=shadow` | rc mismatch 0, **stdout (IR) mismatch 0**; `R_CREATEMASK_S` `status=hit` on 18 files |
| synthetic probe | `vmi_to_vpto_constant_mask(.rematerialize).pto`; `vmi_layout_assignment_create_group_mask_s16/s32_dynamic.pto` | `R_CMASK_S` hit, `R_CGMASK_S` hit; rc and emitted IR identical to the oracle |
| rejection diagnostic | `vmi_create_group_mask_invalid`, `vmi_constant_mask_{element_count,element_type,attr_kind}_invalid` | rc / stdout / stderr **identical** on both binaries |
| generated tables | `--emit-cpp-rule-table`, `--check-cpp-rule-table` | **in sync** (cast 118 rules / memory 32 rows) |
| candidates / dispatch | `--check-candidates --check-dispatch` | 62 / 0 / 278 and 13 / 269 (unchanged) |
| coverage | `--check-coverage --hand-rows ... --phase P1` | forwardRows=27, phaseMismatches=0, reverseRules=62 (unchanged) |
| handwritten emit P3 | `--check-no-handwritten-emit --phase P3 --registry-dump` | scopeOps=14, **H_op=0, H_sym=0**; old symbols absent, drive entries present |
| handwritten emit P4 | `--check-no-handwritten-emit --phase P4 --registry-dump` | scopeOps=30, **H_op=2, H_sym=2** (the two dense load/store residuals, unchanged) |
| shadow-run | `--shadow-run` | 288/288, 95/95, L1/L2/L3 1.0; output files unchanged |
| shadow rule-emit | `--shadow-rule-emit` | 36/36 modules byte-identical, 103/103 functions; output files unchanged |
| shadow byte diff, N=10 | `--shadow-byte-diff --runs 10` | 380/380 identical, deterministic; output files unchanged |
| lit/vmi_new | `llvm-lit -s -j 32` | **617 / 565 / 52**, fail set name-identical to the archived DP arm (`only_in_dp = only_in_current = []`) |
| lit/vpto | `llvm-lit -s -j 16` | **630 / 629 / 1** (`vpto/vmi_f4x2_to_bf16x2_vcvt_llvm.pto`) |
| compliance | `check_changed_code.py --repo . --base HEAD` | checked_files=5, **errors=0 warnings=0** |

The `--check-no-handwritten-emit --registry-dump` run still prints the
pre-existing `required_drive_entry "lowerRule_<RuleId>"` template failures for
the nine P1 cast entries (the tool literal-matches that template); that is the
known limitation recorded in the P2 charter section 3.3-5 and is unrelated to
this sub-batch.  The P3 metrics are honest at 0/0.

## 4. Open items

- P4 merge/interleave (`vintlv` / `vdintlv` / the mask binary ops) and the P5
  group/reduce/elementwise/fused classes remain.
- Gen A (generate the `VMILayoutSupport*.inc` legality/cost tables from the
  rulebase) remains.
- The two dense load/store address-illegal / diagnostic fall-throughs
  (`OneToNVMILoadOpPattern`, `OneToNVMIStoreOpPattern`) remain the only
  H_op/H_sym contributors (2/2).
