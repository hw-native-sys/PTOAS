<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI lowering rulebase P5 sub-batch 10: group_reduce findings

> Status: **landed and measured**.  `pto.vmi.group_reduce_{addf,addi,maxi,maxf,
> mini,minf}` are migrated to the rulebase: the bare-`*` row
> `R_GMREDUCE_S`, the shared `VMIGroupReduceLowering` template and the C++
> drive template `OneToNVMIRuleGroupReduceOpPattern` are landed, the
> hand-written template and its registration are deleted, and the emitted VPTO
> IR is byte-identical to the b9 build on every `test/lit/vmi_new` RUN line
> and every golden bind/lower probe.  This completes the P5 migration of every
> registered Layer-2 hand-written emit path in scope.

## 1. Change

- Worktree: `.work/upstream-port/workspaces/port-upgrade-recon`, branch
  `feature/vmi-layout-solver-cost-rework`, base `3768b94c9` (the P5 b9
  commit).
- Files:
  - `tools/vmi-rulegen/vmi_rulegen/s1_rulebase.py` -- the one `MemRule` row
    and the one `CPP_MEMORY_OP_CLASS` entry.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp` -- the `GroupReduce`
    `VMIRuleOpClass` value, the lowering forward declaration and the drive
    template.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleMemTable.gen.inc` -- regenerated
    (cast 118 rules / memory 67 rows).
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals5.cpp` -- the
    hand-written template became the shared lowering (the byte-for-byte move of
    its `matchAndRewrite` body; only the base class becomes a plain lowering
    with a private `getTypeConverter()`).
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals7.cpp` -- the drive
    registrations replace the deleted registrations.
  - `docs/designs/rulebase-td-skeleton/coverage/migration-manifest.json` --
    the six new P5 scope entries.

## 2. Rule, plan and facts

    {"R_GMREDUCE_S", VMIRuleOpClass::GroupReduce, "*", "GroupReduce", ""}

The deleted template `OneToNVMIGroupReduceOpPattern<OpTy, GroupReduceOpTy,
RowReduceOpTy, CombineOpTy>` read the bound layout only *inside* the shared
procedure to run `getSupport` and `classifyGroupReduceLoweringPlan` (the
compact-masked-rows / one-block / two-block / four-block / full-deinterleaved /
contiguous-rows decision tree), never as a dispatch key.  All six
instantiations therefore share one bare `*` row and one
`VMIGroupReduceLowering` procedure; the only per-op axes are the three VPTO
ops and the layout-support overload.  The sole drive template is their sole
registered emitter.

## 3. Verification (measured at the change commit)

| Gate | Command | Result |
|---|---|---|
| corpus A/B, byte diff | every `test/lit/vmi_new/**/*.pto` RUN first segment, b9 baseline binary vs new | 617 files / 792 RUN lines, 792 comparable jobs, **791 deterministic jobs identical**; the lone difference is the pre-existing non-deterministic diagnostic-count case `vmi_reduction_element_types.pto` |
| golden-bind/lower IR probe + synthetic probes | 105 `bind.*.generic.mlir` + 105 `lower.*.generic.mlir` plus 19 lit-derived probes, `-vmi-to-vpto=vmi-rule-emit=shadow` | **229/229 rc + stdout identical**; only the expected new `status=hit` traces and step lines; the new rule `R_GMREDUCE_S` hit 19 times (golden addf/addi/maxf probes plus the synthetic i16/i8/maxf/minmaxf/group-sum probes) |
| generated tables | `--emit-cpp-rule-table`, `--check-cpp-rule-table` | **in sync** (cast 118 rules / memory 67 rows) |
| candidates / dispatch | `--check-candidates --check-dispatch` | 62 / 0 / 278 and 13 / 269 (unchanged) |
| handwritten emit P5 | `--check-no-handwritten-emit --phase P5 --registry-dump` | scopeOps=**79**, **H_op=2, H_sym=2** (unchanged; only the pre-existing 9 `lowerRule_<RuleId>` template-string tool-limitation errors and the two documented dense load/store residual errors remain; the new drive entry is present in the registry) |
| shadow-run | `--shadow-run` | 288/288, 95/95, L1/L2/L3 1.0; output files unchanged |
| shadow rule-emit | `--shadow-rule-emit` | 36/36 modules byte-identical, 103/103 functions, L1/L2 97/103; output files unchanged |
| shadow byte diff, N=10 | `--shadow-byte-diff --runs 10` | 380/380 identical, deterministic; output files unchanged |
| lit/vmi_new | `llvm-lit -s -j 16` | **617 / 565 / 52**, fail set name-identical to the b7 oracle arm (empty setdiff on 52 names) |
| lit/vpto | `llvm-lit -s -j 16` | **630 / 629 / 1** (`vpto/vmi_f4x2_to_bf16x2_vcvt_llvm.pto`) |
| compliance | `check_changed_code.py --repo . --base HEAD` | checked_files=5, **errors=0 warnings=0** |

## 4. Open items

- P5 migration is complete for every registered Layer-2 hand-written emit path
  in scope (79 scope ops; the only H_op/H_sym contributors are the two
  documented dense load/store residuals).  See
  [P5-inventory-and-charter.md](P5-inventory-and-charter.md).
- Gen A (generate the `VMILayoutSupport*.inc` legality/cost tables from the
  rulebase, with a `--check` assertion that the generated
  `enumerateCandidates` matches the hand-written tables) remains at 0%: the
  legality/cost carriers are still hand-written.  This is the next P5 task.
- The dead unregistered `OneToNVMIShiftOpPattern` struct is annotated, not
  migrated (no manifest entry; superseded by the unified masked vshl/vshr
  pattern).
