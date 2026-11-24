<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI lowering rulebase P5 sub-batch 3: group_broadcast findings

> Status: **landed and measured**.  `pto.vmi.group_broadcast` is migrated to
> the rulebase: the bare-`*` row `R_GBRC_S`, the shared
> `VMIGroupBroadcastLowering` procedure in
> `VMIToVPTOPatternInternals5.cpp`, and the C++ drive pattern
> `OneToNVMIRuleGroupBroadcastOpPattern` are landed, the hand-written pattern
> is deleted, and the emitted VPTO IR is byte-identical to the pre-change build
> on every golden bind probe and every `test/lit/vmi_new` RUN line.

## 1. Change

- Worktree: `.work/upstream-port/workspaces/port-upgrade-recon`, branch
  `feature/vmi-layout-solver-cost-rework`, base `cdb1fc6e6` (the P5 b2
  commit).
- Files:
  - `tools/vmi-rulegen/vmi_rulegen/s1_rulebase.py` -- the `MemRule` row and
    the `CPP_MEMORY_OP_CLASS` entry.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp` -- the
    `VMIRuleOpClass::GroupBroadcast` value, the `VMIGroupBroadcastLowering`
    forward declaration, and the `OneToNVMIRuleGroupBroadcastOpPattern` drive
    pattern.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleMemTable.gen.inc` -- regenerated
    (cast 118 rules / memory 44 rows).
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals5.cpp` -- the
    hand-written pattern became the shared `VMIGroupBroadcastLowering` helper
    (the byte-for-byte move of its `matchAndRewrite` body).
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals7.cpp` -- the drive
    registration; the deleted registration is removed.
  - `docs/designs/rulebase-td-skeleton/coverage/migration-manifest.json` -- the
    new P5 scope entry.

## 2. Rule, plan and fact

    {"R_GBRC_S", VMIRuleOpClass::GroupBroadcast, "*", "GroupBroadcast", ""}

The deleted hand-written pattern read no bound layout.  It converted the
physical input with `getVMIPhysicalConversionInput`, delegated the whole
emission to the shared `lowerGroupBroadcastParts` procedure, and replaced the
op with the flat converted values.  The static key is therefore the bare `*`
wildcard with no layout, variant or option axis; the rule pattern is the sole
registered emitter.

## 3. Verification (measured at the change commit)

| Gate | Command | Result |
|---|---|---|
| corpus A/B, byte diff | every `test/lit/vmi_new/**/*.pto` RUN first segment, oracle (`096b8882b` binary) vs new | 617 files / 793 RUN lines, 680 comparable jobs, **680/680 identical** |
| golden-bind/lower IR probe | 105 `bind.*.generic.mlir` + 105 `lower.*.generic.mlir`, `-vmi-to-vpto=vmi-rule-emit=shadow` | **210/210 rc + stdout identical**; the only stderr deltas are the expected `R_GBRC_S status=hit` trace pair on the **7** golden bind files that contain `pto.vmi.group_broadcast` (0 removed, 0 unexpected lines) |
| corpus coverage of the op | `grep -rl vmi.group_broadcast` | 17 `test/lit/vmi_new` files, 7 golden bind files |
| generated tables | `--emit-cpp-rule-table`, `--check-cpp-rule-table` | **in sync** (cast 118 rules / memory 44 rows) |
| candidates / dispatch | `--check-candidates --check-dispatch` | 62 / 0 / 278 and 13 / 269 (unchanged) |
| coverage | `--check-coverage --hand-rows ... --phase P1` | forwardRows=27, phaseMismatches=0, reverseRules=62 (unchanged) |
| handwritten emit P5 | `--check-no-handwritten-emit --phase P5 --registry-dump` | scopeOps=**42**, **H_op=2, H_sym=2** (group_broadcast clean; registry has 12 `OneToNVMIRuleGroupBroadcastOpPattern` entries and 0 deleted entries) |
| shadow-run | `--shadow-run` | 288/288, 95/95, L1/L2/L3 1.0; output files unchanged |
| shadow rule-emit | `--shadow-rule-emit` | 36/36 modules byte-identical, 103/103 functions, L1/L2 97/103; unchanged |
| shadow byte diff, N=10 | `--shadow-byte-diff --runs 10` | 380/380 identical, deterministic; unchanged |
| lit/vmi_new | `llvm-lit -s -j 32` | **617 / 565 / 52**, fail set name-identical to the archived DP arm (`only_in_dp = only_in_now = []`) |
| lit/vpto | `llvm-lit -s -j 16` | **630 / 629 / 1** (`vpto/vmi_f4x2_to_bf16x2_vcvt_llvm.pto`) |
| compliance | `check_changed_code.py --repo . --base HEAD` | checked_files=5, **errors=0 warnings=0** |

Unlike the reduce sub-batches, this op is present in the frozen corpus, so the
byte-level golden evidence is real (7 bind files) and the `=shadow` trace
delta is the expected one per case.

## 4. Open items

- P5 remainder: elementwise/arithmetic (vec_scalar/carry/vmull/vexpdif/unary/
  cmp/select/vselr/active_prefix_index/compress), group_reduce, vdhist/vchist,
  channel_split/channel_merge, shuffle, ensure_layout, broadcast, iota, constant,
  pack/unpack.  See [P5-inventory-and-charter.md](P5-inventory-and-charter.md).
- Gen A (generate the `VMILayoutSupport*.inc` legality/cost tables from the
  rulebase) remains at 0%.
- The two dense load/store address-illegal / diagnostic fall-throughs
  (`OneToNVMILoadOpPattern`, `OneToNVMIStoreOpPattern`) remain the only
  H_op/H_sym contributors (2/2).
