<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI lowering rulebase P5 sub-batch 4: vdhist / vchist findings

> Status: **landed and measured**.  `pto.vmi.vdhist` and `pto.vmi.vchist` are
> migrated to the rulebase: the bare-`*` rows `R_VDHIST_S` / `R_VCHIST_S`,
> the shared `VMIHistogramLowering` procedure in
> `VMIToVPTOPatternInternals5.cpp`, and the C++ drive pattern
> `OneToNVMIRuleHistogramOpPattern` are landed, the two hand-written patterns
> are deleted, and the emitted VPTO IR is byte-identical to the pre-change build
> on every `test/lit/vmi_new` RUN line and every golden bind/lower probe.

## 1. Change

- Worktree: `.work/upstream-port/workspaces/port-upgrade-recon`, branch
  `feature/vmi-layout-solver-cost-rework`, base `163a10fda` (the P5 b3
  commit).
- Files:
  - `tools/vmi-rulegen/vmi_rulegen/s1_rulebase.py` -- the two `MemRule`
    rows and the two `CPP_MEMORY_OP_CLASS` entries.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp` -- the `Vdhist` /
    `Vchist` `VMIRuleOpClass` values, the `VMIHistogramLowering` forward
    declaration, and the `OneToNVMIRuleHistogramOpPattern` drive pattern.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleMemTable.gen.inc` -- regenerated
    (cast 118 rules / memory 46 rows).
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals5.cpp` -- the two
    hand-written patterns became the shared `VMIHistogramLowering` helper (the
    byte-for-byte move of their one-line `matchAndRewrite` bodies).
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals7.cpp` -- the two
    drive registrations; the deleted registrations are removed.
  - `docs/designs/rulebase-td-skeleton/coverage/migration-manifest.json` --
    the two new P5 scope entries.

## 2. Rule, plan and fact

    {"R_VDHIST_S", VMIRuleOpClass::Vdhist, "*", "Vdhist", ""}
    {"R_VCHIST_S", VMIRuleOpClass::Vchist, "*", "Vchist", ""}

The two deleted patterns read no bound layout.  Each converted the physical
source/mask/bin tokens with `prepareHistogramPhysicalPlan`, ran the per-part
`lowerHistogramChunk` loop and replaced the op with the flat converted halves;
that whole body already lived in the shared `lowerVMIHistogramToVPTO`
function, so the two rules differ only in the VPTO histogram op
(`Dhistv2Op` / `Chistv2Op`) and the op class.  Each op therefore has one bare
`*` row and the drive pattern is the sole registered emitter.

## 3. Verification (measured at the change commit)

| Gate | Command | Result |
|---|---|---|
| corpus A/B, byte diff | every `test/lit/vmi_new/**/*.pto` RUN first segment, oracle (`096b8882b` binary) vs new | 617 files / 793 RUN lines, 680 comparable jobs, **680/680 identical** |
| golden-bind/lower IR probe | 105 `bind.*.generic.mlir` + 105 `lower.*.generic.mlir`, `-vmi-to-vpto=vmi-rule-emit=shadow` | **210/210 rc + stdout identical**; the only stderr deltas are the expected `R_GBRC_S` (7) and `R_VDHIST_S` (1) `status=hit` trace pairs plus their `part=Vdhist` step lines (0 removed, 0 unexpected) |
| corpus coverage of the ops | `grep -rl vmi.vdhist/vchist` | 13 + 8 `test/lit/vmi_new` files; 1 golden bind probe contains `vdhist`, 0 contain `vchist` |
| generated tables | `--emit-cpp-rule-table`, `--check-cpp-rule-table` | **in sync** (cast 118 rules / memory 46 rows) |
| candidates / dispatch | `--check-candidates --check-dispatch` | 62 / 0 / 278 and 13 / 269 (unchanged) |
| coverage | `--check-coverage --hand-rows ... --phase P1` | forwardRows=27, phaseMismatches=0, reverseRules=62 (unchanged) |
| handwritten emit P5 | `--check-no-handwritten-emit --phase P5 --registry-dump` | scopeOps=**44**, **H_op=2, H_sym=2** (vdhist/vchist clean; registry has 20 `OneToNVMIRuleHistogramOpPattern` entries and 0 deleted entries; the 9 `lowerRule_<RuleId>` placeholders of the P1 cast scope remain the known registry-dump tool limitation) |
| shadow-run | `--shadow-run` | 288/288, 95/95, L1/L2/L3 1.0; output files unchanged |
| shadow rule-emit | `--shadow-rule-emit` | 36/36 modules byte-identical, 103/103 functions, L1/L2 97/103; unchanged |
| shadow byte diff, N=10 | `--shadow-byte-diff --runs 10` | 380/380 identical, deterministic; unchanged |
| lit/vmi_new | `llvm-lit -s -j 32` | **617 / 565 / 52**, fail set name-identical to the b3 arm (`diff` empty) |
| lit/vpto | `llvm-lit -s -j 16` | **630 / 629 / 1** (`vpto/vmi_f4x2_to_bf16x2_vcvt_llvm.pto`) |
| compliance | `check_changed_code.py --repo . --base HEAD` | checked_files=5, **errors=0 warnings=0** |

Unlike the reduce sub-batches, both ops have real frozen-corpus coverage (21 lit
files), so the byte-level golden evidence is real; the one golden bind probe
carries the expected `R_VDHIST_S status=hit` trace pair.

## 4. Open items

- P5 remainder: elementwise/arithmetic (vec_scalar/carry/vmull/vexpdif/unary/
  cmp/select/vselr/active_prefix_index/compress), group_reduce, channel_split/
  channel_merge/shuffle, ensure_layout/broadcast/iota/constant, pack/unpack.
  See [P5-inventory-and-charter.md](P5-inventory-and-charter.md).
- Gen A (generate the `VMILayoutSupport*.inc` legality/cost tables from the
  rulebase) remains at 0%.
- The two dense load/store address-illegal / diagnostic fall-throughs
  (`OneToNVMILoadOpPattern`, `OneToNVMIStoreOpPattern`) remain the only
  H_op/H_sym contributors (2/2).
