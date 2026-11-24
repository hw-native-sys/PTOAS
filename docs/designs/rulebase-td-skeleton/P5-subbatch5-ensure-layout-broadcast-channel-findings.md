<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI lowering rulebase P5 sub-batch 5: ensure_layout / broadcast / channel_split / channel_merge findings

> Status: **landed and measured**.  `pto.vmi.ensure_layout`, `pto.vmi.broadcast`,
> `pto.vmi.channel_split` and `pto.vmi.channel_merge` are migrated to the
> rulebase: the bare-`*` rows `R_ENSURELAYOUT_S`, `R_BROADCAST_S`,
> `R_CHSPLIT_S` and `R_CHMERGE_S`, the shared `lowerEnsureLayoutParts` /
> `lowerBroadcastParts` / `lowerChannelSplitParts` / `lowerChannelMergeParts`
> procedures, and the four C++ drive patterns
> `OneToNVMIRule{EnsureLayout,Broadcast,ChannelSplit,ChannelMerge}OpPattern` are
> landed, the four hand-written patterns are deleted, and the emitted VPTO IR is
> byte-identical to the pre-change build on every `test/lit/vmi_new` RUN line
> and every golden bind/lower probe.

## 1. Change

- Worktree: `.work/upstream-port/workspaces/port-upgrade-recon`, branch
  `feature/vmi-layout-solver-cost-rework`, base `558fef55f` (the P5 b4
  commit).
- Files:
  - `tools/vmi-rulegen/vmi_rulegen/s1_rulebase.py` -- the four `MemRule`
    rows and the four `CPP_MEMORY_OP_CLASS` entries.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp` -- the four
    `VMIRuleOpClass` values, the four static procedure forward declarations and
    the four drive patterns.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleMemTable.gen.inc` -- regenerated
    (cast 118 rules / memory 50 rows).
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals0.cpp` -- the
    ensure_layout and broadcast pattern bodies became the shared
    `lowerEnsureLayoutParts` / `lowerBroadcastParts` procedures.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals7.cpp` -- the
    channel_split and channel_merge pattern bodies became the shared
    `lowerChannelSplitParts` / `lowerChannelMergeParts` procedures; the four
    drive registrations replace the deleted pattern registrations.
  - `docs/designs/rulebase-td-skeleton/coverage/migration-manifest.json` --
    the four new P5 scope entries.

## 2. Rules, plans and facts

    {"R_ENSURELAYOUT_S", VMIRuleOpClass::EnsureLayout, "*", "EnsureLayout", ""}
    {"R_BROADCAST_S",    VMIRuleOpClass::Broadcast,    "*", "Broadcast",    ""}
    {"R_CHSPLIT_S",      VMIRuleOpClass::ChannelSplit, "*", "ChannelSplit", ""}
    {"R_CHMERGE_S",      VMIRuleOpClass::ChannelMerge, "*", "ChannelMerge", ""}

None of the four deleted patterns used the bound layout as a dispatch key.
`ensure_layout` read the source/result vreg layouts only inside
`materializeEnsureLayoutConversion`; `channel_split`/`channel_merge`
validated the contiguous/deinterleaved relation and planned the conversion in
`materializeDataLayoutConversion`; `broadcast` read no layout at all and
materialized one `vdup` per converted result.  Each op therefore keeps one bare
`*` row whose one emit step is a call into the extracted procedure, and the
four drive patterns are the sole registered emitters (so every diagnostic the
deleted bodies emitted is preserved).

## 3. Verification (measured at the change commit)

| Gate | Command | Result |
|---|---|---|
| corpus A/B, byte diff | every `test/lit/vmi_new/**/*.pto` RUN first segment, oracle (`096b8882b` binary) vs new | 617 files / 793 RUN lines, 680 comparable jobs, **680/680 identical** |
| golden-bind/lower IR probe | 105 `bind.*.generic.mlir` + 105 `lower.*.generic.mlir`, `-vmi-to-vpto=vmi-rule-emit=shadow` | **210/210 rc + stdout identical**; only the expected `R_ENSURELAYOUT_S` (65 lines / 25 probes), `R_BROADCAST_S` (19 / 10), `R_GBRC_S` (7) and `R_VDHIST_S` (1) `status=hit` traces plus their step lines (0 removed, 0 unexpected) |
| corpus coverage of the ops | `grep -rl vmi.{op}` | ensure_layout 75 lit / 49 golden files; broadcast 14 / 29; channel_split 10 / 1; channel_merge 11 / 1 |
| generated tables | `--emit-cpp-rule-table`, `--check-cpp-rule-table` | **in sync** (cast 118 rules / memory 50 rows) |
| candidates / dispatch | `--check-candidates --check-dispatch` | 62 / 0 / 278 and 13 / 269 (unchanged) |
| coverage | `--check-coverage --hand-rows ... --phase P1` | forwardRows=27, phaseMismatches=0, reverseRules=62 (unchanged) |
| handwritten emit P5 | `--check-no-handwritten-emit --phase P5 --registry-dump` | scopeOps=**48**, **H_op=2, H_sym=2** (registry has 12/12/12/10 drive-pattern entries and 0 deleted entries) |
| shadow-run | `--shadow-run` | 288/288, 95/95, L1/L2/L3 1.0; output files unchanged |
| shadow rule-emit | `--shadow-rule-emit` | 36/36 modules byte-identical, 103/103 functions, L1/L2 97/103; unchanged |
| shadow byte diff, N=10 | `--shadow-byte-diff --runs 10` | 380/380 identical, deterministic; unchanged |
| lit/vmi_new | `llvm-lit -s -j 16` | **617 / 565 / 52**, fail set name-identical to the b4 arm (`diff` empty) |
| lit/vpto | `llvm-lit -s -j 16` | **630 / 629 / 1** (`vpto/vmi_f4x2_to_bf16x2_vcvt_llvm.pto`) |
| compliance | `check_changed_code.py --repo . --base HEAD` | checked_files=5, **errors=0 warnings=0** |

`ensure_layout` and `broadcast` have broad frozen-corpus coverage; the two
channel ops are covered by 21 lit files and their one golden file each is an
assign/probe stage, so the golden probes carry no channel_split/merge trace.  The
synthetic equivalent is the corpus A/B byte diff, which does exercise both ops.

## 4. Open items

- P5 remainder: elementwise/arithmetic (vec_scalar/carry/vmull/vexpdif/unary/
  cmp/select/vselr/active_prefix_index/compress), group_reduce, shuffle, iota,
  constant, pack/unpack.  See [P5-inventory-and-charter.md](P5-inventory-and-charter.md).
- Gen A (generate the `VMILayoutSupport*.inc` legality/cost tables from the
  rulebase) remains at 0%.
- The two dense load/store address-illegal / diagnostic fall-throughs
  (`OneToNVMILoadOpPattern`, `OneToNVMIStoreOpPattern`) remain the only
  H_op/H_sym contributors (2/2).
