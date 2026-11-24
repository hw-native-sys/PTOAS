<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI lowering rulebase P5 sub-batch 2: reduce_maxf/maxi/minf/mini findings

> Status: **landed and measured**.  `pto.vmi.reduce_maxf`, `pto.vmi.reduce_maxi`,
> `pto.vmi.reduce_minf` and `pto.vmi.reduce_mini` are migrated to the
> rulebase: the bare-`*` rows `R_REDUCEMAXF_S` / `R_REDUCEMAXI_S` /
> `R_REDUCEMINF_S` / `R_REDUCEMINI_S`, the shared
> `VMIReduceMinMaxLowering` procedure in
> `VMIToVPTOPatternInternals5.cpp`, and the C++ drive pattern
> `OneToNVMIRuleReduceMinMaxOpPattern` are landed, the shared hand-written
> template is deleted, and the emitted VPTO IR is byte-identical to the
> pre-change build on every synthetic probe and every `test/lit/vmi_new`
> RUN line.

## 1. Change

- Worktree: `.work/upstream-port/workspaces/port-upgrade-recon`, branch
  `feature/vmi-layout-solver-cost-rework`, base `955c37d8f` (the P5 b1
  commit).
- Files:
  - `tools/vmi-rulegen/vmi_rulegen/s1_rulebase.py` -- the four `MemRule`
    rows and the four `CPP_MEMORY_OP_CLASS` entries.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp` -- the
    `ReduceMaxF`/`ReduceMaxI`/`ReduceMinF`/`ReduceMinI`
    `VMIRuleOpClass` values, the `VMIReduceMinMaxLowering` forward
    declaration, and the `OneToNVMIRuleReduceMinMaxOpPattern` drive pattern.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleMemTable.gen.inc` -- regenerated
    (cast 118 rules / memory 43 rows).
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals5.cpp` -- the shared
    `OneToNVMIReduceMinMaxOpPattern<SourceOp, ChunkReduceOp, CombineOp>`
    template became the shared
    `VMIReduceMinMaxLowering<SourceOp, ChunkReduceOp, CombineOp>` helper (the
    byte-for-byte move of its three reduction methods and `matchAndRewrite`).
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals7.cpp` -- the four
    drive registrations; the four deleted template registrations are removed.
  - `docs/designs/rulebase-td-skeleton/coverage/migration-manifest.json` --
    the four new P5 scope entries.

## 2. Rule, plan and fact

    {"R_REDUCEMAXF_S", VMIRuleOpClass::ReduceMaxF, "*", "ReduceMinMax", ""}
    {"R_REDUCEMAXI_S", VMIRuleOpClass::ReduceMaxI, "*", "ReduceMinMax", ""}
    {"R_REDUCEMINF_S", VMIRuleOpClass::ReduceMinF, "*", "ReduceMinMax", ""}
    {"R_REDUCEMINI_S", VMIRuleOpClass::ReduceMinI, "*", "ReduceMinMax", ""}

The deleted shared template read no bound layout.  Each instantiation converted
the physical result types, validated the source/mask/result chunks
(`validatePhysicalParts`), tried the equivalent-mask combine path
(`combineEquivalentMaskedParts<CombineOp>` + one chunk reduce) and otherwise
ran the sequential per-chunk reduce + combine loop
(`lowerSequentialReduction`).  The only per-op axes are the chunk-reduce op
(`VcmaxOp`/`VcminOp`), the combine op (`VmaxOp`/`VminOp`) and the op class,
so each op has one bare `*` row and one shared procedure.  The drive pattern
is the sole registered emitter for all four ops.

## 3. Verification (measured at the change commit)

| Gate | Command | Result |
|---|---|---|
| corpus A/B, byte diff | every `test/lit/vmi_new/**/*.pto` RUN first segment, oracle (`096b8882b` binary) vs new | 617 files / 793 RUN lines, 680 comparable jobs, **680/680 identical** |
| golden-bind/lower IR probe | 105 `bind.*.generic.mlir` + 105 `lower.*.generic.mlir`, `-vmi-to-vpto=vmi-rule-emit=shadow` | **210/210 identical** (rc/stdout/stderr) |
| synthetic probe, hit | 7 valid `reduce_max/min` bind probes (f16 1-part, f32 2/4-part, i32 1/2-part for max; f16 1-part for min; i32 2-part for mini) | every `-vmi-to-vpto` run byte-identical (rc/stdout/stderr); `R_REDUCEMAXF_S`/`R_REDUCEMAXI_S`/`R_REDUCEMINF_S`/`R_REDUCEMINI_S` each `status=hit` in `=shadow` |
| generated tables | `--emit-cpp-rule-table`, `--check-cpp-rule-table` | **in sync** (cast 118 rules / memory 43 rows) |
| candidates / dispatch | `--check-candidates --check-dispatch` | 62 / 0 / 278 and 13 / 269 (unchanged) |
| coverage | `--check-coverage --hand-rows ... --phase P1` | forwardRows=27, phaseMismatches=0, reverseRules=62 (unchanged) |
| handwritten emit P5 | `--check-no-handwritten-emit --phase P5 --registry-dump` | scopeOps=**41**, **H_op=2, H_sym=2** (reduce_max/min clean; registry has 52 `OneToNVMIRuleReduceMinMaxOpPattern` entries and 0 deleted-template entries) |
| shadow-run | `--shadow-run` | 288/288, 95/95, L1/L2/L3 1.0; output files unchanged |
| shadow rule-emit | `--shadow-rule-emit` | 36/36 modules byte-identical, 103/103 functions, L1/L2 97/103; unchanged |
| shadow byte diff, N=10 | `--shadow-byte-diff --runs 10` | 380/380 identical, deterministic; unchanged |
| lit/vmi_new | `llvm-lit -s -j 32` | **617 / 565 / 52**, fail set name-identical to the archived DP arm (`only_in_dp = only_in_now = []`) |
| lit/vpto | `llvm-lit -s -j 16` | **630 / 629 / 1** (`vpto/vmi_f4x2_to_bf16x2_vcvt_llvm.pto`) |
| compliance | `check_changed_code.py --repo . --base HEAD` | checked_files=5, **errors=0 warnings=0** |

The frozen golden corpus again contains **no** `reduce_max/min` occurrence, so
the valid-emission evidence is the seven synthetic probes; the invalid
`reduce_shape` diagnostics (`vmi_to_vpto_reduce_shape_invalid.pto`) are covered
by the corpus A/B run, which also exercises `validatePhysicalParts`.

## 4. Open items

- P5 remainder: elementwise/arithmetic (shift/vec_scalar/carry/vmull/vexpdif/
  unary/cmp/select/vselr/active_prefix_index/compress), group_reduce,
  group_broadcast, vdhist/vchist, channel_split/channel_merge, shuffle,
  ensure_layout, broadcast, iota, constant, pack/unpack.  See
  [P5-inventory-and-charter.md](P5-inventory-and-charter.md).
- Gen A (generate the `VMILayoutSupport*.inc` legality/cost tables from the
  rulebase) remains at 0%.
- The two dense load/store address-illegal / diagnostic fall-throughs
  (`OneToNVMILoadOpPattern`, `OneToNVMIStoreOpPattern`) remain the only
  H_op/H_sym contributors (2/2).
