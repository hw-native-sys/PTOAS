<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI lowering rulebase P5 sub-batch 1: reduce_addi / reduce_addf findings

> Status: **landed and measured**.  `pto.vmi.reduce_addi` and
> `pto.vmi.reduce_addf` are migrated to the rulebase: the bare-`*` rows
> `R_REDUCEADDI_S` / `R_REDUCEADDF_S`, the shared `VMIReduceAddLowering`
> procedure in `VMIToVPTOPatternInternals4.cpp`, and the C++ drive pattern
> `OneToNVMIRuleReduceAddOpPattern` are landed, the two hand-written patterns
> are deleted, and the emitted VPTO IR is byte-identical to the pre-change
> build on every synthetic probe and every `test/lit/vmi_new` RUN line.

## 1. Change

- Worktree: `.work/upstream-port/workspaces/port-upgrade-recon`, branch
  `feature/vmi-layout-solver-cost-rework`, base `096b8882b` (the P4 b2
  commit).
- Files:
  - `tools/vmi-rulegen/vmi_rulegen/s1_rulebase.py` -- the two `MemRule` rows
    and the two `CPP_MEMORY_OP_CLASS` entries.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp` -- the `ReduceAddI` /
    `ReduceAddF` `VMIRuleOpClass` values, the `VMIReduceAddLowering`
    forward declaration, and the `OneToNVMIRuleReduceAddOpPattern` drive
    pattern.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleMemTable.gen.inc` -- regenerated
    (cast 118 rules / memory 39 rows).
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals4.cpp` -- the two
    `OneToNVMIReduceAddI/FOpPattern` structs became the shared
    `VMIReduceAddLowering<SourceOp>` helper (the byte-for-byte move of their
    two `matchAndRewrite` bodies).
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals7.cpp` -- the two
    drive registrations; the two deleted registrations are removed.
  - `docs/designs/rulebase-td-skeleton/coverage/migration-manifest.json` --
    the two new P5 scope entries.

## 2. Rule, plan and fact

    {"R_REDUCEADDI_S", VMIRuleOpClass::ReduceAddI, "*", "ReduceAdd", ""}
    {"R_REDUCEADDF_S", VMIRuleOpClass::ReduceAddF, "*", "ReduceAdd", ""}

The two deleted patterns read no bound layout.  Each converted the physical
result types, validated the source/mask/result chunks with
`buildReduceAddPhysicalPlan`, then delegated the whole emission to
`lowerReduceAddParts` (both already op-independent helpers in the shared
procedure library).  The only per-op axes are the result-type getter
(`getConvertedResultTypesOrFailure` for the integer op versus
`getConvertedResultTypes(op, 0, ...)` for the float op) and the two diagnostic
labels (`reduce_addi` / `reduce_addf` and the matching first-lane-mask
text), so each op has one bare `*` row and one shared procedure.  The drive
pattern is the sole registered emitter for both ops.

## 3. Verification (measured at the change commit)

| Gate | Command | Result |
|---|---|---|
| corpus A/B, byte diff | every `test/lit/vmi_new/**/*.pto` RUN first segment, oracle (`096b8882b` binary) vs new | 617 files / 793 RUN lines, 680 comparable jobs, **680/680 identical**; the two known non-deterministic diagnostic-count cases (`vmi_reduction_element_types`, `vmi_vcvt_fptosi_new_paths_invalid`) both happened to match this run |
| golden-bind/lower IR probe | 105 `bind.*.generic.mlir` + 105 `lower.*.generic.mlir`, `-vmi-to-vpto=vmi-rule-emit=shadow` | **210/210 identical** (rc/stdout/stderr) |
| synthetic probe, hit | 5 valid `reduce_add` bind probes (`ra_f16_1part`, `ra_f32_2part`, `ra_f32_4part`, `ra_i32_1part`, `ra_i32_2part`) | every `-vmi-to-vpto` run byte-identical (rc/stdout/stderr); `R_REDUCEADDI_S` / `R_REDUCEADDF_S` each `status=hit` in `=shadow` with the sole trace-line delta |
| generated tables | `--emit-cpp-rule-table`, `--check-cpp-rule-table` | **in sync** (cast 118 rules / memory 39 rows) |
| candidates / dispatch | `--check-candidates --check-dispatch` | 62 / 0 / 278 and 13 / 269 (unchanged) |
| coverage | `--check-coverage --hand-rows ... --phase P1` | forwardRows=27, phaseMismatches=0, reverseRules=62 (unchanged) |
| handwritten emit P3 | `--check-no-handwritten-emit --phase P3 --registry-dump` | scopeOps=14, **H_op=0, H_sym=0** |
| handwritten emit P4 | `--check-no-handwritten-emit --phase P4 --registry-dump` | scopeOps=35, **H_op=2, H_sym=2** (the two dense load/store residuals, unchanged) |
| handwritten emit P5 | `--check-no-handwritten-emit --phase P5 --registry-dump` | scopeOps=**37**, **H_op=2, H_sym=2** (reduce_add clean; registry has 24 `OneToNVMIRuleReduceAddOpPattern` entries and 0 deleted-symbol entries) |
| shadow-run | `--shadow-run` | 288/288, 95/95, L1/L2/L3 1.0; output files unchanged |
| shadow rule-emit | `--shadow-rule-emit` | 36/36 modules byte-identical, 103/103 functions, L1/L2 97/103; output files unchanged |
| shadow byte diff, N=10 | `--shadow-byte-diff --runs 10` | 380/380 identical, deterministic; output files unchanged |
| lit/vmi_new | `llvm-lit -s -j 32` | **617 / 565 / 52**, fail set name-identical to the archived DP arm (`only_in_dp = only_in_now = []`) |
| lit/vpto | `llvm-lit -s -j 16` | **630 / 629 / 1** (`vpto/vmi_f4x2_to_bf16x2_vcvt_llvm.pto`) |
| compliance | `check_changed_code.py --repo . --base HEAD` | checked_files=5, **errors=0 warnings=0** |

The `--check-no-handwritten-emit --registry-dump` run still prints the
pre-existing `required_drive_entry "lowerRule_<RuleId>"` template failures for
the nine P1 cast entries (the tool literal-matches that template); that is the
known limitation recorded in the P2 charter section 3.3-5 and is unrelated to
this sub-batch.

Because the frozen golden corpus contains **no** `reduce_add` occurrence (the
four lit cases are one assignment case and three negative diagnostic cases), the
valid-emission evidence is the five synthetic probes above; the two negative
diagnostic cases are covered by the corpus A/B.

## 4. Open items

- P5 remainder (~35 pattern classes / ~40+ op instantiations): `group_reduce`,
  `group_broadcast`, `reduce_minmax`, `vdhist`/`vchist`, `channel_split`/
  `channel_merge`, `shuffle`, `shift`, `vec_scalar`, `carry_input`/
  `carry_output`, `vmull`, `vexpdif`, `unary`, `cmp`, `select`,
  `vselr`, `active_prefix_index`, `compress`, `pack`/`unpack`,
  `broadcast`, `iota`, `constant`, `ensure_layout`; see
  [P5-inventory-and-charter.md](P5-inventory-and-charter.md).
- Gen A (generate the `VMILayoutSupport*.inc` legality/cost tables from the
  rulebase) remains at 0%.
- The two dense load/store address-illegal / diagnostic fall-throughs
  (`OneToNVMILoadOpPattern`, `OneToNVMIStoreOpPattern`) remain the only
  H_op/H_sym contributors (2/2).
