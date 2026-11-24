<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI lowering rulebase P5 sub-batch 9: elementwise/arithmetic remainder findings

> Status: **landed and measured**.  The elementwise/arithmetic family is fully
> migrated: the bare-`*` rows `R_VEXPDIF_S`, `R_UNARY_S`, `R_CMP_S`,
> `R_SELECT_S`, `R_VSELR_S`, `R_ACTIVEPREFIXINDEX_S` and
> `R_COMPRESS_S`, the shared `VMIVexpdifLowering` / `VMIVUnaryLowering` /
> `VMICmpLowering` / `VMISelectLowering` / `VMIVselrLowering` /
> `VMIActivePrefixIndexLowering` / `VMIVCompressLowering` procedures, and
> the C++ drive templates are landed, the seven hand-written classes are
> deleted, and the emitted VPTO IR is byte-identical to the b8 build on every
> `test/lit/vmi_new` RUN line and every golden bind/lower probe.

## 1. Change

- Worktree: `.work/upstream-port/workspaces/port-upgrade-recon`, branch
  `feature/vmi-layout-solver-cost-rework`, base `1be3d4539` (the P5 b8
  commit).
- Files:
  - `tools/vmi-rulegen/vmi_rulegen/s1_rulebase.py` -- the seven `MemRule`
    rows and the seven `CPP_MEMORY_OP_CLASS` entries.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp` -- the `Vexpdif` /
    `Unary` / `Cmp` / `Select` / `Vselr` / `ActivePrefixIndex` /
    `Compress` `VMIRuleOpClass` values, the seven lowering forward
    declarations and the seven drive templates.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleMemTable.gen.inc` -- regenerated
    (cast 118 rules / memory 66 rows).
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals4.cpp` -- the
    seven hand-written classes became the shared lowerings (the byte-for-byte
    move of their `matchAndRewrite` bodies; only the base class becomes a
    plain lowering with a private `getTypeConverter()`).
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals7.cpp` -- the
    drive registrations replace the deleted registrations, including the
    mask-unary registration that was folded into the structural add.
  - `docs/designs/rulebase-td-skeleton/coverage/migration-manifest.json` --
    the eight new P5 scope entries.

## 2. Rules, plans and facts

    {"R_VEXPDIF_S",          VMIRuleOpClass::Vexpdif,          "*", "Vexpdif",          ""}
    {"R_UNARY_S",            VMIRuleOpClass::Unary,            "*", "Unary",            ""}
    {"R_CMP_S",              VMIRuleOpClass::Cmp,              "*", "Cmp",              ""}
    {"R_SELECT_S",           VMIRuleOpClass::Select,           "*", "Select",           ""}
    {"R_VSELR_S",            VMIRuleOpClass::Vselr,            "*", "Vselr",            ""}
    {"R_ACTIVEPREFIXINDEX_S",VMIRuleOpClass::ActivePrefixIndex,"*", "ActivePrefixIndex",""}
    {"R_COMPRESS_S",         VMIRuleOpClass::Compress,         "*", "Compress",         ""}

None of the seven deleted classes read the bound layout as a dispatch key.
vexpdif keeps its f32 one-result and f16 EVEN/ODD f32 two-result plans inside
the shared procedure; the single mask unary (mask_not -> pnot) keeps the
all-true pnot seed; cmp keeps the predicate legality diagnostic and the
signedness-carrier / predicate-width plans; select, vselr, active_prefix_index
and compress each keep their one physical-part validation and emit.  The op
axis is the template instantiation plus the per-op diagnostics, so each class
has one shared procedure and one bare `*` row (cmp and unary are templates
with two and one live instantiations).  Each drive template is itself a
template so the lowering definition, which lives in the pattern unit included
after `VMIRuleEmitter.cpp`, is only instantiated in the registration unit.

## 3. Verification (measured at the change commit)

| Gate | Command | Result |
|---|---|---|
| corpus A/B, byte diff | every `test/lit/vmi_new/**/*.pto` RUN first segment, b8 baseline binary vs new | 617 files / 792 RUN lines, 792 comparable jobs, **790 deterministic jobs identical**; the two differences are the pre-existing non-deterministic diagnostic-count cases `vmi_reduction_element_types.pto` (25 runs each: new 13x1 / 9x2 / 3x3 errors, b8 18x1 / 5x2 / 1x3 / 1x4) and `vmi_vcvt_fptosi_new_paths_invalid.pto` |
| golden-bind/lower IR probe + synthetic probes | 105 `bind.*.generic.mlir` + 105 `lower.*.generic.mlir` plus 12 lit-derived probes, `-vmi-to-vpto=vmi-rule-emit=shadow` | **222/222 rc + stdout identical**; only the expected new `status=hit` traces and step lines; the seven new rules hit: `R_VEXPDIF_S` 3, `R_UNARY_S` 1, `R_CMP_S` 3, `R_SELECT_S` 1, `R_VSELR_S` 1, `R_ACTIVEPREFIXINDEX_S` 1, `R_COMPRESS_S` 1 |
| generated tables | `--emit-cpp-rule-table`, `--check-cpp-rule-table` | **in sync** (cast 118 rules / memory 66 rows) |
| candidates / dispatch | `--check-candidates --check-dispatch` | 62 / 0 / 278 and 13 / 269 (unchanged) |
| handwritten emit P5 | `--check-no-handwritten-emit --phase P5 --registry-dump` | scopeOps=**73**, **H_op=2, H_sym=2** (unchanged; only the pre-existing 9 `lowerRule_<RuleId>` template-string tool-limitation errors and the two documented dense load/store residual errors remain; the seven new drive entries are present in the registry) |
| shadow-run | `--shadow-run` | 288/288, 95/95, L1/L2/L3 1.0; output files unchanged |
| shadow rule-emit | `--shadow-rule-emit` | 36/36 modules byte-identical, 103/103 functions, L1/L2 97/103; output files unchanged |
| shadow byte diff, N=10 | `--shadow-byte-diff --runs 10` | 380/380 identical, deterministic; output files unchanged |
| lit/vmi_new | `llvm-lit -s -j 16` | **617 / 565 / 52**, fail set name-identical to the b7 oracle arm (empty setdiff on 52 names) |
| lit/vpto | `llvm-lit -s -j 16` | **630 / 629 / 1** (`vpto/vmi_f4x2_to_bf16x2_vcvt_llvm.pto`) |
| compliance | `check_changed_code.py --repo . --base HEAD` | checked_files=5, **errors=0 warnings=0** |

The golden corpus already exercises vexpdif (1 bind file), cmpf/cmpi (3) and
select (1); the remaining rules get valid-emission evidence from the synthetic
probes (`vmi_to_vpto_vexpdif_f32`, `vmi_to_vpto_vexpdif_f16`,
`vmi_to_vpto_mask_logic`, `vmi_to_vpto_vselr`,
`vmi_to_vpto_active_prefix_index`, `vmi_to_vpto_compress`).

## 4. Open items

- P5 remainder: `group_reduce` (1 class / 6 instantiations, ~1000 lines).  See
  [P5-inventory-and-charter.md](P5-inventory-and-charter.md).
- Gen A (generate the `VMILayoutSupport*.inc` legality/cost tables from the
  rulebase) remains at 0%.
- The two dense load/store address-illegal / diagnostic fall-throughs
  (`OneToNVMILoadOpPattern`, `OneToNVMIStoreOpPattern`) remain the only
  H_op/H_sym contributors (2/2).
