<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI lowering rulebase P5 sub-batch 8: vec_scalar / carry / vmull findings

> Status: **landed and measured**.  The elementwise/arithmetic part-1 family is
> migrated to the rulebase: the bare-`*` rows `R_VECSCALAR_S`,
> `R_CARRYOUT_S`, `R_CARRYIN_S` and `R_VMULL_S`, the shared
> `VMIVecScalarLowering` / `VMICarryOutputLowering` /
> `VMICarryInputLowering` / `VMIVmullLowering` procedures, and the C++
> drive patterns `OneToNVMIRuleVecScalarOpPattern` (six instantiations),
> `OneToNVMIRuleCarryOutputOpPattern` / `OneToNVMIRuleCarryInputOpPattern`
> (two each) and `OneToNVMIRuleVmullOpPattern` are landed, the four
> hand-written templates are deleted, and the emitted VPTO IR is byte-identical
> to the pre-change build on every `test/lit/vmi_new` RUN line and every
> golden bind/lower probe.

## 1. Change

- Worktree: `.work/upstream-port/workspaces/port-upgrade-recon`, branch
  `feature/vmi-layout-solver-cost-rework`, base `2dae224b6` (the P5 b7
  commit).
- Files:
  - `tools/vmi-rulegen/vmi_rulegen/s1_rulebase.py` -- the four `MemRule`
    rows and the four `CPP_MEMORY_OP_CLASS` entries.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp` -- the `VecScalar` /
    `CarryOutput` / `CarryInput` / `Vmull` `VMIRuleOpClass` values, the
    four lowering forward declarations and the four drive templates.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleMemTable.gen.inc` -- regenerated
    (cast 118 rules / memory 59 rows).
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals4.cpp` -- the four
    hand-written templates became the shared lowerings (the byte-for-byte move
    of their `matchAndRewrite` bodies; only `*this->getTypeConverter()`
    becomes `*typeConverter`).
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals7.cpp` -- the
    drive registrations replace the deleted registrations and
    `populateVMIArithmeticPatterns` gains the `traceRuleEmit` parameter.
  - `docs/designs/rulebase-td-skeleton/coverage/migration-manifest.json` --
    the eleven new P5 scope entries.

## 2. Rules, plans and facts

    {"R_VECSCALAR_S", VMIRuleOpClass::VecScalar,   "*", "VecScalar",   ""}
    {"R_CARRYOUT_S",  VMIRuleOpClass::CarryOutput, "*", "CarryOutput", ""}
    {"R_CARRYIN_S",   VMIRuleOpClass::CarryInput,  "*", "CarryInput",  ""}
    {"R_VMULL_S",     VMIRuleOpClass::Vmull,       "*", "Vmull",       ""}

None of the four deleted templates read the bound layout as a dispatch key: the
vec_scalar body lowercases each physical source/mask part through
`lowerPointwisePhysicalParts` with the per-op VPTO target; the two carry
templates validate the 32-bit data / b32 mask part shapes and emit one
`pto.vaddc`/`pto.vsubc` (or `pto.vaddcs`/`pto.vsubcs`) per part; and
vmull validates the 64-lane i32/ui32 parts and emits one `pto.vmull` per
part.  The op axis is the VPTO target plus the per-op diagnostics, so each
lowering family has one shared procedure and one bare `*` row.  One drive
template per family is the sole registered emitter (11 op instantiations over
four rows).  The vec_scalar/carry/vmull drive templates are themselves
templates so the lowering definition, which lives in the pattern unit included
after `VMIRuleEmitter.cpp`, is only instantiated in the registration unit.

## 3. Verification (measured at the change commit)

| Gate | Command | Result |
|---|---|---|
| corpus A/B, byte diff | every `test/lit/vmi_new/**/*.pto` RUN first segment, oracle (HEAD `2dae224b6` binary) vs new | 617 files / 792 RUN lines, 792 comparable jobs, **791 deterministic jobs identical**; the lone difference is the pre-existing non-deterministic diagnostic-count case `vmi_vcvt_fptosi_new_paths_invalid.pto` (25 runs each: oracle 17x1 / 8x2 errors, new 15x1 / 10x2 errors) |
| golden-bind/lower IR probe + synthetic probes | 105 `bind.*.generic.mlir` + 105 `lower.*.generic.mlir` plus 6 lit-derived probes, `-vmi-to-vpto=vmi-rule-emit=shadow` | **216/216 rc + stdout identical**; only the expected new `status=hit` traces and step lines; the four new rules hit: `R_VECSCALAR_S` 3, `R_CARRYOUT_S` 1, `R_CARRYIN_S` 1, `R_VMULL_S` 2 |
| generated tables | `--emit-cpp-rule-table`, `--check-cpp-rule-table` | **in sync** (cast 118 rules / memory 59 rows) |
| candidates / dispatch | `--check-candidates --check-dispatch` | 62 / 0 / 278 and 13 / 269 (unchanged) |
| handwritten emit P5 | `--check-no-handwritten-emit --phase P5 --registry-dump` | scopeOps=**65**, **H_op=2, H_sym=2** (unchanged; only the pre-existing 9 `lowerRule_<RuleId>` template-string tool-limitation errors and the two documented dense load/store residual errors remain; the four new drive entries are present in the registry) |
| shadow-run | `--shadow-run` | 288/288, 95/95, L1/L2/L3 1.0; output files unchanged |
| shadow rule-emit | `--shadow-rule-emit` | 36/36 modules byte-identical, 103/103 functions, L1/L2 97/103; output files unchanged |
| shadow byte diff, N=10 | `--shadow-byte-diff --runs 10` | 380/380 identical, deterministic; output files unchanged |
| lit/vmi_new | `llvm-lit -s -j 16` | **617 / 565 / 52**, fail set name-identical to the oracle arm (empty setdiff on 52 names) |
| lit/vpto | `llvm-lit -s -j 16` | **630 / 629 / 1** (`vpto/vmi_f4x2_to_bf16x2_vcvt_llvm.pto`) |
| compliance | `check_changed_code.py --repo . --base HEAD` | checked_files=5, **errors=0 warnings=0** |

Because the frozen golden corpus contains no vec_scalar / carry / vmull
occurrence, the valid-emission evidence is the six synthetic probes
(`vmi_to_vpto_vector_scalar_ops`, `vmi_lower_vmaxs_vmins_integer`,
`vmi_lower_vshrs_signedness`, `vmi_to_vpto_carry`,
`vmi_to_vpto_vmull_contiguous`, `vmi_to_vpto_vmull_deinterleaved`); the
corpus A/B exercises all of them through their own lit pipelines.

## 4. Open items

- P5 remainder: the elementwise/arithmetic remainder (vexpdif / unary / cmp /
  select / vselr / active_prefix_index / compress, 8 instantiations) and
  group_reduce (6 instantiations).  See
  [P5-inventory-and-charter.md](P5-inventory-and-charter.md).
- Gen A (generate the `VMILayoutSupport*.inc` legality/cost tables from the
  rulebase) remains at 0%.
- The two dense load/store address-illegal / diagnostic fall-throughs
  (`OneToNVMILoadOpPattern`, `OneToNVMIStoreOpPattern`) remain the only
  H_op/H_sym contributors (2/2).
