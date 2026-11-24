<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI lowering rulebase P5 sub-batch 7: iota / group_iota / shuffle findings

> Status: **landed and measured**.  `pto.vmi.iota`, `pto.vmi.group_iota` and
> `pto.vmi.shuffle` are migrated to the rulebase: the bare-`*` rows
> `R_IOTA_S` and `R_SHUFFLE_S`, the shared `VMIIotaLowering<IotaOp>` and
> `VMIShuffleLowering<SourceOp>` procedures, and the C++ drive patterns
> `OneToNVMIRuleIotaOpPattern` (one template, two instantiations) and
> `OneToNVMIRuleShuffleOpPattern` are landed, the two hand-written patterns
> are deleted, and the emitted VPTO IR is byte-identical to the pre-change
> build on every `test/lit/vmi_new` RUN line and every golden bind/lower
> probe.

## 1. Change

- Worktree: `.work/upstream-port/workspaces/port-upgrade-recon`, branch
  `feature/vmi-layout-solver-cost-rework`, base `eed5e7e5b` (the P5 b6
  commit).
- Files:
  - `tools/vmi-rulegen/vmi_rulegen/s1_rulebase.py` -- the `R_IOTA_S` /
    `R_SHUFFLE_S` `MemRule` rows and the two `CPP_MEMORY_OP_CLASS` entries.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp` -- the `Iota` /
    `Shuffle` `VMIRuleOpClass` values, the `VMIIotaLowering` /
    `VMIShuffleLowering` template forward declarations and the two drive
    patterns.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleMemTable.gen.inc` -- regenerated
    (cast 118 rules / memory 55 rows).
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals0.cpp` -- the
    `OneToNVMIIotaOpPattern` template body became the shared
    `VMIIotaLowering<IotaOp>` procedure (the private helpers and the
    `if constexpr` grouped-iota dispatch move unchanged; only
    `*this->getTypeConverter()` becomes `*typeConverter`).
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals7.cpp` -- the
    shuffle pattern body became the shared `VMIShuffleLowering<SourceOp>`
    procedure, and the drive registrations replace the deleted pattern
    registrations.
  - `docs/designs/rulebase-td-skeleton/coverage/migration-manifest.json` --
    the three new P5 scope entries (`iota`, `group_iota`, `shuffle`).

## 2. Rules, plans and facts

    {"R_IOTA_S",    VMIRuleOpClass::Iota,    "*", "Iota",    ""}
    {"R_SHUFFLE_S", VMIRuleOpClass::Shuffle, "*", "Shuffle", ""}

The deleted iota template read the bound result layout only to choose its
contiguous / deinterleaved / grouped plan *inside* the lowering, never as a
dispatch key, so `iota` and `group_iota` share one bare `*` row and the
one `VMIIotaLowering` template is instantiated once per op.  The deleted
shuffle pattern read no bound layout at all (its lane0-splat / forwarding /
vselr plans come from the op), so it has its own bare `*` row.  The drive
patterns are the sole registered emitters (so every diagnostic the deleted
bodies emitted is preserved).

## 3. Verification (measured at the change commit)

| Gate | Command | Result |
|---|---|---|
| corpus A/B, byte diff | every `test/lit/vmi_new/**/*.pto` RUN first segment, oracle (`096b8882b`-era `p5b1_oracle`) vs new | 617 files / 793 RUN lines, 680 comparable jobs, **680/680 identical** |
| golden-bind/lower IR probe | 105 `bind.*.generic.mlir` + 105 `lower.*.generic.mlir`, `-vmi-to-vpto=vmi-rule-emit=shadow` | **210/210 rc + stdout identical**; only the expected new `R_IOTA_S` (3 hits) `status=hit` traces plus their step lines (0 removed, 0 unexpected) |
| synthetic shuffle probe | `vmi_to_vpto_shuffle_forwarding.pto` `-vmi-lower-unified-to-legacy -vmi-mask-granularity-assignment -vmi-layout-assignment -vmi-to-vpto=vmi-rule-emit=shadow` | rc + stdout identical; oracle 0 hits, new `R_SHUFFLE_S` (6) `status=hit`; new-only stderr is exactly the expected trace + step lines |
| corpus coverage of the ops | `grep -rl` | iota/group_iota 4 lit / 1 golden files; shuffle 5 lit / 1 golden (a `PROBE` stage, hence the synthetic probe); the corpus A/B byte diff exercises both |
| generated tables | `--emit-cpp-rule-table`, `--check-cpp-rule-table` | **in sync** (cast 118 rules / memory 55 rows) |
| candidates / dispatch | `--check-candidates --check-dispatch` | 62 / 0 / 278 and 13 / 269 (unchanged) |
| coverage | `--check-coverage --hand-rows ... --phase P1` | forwardRows=27, phaseMismatches=0, reverseRules=62 (unchanged) |
| handwritten emit P5 | `--check-no-handwritten-emit --phase P5 --registry-dump` | scopeOps=**54**, **H_op=2, H_sym=2** (unchanged; only the pre-existing 9 `lowerRule_<RuleId>` template-string tool-limitation errors and the two documented dense load/store residual errors remain) |
| shadow-run | `--shadow-run` | 288/288, 95/95, L1/L2/L3 1.0; unchanged |
| shadow rule-emit | `--shadow-rule-emit` | 36/36 modules byte-identical, 103/103 functions, L1/L2 97/103; unchanged |
| shadow byte diff, N=10 | `--shadow-byte-diff --runs 10` | 380/380 identical, deterministic; unchanged |
| lit/vmi_new | `llvm-lit -s -j 16` | **617 / 565 / 52**, fail set name-identical to the b6 arm |
| lit/vpto | `llvm-lit -s -j 16` | **630 / 629 / 1** (`vpto/vmi_f4x2_to_bf16x2_vcvt_llvm.pto`) |
| compliance | `check_changed_code.py --repo . --base HEAD` | checked_files=5, **errors=0 warnings=0** |

## 4. Open items

- P5 remainder: the elementwise/arithmetic family (vec_scalar / carry-output /
  carry-input / vmull / vexpdif / unary / cmp / select / vselr /
  active_prefix_index / compress) and group_reduce.  See
  [P5-inventory-and-charter.md](P5-inventory-and-charter.md).
- The `OneToNVMIShiftOpPattern` struct is dead and unregistered (superseded by
  the unified masked vshl/vshr pattern); it is annotated, not migrated.
- Gen A (generate the `VMILayoutSupport*.inc` legality/cost tables from the
  rulebase) remains at 0%.
- The two dense load/store address-illegal / diagnostic fall-throughs
  (`OneToNVMILoadOpPattern`, `OneToNVMIStoreOpPattern`) remain the only
  H_op/H_sym contributors (2/2).
