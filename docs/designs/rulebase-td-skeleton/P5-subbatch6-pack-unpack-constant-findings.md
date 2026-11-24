<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI lowering rulebase P5 sub-batch 6: pack / unpack / constant findings

> Status: **landed and measured**.  `pto.vmi.unpack`, `pto.vmi.pack` and
> `pto.vmi.constant` are migrated to the rulebase: the bare-`*` rows
> `R_UNPACK_S`, `R_PACK_S` and `R_CONSTANT_S`, the shared
> `lowerUnpackParts` / `lowerPackParts` / `lowerConstantParts` procedures,
> and the three C++ drive patterns
> `OneToNVMIRule{Unpack,Pack,Constant}OpPattern` are landed, the three
> hand-written patterns are deleted, and the emitted VPTO IR is byte-identical
> to the pre-change build on every `test/lit/vmi_new` RUN line and every golden
> bind/lower probe.

## 1. Change

- Worktree: `.work/upstream-port/workspaces/port-upgrade-recon`, branch
  `feature/vmi-layout-solver-cost-rework`, base `605ae47a8` (the P5 b5
  commit).
- Files:
  - `tools/vmi-rulegen/vmi_rulegen/s1_rulebase.py` -- the three `MemRule`
    rows and the three `CPP_MEMORY_OP_CLASS` entries.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp` -- the three
    `VMIRuleOpClass` values, the `lowerConstantParts` forward declaration and
    the three drive patterns.
  - `lib/PTO/Transforms/VMIToVPTO/VMIRuleMemTable.gen.inc` -- regenerated
    (cast 118 rules / memory 53 rows).
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOMaskInternals.cpp` -- the pack and
    unpack pattern bodies became the shared `lowerPackParts` /
    `lowerUnpackParts` procedures (this unit is included before
    `VMIRuleEmitter.cpp`, so the drive patterns call them directly).
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals0.cpp` -- the
    constant pattern body became the shared `lowerConstantParts` procedure.
  - `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals7.cpp` -- the drive
    registrations replace the three deleted pattern registrations.
  - `docs/designs/rulebase-td-skeleton/coverage/migration-manifest.json` --
    the three new P5 scope entries.

## 2. Rules, plans and facts

    {"R_UNPACK_S",   VMIRuleOpClass::Unpack,   "*", "Unpack",   ""}
    {"R_PACK_S",     VMIRuleOpClass::Pack,     "*", "Pack",     ""}
    {"R_CONSTANT_S", VMIRuleOpClass::Constant, "*", "Constant", ""}

None of the three deleted patterns used the bound layout as a dispatch key.
`unpack` forwarded the converted source parts unchanged; `pack` checked the
converted physical arity and forwarded the flattened operands unchanged;
`constant` remapped a signed/unsigned integer splat to its signless equivalent
and materialized one `pto.vdup` per converted result with an all-true mask.
Each op therefore keeps one bare `*` row whose one emit step is a call into the
extracted procedure, and the three drive patterns are the sole registered
emitters (so every diagnostic the deleted bodies emitted is preserved).

## 3. Verification (measured at the change commit)

| Gate | Command | Result |
|---|---|---|
| corpus A/B, byte diff | every `test/lit/vmi_new/**/*.pto` RUN first segment, oracle (`096b8882b`-era `p5b1_oracle`) vs new | 617 files / 793 RUN lines, 680 comparable jobs, **680/680 identical** |
| golden-bind/lower IR probe | 105 `bind.*.generic.mlir` + 105 `lower.*.generic.mlir`, `-vmi-to-vpto=vmi-rule-emit=shadow` | **210/210 rc + stdout identical**; only the expected new `R_UNPACK_S` (72 lines / 30 probes) and `R_CONSTANT_S` (1) `status=hit` traces plus their step lines (0 removed, 0 unexpected) |
| synthetic pack probe | `vmi_to_vpto_memory_footprint.pto` `-vmi-lower-unified-to-legacy -vmi-to-vpto=vmi-rule-emit=shadow` | rc + stdout identical; oracle 0 hits, new `R_PACK_S` (3) and `R_UNPACK_S` (4) `status=hit`; new-only stderr is exactly the expected trace + step lines |
| corpus coverage of the ops | `grep -rl` | unpack 130 lit / 60 golden files; pack 4 / 1; constant 11 / 4 |
| generated tables | `--emit-cpp-rule-table`, `--check-cpp-rule-table` | **in sync** (cast 118 rules / memory 53 rows) |
| candidates / dispatch | `--check-candidates --check-dispatch` | 62 / 0 / 278 and 13 / 269 (unchanged) |
| coverage | `--check-coverage --hand-rows ... --phase P1` | forwardRows=27, phaseMismatches=0, reverseRules=62 (unchanged) |
| handwritten emit P5 | `--check-no-handwritten-emit --phase P5 --registry-dump` | scopeOps=**51**, **H_op=2, H_sym=2** (unchanged; only the pre-existing 9 `lowerRule_<RuleId>` template-string tool-limitation errors and the two documented dense load/store residual errors remain) |
| shadow-run | `--shadow-run` | 288/288, 95/95, L1/L2/L3 1.0; unchanged |
| shadow rule-emit | `--shadow-rule-emit` | 36/36 modules byte-identical, 103/103 functions, L1/L2 97/103; unchanged |
| shadow byte diff, N=10 | `--shadow-byte-diff --runs 10` | 380/380 identical, deterministic; unchanged |
| lit/vmi_new | `llvm-lit -s -j 16` | **617 / 565 / 52**, fail set name-identical to the b5 arm (`diff` empty after stripping the runner's `(N of M)` suffix) |
| lit/vpto | `llvm-lit -s -j 16` | **630 / 629 / 1** (`vpto/vmi_f4x2_to_bf16x2_vcvt_llvm.pto`) |
| compliance | `check_changed_code.py --repo . --base HEAD` | checked_files=6, **errors=0 warnings=0** |

`pack` has the least golden coverage (its one golden file is a `PROBE` stage),
so the synthetic probe above is the primary `R_PACK_S` `status=hit` evidence;
the corpus A/B byte diff also exercises it (3 hits in
`vmi_to_vpto_memory_footprint.pto`).

## 4. Open items

- P5 remainder: iota/group_iota, shuffle, the elementwise/arithmetic family
  (vec_scalar/carry/vmull/vexpdif/unary/cmp/select/vselr/active_prefix_index/
  compress) and group_reduce.  See
  [P5-inventory-and-charter.md](P5-inventory-and-charter.md).
- Gen A (generate the `VMILayoutSupport*.inc` legality/cost tables from the
  rulebase) remains at 0%.
- The two dense load/store address-illegal / diagnostic fall-throughs
  (`OneToNVMILoadOpPattern`, `OneToNVMIStoreOpPattern`) remain the only
  H_op/H_sym contributors (2/2).
